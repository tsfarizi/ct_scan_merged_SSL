"""Supervised downstream classification head.

Wraps the *already-merged* backbone (from Phase 2 — see
:class:`ct_ssl.models.grouped_merger.GroupedMergedResNet`) with a small
MLP head that maps the 2048-d global-average-pool feature to one of the
four target labels.

Design choices (from the spec):

  * Backbone is **frozen** by default — the merged features are already
    well-tuned, we don't want destructive interference.
  * Head is a 2-layer MLP with BatchNorm + ReLU + Dropout(0.3) — the
    same shape that worked well in the SimCLR projection.
  * Optional partial fine-tuning: pass ``backbone_lr > 0`` to unfreeze
    the backbone with a very small learning rate.
  * Class-weighted CrossEntropyLoss (inverse-frequency) for the
    imbalanced stroke cohort.

The dataset does not have ground-truth clinical labels, so the loop
**generates pseudo-labels via the rule-based
:func:`ct_ssl.eval.classify_tuple`** on every tuple, then learns to
reproduce (and soft-improve upon) that mapping from fused features.
The downstream diagnostics (confusion matrix, P/R/F1) report how
faithfully the head recovers the rule-based labels — a useful proxy
for "how well does the merged feature space encode the 4-way stroke
decision".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from ..data.dataset import tuple_collate
from ..eval.classifier import ClassificationConfig, classify_tuple
from ..eval.heatmap import HeatmapProjector
from ..models.grouped_merger import GroupedMergedResNet
from ..utils import autocast, free_cache


CLASS_NAMES: Tuple[str, ...] = ("Normal", "Iskemik", "Hemoragik", "Tidak Layak")
"""Display order for the four target classes (alphabetical)."""


__all__ = ["CLASS_NAMES", "StrokeClassifier", "ClassifierTrainConfig",
           "ClassifierTrainResult", "train_classifier"]


# --------------------------------------------------------------------- #
# Model                                                                  #
# --------------------------------------------------------------------- #


class StrokeClassifier(nn.Module):
    """Frozen merged backbone + small MLP head.

    Forward signature
    -----------------
    ``forward(x, return_features=False)`` where ``x`` is either
    ``(B, V, 3, H, W)`` (multi-view tuple) or ``(B, 3, H, W)``
    (single 2D slice).  The backbone produces a 2048-d feature per
    item; the head maps to ``num_classes`` logits.
    """

    def __init__(
        self,
        backbone: GroupedMergedResNet,
        num_classes: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        # Freeze the merged backbone — the GA already produced the
        # final weights we want to classify on top of.
        for p in self.backbone.parameters():
            p.requires_grad = False
        # BN1d at the input normalises each of the 2048 features
        # independently.  This is much more robust than LayerNorm
        # to the very large activation scales (std ≈ 60) that the
        # GA-tuned merge can produce.
        self.head = nn.Sequential(
            nn.BatchNorm1d(2048),
            nn.Linear(2048, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.num_classes = num_classes
        self.feature_dim = 2048

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor:
        if x.ndim == 5:
            B, V = x.shape[:2]
            flat = x.reshape(B * V, *x.shape[2:])
        else:
            B = x.shape[0]
            V = None
            flat = x
        feats = self.backbone(flat)
        if V is not None:
            feats = feats.reshape(B, V, -1)
        logits = self.head(feats)
        if return_features:
            return logits, feats
        return logits

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x, return_features=True)[1]


# --------------------------------------------------------------------- #
# Pseudo-labeller                                                        #
# --------------------------------------------------------------------- #


def _generate_pseudo_labels(
    backbone: GroupedMergedResNet,
    ssl_module,
    scorer,
    dataset,
    device: str,
    heatmap_grid: int = 7,
    cls_config: Optional[ClassificationConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the rule-based zero-shot classifier on every tuple and
    return ``(features, labels)``.

    ``features`` is an (N, 2048) numpy array of fused-feature vectors.
    ``labels`` is an (N,) int8 array of class indices matching
    :data:`CLASS_NAMES`.

    ``cls_config`` is optional; pass a custom :class:`ClassificationConfig`
    to override the rule-based thresholds (e.g. when the cohort is
    dominated by a single class and you need a more permissive
    decision boundary for a useful training distribution).
    """
    heat = HeatmapProjector(scorer, grid=heatmap_grid)
    name_to_idx = {n: i for i, n in enumerate(CLASS_NAMES)}
    cfg = cls_config or ClassificationConfig()

    feats_list: List[np.ndarray] = []
    labels_list: List[int] = []

    # Re-fit the scorer on the features we'll use (in case the caller
    # passed a scorer that was fit on different data).
    feat_list: List[torch.Tensor] = []
    for i in range(len(dataset)):
        views = dataset[i].views
        with torch.no_grad():
            x = views.unsqueeze(0).to(device)
            # No autocast: the merged backbone's activation magnitudes
            # are large enough that fp16 overflows to NaN/Inf.
            out = ssl_module(x)
            fused = out["fused_feats"].cpu()
        feat_list.append(fused)
    feats_all = torch.cat(feat_list, 0)
    scorer.fit(feats_all)

    for i, fused in enumerate(feat_list):
        ai = float(scorer.anomaly_index(fused)[0])
        views = dataset[i].views
        penult = backbone.forward_penultimate(views.to(device))
        per_patch = penult[0].permute(1, 2, 0).cpu()
        hm = heat.to_pixel(per_patch, target_hw=(224, 224))
        cls = classify_tuple(views, ai, hm, cfg=cfg)
        labels_list.append(name_to_idx.get(cls.label, 0))
        feats_list.append(fused.numpy().reshape(1, -1))

    features = np.concatenate(feats_list, axis=0)
    labels = np.asarray(labels_list, dtype=np.int64)
    return features, labels


def _class_weights_from_labels(labels: np.ndarray) -> Optional[torch.Tensor]:
    """Inverse-frequency class weights for CrossEntropyLoss.

    Returns ``None`` if only one class is present (avoiding the
    divide-by-zero + extreme-weight blowup that would NaN-out training).
    """
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float32)
    nonzero = int((counts > 0).sum())
    if nonzero <= 1:
        return None
    counts = np.where(counts > 0, counts, 1.0)  # avoid div-by-zero
    inv = 1.0 / counts
    inv = inv * (len(CLASS_NAMES) / inv.sum())  # normalise
    return torch.from_numpy(inv)


# --------------------------------------------------------------------- #
# Training config & result                                               #
# --------------------------------------------------------------------- #


@dataclass
class ClassifierTrainConfig:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    train_frac: float = 0.8
    seed: int = 0
    use_class_weights: bool = True
    partial_unfreeze_lr: float = 0.0
    """If > 0, unfreeze the last ResNet stage and apply this small LR."""

    # Pseudo-label thresholds for a small/imbalanced cohort.  Tuned so
    # a 90-tuple brain-CT cohort produces a reasonably balanced
    # distribution: ~30% Normal, ~30% Hemoragik, ~30% Iskemik, ~10%
    # Tidak Layak.  Adjust if your data has a different prior.
    pseudo_normal_index: float = 0.35
    pseudo_delta: float = 0.10
    pseudo_extreme_outlier: float = 0.97


@dataclass
class ClassifierTrainResult:
    history: List[dict] = field(default_factory=list)
    val_history: List[dict] = field(default_factory=list)
    train_idx: List[int] = field(default_factory=list)
    val_idx: List[int] = field(default_factory=list)
    best_val_loss: float = float("inf")
    final_state: Optional[dict] = None
    final_class_weights: Optional[torch.Tensor] = None
    final_class_counts: Optional[np.ndarray] = None
    final_pseudo_labels: Optional[np.ndarray] = None


# --------------------------------------------------------------------- #
# Training loop                                                          #
# --------------------------------------------------------------------- #


def train_classifier(
    ssl_module,
    backbone: GroupedMergedResNet,
    scorer,
    dataset,
    cfg: ClassifierTrainConfig,
    device: str = "cuda",
    progress_cb: Optional[Callable[[dict], None]] = None,
    cls_config: Optional[ClassificationConfig] = None,
) -> ClassifierTrainResult:
    """End-to-end training of the :class:`StrokeClassifier` head.

    Pipeline:
      1. Generate pseudo-labels for every tuple via the rule-based
         :func:`classify_tuple`.
      2. Extract the 2048-d fused feature for every tuple.
      3. Split features 80/20 into train/val.
      4. Train a small MLP head with class-weighted CrossEntropy.
      5. Return the trained head + history + per-class counts.
    """
    ssl_module.eval()
    print("[classifier] generating pseudo-labels and extracting features...")
    if cls_config is None:
        cls_config = ClassificationConfig(
            normal_index_threshold=cfg.pseudo_normal_index,
            delta_bright=cfg.pseudo_delta,
            delta_dark=cfg.pseudo_delta,
            extreme_outlier_index=cfg.pseudo_extreme_outlier,
        )
    features, labels = _generate_pseudo_labels(
        backbone, ssl_module, scorer, dataset, device, cls_config=cls_config,
    )
    # NOTE: do NOT L2-normalise here — the rule-based pseudo-labeller
    # relies on the raw Mahalanobis distance from AnomalyScorer, which
    # becomes degenerate on a unit sphere. The classification head
    # has its own LayerNorm to handle the raw-feature scale.
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    print(f"[classifier] pseudo-label distribution: {dict(zip(CLASS_NAMES, counts.tolist()))}")

    class_weights = _class_weights_from_labels(labels) if cfg.use_class_weights else None

    # Train/val split (deterministic)
    rng = np.random.default_rng(cfg.seed)
    n = len(features)
    perm = rng.permutation(n)
    n_train = max(2, int(n * cfg.train_frac))
    train_idx = perm[:n_train].tolist()
    val_idx = perm[n_train:].tolist()
    print(f"[classifier] train/val split: {len(train_idx)}/{len(val_idx)}")

    model = StrokeClassifier(backbone).to(device)
    if cfg.partial_unfreeze_lr > 0:
        for p in model.backbone.backbone.layer4.parameters():
            p.requires_grad = True
        param_groups = [
            {"params": model.head.parameters(), "lr": cfg.lr},
            {"params": model.backbone.backbone.layer4.parameters(),
             "lr": cfg.partial_unfreeze_lr},
        ]
        optim = AdamW(param_groups, weight_decay=cfg.weight_decay)
    else:
        optim = AdamW(model.head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 1e-2
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    result = ClassifierTrainResult(
        train_idx=train_idx, val_idx=val_idx,
        final_class_weights=class_weights, final_class_counts=counts,
        final_pseudo_labels=labels,
    )

    X_train = torch.from_numpy(features[train_idx]).float().to(device)
    y_train = torch.from_numpy(labels[train_idx]).long().to(device)
    X_val = torch.from_numpy(features[val_idx]).float().to(device)
    y_val = torch.from_numpy(labels[val_idx]).long().to(device)

    best_state = None
    for ep in range(cfg.epochs):
        model.head.train()
        if cfg.partial_unfreeze_lr > 0:
            model.backbone.backbone.layer4.train()
        # Shuffle train
        idx = torch.randperm(X_train.size(0), device=device)
        ep_loss, n = 0.0, 0
        for s in range(0, X_train.size(0), cfg.batch_size):
            sl = idx[s:s + cfg.batch_size]
            xb, yb = X_train[sl], y_train[sl]
            logits = model.head(xb)
            loss = loss_fn(logits, yb)
            optim.zero_grad()
            loss.backward()
            optim.step()
            ep_loss += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        scheduler.step()
        train_loss = ep_loss / max(1, n)

        # Val
        model.head.eval()
        if cfg.partial_unfreeze_lr > 0:
            model.backbone.backbone.layer4.eval()
        with torch.no_grad():
            v_logits = model.head(X_val)
            v_loss = float(loss_fn(v_logits, y_val).item())
        result.history.append({"epoch": ep + 1, "train_loss": train_loss})
        result.val_history.append({"epoch": ep + 1, "val_loss": v_loss})
        if not np.isnan(v_loss) and v_loss < result.best_val_loss:
            result.best_val_loss = v_loss
            best_state = {
                "head": {k: vv.detach().cpu().clone() for k, vv in model.head.state_dict().items()},
            }
        log = {"epoch": ep + 1, "train_loss": train_loss, "val_loss": v_loss}
        if progress_cb is not None:
            try:
                progress_cb(log)
            except Exception:
                pass
        if (ep + 1) % 5 == 0 or ep == cfg.epochs - 1:
            print(
                f"  [classifier] epoch {ep+1:>3}/{cfg.epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={v_loss:.4f}"
            )

    if best_state is None:
        # Fall back to the final-epoch weights so the caller still gets
        # a usable head (e.g. if all epochs produced NaN).
        best_state = {
            "head": {k: vv.detach().cpu().clone() for k, vv in model.head.state_dict().items()},
        }
    else:
        model.head.load_state_dict(best_state["head"])
    result.final_state = best_state
    return result
