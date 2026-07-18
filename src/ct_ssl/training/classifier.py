from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from ..eval.classifier import ClassificationConfig, classify_tuple
from ..eval.heatmap import HeatmapProjector
from ..models.grouped_merger import GroupedMergedResNet


CLASS_NAMES: Tuple[str, ...] = ("Normal", "Iskemik", "Hemoragik", "Tidak Layak")


class StrokeClassifier(nn.Module):

    def __init__(
        self,
        backbone: GroupedMergedResNet,
        num_classes: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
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


def _generate_pseudo_labels(
    backbone: GroupedMergedResNet,
    ssl_module,
    scorer,
    dataset,
    device: str,
    heatmap_grid: int = 7,
    cls_config: Optional[ClassificationConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    heat = HeatmapProjector(scorer, grid=heatmap_grid)
    name_to_idx = {n: i for i, n in enumerate(CLASS_NAMES)}
    cfg = cls_config or ClassificationConfig()

    feats_list: list = []
    labels_list: list = []

    feat_list: list = []
    for i in range(len(dataset)):
        views = dataset[i].views
        with torch.no_grad():
            x = views.unsqueeze(0).to(device)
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
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float32)
    nonzero = int((counts > 0).sum())
    if nonzero <= 1:
        return None
    counts = np.where(counts > 0, counts, 1.0)
    inv = 1.0 / counts
    inv = inv * (len(CLASS_NAMES) / inv.sum())
    return torch.from_numpy(inv)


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
    pseudo_normal_index: float = 0.35
    pseudo_delta: float = 0.10
    pseudo_extreme_outlier: float = 0.97


@dataclass
class ClassifierTrainResult:
    history: list = field(default_factory=list)
    val_history: list = field(default_factory=list)
    train_idx: list = field(default_factory=list)
    val_idx: list = field(default_factory=list)
    best_val_loss: float = float("inf")
    final_state: Optional[dict] = None
    final_class_weights: Optional[torch.Tensor] = None
    final_class_counts: Optional[np.ndarray] = None
    final_pseudo_labels: Optional[np.ndarray] = None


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
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    print(f"[classifier] pseudo-label distribution: {dict(zip(CLASS_NAMES, counts.tolist()))}")

    class_weights = _class_weights_from_labels(labels) if cfg.use_class_weights else None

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
        best_state = {
            "head": {k: vv.detach().cpu().clone() for k, vv in model.head.state_dict().items()},
        }
    else:
        model.head.load_state_dict(best_state["head"])
    result.final_state = best_state
    return result
