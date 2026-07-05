# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: .venv (3.12.5.final.0)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Two-Phase Medical SSL — Brain CT
#
# **Phase 1 · Decoupled experts** → **Phase 2 · Group-wise evolutionary merger** → **Unsupervised evaluation on new patients**
#
# - 3 specialists: **Axial** + **Sagittal** + **Coronal** (RadImageNet init)
# - SimCLR pretraining with **gradient accumulation**, **LinearWarmup + CosineAnnealing**, and **radiology-safe augmentation**
# - Merger with a **10-dimensional genome** (2 parameters per group × 5 groups: stem, stage1…stage4)
# - Cross-view NT-Xent on the 90 aligned tuples, **calibration only**
# - Zero-shot classification: *Normal / Hemoragik / Iskemik / Tidak Layak*
# - **Group 5: Unsupervised evaluation on 3 new patients (269 slices) with heatmap + ROI detection**
#
# > **Auto-execute** — the notebook automatically trains the 3 experts (if missing), runs the GA merger (if not yet run).
#

# %% [markdown]
# ## Imports & GPU Setup

# %%
from ct_ssl.runtime import force_cuda, gpu_diag, assert_cuda_or_die
pinned_device = force_cuda(device_index=0)
diag = gpu_diag()

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from ct_ssl.config import CFG
from ct_ssl.config import NotebookConfig
from ct_ssl.data import (
    build_manifest,
    build_alignment,
    MultiViewTupleDataset,
    ExpertSimCLRDataset,
    list_pngs_in_dirs,
    RadiologyAugConfig,
)
from ct_ssl.data.transforms import CTConfig
from ct_ssl.data.dataset import tuple_collate
from ct_ssl.models import (
    load_radimagenet_resnet50,
    ResNet50Features,
    SimCLRProjection,
    build_grouped_merge_spec,
    GroupedMergedResNet,
    GROUPS,
    group_of_key,
    MultiViewSSLModule,
)
from ct_ssl.training import (
    pretrain_expert,
    PretrainConfig,
)
from ct_ssl.evolutionary import evolve_grouped, GroupedEvolutionResult
from ct_ssl.eval import (
    AnomalyScorer,
    HeatmapProjector,
    Retriever,
    classify_tuple,
)
from ct_ssl.data import NewPatientsDataset
from ct_ssl.loss import multi_view_nt_xent, nt_xent_fused
from ct_ssl.utils import autocast, gpu_mem_mb, gpu_mem_total_mb

print(
    f"device: {diag['device']}  ({diag['name']}, "
    f"{diag['vram_total_gb']} GB)  default={diag['default_device']}"
)
print(f"VRAM in use: {gpu_mem_mb():.0f}/{gpu_mem_total_mb():.0f} MB")
print("groups:", GROUPS)

# %% [markdown]
# ## Group 1 · Reactive Data Pipeline

# %%
# Notebook configuration
nb_cfg = NotebookConfig(
    # Phase 1: Expert Pretraining
    pretrain_epochs=15,
    pretrain_bs=4,
    pretrain_accum=8,
    pretrain_lr=3e-4,
    
    # Phase 2: Genetic Algorithm
    ga_generations=30,
    ga_population=16,
    ga_sigma=0.15,
    ga_cal_tuples=45,
    
    # Phase 4: SSL Fine-tuning
    ssl_finetune_epochs=5,
    run_ssl_finetune=True,
    
    # Phase 4: Dashboard
    test_tuple_index=10,
    top_k=4,
    
    # Phase 5: New Patient Evaluation
    selected_patient="AX_HJ",
    slice_index=40,
)
nb_cfg.validate()

print("Notebook configuration loaded:")
for key, value in nb_cfg.to_dict().items():
    print(f"  {key}: {value}")

# %% [markdown]
# **Pipeline configuration**
#
# Parameter konfigurasi diatur langsung sebagai variabel Python.

# %%
# Pipeline configuration
disk_cache_switch = True
image_size = CFG.image_size
cache_size = CFG.cache_size

print(f"disk_cache={disk_cache_switch}  image_size={image_size}  cache_size={cache_size}")

# %%
manifest = build_manifest(CFG.data_root, CFG.view_aliases, CFG.excluded_dirs)
alignment = build_alignment(manifest)
ct_config = CTConfig(
    image_size=int(image_size),
    window_center=CFG.ct_window_center,
    window_width=CFG.ct_window_width,
)
dataset = MultiViewTupleDataset(
    alignment,
    ct_config,
    cache_size=int(cache_size),
    use_disk_cache=bool(disk_cache_switch),
    disk_cache_dir=CFG.cache_dir,
)
print(
    f"manifest: {manifest.n_rows} slices · "
    f"{len(manifest.by_view)} views · "
    f"{len(alignment)} aligned tuples"
)

# %%
by_view_counts = (
    manifest.df.groupby("view").size().rename("n_slices").reset_index()
)
alignment_preview = alignment.to_dataframe().head(8)

print("=== Per-view slice counts ===")
print(by_view_counts.to_string(index=False))
print("\n=== First 8 aligned positive tuples ===")
print(alignment_preview.to_string())

# %% [markdown]
# ## Group 2 · Phase 1 — Decoupled Domain-Specific Pretraining
#
# **Auto-execute** — jika ada expert checkpoint yang hilang di `checkpoints/`, expert tersebut akan dilatih otomatis.
#
# | Expert | Init | Sub-folders | n_slices |
# |---|---|---|---|
# | **Axial**    | RadImageNet | `data/Axial/{Bawah,Atas,Wajah,Tengah} Kepala` | ~380 |
# | **Sagittal** | RadImageNet | `data/Sagittal/Sagittal Kepala` (merged 1+2+3) | ~264 |
# | **Coronal**  | RadImageNet | `data/Coronal/Coronal Wajah` (merged 1+2) | ~200 |
#
# SimCLR dengan **grad-accumulation**, **LinearWarmup → CosineAnnealing**, dan **radiology-safe augmentation** (no color jitter).

# %%
# Pretrain config
pretrain_epochs = 15
pretrain_bs = 4
pretrain_accum = 8
pretrain_lr = 3e-4

# Untuk retrain manual, ubah variabel di bawah:
run_all_experts = False
run_axial_only = False
run_sagittal_only = False
run_coronal_only = False

print(
    f"Effective batch = micro x accum = "
    f"{pretrain_bs} x {pretrain_accum} = {pretrain_bs * pretrain_accum}"
)


# %%
# Helper: safe load state dicts
def _load_one(_p):
    if not _p.exists() or _p.stat().st_size == 0:
        return None
    try:
        _sd = torch.load(_p, map_location="cpu", weights_only=False)
    except Exception as _e:
        print(
            f"[phase1] WARN: {_p.name} corrupt "
            f"({type(_e).__name__}: {str(_e)[:60]}); quarantining."
        )
        try:
            _bak = _p.with_suffix(_p.suffix + ".corrupt")
            if _bak.exists():
                _bak.unlink()
            _p.rename(_bak)
        except Exception:
            _p.unlink(missing_ok=True)
        return None
    if not isinstance(_sd, dict) or len(_sd) < 50:
        print(f"[phase1] WARN: {_p.name} invalid; removing.")
        try:
            _p.unlink(missing_ok=True)
        except Exception:
            pass
        return None
    return _sd

def safe_load_func(_out_paths):
    return (
        _load_one(_out_paths["axial"]),
        _load_one(_out_paths["sagittal"]),
        _load_one(_out_paths["coronal"]),
    )


# %%
from tqdm.auto import tqdm

pretrain_log_axial: list = []
pretrain_log_sagittal: list = []
pretrain_log_coronal: list = []

axial_expert_state = None
sagittal_expert_state = None
coronal_expert_state = None

_ct = CTConfig(
    image_size=CFG.image_size,
    window_center=CFG.ct_window_center,
    window_width=CFG.ct_window_width,
)
_aug = RadiologyAugConfig()

_subs = {
    "axial":    ["data/Axial/Aksial Bawah Kepala", "data/Axial/Aksial Atas Kepala",
                 "data/Axial/Aksial Wajah", "data/Axial/Aksial Tengah Kepala"],
    "sagittal": ["data/Sagittal/Sagittal Kepala"],
    "coronal":  ["data/Coronal/Coronal Wajah"],
}

_out_names = {
    "axial":    "Axial_Expert.pth",
    "sagittal": "Sagittal_Expert.pth",
    "coronal":  "Coronal_Expert.pth",
}
_out_paths = {k: CFG.checkpoint_dir / v for k, v in _out_names.items()}

def _is_corrupt(_p):
    if not _p.exists() or _p.stat().st_size == 0:
        return True
    try:
        _sd = torch.load(_p, map_location="cpu", weights_only=False)
    except Exception:
        return True
    return not isinstance(_sd, dict) or len(_sd) < 50

_missing = [k for k, p in _out_paths.items() if _is_corrupt(p)]
if run_all_experts:
    _to_train = list(_subs.keys())
elif run_axial_only or run_sagittal_only or run_coronal_only:
    _to_train = []
    if run_axial_only:
        _to_train.append("axial")
    if run_sagittal_only:
        _to_train.append("sagittal")
    if run_coronal_only:
        _to_train.append("coronal")
else:
    _to_train = _missing

if _to_train:
    _pbar = tqdm(total=len(_to_train), desc="Phase 1 - experts")
    for _view_name in _to_train:
        _out = _out_paths[_view_name]
        _paths = list_pngs_in_dirs(CFG.data_root, _subs[_view_name])
        _ds = ExpertSimCLRDataset(
            _paths, _ct, _aug, cache_size=64,
            use_disk_cache=True,
            disk_cache_dir=CFG.cache_dir / f"expert_{_view_name}",
        )
        _cfg_t = PretrainConfig(
            epochs=int(pretrain_epochs),
            batch_size=int(pretrain_bs),
            accumulate_steps=int(pretrain_accum),
            lr=float(pretrain_lr),
            warmup_epochs=min(5, max(1, int(pretrain_epochs) // 3)),
        )
        _log = {
            "axial":    pretrain_log_axial,
            "sagittal": pretrain_log_sagittal,
            "coronal":  pretrain_log_coronal,
        }[_view_name]

        if _out.exists():
            print(f"[skip] {_out.name} already exists")
        else:
            _tpl, _sd = load_radimagenet_resnet50(CFG.radimagenet_path, device=pinned_device)
            _bb = ResNet50Features().to(pinned_device)
            _bb.backbone.load_state_dict(_sd, strict=False)
            _bb = _bb.to(pinned_device)
            
            # Freeze early layers (stem to stage2) to prevent overfitting on small dataset
            # Only stage3 and stage4 will be trainable
            for name, param in _bb.backbone.named_parameters():
                if 'layer1' in name or 'layer2' in name or 'conv1' in name or 'bn1' in name:
                    param.requires_grad = False
            
            _proj = SimCLRProjection(in_dim=2048, hidden_dim=2048, out_dim=128).to(pinned_device)

            def _cb(_d, _l=_log):
                _l.append(_d)

            _res = pretrain_expert(_bb, _proj, _ds, _cfg_t, device=pinned_device, progress_cb=_cb)
            torch.save(_res.final_state["backbone"], _out)
            print(
                f"  [done] {_out.name}  best_loss={_res.best_loss:.4f}  "
                f"slices={len(_ds)}"
            )
            del _bb, _proj, _res, _tpl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _pbar.update(1)
    _pbar.close()

    axial_expert_state, sagittal_expert_state, coronal_expert_state = (
        safe_load_func(_out_paths)
    )
    if len(_to_train) == len(_missing) and not (
        run_all_experts or run_axial_only or run_sagittal_only or run_coronal_only
    ):
        print(f"** Auto-Phase 1 complete ** (auto-train). Trained: {', '.join(_to_train)}.")
    else:
        print(f"** Phase 1 done. ** Trained: {', '.join(_to_train)}.")
else:
    axial_expert_state, sagittal_expert_state, coronal_expert_state = (
        safe_load_func(_out_paths)
    )
    _all_ok = all(
        s is not None for s in
        (axial_expert_state, sagittal_expert_state, coronal_expert_state)
    )
    if _all_ok:
        print("** Phase 1 ready ** - all 3 expert checkpoints present.")
    else:
        print("> Phase 1 will retrain any corrupt / missing checkpoint automatically.")

# %%
import matplotlib.pyplot as plt

_logs = {
    "Axial": pretrain_log_axial,
    "Sagittal": pretrain_log_sagittal,
    "Coronal": pretrain_log_coronal,
}
if any(_logs.values()):
    _fig, _ax = plt.subplots(figsize=(6, 3))
    for _name, _l in _logs.items():
        if not _l:
            continue
        _xs = [_d["epoch"] for _d in _l]
        _ys = [_d["loss"] for _d in _l]
        _ax.plot(_xs, _ys, marker="o", label=_name)
    _ax.set_xlabel("epoch")
    _ax.set_ylabel("NT-Xent loss (SimCLR)")
    _ax.set_title("Phase 1 - per-expert pretraining loss")
    _ax.grid(True, alpha=0.3)
    _ax.legend()
    _fig.tight_layout()
    plt.show()
else:
    print("> no Phase 1 logs yet (all experts were already trained)")

# %% [markdown]
# ## Group 3 · Phase 2 — Group-wise Evolutionary Merger
#
# **Auto-execute** — jika tidak ada `merged_backbone.pt`, GA akan berjalan otomatis menggabungkan expert **axial × coronal**.
# Search space 106-block di-reduksi menjadi **5 functional groups** (stem, stage1…stage4).
#
# **90 aligned positive tuples** hanya digunakan sebagai GA calibration anchor — tidak melatih Phase 1 expert.

# %%
# GA configuration
ga_generations = 30
ga_population = 16
ga_sigma = 0.15
ga_cal_tuples = 45

print(
    f"GA config: generations={ga_generations}, population={ga_population}, "
    f"sigma={ga_sigma}, cal_tuples={ga_cal_tuples}"
)

# %%
_state_map = {
    "axial": axial_expert_state,
    "coronal": coronal_expert_state,
    "sagittal": sagittal_expert_state,
}

if any(v is None for v in _state_map.values()):
    merged_model = None
    print("> Expert states not available; run Phase 1 first.")
else:
    _sd_a = {k: v.to(pinned_device) for k, v in _state_map["axial"].items()}
    _sd_b = {k: v.to(pinned_device) for k, v in _state_map["coronal"].items()}
    _sd_c = {k: v.to(pinned_device) for k, v in _state_map["sagittal"].items()}
    
    _template = ResNet50Features().to(pinned_device)
    _template.backbone.load_state_dict(_sd_a, strict=False)
    
    # Freeze early layers (stem to stage2) to prevent overfitting on small dataset
    # Only stage3 and stage4 will be trainable
    for name, param in _template.backbone.named_parameters():
        if 'layer1' in name or 'layer2' in name or 'conv1' in name or 'bn1' in name:
            param.requires_grad = False
    
    # Force 3-expert configuration layout specification
    _spec = build_grouped_merge_spec(_sd_a, _sd_b, _sd_c)
    merged_model = GroupedMergedResNet(_spec, _template).to(pinned_device)
    print("Merged model built securely (axial x coronal x sagittal).")

# %%
from tqdm.auto import tqdm as tqdm_ga

ga_log: list = []
ga_result = None

_merged_path = CFG.merged_backbone_path
_should_run = (
    merged_model is not None
    and (not _merged_path.exists() or _merged_path.stat().st_size == 0)
)

if _should_run:
    _pbar_ga = tqdm_ga(total=int(ga_generations), desc="Phase 2 - GA")
    def _ga_cb(_d):
        ga_log.append(_d)
        _pbar_ga.update(1)
    ga_result = evolve_grouped(
        model=merged_model,
        dataset=dataset,
        device=pinned_device,
        n_generations=int(ga_generations),
        population=int(ga_population),
        sigma=float(ga_sigma),
        elitism=1,
        calibration_tuples=int(ga_cal_tuples),
        seed=0,
        progress_cb=_ga_cb,
    )
    _pbar_ga.close()
    merged_model.set_lambda(
        torch.from_numpy(ga_result.best_lambda).to(pinned_device, non_blocking=True)
    )
    print(
        f"** Auto-Phase 2 complete ** (axial x coronal).  "
        f"best_fitness = {ga_result.best_fitness:.4f}  |  "
        f"best lambda = {dict(zip(ga_result.group_ids, [round(x,3) for x in ga_result.best_lambda]))}"
    )
elif merged_model is not None:
    print("> merged_backbone.pt already exists. Skipping GA.")
else:
    print("> Phase 2 ready. Run Phase 1 first, then re-run this cell.")

# %%
if ga_log:
    _df = pd.DataFrame(ga_log)
    _fig, _ax = plt.subplots(figsize=(6, 3))
    _ax.plot(_df["gen"], _df["best"], marker="o", label="best", linewidth=2)
    _ax.plot(_df["gen"], _df["mean"], marker="s", label="mean", alpha=0.6)
    _ax.plot(_df["gen"], _df["worst"], marker="x", label="worst", alpha=0.4)
    _ax.set_xlabel("generation")
    _ax.set_ylabel("fitness")
    _ax.set_title("Phase 2 - evolutionary group-wise merger")
    _ax.grid(True, alpha=0.3)
    _ax.legend()
    _fig.tight_layout()
    plt.show()
    display(_df.drop(columns=["best_lambda"]))
else:
    print("> (no GA logs yet - GA was skipped or already completed)")

# %% [markdown]
# ## Group 4 · Tri-centric Diagnostic Dashboard

# %%
# Optional fine-tune config
ssl_finetune_epochs = 5
run_ssl_finetune = True

print(f"Fine-tune epochs: {ssl_finetune_epochs}, enabled: {run_ssl_finetune}")

# %%
if merged_model is None:
    ssl_module = None
    print("> merged_model not available - run Phase 1 + Phase 2 first.")
else:
    ssl_module = MultiViewSSLModule(
        merged_model,
        views=dataset.views(),
        hidden_dim=CFG.ssl_hidden_dim,
        proj_dim=CFG.ssl_proj_dim,
    ).to(pinned_device)
    print("SSL module built.")

# %%
from torch.utils.data import DataLoader

ssl_history: list = []
if run_ssl_finetune and ssl_module is not None:
    _loader = DataLoader(
        dataset, batch_size=8, shuffle=True, num_workers=0,
        collate_fn=tuple_collate,
    )
    ssl_module.train()
    _optim = torch.optim.AdamW(
        [p for p in ssl_module.parameters() if p.requires_grad],
        lr=CFG.ssl_lr, weight_decay=CFG.ssl_weight_decay,
    )
    _ep_n = int(ssl_finetune_epochs)
    _pbar_ft = tqdm(total=_ep_n, desc="Fine-tune")
    for _ep in range(_ep_n):
        _ep_loss = 0.0
        _n = 0
        for _batch in _loader:
            _x = _batch.to(pinned_device, non_blocking=True)
            with autocast(enabled=torch.cuda.is_available()):
                _out = ssl_module(_x)
                _loss = multi_view_nt_xent(_out["proj"], tau=CFG.ssl_temperature)
                _loss = _loss + 0.5 * nt_xent_fused(
                    _out["fused_proj"], _out["refined_proj"], tau=CFG.ssl_temperature
                )
            _optim.zero_grad()
            _loss.backward()
            _optim.step()
            _ep_loss += float(_loss.item())
            _n += 1
        _avg = _ep_loss / max(1, _n)
        ssl_history.append({"epoch": _ep + 1, "loss": _avg})
        _pbar_ft.update(1)
    _pbar_ft.close()
    print(f"Fine-tune complete. {len(ssl_history)} epochs.")
else:
    print("> Fine-tune skipped (set run_ssl_finetune=True to enable).")

# %%
if ssl_module is None or merged_model is None:
    scorer = None
    retriever = None
    train_feats = None
    print("> Deployment modules not available. Run Phase 1 and Phase 2 first.")
else:
    ssl_module.eval()
    merged_model.eval()
    _feats = []
    
    with torch.no_grad():
        for i in range(len(dataset)):
            # Alignment tuple order: (0) Sagittal, (1) Axial, (2) Coronal
            # Extract ONLY axial view (index 1) to match Phase 5 validation topology
            _axial_idx = dataset.alignment.views.index("Axial")
            axial_img = dataset[i].views[_axial_idx].unsqueeze(0).to(pinned_device)
            
            # Forward pass through raw merged backbone to align mathematical distributions
            feats = merged_model(axial_img)
            _feats.append(feats.cpu())
            
    train_feats = torch.cat(_feats, dim=0)
    
    # Apply PCA dimensionality reduction to prevent overfitting (2048 → 64)
    # Small dataset (90 tuples) with high-dimensional features causes covariance shrinkage
    pca = PCA(n_components=64, random_state=42)
    train_feats_reduced = pca.fit_transform(train_feats.numpy())
    train_feats_reduced = torch.from_numpy(train_feats_reduced)
    
    scorer = AnomalyScorer()
    scorer.fit(train_feats_reduced)
    
    retriever = Retriever(dim=train_feats_reduced.size(-1))
    retriever.fit(train_feats_reduced)
    print(f"Scorer & Retriever successfully fitted on {train_feats_reduced.shape[0]} single-view Axial backbone embeddings (PCA: 2048 → 64 dims).")

# %%
# Dashboard selector
_n = len(dataset)
test_tuple_index = min(10, _n - 1)
top_k = 4

print(f"Test tuple index: {test_tuple_index}, Top-K: {top_k}")

# %%
if (
    ssl_module is None
    or merged_model is None
    or scorer is None
    or retriever is None
):
    dash = None
    print("> Run Phase 1 + Phase 2 first.")
else:
    _i = int(test_tuple_index)
    _k = int(top_k)
    ssl_module.eval()
    with torch.no_grad():
        _xq = dataset[_i].views.unsqueeze(0).to(pinned_device)
        _oq = ssl_module(_xq)
        _fused = _oq["fused_feats"].cpu()
    # Apply PCA transformation to match training distribution
    _fused_reduced = torch.from_numpy(pca.transform(_fused.numpy()))
    _ai = float(scorer.anomaly_index(_fused_reduced)[0])
    _scores, _neigh = retriever.top_k(_fused_reduced, k=_k)
    _neigh = _neigh[0].tolist()
    _penult = merged_model.forward_penultimate(dataset[_i].views.to(pinned_device))
    _per_patch = _penult[0].permute(1, 2, 0).cpu()
    # Apply PCA transformation to patch features (7x7x2048 → 7x7x64)
    _g, _, _D = _per_patch.shape
    _per_patch_flat = _per_patch.reshape(_g * _g, _D).numpy()
    _per_patch_reduced = torch.from_numpy(pca.transform(_per_patch_flat)).reshape(_g, _g, -1)
    _heat = HeatmapProjector(scorer, grid=7)
    # Load original image for background masking
    from PIL import Image as _Image_orig
    _orig_img = np.array(_Image_orig.open(dataset[_i].paths[0]).convert("L").resize((224, 224)))
    _hm = _heat.to_pixel(_per_patch_reduced, target_hw=(224, 224), original_image=_orig_img)
    _axial_views = dataset[_i].views.cpu()
    _cls_zshot = classify_tuple(_axial_views, _ai, _hm)
    dash = {
        "idx": _i,
        "anomaly_index": _ai,
        "neighbors": _neigh,
        "neighbor_scores": _scores[0].tolist(),
        "heatmap": _hm,
        "paths": dataset[_i].paths,
        "diagnosis": {
            "label": _cls_zshot.label,
            "confidence": _cls_zshot.confidence,
            "roi_intensity": _cls_zshot.roi_intensity,
            "base_intensity": _cls_zshot.base_intensity,
            "delta": _cls_zshot.delta,
            "roi_bbox": _cls_zshot.roi_bbox,
            "extra": _cls_zshot.extra or {},
        },
    }

# %%
if dash is None:
    print("> run Phase 1 + Phase 2 first")
else:
    _d = dash["diagnosis"]
    _label = _d["label"]
    _roi = ""
    if _d.get("roi_intensity") is not None:
        _roi = (
            f"  |  M(ROI)={_d['roi_intensity']:.3f}  "
            f"M(Base)={_d['base_intensity']:.3f}  "
            f"d={_d['delta']:+.3f}"
        )
    _extra = ""
    if _d.get("extra", {}).get("reason"):
        _extra = f"  |  reason: `{_d['extra']['reason']}`"

    print("## Sistem Diagnosis (zero-shot rule-based)")
    print(f"  Label        : {_label}")
    print(f"  Confidence   : {_d['confidence']:.2f}")
    print(f"  Anomaly Index: {dash['anomaly_index']:.3f}{_roi}{_extra}")

# %%
if dash is None:
    print("> no dashboard data")
else:
    from matplotlib import gridspec as _gridspec4
    from matplotlib.patches import Rectangle as _Rectangle4
    from PIL import Image as _Image4

    _idx_d = dash["idx"]
    _ai_d = dash["anomaly_index"]
    _hm_d = dash["heatmap"]
    _neigh_d = dash["neighbors"]
    _paths_d = dash["paths"]
    _d = dash["diagnosis"]
    _label = _d["label"]

    def _load(_p):
        return np.array(_Image4.open(_p).convert("L").resize((224, 224)))

    _fig = plt.figure(figsize=(15, 7))
    _gs = _gridspec4.GridSpec(2, 4, height_ratios=[1, 0.4], hspace=0.4, wspace=0.3)
    for _v in range(3):
        _ax = _fig.add_subplot(_gs[0, _v])
        _ax.imshow(_load(_paths_d[_v]), cmap="gray")
        _ax.set_title(f"view {_v}  ({dataset.alignment.views[_v]})", fontsize=9)
        _ax.axis("off")
    _ax = _fig.add_subplot(_gs[0, 3])
    _ax.imshow(_load(_paths_d[0]), cmap="gray", alpha=0.6)
    _ax.imshow(_hm_d, cmap="jet", alpha=0.5)
    _roi_bbox = _d.get("roi_bbox")
    if _roi_bbox is not None:
        _x0, _y0, _x1, _y1 = _roi_bbox
        _w, _h = _x1 - _x0, _y1 - _y0
        _edge = (
            "#c62828" if _label == "Hemoragik" else
            "#1565c0" if _label == "Iskemik" else
            "#ffeb3b"
        )
        _rect = _Rectangle4(
            (_x0, _y0), _w, _h,
            linewidth=2.5, edgecolor=_edge, facecolor="none",
        )
        _ax.add_patch(_rect)
        _ax.text(
            _x0, max(0, _y0 - 4),
            f"{_label[:3].upper()} ROI",
            color=_edge, fontsize=9, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
        )
    _ax.set_title(f"Anomaly heatmap\nindex = {_ai_d:.3f}", fontsize=9)
    _ax.axis("off")
    for _k_i, _n_idx in enumerate(_neigh_d):
        _ax = _fig.add_subplot(_gs[1, _k_i % 4])
        _ax.imshow(_load(dataset[_n_idx].paths[0]), cmap="gray")
        _ax.set_title(f"top-{_k_i+1}  idx={_n_idx}", fontsize=9)
        _ax.axis("off")
    _fig.suptitle(
        f"Test tuple #{_idx_d}  |  Anomaly Index {_ai_d:.3f}  |  "
        f"Diagnosis: {_label} ({_d['confidence']:.2f})",
        fontsize=12,
    )
    _fig.tight_layout(rect=[0, 0, 1, 0.92])
    plt.show()

# %%
if dash is not None:
    _summary = pd.DataFrame(
        [
            {
                "rank": _k + 1,
                "tuple_index": int(_n),
                "score": float(_s),
            }
            for _k, (_n, _s) in enumerate(
                zip(dash["neighbors"], dash["neighbor_scores"])
            )
        ]
    )
    _d = dash["diagnosis"]
    print(
        f"** Test tuple #{dash['idx']} **  |  "
        f"Anomaly Index **{dash['anomaly_index']:.4f}**  |  "
        f"label=`{_d['label']}`  |  confidence=`{_d['confidence']:.3f}`"
    )
    display(_summary)
else:
    print("> no dashboard data")

# %%
if ssl_module is not None and merged_model is not None:
    torch.save(merged_model.state_dict(), CFG.merged_backbone_path)
    torch.save(ssl_module.state_dict(), CFG.ssl_projection_path)
    if scorer is not None:
        torch.save(
            {
                "mu": scorer.mu,
                "inv_cov": scorer.inv_cov,
                "sigmoid_center": scorer._sigmoid_center,
                "sigmoid_scale": scorer._sigmoid_scale,
            },
            CFG.checkpoint_dir / "anomaly_scorer.pt",
        )
    if retriever is not None and retriever.embs is not None:
        torch.save(retriever.embs, CFG.checkpoint_dir / "faiss_index.pt")
    print(f"** Saved to ** `{CFG.checkpoint_dir}`")
else:
    print("> run Phase 1 + Phase 2 first")

# %% [markdown]
# ## Group 5 · Unsupervised Evaluation on New Patients
#
# Evaluasi model pada **3 pasien baru tanpa label** dari folder `Validation/`.
# Setiap pasien memiliki ~90 slice gambar axial.
#
# Pipeline:
# 1. Load 269 slice dari 3 pasien (AX_HJ, AX_AZMI, AX_DARLIS)
# 2. Ekstrak embedding menggunakan `merged_model` hasil GA merger
# 3. Hitung anomaly index per pasien
# 4. Visualisasi heatmap dan ROI untuk analisis kualitatif

# %%
new_patients_dir = CFG.data_root / "Validation"
new_patients_ct_config = CTConfig(
    image_size=CFG.image_size,
    window_center=CFG.ct_window_center,
    window_width=CFG.ct_window_width,
)

# %%
new_patients_dataset = NewPatientsDataset(
    validation_dir=new_patients_dir,
    ct_config=new_patients_ct_config,
)
patient_ids = new_patients_dataset.get_patient_ids()
n_slices_per_patient = {
    pid: len(new_patients_dataset.get_patient_slices(pid))
    for pid in patient_ids
}
print(f"** Loaded {len(new_patients_dataset)} slices from {len(patient_ids)} patients **")
for pid in patient_ids:
    print(f"  - {pid}: {n_slices_per_patient[pid]} slices")

# %%
if merged_model is None or scorer is None:
    patient_embeddings = None
    patient_anomaly_stats = None
    print("> run Phase 1 + Phase 2 first")
else:
    patient_embeddings = {}
    patient_anomaly_stats = {}
    merged_model.eval()
    with torch.no_grad():
        for dataset_idx in range(len(new_patients_dataset)):
            sample = new_patients_dataset[dataset_idx]
            img = sample['image'].unsqueeze(0).to(pinned_device)
            with autocast(enabled=torch.cuda.is_available()):
                feats = merged_model(img)
            # Apply PCA transformation to match training distribution
            feats_reduced = torch.from_numpy(pca.transform(feats.cpu().numpy()))
            ai = float(scorer.anomaly_index(feats_reduced)[0])
            pid = sample['patient_id']
            if pid not in patient_embeddings:
                patient_embeddings[pid] = []
                patient_anomaly_stats[pid] = []
            patient_embeddings[pid].append({
                'dataset_idx': dataset_idx,
                'slice_idx': sample['slice_idx'],
                'path': sample['path'],
                'embedding': feats_reduced,
                'anomaly_index': ai,
            })
            patient_anomaly_stats[pid].append(ai)
    print("** Embedding extraction complete **")

# %%
if patient_anomaly_stats is None:
    print("> no data")
    stats_df = None
else:
    stats_rows = []
    for pid, ai_list in patient_anomaly_stats.items():
        ai_arr = np.array(ai_list)
        stats_rows.append({
            'patient_id': pid,
            'n_slices': len(ai_list),
            'mean_anomaly_index': float(ai_arr.mean()),
            'std_anomaly_index': float(ai_arr.std()),
            'min_anomaly_index': float(ai_arr.min()),
            'max_anomaly_index': float(ai_arr.max()),
            'median_anomaly_index': float(np.median(ai_arr)),
        })
    stats_df = pd.DataFrame(stats_rows)
    print("** Anomaly Index Statistics per Patient **")
    display(stats_df)

# %%
# Patient selector
selected_patient = patient_ids[0] if patient_ids else None
slice_index = 40

print(f"Selected patient: {selected_patient}, slice index: {slice_index}")

# %%
if patient_embeddings is None or merged_model is None:
    print("> no data")
else:
    from matplotlib import gridspec as _gridspec5
    from matplotlib.patches import Rectangle as _Rectangle5
    from PIL import Image as _Image5

    pid = selected_patient
    target_slice = int(slice_index)

    patient_samples = patient_embeddings.get(pid, [])
    if not patient_samples:
        print(f"> No embeddings for patient {pid}")
    else:
        best = min(patient_samples, key=lambda s: abs(s['slice_idx'] - target_slice))
        ds_idx = best['dataset_idx']
        actual_slice = best['slice_idx']
        ai = best['anomaly_index']
        path = best['path']

        img_arr = np.array(_Image5.open(path).convert("L").resize((224, 224)))

        sample_tensor = new_patients_dataset[ds_idx]['image']

        merged_model.eval()
        with torch.no_grad():
            img_dev = sample_tensor.unsqueeze(0).to(pinned_device)
            penult = merged_model.forward_penultimate(img_dev)
            per_patch = penult[0].permute(1, 2, 0).cpu()
            # Apply PCA transformation to patch features (7x7x2048 → 7x7x64)
            _g5, _, _D5 = per_patch.shape
            per_patch_flat = per_patch.reshape(_g5 * _g5, _D5).numpy()
            if np.isnan(per_patch_flat).any():
                per_patch_flat = np.nan_to_num(per_patch_flat, nan=0.0)
            per_patch = torch.from_numpy(pca.transform(per_patch_flat)).reshape(_g5, _g5, -1)
            heat = HeatmapProjector(scorer, grid=7)
            # Pass original image for background masking (zero out black pixels)
            hm = heat.to_pixel(per_patch, target_hw=(224, 224), original_image=img_arr)

        cls_result = classify_tuple(sample_tensor.cpu(), ai, hm)

        _fig5 = plt.figure(figsize=(15, 5))
        _gs5 = _gridspec5.GridSpec(1, 3, wspace=0.3)

        _ax5 = _fig5.add_subplot(_gs5[0, 0])
        _ax5.imshow(img_arr, cmap="gray")
        _ax5.set_title(f"Patient: {pid}\nSlice: {actual_slice}", fontsize=11)
        _ax5.axis("off")

        _ax5 = _fig5.add_subplot(_gs5[0, 1])
        _ax5.imshow(img_arr, cmap="gray", alpha=0.6)
        _ax5.imshow(hm, cmap="jet", alpha=0.5)
        _ax5.set_title(f"Anomaly Heatmap\nAI = {ai:.3f}", fontsize=11)
        _ax5.axis("off")

        _ax5 = _fig5.add_subplot(_gs5[0, 2])
        _ax5.imshow(img_arr, cmap="gray", alpha=0.6)
        _ax5.imshow(hm, cmap="jet", alpha=0.4)
        _roi_bbox = cls_result.roi_bbox
        if _roi_bbox is not None:
            _x0, _y0, _x1, _y1 = _roi_bbox
            _w, _h = _x1 - _x0, _y1 - _y0
            _edge = (
                "#c62828" if cls_result.label == "Hemoragik" else
                "#1565c0" if cls_result.label == "Iskemik" else
                "#ffeb3b"
            )
            _rect5 = _Rectangle5(
                (_x0, _y0), _w, _h,
                linewidth=2.5, edgecolor=_edge, facecolor="none",
            )
            _ax5.add_patch(_rect5)
            _ax5.text(
                _x0, max(0, _y0 - 4),
                f"{cls_result.label[:3].upper()} ROI",
                color=_edge, fontsize=10, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
            )
        _ax5.set_title(
            f"Diagnosis: {cls_result.label}\n"
            f"Conf: {cls_result.confidence:.2f}",
            fontsize=11,
        )
        _ax5.axis("off")

        _fig5.suptitle(
            f"New Patient Evaluation  ·  {pid}  ·  "
            f"Slice {actual_slice}  ·  Anomaly Index {ai:.3f}  ·  "
            f"{cls_result.label} ({cls_result.confidence:.2f})",
            fontsize=12,
        )
        _fig5.tight_layout(rect=[0, 0, 1, 0.92])
        plt.show()
