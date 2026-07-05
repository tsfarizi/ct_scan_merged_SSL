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
# # Unsupervised Validation Framework
#
# **Self-contained technical validation** for the CT anomaly detection pipeline.
#
# Three validation components:
# 1. **Synthetic Anomaly Injection** — inject artificial lesions and verify the
#    heatmap / anomaly index responds correctly.
# 2. **Ablation Study** — compare the GA-merged multi-view backbone against a
#    single-view (Axial-only) expert baseline across 269 new-patient slices.
# 3. **t-SNE Latent Cluster Analysis** — project the 64-d PCA space to 2D and
#    verify that normal tuples form a tight cluster while high-anomaly slices
#    scatter as outliers.

# %% [markdown]
# ## Imports & GPU Setup

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
try:
    _ip = get_ipython()
    if _ip is not None:
        _ip.run_line_magic('matplotlib', 'inline')
except NameError:
    pass

from ct_ssl.runtime import force_cuda, gpu_diag
pinned_device = force_cuda(device_index=0)
diag = gpu_diag()

from ct_ssl.config import CFG
from ct_ssl.data import (
    build_manifest,
    build_alignment,
    MultiViewTupleDataset,
    NewPatientsDataset,
)
from ct_ssl.data.transforms import CTConfig
from ct_ssl.models import (
    load_radimagenet_resnet50,
    ResNet50Features,
    build_grouped_merge_spec,
    GroupedMergedResNet,
    MultiViewSSLModule,
)
from ct_ssl.eval import (
    AnomalyScorer,
    HeatmapProjector,
    classify_tuple,
)

print(f"device: {diag['device']} ({diag['name']})")
print(f"torch {torch.__version__}  /  sklearn loaded")

# %% [markdown]
# ## Build Datasets & Load Pipeline State

# %%
manifest = build_manifest(CFG.data_root, CFG.view_aliases, CFG.excluded_dirs)
alignment = build_alignment(manifest)
ct_cfg = CTConfig(
    image_size=CFG.image_size,
    window_center=CFG.ct_window_center,
    window_width=CFG.ct_window_width,
)
dataset = MultiViewTupleDataset(
    alignment, ct_cfg,
    cache_size=CFG.cache_size,
    use_disk_cache=True,
    disk_cache_dir=CFG.cache_dir,
)
print(f"Training tuples: {len(dataset)}")

new_patients_dataset = NewPatientsDataset(
    validation_dir=CFG.data_root / "Validation",
    ct_config=ct_cfg,
)
patient_ids = new_patients_dataset.get_patient_ids()
print(f"New patients: {patient_ids}  ({len(new_patients_dataset)} slices)")

# %%
_merged_path = CFG.merged_backbone_path
_axial_checkpoint = CFG.checkpoint_dir / "Axial_Expert.pth"
if not _merged_path.exists():
    raise FileNotFoundError(f"Run notebook.py first to generate {_merged_path}")

_sd_axial = torch.load(_axial_checkpoint, map_location="cpu", weights_only=False)
_template = ResNet50Features().to(pinned_device)
_template.backbone.load_state_dict(_sd_axial, strict=False)

_sd_coronal = torch.load(CFG.checkpoint_dir / "Coronal_Expert.pth", map_location="cpu", weights_only=False)
_sd_sagittal = torch.load(CFG.checkpoint_dir / "Sagittal_Expert.pth", map_location="cpu", weights_only=False)
_spec = build_grouped_merge_spec(_sd_axial, _sd_coronal, _sd_sagittal)
merged_model = GroupedMergedResNet(_spec, _template).to(pinned_device)
merged_model.load_state_dict(torch.load(_merged_path, map_location="cpu", weights_only=False), strict=False)
merged_model.eval()
print("Merged backbone loaded.")

axial_backbone = ResNet50Features().to(pinned_device)
axial_backbone.backbone.load_state_dict(_sd_axial, strict=False)
axial_backbone.eval()
print("Axial-only backbone loaded.")

# %%
# Single PCA + scorer pipeline: compute training features once, then fit both
_feats = []
with torch.no_grad():
    for i in range(len(dataset)):
        _axial_idx = dataset.alignment.views.index("Axial")
        _img = dataset[i].views[_axial_idx].unsqueeze(0).to(pinned_device)
        _feats.append(merged_model(_img).cpu())
train_feats = torch.cat(_feats, dim=0)

pca = PCA(n_components=64, random_state=42)
train_feats_64 = torch.from_numpy(pca.fit_transform(train_feats.numpy()))

scorer = AnomalyScorer()
scorer.fit(train_feats_64)
print(f"Scorer + PCA fitted on {len(train_feats)} training embeddings (2048 -> 64).")
# %%
def extract_embeddings(model, pca_model, new_patients_dataset, device):
    results = []
    model.eval()
    with torch.no_grad():
        for idx in range(len(new_patients_dataset)):
            sample = new_patients_dataset[idx]
            img = sample["image"].unsqueeze(0).to(device)
            raw_feats = model(img).cpu().numpy()
            if np.isnan(raw_feats).any():
                raw_feats = np.nan_to_num(raw_feats, nan=0.0)
            feats_64 = torch.from_numpy(pca_model.transform(raw_feats))
            ai = float(scorer.anomaly_index(feats_64)[0])
            results.append({
                "patient_id": sample["patient_id"],
                "slice_idx": sample["slice_idx"],
                "embedding": feats_64,
                "anomaly_index": ai,
            })
    return results

# %% [markdown]
# ---
# ## Component 1 - Synthetic Anomaly Injection

# %%
def inject_white_box(img, x, y, size=20, value=0.0):
    img = img.copy()
    img[y:y+size, x:x+size] = value
    return img

def inject_gaussian_noise(img, x, y, size=20, std=0.5):
    img = img.copy()
    noise = np.random.randn(size, size) * std
    patch = img[y:y+size, x:x+size]
    patch = np.clip(patch + noise, 0.0, 1.0)
    img[y:y+size, x:x+size] = patch
    return img

# %%
_tuple_idx = 0
_axial_idx = dataset.alignment.views.index("Axial")
normal_tensor = dataset[_tuple_idx].views[_axial_idx]
normal_np = normal_tensor.numpy().transpose(1, 2, 0)
normal_gray = normal_np.mean(axis=-1)

inj_x, inj_y, inj_size = 160, 30, 25

samples_injected = {
    "original": normal_gray.copy(),
    "black_box": inject_white_box(normal_gray, inj_x, inj_y, inj_size, 0.0),
    "white_box": inject_white_box(normal_gray, inj_x, inj_y, inj_size, 1.0),
    "gaussian": inject_gaussian_noise(normal_gray, inj_x, inj_y, inj_size, 0.4),
}

_grid_size = 224 // 7  # 32 px per grid cell
_inj_patch_row = inj_y // _grid_size  # 30//32 = 0
_inj_patch_col = inj_x // _grid_size  # 160//32 = 5

results_injection = []
for label, img_2d in samples_injected.items():
    img_3c = np.stack([img_2d] * 3, axis=0).astype(np.float32)
    t = torch.from_numpy(img_3c).unsqueeze(0).to(pinned_device)
    with torch.no_grad():
        raw_feats = merged_model(t)
    feats_np = raw_feats.cpu().numpy()
    if np.isnan(feats_np).any():
        feats_np = np.nan_to_num(feats_np, nan=0.0)
    feats_64 = torch.from_numpy(pca.transform(feats_np))
    ai = float(scorer.anomaly_index(feats_64)[0])
    penult = merged_model.forward_penultimate(t)
    per_patch = penult[0].permute(1, 2, 0).cpu()
    g7, _, dim7 = per_patch.shape
    flat_patch = per_patch.reshape(g7 * g7, dim7).numpy()
    if np.isnan(flat_patch).any():
        flat_patch = np.nan_to_num(flat_patch, nan=0.0)
    patch_64 = torch.from_numpy(pca.transform(flat_patch)).reshape(g7, g7, -1)
    _heat = HeatmapProjector(scorer, grid=7)
    hm = _heat.to_pixel(patch_64, target_hw=(224, 224))
    hot_y, hot_x = np.unravel_index(hm.argmax(), hm.shape)
    # Per-patch Mahalanobis distance at injection location
    _inj_patch_score = float(scorer.raw_score(patch_64[_inj_patch_row, _inj_patch_col].unsqueeze(0))[0])
    results_injection.append({
        "label": label,
        "anomaly_index": ai,
        "hotspot (x, y)": (hot_x, hot_y),
        "injection (x, y)": (inj_x, inj_y),
        "hit": (inj_x <= hot_x <= inj_x + inj_size and inj_y <= hot_y <= inj_y + inj_size),
        "inj_patch_maha": _inj_patch_score,
    })

df_inj = pd.DataFrame(results_injection)
print("=== Synthetic Anomaly Injection Results ===")
print(df_inj.to_string(index=False))

orig_patch_maha = df_inj.loc[df_inj.label == "original", "inj_patch_maha"].values[0]
print(f"\n  Baseline Mahalanobis at injection patch: {orig_patch_maha:.3f}")
for _label in ["black_box", "white_box", "gaussian"]:
    _row = df_inj.loc[df_inj.label == _label].iloc[0]
    _patch_maha = _row["inj_patch_maha"]
    _delta = _patch_maha - orig_patch_maha
    _sig = "INCREASED" if _delta > 0 else "DECREASED"
    status = "PASS" if _delta > 0 else "FAIL"
    print(f"  [{status}] {_label:12s}  patch_maha={_patch_maha:.3f} ({_sig} by {abs(_delta):.3f})")

# %%
_fig_inj, _axes = plt.subplots(3, 4, figsize=(16, 10))
_img_keys = ["original", "black_box", "white_box", "gaussian"]

for col, key in enumerate(_img_keys):
    _img_2d = samples_injected[key]
    _row = results_injection[col]
    _ai = _row["anomaly_index"]
    _axes[0, col].imshow(_img_2d, cmap="gray")
    _axes[0, col].set_title(f"{key}\nAI={_ai:.3f}", fontsize=9)
    _axes[0, col].axis("off")
    rect = plt.Rectangle((inj_x, inj_y), inj_size, inj_size,
                         linewidth=2, edgecolor="red", facecolor="none", linestyle="--")
    _axes[0, col].add_patch(rect)
    img_3c = np.stack([_img_2d] * 3, axis=0).astype(np.float32)
    t = torch.from_numpy(img_3c).unsqueeze(0).to(pinned_device)
    with torch.no_grad():
        penult = merged_model.forward_penultimate(t)
    _pp = penult[0].permute(1, 2, 0).cpu()
    _g, _, _d = _pp.shape
    _flat = _pp.reshape(_g * _g, _d).numpy()
    if np.isnan(_flat).any():
        _flat = np.nan_to_num(_flat, nan=0.0)
    _pp_64 = torch.from_numpy(pca.transform(_flat)).reshape(_g, _g, -1)
    _hm = HeatmapProjector(scorer, grid=7).to_pixel(_pp_64, target_hw=(224, 224))
    _axes[1, col].imshow(_img_2d, cmap="gray", alpha=0.6)
    _axes[1, col].imshow(_hm, cmap="jet", alpha=0.5)
    _axes[1, col].set_title("Heatmap overlay", fontsize=9)
    _axes[1, col].axis("off")
    _axes[2, col].imshow(_hm, cmap="jet")
    _axes[2, col].set_title("Heatmap only", fontsize=9)
    _axes[2, col].axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Component 2 - Ablation Study

# %%
print("Extracting Skenario A (axial-only)...")
results_a = extract_embeddings(axial_backbone, pca, new_patients_dataset, pinned_device)

print("Extracting Skenario B (GA merged)...")
results_b = extract_embeddings(merged_model, pca, new_patients_dataset, pinned_device)

# %%
def _ablation_stats(results, scenario_label):
    ais = np.array([r["anomaly_index"] for r in results])
    return {
        "scenario": scenario_label,
        "n_slices": len(ais),
        "mean_ai": float(ais.mean()),
        "std_ai": float(ais.std()),
        "min_ai": float(ais.min()),
        "max_ai": float(ais.max()),
        "median_ai": float(np.median(ais)),
        "p95_ai": float(np.percentile(ais, 95)),
        "collapse_ratio": float(ais.max() / max(ais.min(), 1e-8)),
    }

rows = [
    _ablation_stats(results_a, "A: Axial-only"),
    _ablation_stats(results_b, "B: GA Merged + PCA"),
]
df_abl = pd.DataFrame(rows)
print("\n=== Ablation Study ===")
print(df_abl.to_string(index=False))

mean_a = df_abl.loc[df_abl.scenario == "A: Axial-only", "mean_ai"].values[0]
std_a = df_abl.loc[df_abl.scenario == "A: Axial-only", "std_ai"].values[0]
std_b = df_abl.loc[df_abl.scenario == "B: GA Merged + PCA", "std_ai"].values[0]
ratio_a = df_abl.loc[df_abl.scenario == "A: Axial-only", "collapse_ratio"].values[0]
ratio_b = df_abl.loc[df_abl.scenario == "B: GA Merged + PCA", "collapse_ratio"].values[0]

print(f"\n  -> GA merged std ({std_b:.4f}) < axial-only std ({std_a:.4f})? ", end="")
print("YES - more stable" if std_b < std_a else "NO")
print(f"  -> GA merged collapse_ratio ({ratio_b:.2f}) < axial-only ({ratio_a:.2f})? ", end="")
print("YES - less score collapse" if ratio_b < ratio_a else "NO")

# %%
_fig_abl, (_ax_box, _ax_hist) = plt.subplots(1, 2, figsize=(14, 5))

ais_a = [r["anomaly_index"] for r in results_a]
ais_b = [r["anomaly_index"] for r in results_b]

_ax_box.boxplot([ais_a, ais_b])
_ax_box.set_xticklabels(["Axial-only", "GA Merged + PCA"])
_ax_box.set_ylabel("Anomaly Index")
_ax_box.set_title("Distribution of Anomaly Indices")
_ax_box.grid(axis="y", alpha=0.3)

_ax_hist.hist(ais_a, bins=40, alpha=0.5, label="Axial-only", color="C0", density=True)
_ax_hist.hist(ais_b, bins=40, alpha=0.5, label="GA Merged + PCA", color="C1", density=True)
_ax_hist.set_xlabel("Anomaly Index")
_ax_hist.set_ylabel("Density")
_ax_hist.set_title("Ablation: Score Distribution")
_ax_hist.legend()
_ax_hist.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Component 3 - Latent Cluster Analysis (t-SNE)

# %%
normal_embs = []
with torch.no_grad():
    for i in range(len(dataset)):
        _axial_idx = dataset.alignment.views.index("Axial")
        _img = dataset[i].views[_axial_idx].unsqueeze(0).to(pinned_device)
        _raw = merged_model(_img).cpu().numpy()
        normal_embs.append(_raw)
normal_embs_2048 = np.concatenate(normal_embs, axis=0)
normal_embs_64 = pca.transform(normal_embs_2048)

patient_embs_64 = []
patient_ais = []
for r in results_b:
    patient_ais.append(r["anomaly_index"])
    patient_embs_64.append(r["embedding"].numpy().flatten())
patient_embs_64 = np.array(patient_embs_64)
patient_ais = np.array(patient_ais)

all_embs_64 = np.concatenate([normal_embs_64, patient_embs_64], axis=0)
n_normal = len(normal_embs_64)

print(f"t-SNE input: {all_embs_64.shape}  ({n_normal} normal, {len(patient_embs_64)} patient)")

# %%
tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
proj_2d = tsne.fit_transform(all_embs_64)
print("t-SNE done.")

# %%
_fig_tsne, _ax = plt.subplots(figsize=(10, 8))

_ax.scatter(
    proj_2d[:n_normal, 0], proj_2d[:n_normal, 1],
    c="blue", label=f"Baseline normal (n={n_normal})",
    alpha=0.7, edgecolors="k", s=40,
)
sc = _ax.scatter(
    proj_2d[n_normal:, 0], proj_2d[n_normal:, 1],
    c=patient_ais, cmap="hot",
    label=f"New patients (n={len(patient_embs_64)})",
    alpha=0.8, edgecolors="k", s=40,
)
plt.colorbar(sc, label="Anomaly Index")

_ax.set_title("t-SNE 2D Projection of 64-d Latent Space")
_ax.set_xlabel("t-SNE dim 1")
_ax.set_ylabel("t-SNE dim 2")
_ax.legend(loc="best")
_ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Summary

# %%
print("=" * 60)
print("  UNSUPERVISED VALIDATION - SUMMARY")
print("=" * 60)
print(f"\n  [1] Synthetic anomaly injection:")
orig_patch_maha = results_injection[0]["inj_patch_maha"]
for i, _row in enumerate(results_injection):
    _delta = _row["inj_patch_maha"] - orig_patch_maha
    _status = "PASS" if _delta > 0 or i == 0 else "FAIL"
    _hx, _hy = _row["hotspot (x, y)"]
    print(f"      [{_status}] {_row['label']:12s}  AI={_row['anomaly_index']:.4f}  "
          f"patch_maha_delta={_delta:+.3f}  hotspot=({_hx}, {_hy})")

print(f"\n  [2] Ablation study:")
for i in range(len(df_abl)):
    print(f"      {df_abl.loc[i,'scenario']}:  mean={df_abl.loc[i,'mean_ai']:.4f}  "
          f"std={df_abl.loc[i,'std_ai']:.4f}  collapse_ratio={df_abl.loc[i,'collapse_ratio']:.2f}")

print(f"      {n_normal} normal samples vs {len(patient_embs_64)} patient slices")

print("=" * 60)
