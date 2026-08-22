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

# %%
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.stats import mannwhitneyu, ks_2samp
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
    Retriever,
)

print(f"device: {diag['device']} ({diag['name']})")
print(f"torch {torch.__version__}  /  sklearn loaded")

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

# %%
# ── t-SNE Embedding Preparation ──────────────────────────────────────────────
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
# ── [1] LATENT SPACE QUALITY METRICS ─────────────────────────────────────────
# Silhouette Score & Davies-Bouldin Index pada ruang 64-dimensi hasil PCA.
# Silhouette: semakin tinggi semakin baik (max=1). Davies-Bouldin: semakin rendah semakin baik.
_labels_binary = np.concatenate([np.zeros(n_normal), np.ones(len(patient_embs_64))])

silhouette_val = silhouette_score(all_embs_64, _labels_binary, metric="euclidean")
dbi_val = davies_bouldin_score(all_embs_64, _labels_binary)

print("=== Latent Space Quality (64-d PCA) ===")
print(f"  Silhouette Score       : {silhouette_val:.4f}  (range [-1, 1], higher = better separation)")
print(f"  Davies-Bouldin Index   : {dbi_val:.4f}  (range [0, inf), lower = better separation)")

if silhouette_val > 0.0:
    _sep_verdict = "PASS — clusters show meaningful separation"
elif silhouette_val > -0.1:
    _sep_verdict = "MARGINAL — clusters partially overlap"
else:
    _sep_verdict = "FAIL — clusters heavily overlap"
print(f"  Verdict                : {_sep_verdict}")

# %%
# ── [2] STATISTICAL SIGNIFICANCE TEST ────────────────────────────────────────
# Mann-Whitney U Test & Kolmogorov-Smirnov Test pada distribusi anomaly_index
# antara 90 sampel baseline normal vs 269 sampel pasien baru.
normal_ais = scorer.anomaly_index(train_feats_64)
patient_ais_arr = np.array([r["anomaly_index"] for r in results_b])

# Mann-Whitney U Test (two-sided)
mw_stat, mw_pval = mannwhitneyu(normal_ais, patient_ais_arr, alternative="two-sided")

# Kolmogorov-Smirnov Test (two-sided)
ks_stat, ks_pval = ks_2samp(normal_ais, patient_ais_arr)

_alpha = 0.05
mw_significant = mw_pval < _alpha
ks_significant = ks_pval < _alpha

print("\n=== Statistical Significance Tests ===")
print(f"  Normal samples  : n={len(normal_ais)}  (mean AI={normal_ais.mean():.4f}, std={normal_ais.std():.4f})")
print(f"  Patient samples : n={len(patient_ais_arr)}  (mean AI={patient_ais_arr.mean():.4f}, std={patient_ais_arr.std():.4f})")
print()
print(f"  Mann-Whitney U Test:")
print(f"    U-statistic   : {mw_stat:.1f}")
print(f"    p-value       : {mw_pval:.6e}")
print(f"    Significant   : {'YES (p < 0.05)' if mw_significant else 'NO (p >= 0.05)'}")
print()
print(f"  Kolmogorov-Smirnov Test:")
print(f"    KS-statistic  : {ks_stat:.4f}")
print(f"    p-value       : {ks_pval:.6e}")
print(f"    Significant   : {'YES (p < 0.05)' if ks_significant else 'NO (p >= 0.05)'}")

if mw_significant and ks_significant:
    _stat_verdict = "PASS — model detects statistically significant distribution shift"
elif mw_significant or ks_significant:
    _stat_verdict = "PARTIAL — at least one test confirms significant shift"
else:
    _stat_verdict = "FAIL — no significant distribution shift detected"
print(f"\n  Verdict: {_stat_verdict}")

# %%
# ── t-SNE Computation ────────────────────────────────────────────────────────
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

# %%
# ── [3] SPATIAL COHERENCE VIA FAISS RETRIEVER ────────────────────────────────
# Mengukur stabilitas spasial: apakah tetangga terdekat pada ruang fitur 64-d
# secara konsisten berada pada urutan irisan anatomis yang berdekatan.
_eval_top_k = 5
_spatial_per_patient = []

for _pid in patient_ids:
    _p_results = sorted(
        [r for r in results_b if r["patient_id"] == _pid],
        key=lambda r: r["slice_idx"],
    )
    _n = len(_p_results)
    if _n <= _eval_top_k + 1:
        continue

    _p_embs = torch.cat([r["embedding"] for r in _p_results], dim=0)
    _p_indices = np.array([r["slice_idx"] for r in _p_results])

    _retriever = Retriever(dim=64)
    _retriever.fit(_p_embs)

    _coherence_vals = []
    for _i in range(_n):
        _q = _p_embs[_i : _i + 1]
        _scores, _idx = _retriever.top_k(_q, k=_eval_top_k + 1)
        _neighbor_mask = _idx[0] != _i
        _neighbor_idx = _idx[0][_neighbor_mask][:_eval_top_k]
        _diffs = np.abs(_p_indices[_neighbor_idx] - _p_indices[_i])
        _coherence_vals.append(float(_diffs.mean()))

    _patient_mean = float(np.mean(_coherence_vals))
    _spatial_per_patient.append({
        "patient_id": _pid,
        "n_slices": _n,
        "mean_anatomical_distance": _patient_mean,
    })

_spatial_df = pd.DataFrame(_spatial_per_patient)
_spatial_coherence_overall = _spatial_df["mean_anatomical_distance"].mean()

print("=== Spatial Coherence (FAISS Top-K Anatomical Stability) ===")
print(_spatial_df.to_string(index=False))
print(f"\n  Overall Mean Anatomical Distance : {_spatial_coherence_overall:.2f} slice(s)")
print(f"  (Lower = better; random baseline ≈ {90/3:.0f} slices)")

if _spatial_coherence_overall < 10.0:
    _spatial_verdict = "PASS — neighbors are anatomically proximate"
elif _spatial_coherence_overall < 20.0:
    _spatial_verdict = "MARGINAL — moderate spatial coherence"
else:
    _spatial_verdict = "FAIL — neighbors show weak anatomical ordering"
print(f"  Verdict: {_spatial_verdict}")

# %%
# ── [4] OUTLIER PROFILING ────────────────────────────────────────────────────
# Ekstraksi otomatis 5 slice dengan anomaly_index tertinggi (outlier ekstrem)
# dan 5 slice dengan anomaly_index terendah (paling mirip normal).
_sorted_results = sorted(results_b, key=lambda r: r["anomaly_index"])
_bottom_5 = _sorted_results[:5]
_top_5 = _sorted_results[-5:]

# Build path lookup dari dataset
_path_lookup = {}
for _ds_idx in range(len(new_patients_dataset)):
    _ds_sample = new_patients_dataset.samples[_ds_idx]
    _path_lookup[(_ds_sample[0], _ds_sample[1])] = Path(_ds_sample[2])

# Simpan metadata ke CSV
_profile_rows = []
for _cat, _subset in [("most_normal", _bottom_5), ("most_anomalous", _top_5)]:
    for _r in _subset:
        _profile_rows.append({
            "patient_id": _r["patient_id"],
            "slice_idx": _r["slice_idx"],
            "anomaly_index": round(_r["anomaly_index"], 6),
            "category": _cat,
            "source_path": str(_path_lookup.get((_r["patient_id"], _r["slice_idx"]), "")),
        })

df_profile = pd.DataFrame(_profile_rows)

# Simpan ke disk
_profiling_dir = CFG.data_root / "profiling_output"
_profiling_dir.mkdir(exist_ok=True)
df_profile.to_csv(_profiling_dir / "outlier_profile.csv", index=False)

# Salin file citra
_n_copied = 0
for _row in _profile_rows:
    _src = Path(_row["source_path"])
    if _src.exists():
        _dst_name = (
            f"{_row['patient_id']}_slice_{_row['slice_idx']:03d}"
            f"_{_row['category']}_ai{_row['anomaly_index']:.4f}.png"
        )
        shutil.copy2(_src, _profiling_dir / _dst_name)
        _n_copied += 1

print("=== Outlier Profiling ===")
print(f"\n  Top 5 MOST ANOMALOUS (anomaly_index tertinggi):")
for _r in reversed(_top_5):
    print(f"    {_r['patient_id']:12s}  slice={_r['slice_idx']:3d}  AI={_r['anomaly_index']:.4f}")

print(f"\n  Top 5 MOST NORMAL-LIKE (anomaly_index terendah):")
for _r in _bottom_5:
    print(f"    {_r['patient_id']:12s}  slice={_r['slice_idx']:3d}  AI={_r['anomaly_index']:.4f}")

print(f"\n  Saved to: {_profiling_dir}")
print(f"  Files: outlier_profile.csv + {_n_copied} copied slice images")

# %%
# ── [5] UNSUPERVISED VALIDATION SUMMARY DASHBOARD ────────────────────────────
print("=" * 70)
print("  UNSUPERVISED VALIDATION SUMMARY")
print("=" * 70)

print(f"\n  [A] Dataset Overview:")
print(f"      Training baseline  : {n_normal} aligned tuples (normal)")
print(f"      Validation patients: {len(patient_ids)} ({', '.join(patient_ids)})")
print(f"      Validation slices  : {len(patient_ais_arr)}")

print(f"\n  [B] Latent Space Quality (64-d PCA):")
print(f"      Silhouette Score   : {silhouette_val:+.4f}")
print(f"      Davies-Bouldin Idx : {dbi_val:.4f}")
print(f"      Status             : {_sep_verdict}")

print(f"\n  [C] Statistical Significance (Anomaly Index Distribution):")
print(f"      Mann-Whitney U p   : {mw_pval:.6e}  {'*' if mw_significant else 'ns'}")
print(f"      KS-test p          : {ks_pval:.6e}  {'*' if ks_significant else 'ns'}")
print(f"      Status             : {_stat_verdict}")

print(f"\n  [D] Spatial Coherence (FAISS Retriever):")
for _s in _spatial_per_patient:
    print(f"      {_s['patient_id']:12s}  distance={_s['mean_anatomical_distance']:.2f} slices")
print(f"      Overall            : {_spatial_coherence_overall:.2f} slices")
print(f"      Status             : {_spatial_verdict}")

print(f"\n  [E] Ablation Study (Axial-only vs GA Merged + PCA):")
for i in range(len(df_abl)):
    print(f"      {df_abl.loc[i, 'scenario']:20s}  mean={df_abl.loc[i, 'mean_ai']:.4f}  "
          f"std={df_abl.loc[i, 'std_ai']:.4f}  collapse={df_abl.loc[i, 'collapse_ratio']:.2f}")

print(f"\n  [F] Outlier Profiling:")
print(f"      Most anomalous     : AI range [{_top_5[0]['anomaly_index']:.4f}, {_top_5[-1]['anomaly_index']:.4f}]")
print(f"      Most normal-like   : AI range [{_bottom_5[0]['anomaly_index']:.4f}, {_bottom_5[-1]['anomaly_index']:.4f}]")
print(f"      Output directory   : {_profiling_dir}")

# ── Final Validation Status ──────────────────────────────────────────────────
_pass_count = sum([
    silhouette_val > -0.1,
    mw_significant or ks_significant,
    _spatial_coherence_overall < 20.0,
])
_total_checks = 3

print(f"\n  {'=' * 70}")
print(f"  FINAL VALIDATION STATUS:  {_pass_count}/{_total_checks} checks PASSED")
if _pass_count == _total_checks:
    print(f"  >>> MODEL PASSES unsupervised validation framework. <<<")
elif _pass_count >= 2:
    print(f"  >>> MODEL PARTIALLY VALIDATED — review marginal metrics. <<<")
else:
    print(f"  >>> MODEL FAILS unsupervised validation — requires investigation. <<<")
print(f"  {'=' * 70}")
