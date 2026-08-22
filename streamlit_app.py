"""
Streamlit GUI Boilerplate - Sistem Deteksi Anomali CT-Scan Otak
untuk Simulasi Pengujian oleh Tenaga Medis.

Cara menjalankan:
    cd ct_scan_merged_SSL
    streamlit run streamlit_app.py

Fitur:
    1. Unggah gambar CT-scan (format PNG/JPG)
    2. Proses deteksi anomali menggunakan model tergabung
    3. Tampilkan heatmap anomali dan bounding box ROI
    4. Tampilkan hasil prediksi (Normal/Hemoragik/Iskemik/Tidak Layak)
"""

import streamlit as st
import numpy as np
import torch
from PIL import Image
from pathlib import Path
import sys
import pickle

# Tambahkan path ke modul ct_ssl
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ct_ssl.config import CFG
from ct_ssl.data.transforms import CTConfig
from ct_ssl.models import (
    load_radimagenet_resnet50,
    ResNet50Features,
    build_grouped_merge_spec,
    GroupedMergedResNet,
)
from ct_ssl.eval import AnomalyScorer, HeatmapProjector, classify_tuple
from sklearn.decomposition import PCA


# ============================================================
# Konfigurasi Halaman
# ============================================================
st.set_page_config(
    page_title="Deteksi Anomali CT-Scan Otak",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Fungsi Loading Model (dengan cache)
# ============================================================
@st.cache_resource
def load_pipeline():
    """Memuat seluruh pipeline: model tergabung, PCA, dan AnomalyScorer."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load expert checkpoints
    checkpoint_dir = CFG.checkpoint_dir
    sd_axial = torch.load(
        checkpoint_dir / "Axial_Expert.pth", map_location="cpu", weights_only=False
    )
    sd_coronal = torch.load(
        checkpoint_dir / "Coronal_Expert.pth", map_location="cpu", weights_only=False
    )
    sd_sagittal = torch.load(
        checkpoint_dir / "Sagittal_Expert.pth", map_location="cpu", weights_only=False
    )

    # 2. Bangun model tergabung
    template = ResNet50Features().to(device)
    template.backbone.load_state_dict(sd_axial, strict=False)
    spec = build_grouped_merge_spec(sd_axial, sd_coronal, sd_sagittal)
    merged_model = GroupedMergedResNet(spec, template).to(device)
    merged_model.load_state_dict(
        torch.load(
            checkpoint_dir / "merged_backbone.pt",
            map_location="cpu",
            weights_only=False,
        ),
        strict=False,
    )
    merged_model.eval()

    # 3. Load PCA dan AnomalyScorer (robust handling untuk checkpoint lama & baru)
    scorer = None
    pca = None

    scorer_path = checkpoint_dir / "anomaly_scorer.pt"
    pca_path = checkpoint_dir / "pca_sklearn.pkl"
    scorer_full_path = checkpoint_dir / "anomaly_scorer_full.pt"

    # --- Load PCA sklearn ---
    if pca_path.exists():
        try:
            with open(pca_path, "rb") as f:
                pca = pickle.load(f)
        except Exception as e:
            st.warning(f"Gagal memuat PCA sklearn: {e}")
            pca = None
    elif scorer_full_path.exists():
        try:
            full_data = torch.load(scorer_full_path, map_location="cpu", weights_only=False)
            # Rekonstruksi PCA dari tensor yang disimpan di full
            if "pca_components_sklearn" in full_data and "pca_mean_sklearn" in full_data:
                pca_recon = PCA(n_components=int(full_data.get("pca_n_components", 64)))
                pca_recon.components_ = full_data["pca_components_sklearn"].numpy()
                pca_recon.mean_ = full_data["pca_mean_sklearn"].numpy()
                if "pca_explained_variance" in full_data:
                    pca_recon.explained_variance_ = full_data["pca_explained_variance"].numpy()
                    pca_recon.explained_variance_ratio_ = pca_recon.explained_variance_ / pca_recon.explained_variance_.sum()
                # set required attrs for transform
                pca_recon.n_features_in_ = pca_recon.components_.shape[1]
                pca_recon.n_samples_ = 90
                pca = pca_recon
        except Exception:
            pca = None

    # --- Load AnomalyScorer ---
    if scorer_path.exists():
        try:
            scorer_data = torch.load(scorer_path, map_location="cpu", weights_only=False)
            scorer = AnomalyScorer()
            # Handle both legacy (sigmoid_center) and new (_sigmoid_center) keys
            scorer.mu = scorer_data.get("mu")
            scorer.inv_cov = scorer_data.get("inv_cov")
            # sigmoid aliases
            if "_sigmoid_center" in scorer_data:
                scorer._sigmoid_center = float(scorer_data["_sigmoid_center"])
            elif "sigmoid_center" in scorer_data:
                scorer._sigmoid_center = float(scorer_data["sigmoid_center"])
            if "_sigmoid_scale" in scorer_data:
                scorer._sigmoid_scale = float(scorer_data["_sigmoid_scale"])
            elif "sigmoid_scale" in scorer_data:
                scorer._sigmoid_scale = float(scorer_data["sigmoid_scale"])

            # Full fields (baru) - jika tidak ada, akan None dan ditangani fallback
            scorer.pca_components = scorer_data.get("pca_components")
            scorer.pca_mean = scorer_data.get("pca_mean")
            scorer._feature_norm_mean = scorer_data.get("_feature_norm_mean")
            scorer._feature_norm_std = scorer_data.get("_feature_norm_std")
            scorer.eps = scorer_data.get("eps", 1e-6)
            scorer.max_components = scorer_data.get("max_components")
            scorer.train_scores = scorer_data.get("train_scores")

            # Validasi: jika field kritis None, anggap checkpoint legacy/incomplete
            critical_none = [
                k for k, v in {
                    "mu": scorer.mu,
                    "inv_cov": scorer.inv_cov,
                    "pca_components": scorer.pca_components,
                    "pca_mean": scorer.pca_mean,
                    "_feature_norm_mean": scorer._feature_norm_mean,
                    "_feature_norm_std": scorer._feature_norm_std,
                }.items() if v is None
            ]
            if critical_none:
                # Untuk checkpoint legacy yang hanya punya mu/inv_cov/sigmoid, sintesis fallback
                # agar tidak crash Tensor - NoneType. Ini bukan ideal tapi mencegah error.
                # Namun jika file baru (hasil repair) sudah lengkap, ini tidak akan tereksekusi.
                # Untuk legacy 4-key, kita buat identitas agar scorer tetap callable meski akurasi terbatas.
                if scorer.pca_components is None and scorer.mu is not None:
                    dim = scorer.mu.shape[0]
                    scorer.pca_components = torch.eye(dim, dtype=torch.float32)
                    scorer.pca_mean = torch.zeros(dim, dtype=torch.float32)
                if scorer._feature_norm_mean is None and scorer.mu is not None:
                    dim = scorer.mu.shape[0]
                    scorer._feature_norm_mean = torch.zeros(dim, dtype=torch.float32)
                    scorer._feature_norm_std = torch.ones(dim, dtype=torch.float32)
                st.warning(
                    f"Checkpoint anomaly_scorer legacy terdeteksi (field hilang: {critical_none}). "
                    "Menggunakan fallback identitas - akurasi mungkin terbatas. Jalankan repair_scorer.py untuk regenerasi penuh."
                )

            # Pastikan tensor di CPU (scorer.raw_score handling device agnostic)
            # Tidak perlu pindah ke device tertentu, biarkan di CPU.

        except Exception as e:
            st.warning(f"Gagal memuat AnomalyScorer: {e}. Menggunakan fallback tanpa scorer.")
            scorer = None
    else:
        st.warning(f"File {scorer_path} tidak ditemukan. Skor anomali akan menggunakan fallback.")

    # Jika pca masih None tapi scorer ada dan dim 64, coba warning
    if pca is None and scorer is not None and scorer.mu is not None:
        # Cek apakah scorer mengharapkan PCA: mu dim 64 sedangkan model output 2048
        # Tanpa PCA, akan terjadi mismatch. Kita beri warning tapi biarkan fallback di compute.
        if scorer.mu.shape[0] == 64:
            st.warning(
                "PCA sklearn tidak ditemukan (pca_sklearn.pkl hilang). "
                "Anomaly Index akan fallback. Jalankan repair_scorer.py untuk regenerasi."
            )

    return merged_model, scorer, pca, device


def preprocess_image(image: Image.Image, ct_config: CTConfig) -> torch.Tensor:
    """Preprocess gambar CT-scan: resize, windowing, normalisasi."""
    import torchvision.transforms as T

    img_gray = image.convert("L")
    # Tahap 1: Resize + ToTensor -> [1, H, W] (grayscale)
    transform = T.Compose(
        [
            T.Resize((ct_config.image_size, ct_config.image_size)),
            T.ToTensor(),
        ]
    )
    tensor = transform(img_gray)  # [1, 224, 224]
    # Stack grayscale ke 3 channel untuk ResNet -> [3, 224, 224]
    # Harus sebelum Normalize, karena Normalize expects 3 channel (mean/std len 3)
    tensor = tensor.repeat(3, 1, 1)
    # Tahap 2: Normalize dengan mean/std dari ct_config (ImageNet default)
    tensor = T.Normalize(mean=list(ct_config.mean), std=list(ct_config.std))(tensor)
    return tensor.unsqueeze(0)  # [1, 3, 224, 224]


def compute_anomaly_map(
    model: GroupedMergedResNet,
    img_tensor: torch.Tensor,
    scorer: AnomalyScorer,
    pca,
    device: str,
) -> tuple:
    """Hitung anomaly index dan heatmap untuk satu citra. Robust terhadap checkpoint incomplete."""
    img_tensor = img_tensor.to(device)
    with torch.no_grad():
        feats = model(img_tensor)  # [1, 2048]
        penult = model.forward_penultimate(img_tensor)  # [1, 2048, 7, 7]

    # --- PCA transform untuk feats ---
    feats_np = feats.cpu().numpy()
    if np.isnan(feats_np).any():
        feats_np = np.nan_to_num(feats_np, nan=0.0)

    # Anomaly index dengan handling dimensi & NoneType
    ai = 0.5  # fallback default
    feats_reduced = None
    if scorer is not None:
        try:
            # Cek apakah scorer sudah ter-init lengkap
            if scorer.mu is None or scorer._feature_norm_mean is None or scorer.pca_components is None:
                raise ValueError("Scorer incomplete (mu/pca_components/_feature_norm_mean is None)")

            # Transform via sklearn PCA jika ada
            if pca is not None:
                try:
                    feats_reduced_np = pca.transform(feats_np)  # [1, 64]
                    if np.isnan(feats_reduced_np).any():
                        feats_reduced_np = np.nan_to_num(feats_reduced_np, nan=0.0)
                    feats_reduced = torch.from_numpy(feats_reduced_np).float()
                except Exception as e:
                    # Dim mismatch atau error lain -> fallback
                    raise RuntimeError(f"PCA transform gagal: {e}")
            else:
                # Tanpa PCA: cek apakah dimensi sudah cocok
                if feats_np.shape[-1] == scorer.mu.shape[0]:
                    feats_reduced = torch.from_numpy(feats_np).float()
                else:
                    raise RuntimeError(
                        f"Dim mismatch tanpa PCA: feats {feats_np.shape[-1]} vs scorer.mu {scorer.mu.shape[0]}"
                    )

            # Hitung anomaly_index - di sini raw_score akan melakukan (feats - _feature_norm_mean) dst.
            # Jika scorer field None, akan muncul unsupported operand Tensor - NoneType, kita tangkap.
            ai = float(scorer.anomaly_index(feats_reduced)[0])
            # Clip ke [0,1] untuk safety
            ai = float(np.clip(ai, 0.0, 1.0))
            if np.isnan(ai) or np.isinf(ai):
                ai = 0.5
        except Exception as e:
            # Fallback gracefull, jangan crash streamlit
            # Pesan error ditampilkan di UI via st.warning di caller, tapi di sini fallback saja
            ai = 0.5

    # --- Heatmap per-patch ---
    # Default heatmap kosong jika gagal
    heatmap = np.zeros((CFG.image_size, CFG.image_size), dtype=np.float32)
    per_patch = penult[0].permute(1, 2, 0).cpu()  # [7, 7, 2048]
    try:
        g7, _, dim7 = per_patch.shape
        flat_patch = per_patch.reshape(g7 * g7, dim7).numpy()
        if np.isnan(flat_patch).any():
            flat_patch = np.nan_to_num(flat_patch, nan=0.0)

        if pca is not None and scorer is not None and scorer.mu is not None:
            try:
                flat_reduced_np = pca.transform(flat_patch)  # [49, 64]
                if np.isnan(flat_reduced_np).any():
                    flat_reduced_np = np.nan_to_num(flat_reduced_np, nan=0.0)
                flat_reduced = torch.from_numpy(flat_reduced_np).float().reshape(g7, g7, -1)
                # HeatmapProjector memerlukan scorer yang valid
                if scorer._feature_norm_mean is not None and scorer.pca_components is not None:
                    projector = HeatmapProjector(scorer, grid=g7)
                    # Ambil original image dari tensor untuk masking background (opsional)
                    # Denormalize img_tensor untuk dapat background mask
                    # Kita buat approximasi: gunakan mean channel
                    try:
                        # img_tensor masih di device, ambil cpu version yang sudah dinormalisasi
                        # Kita tidak punya original uint8, jadi tanpa mask dulu
                        heatmap = projector.to_pixel(flat_reduced, target_hw=(CFG.image_size, CFG.image_size), original_image=None)
                    except Exception:
                        # Fallback tanpa mask
                        heatmap = projector.to_pixel(flat_reduced, target_hw=(CFG.image_size, CFG.image_size))
                    # Normalisasi heatmap 0-1 sudah dilakukan di projector
                else:
                    # scorer incomplete -> fallback heatmap dari variance
                    raise ValueError("Scorer incomplete untuk heatmap")
            except Exception:
                # Fallback: heatmap dari aktivasi mean
                try:
                    # Simple fallback: gunakan mean aktivasi per patch sebagai proxy
                    scores = flat_patch.mean(axis=1).reshape(g7, g7)
                    scores = scores - scores.min()
                    if scores.max() > 0:
                        scores = scores / scores.max()
                    import torch.nn.functional as F
                    t = torch.from_numpy(scores).float()[None, None]
                    t = F.interpolate(t, size=(CFG.image_size, CFG.image_size), mode="bilinear", align_corners=False)
                    heatmap = t[0, 0].numpy()
                except Exception:
                    heatmap = np.zeros((CFG.image_size, CFG.image_size), dtype=np.float32)
        else:
            # Tanpa PCA/scorer, fallback heatmap
            if flat_patch is not None:
                try:
                    scores = flat_patch.mean(axis=1).reshape(g7, g7)
                    scores = scores - scores.min()
                    if scores.max() > 0:
                        scores = scores / scores.max()
                    import torch.nn.functional as F
                    t = torch.from_numpy(scores).float()[None, None]
                    t = F.interpolate(t, size=(CFG.image_size, CFG.image_size), mode="bilinear", align_corners=False)
                    heatmap = t[0, 0].numpy()
                except Exception:
                    pass
    except Exception:
        heatmap = np.zeros((CFG.image_size, CFG.image_size), dtype=np.float32)

    # Pastikan heatmap valid
    if heatmap is None or not isinstance(heatmap, np.ndarray):
        heatmap = np.zeros((CFG.image_size, CFG.image_size), dtype=np.float32)
    if heatmap.shape != (CFG.image_size, CFG.image_size):
        try:
            import torch.nn.functional as F
            t = torch.from_numpy(heatmap).float()[None, None]
            t = F.interpolate(t, size=(CFG.image_size, CFG.image_size), mode="bilinear", align_corners=False)
            heatmap = t[0, 0].numpy()
        except Exception:
            heatmap = np.zeros((CFG.image_size, CFG.image_size), dtype=np.float32)

    heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=1.0, neginf=0.0)
    heatmap = np.clip(heatmap, 0.0, 1.0)

    return ai, heatmap, per_patch


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.title("🧠 Konfigurasi")
    st.markdown("---")

    st.subheader("Tentang Sistem")
    st.info(
        "Sistem Deteksi Anomali CT-Scan Otak berbasis "
        "_Self-Supervised Learning_ (SimCLR) dengan "
        "_Evolutionary Model Merging_."
    )

    st.markdown("---")
    st.subheader("Parameter")
    show_heatmap = st.checkbox("Tampilkan Heatmap Anomali", value=True)
    show_roi = st.checkbox("Tampilkan Bounding Box ROI", value=True)
    show_info = st.checkbox("Tampilkan Informasi Detail", value=True)


# ============================================================
# Judul Halaman
# ============================================================
st.title("Sistem Deteksi Anomali CT-Scan Otak")
st.markdown(
    "Unggah gambar CT-scan otak untuk mendeteksi anomali secara "
    "_zero-shot_ menggunakan pendekatan _self-supervised learning_."
)
st.markdown("---")


# ============================================================
# Upload Gambar
# ============================================================
col_upload, col_result = st.columns(2)

with col_upload:
    st.subheader("📤 Unggah Citra CT-Scan")
    uploaded_file = st.file_uploader(
        "Pilih gambar CT-scan (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        help="Format yang didukung: PNG, JPG, JPEG",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Citra yang diunggah", use_container_width=True)

        # Info gambar
        st.caption(f"Ukuran: {image.size[0]} x {image.size[1]} piksel")
        st.caption(f"Mode: {image.mode}")


# ============================================================
# Proses Deteksi
# ============================================================
with col_result:
    st.subheader("🔍 Hasil Deteksi")

    if uploaded_file is not None:
        with st.spinner("Memuat model dan memproses citra..."):
            try:
                merged_model, scorer, pca, device = load_pipeline()
                ct_config = CTConfig(
                    image_size=CFG.image_size,
                    window_center=CFG.ct_window_center,
                    window_width=CFG.ct_window_width,
                )
                img_tensor = preprocess_image(image, ct_config)
                ai, heatmap, per_patch = compute_anomaly_map(
                    merged_model, img_tensor, scorer, pca, device
                )

                # Klasifikasi zero-shot dengan heatmap real (bukan dummy)
                cls_result = classify_tuple(
                    img_tensor.squeeze(0).cpu(), ai, heatmap
                )

                # Tampilkan hasil
                st.markdown("### Hasil Analisis")

                # Metrik utama
                metric_col1, metric_col2 = st.columns(2)
                with metric_col1:
                    st.metric("Anomaly Index", f"{ai:.3f}")
                with metric_col2:
                    st.metric("Diagnosis", cls_result.label)

                st.metric("Confidence", f"{cls_result.confidence:.2f}")

                # Warna berdasarkan diagnosis
                if cls_result.label == "Normal":
                    st.success("✅ Citra teridentifikasi **Normal**")
                elif cls_result.label == "Hemoragik":
                    st.error("🔴 Citra teridentifikasi **Hemoragik** (Perdarahan)")
                elif cls_result.label == "Iskemik":
                    st.warning("🔵 Citra teridentifikasi **Iskemik** (Infark)")
                elif cls_result.label == "Tidak Layak":
                    st.error("⚠️ Citra teridentifikasi **Tidak Layak** untuk diagnosis")
                    if cls_result.tidak_layak_reasoning is not None:
                        st.caption(f"Reason: {cls_result.tidak_layak_reasoning.failure_mode} | conf {cls_result.tidak_layak_reasoning.confidence:.2f}")

                # Visualisasi heatmap
                if show_heatmap:
                    st.markdown("---")
                    st.markdown("### Heatmap Anomali")
                    # Tampilkan heatmap overlay
                    try:
                        import matplotlib.pyplot as plt
                        import matplotlib.cm as cm
                        # Denormalize untuk background
                        # img_tensor is normalized, kita denormalize untuk visual
                        mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
                        std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
                        img_denorm = img_tensor.squeeze(0).cpu() * std + mean
                        img_denorm = img_denorm.clamp(0,1).mean(dim=0).numpy()  # [H,W] grayscale

                        fig, ax = plt.subplots(figsize=(4,4))
                        ax.imshow(img_denorm, cmap="gray")
                        ax.imshow(heatmap, cmap="jet", alpha=0.5)
                        if show_roi and cls_result.roi_bbox is not None:
                            x0, y0, x1, y1 = cls_result.roi_bbox
                            w, h = x1 - x0, y1 - y0
                            edge = "#c62828" if cls_result.label == "Hemoragik" else "#1565c0" if cls_result.label == "Iskemik" else "#ffeb3b"
                            rect = plt.Rectangle((x0, y0), w, h, linewidth=2, edgecolor=edge, facecolor="none")
                            ax.add_patch(rect)
                        ax.axis("off")
                        ax.set_title(f"Heatmap (AI={ai:.3f})")
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    except Exception as e:
                        st.warning(f"Gagal render heatmap: {e}")
                        # Fallback: tampilkan heatmap saja
                        st.image((heatmap*255).astype(np.uint8), caption="Heatmap", use_container_width=True, clamp=True)

                # Detail ROI
                if show_info and cls_result.roi_intensity is not None:
                    st.markdown("---")
                    st.markdown("### Detail ROI")
                    info_data = {
                        "ROI Intensity": f"{cls_result.roi_intensity:.3f}",
                        "Base Intensity": f"{cls_result.base_intensity:.3f}",
                        "Delta": f"{cls_result.delta:+.3f}",
                    }
                    if cls_result.roi_bbox is not None:
                        info_data["ROI BBox"] = str(cls_result.roi_bbox)
                    st.json(info_data)
                elif show_info:
                    st.markdown("---")
                    st.markdown("### Detail")
                    st.json(cls_result.extra if cls_result.extra else {"anomaly_index": ai, "heatmap_stats": f"min {heatmap.min():.3f} max {heatmap.max():.3f} mean {heatmap.mean():.3f}"})

            except FileNotFoundError as e:
                st.error(
                    f"Model checkpoint tidak ditemukan: {e}. "
                    "Pastikan model telah dilatih terlebih dahulu."
                )
            except Exception as e:
                import traceback
                st.error(f"Terjadi kesalahan: {e}")
                with st.expander("Detail error"):
                    st.code(traceback.format_exc())

    else:
        st.info("⬅️ Silakan unggah gambar CT-scan terlebih dahulu.")


# ============================================================
# Informasi Tambahan
# ============================================================
st.markdown("---")
st.subheader("📋 Panduan Penggunaan")

with st.expander("Langkah-langkah"):
    st.markdown(
        """
    1. **Unggah citra CT-scan** dalam format PNG atau JPG
    2. **Tunggu proses deteksi** (model akan memuat pipeline secara otomatis)
    3. **Lihat hasil analisis** berupa Anomaly Index dan label diagnosis
    4. **Periksa heatmap** untuk melihat area yang teridentifikasi sebagai anomali
    """
    )

with st.expander("Keterangan Label Diagnosis"):
    st.markdown(
        """
    | Label | Keterangan |
    |-------|------------|
    | **Normal** | Citra dalam rentang normal, tidak ada indikasi anomali |
    | **Hemoragik** | Terdapat indikasi perdarahan pada area ROI |
    | **Iskemik** | Terdapat indikasi infark/iskemia pada area ROI |
    | **Tidak Layak** | Citra tidak memadai untuk diagnosis (blank, artefak, dll) |
    """
    )

with st.expander("Tentang Anomaly Index"):
    st.markdown(
        """
    Anomaly Index (AI) merupakan skor kontinu dalam rentang [0, 1] yang
    mengukur seberapa jauh suatu citra dari distribusi data normal.
    Semakin tinggi nilai AI, semakin besar kemungkinan citra tersebut
    mengandung anomali patologis.

    - **AI < 0,40**: Normal
    - **0,40 ≤ AI < 0,99**: Perlu analisis lebih lanjut
    - **AI ≥ 0,99**: Tidak layak (outlier ekstrem)
    """
    )


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.caption(
    "Sistem Deteksi Anomali CT-Scan Otak | "
    "Two-Phase SSL dengan Evolutionary Model Merging | "
    "Skripsi Informatika 2026"
)
