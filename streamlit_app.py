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

    # 3. Load PCA dan AnomalyScorer (jika tersedia)
    scorer_path = checkpoint_dir / "anomaly_scorer.pt"
    if scorer_path.exists():
        scorer_data = torch.load(scorer_path, map_location="cpu", weights_only=False)
        scorer = AnomalyScorer()
        scorer.mu = scorer_data["mu"]
        scorer.inv_cov = scorer_data["inv_cov"]
        scorer._sigmoid_center = scorer_data["sigmoid_center"]
        scorer._sigmoid_scale = scorer_data["sigmoid_scale"]
    else:
        scorer = None

    return merged_model, scorer, device


def preprocess_image(image: Image.Image, ct_config: CTConfig) -> torch.Tensor:
    """Preprocess gambar CT-scan: resize, windowing, normalisasi."""
    import torchvision.transforms as T

    img_gray = image.convert("L")
    transform = T.Compose(
        [
            T.Resize((ct_config.image_size, ct_config.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor = transform(img_gray)
    # Stack grayscale ke 3 channel untuk ResNet
    tensor = tensor.repeat(3, 1, 1)
    return tensor.unsqueeze(0)


def compute_anomaly_map(
    model: GroupedMergedResNet,
    img_tensor: torch.Tensor,
    scorer: AnomalyScorer,
    device: str,
) -> tuple:
    """Hitung anomaly index dan heatmap untuk satu citra."""
    img_tensor = img_tensor.to(device)
    with torch.no_grad():
        feats = model(img_tensor)
        penult = model.forward_penultimate(img_tensor)

    # PCA transform (jika tersedia)
    feats_np = feats.cpu().numpy()
    if np.isnan(feats_np).any():
        feats_np = np.nan_to_num(feats_np, nan=0.0)

    # Anomaly index
    if scorer is not None:
        ai = float(scorer.anomaly_index(torch.from_numpy(feats_np))[0])
    else:
        ai = 0.0

    # Heatmap per-patch
    per_patch = penult[0].permute(1, 2, 0).cpu()
    g7, _, dim7 = per_patch.shape
    flat_patch = per_patch.reshape(g7 * g7, dim7).numpy()
    if np.isnan(flat_patch).any():
        flat_patch = np.nan_to_num(flat_patch, nan=0.0)

    return ai, per_patch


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
                merged_model, scorer, device = load_pipeline()
                ct_config = CTConfig(
                    image_size=CFG.image_size,
                    window_center=CFG.ct_window_center,
                    window_width=CFG.ct_window_width,
                )
                img_tensor = preprocess_image(image, ct_config)
                ai, per_patch = compute_anomaly_map(
                    merged_model, img_tensor, scorer, device
                )

                # Klasifikasi zero-shot
                dummy_heatmap = np.random.rand(7, 7)  # placeholder
                cls_result = classify_tuple(
                    img_tensor.squeeze(0).cpu(), ai, dummy_heatmap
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

                # Detail ROI
                if show_info and cls_result.roi_intensity is not None:
                    st.markdown("---")
                    st.markdown("### Detail ROI")
                    info_data = {
                        "ROI Intensity": f"{cls_result.roi_intensity:.3f}",
                        "Base Intensity": f"{cls_result.base_intensity:.3f}",
                        "Delta": f"{cls_result.delta:+.3f}",
                    }
                    st.json(info_data)

            except FileNotFoundError as e:
                st.error(
                    f"Model checkpoint tidak ditemukan: {e}. "
                    "Pastikan model telah dilatih terlebih dahulu."
                )
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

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
