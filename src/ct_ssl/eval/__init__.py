"""Tri-centric downstream evaluator.

Subpackages:
  anomaly       : Continuous Anomaly Index via Mahalanobis distance
  heatmap       : Voxel-level localisation maps
  retrieval     : K-NN / FAISS CBMIR
  classifier    : Zero-shot semantic label (Normal/Iskemik/Hemoragik/Tidak Layak)
  medical_metrics: Confusion matrix + per-class Precision/Recall/F1
"""

from .anomaly import AnomalyScorer
from .heatmap import HeatmapProjector
from .retrieval import Retriever
from .classifier import (
    ClassificationConfig,
    ClassificationResult,
    classify_tuple,
    TidakLayakReasoning,
)
from .medical_metrics import (
    compute_classification_metrics,
    format_metrics_table,
    render_confusion_heatmap,
)

__all__ = [
    "AnomalyScorer",
    "HeatmapProjector",
    "Retriever",
    "ClassificationConfig",
    "ClassificationResult",
    "classify_tuple",
    "TidakLayakReasoning",
    "compute_classification_metrics",
    "format_metrics_table",
    "render_confusion_heatmap",
]
