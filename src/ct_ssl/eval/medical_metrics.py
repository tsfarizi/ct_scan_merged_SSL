"""Medical evaluation metrics for a 4-way stroke classifier.

Produces a dict with:
  * ``accuracy``           : scalar global accuracy
  * ``confusion``         : (C, C) int matrix (rows = true, cols = pred)
  * ``per_class``         : list of dicts, one per class
        {``name``, ``precision``, ``recall``, ``f1``,
         ``support_true``, ``support_pred``}
  * ``macro`` / ``weighted`` : aggregate P/R/F1
  * ``preds``, ``labels``  : raw arrays
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# Display order of the four target classes.  Defined here as a local
# constant (rather than re-importing from ``training.classifier``)
# to break the circular import between eval and training.
CLASS_NAMES: Tuple[str, ...] = ("Normal", "Iskemik", "Hemoragik", "Tidak Layak")


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b > 0 else 0.0


def compute_classification_metrics(
    preds: Sequence[int],
    labels: Sequence[int],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict:
    """Return the standard medical-evaluation block for a 4-way classifier."""
    preds = np.asarray(preds, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    C = len(class_names)
    cm = np.zeros((C, C), dtype=np.int64)
    for t, p in zip(labels, preds):
        if 0 <= t < C and 0 <= p < C:
            cm[t, p] += 1

    n = cm.sum()
    accuracy = _safe_div(np.trace(cm), n) if n > 0 else 0.0

    per_class: List[Dict] = []
    macro_p, macro_r, macro_f1 = [], [], []
    weighted_p, weighted_r, weighted_f1 = [], [], []
    support_true = cm.sum(axis=1)
    support_pred = cm.sum(axis=0)
    for c in range(C):
        tp = int(cm[c, c])
        fp = int(support_pred[c] - tp)
        fn = int(support_true[c] - tp)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec) if (prec + rec) > 0 else 0.0
        per_class.append(
            {
                "name": class_names[c],
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support_true": int(support_true[c]),
                "support_pred": int(support_pred[c]),
            }
        )
        macro_p.append(prec); macro_r.append(rec); macro_f1.append(f1)
        w = int(support_true[c])
        weighted_p.append(prec * w); weighted_r.append(rec * w); weighted_f1.append(f1 * w)

    macro = {
        "precision": float(np.mean(macro_p)),
        "recall": float(np.mean(macro_r)),
        "f1": float(np.mean(macro_f1)),
    }
    if n > 0:
        weighted = {
            "precision": float(sum(weighted_p) / n),
            "recall": float(sum(weighted_r) / n),
            "f1": float(sum(weighted_f1) / n),
        }
    else:
        weighted = macro

    return {
        "accuracy": float(accuracy),
        "confusion": cm,
        "per_class": per_class,
        "macro": macro,
        "weighted": weighted,
        "n": int(n),
        "class_names": list(class_names),
        "preds": preds,
        "labels": labels,
    }


def format_metrics_table(metrics: Dict) -> str:
    """Plain-text rendering of a metrics dict — for logging or display."""
    rows = metrics["per_class"]
    header = f"{'class':<14} {'precision':>10} {'recall':>10} {'f1':>10} {'n_true':>8}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['name']:<14} {r['precision']:>10.3f} {r['recall']:>10.3f} "
            f"{r['f1']:>10.3f} {r['support_true']:>8d}"
        )
    lines.append("-" * len(header))
    m = metrics["macro"]; w = metrics["weighted"]
    lines.append(
        f"{'macro':<14} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['f1']:>10.3f} {metrics['n']:>8d}"
    )
    lines.append(
        f"{'weighted':<14} {w['precision']:>10.3f} {w['recall']:>10.3f} {w['f1']:>10.3f} {metrics['n']:>8d}"
    )
    lines.append(f"accuracy: {metrics['accuracy']:.3f}")
    return "\n".join(lines)


def render_confusion_heatmap(metrics: Dict) -> "matplotlib.Figure":
    """Render the confusion matrix as a matplotlib heatmap."""
    import matplotlib.pyplot as plt
    cm = metrics["confusion"]
    names = metrics["class_names"]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = int(cm[i, j])
            if v > 0:
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > cm.max() / 2 else "black", fontsize=10)
    ax.set_title(f"Confusion Matrix  (n={metrics['n']}, acc={metrics['accuracy']:.3f})", fontsize=11)
    fig.tight_layout()
    return fig
