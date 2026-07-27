"""
Shared evaluation utilities: accuracy / precision / recall / F1
(matching Section 4.3 of the paper) plus confusion-matrix plotting
(Figures 2 and 3).
"""

import os
import json

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

import config


def compute_metrics(y_true, y_pred) -> dict:
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": acc * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
    }


def per_class_report(y_true, y_pred) -> dict:
    return classification_report(
        y_true, y_pred,
        target_names=[config.LABEL_NAMES[0], config.LABEL_NAMES[1]],
        output_dict=True,
        zero_division=0,
    )


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: str):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    labels = [config.LABEL_NAMES[0], config.LABEL_NAMES[1]]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_norm[i, j]:.4f}\n(n={cm[i, j]})",
                     ha="center", va="center",
                     color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm


def save_results(model_name: str, metrics: dict, extra: dict = None):
    """Append a result row to outputs/results.json and outputs/results.csv"""
    row = {"model": model_name, **metrics}
    if extra:
        row.update(extra)

    json_path = os.path.join(config.OUTPUT_DIR, "results.json")
    all_rows = []
    if os.path.exists(json_path):
        with open(json_path) as f:
            all_rows = json.load(f)
    all_rows = [r for r in all_rows if r["model"] != model_name]  # replace if re-run
    all_rows.append(row)
    with open(json_path, "w") as f:
        json.dump(all_rows, f, indent=2, ensure_ascii=False)

    import pandas as pd
    pd.DataFrame(all_rows).to_csv(os.path.join(config.OUTPUT_DIR, "results.csv"), index=False)
    return row
