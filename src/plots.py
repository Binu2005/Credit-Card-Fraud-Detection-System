from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

from src.config import DECISION_THRESHOLD, FIGURES_DIR


def plot_eda_figures(frame, output_dir: Path = FIGURES_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    frame["Class"].value_counts().sort_index().plot.bar(ax=axes[0])
    axes[0].set(title="Class counts", xlabel="Class", ylabel="Rows")
    axes[1].hist(np.log1p(frame["Amount"]), bins=60)
    axes[1].set(
        title="Transaction amount",
        xlabel="log1p(Amount)",
        ylabel="Rows",
    )
    axes[2].hist(frame["Time"] / 3600, bins=60)
    axes[2].set(
        title="Transaction time",
        xlabel="Hours from first transaction",
        ylabel="Rows",
    )
    figure.tight_layout()
    distributions_path = output_dir / "eda_distributions.png"
    figure.savefig(distributions_path, dpi=160)
    plt.close(figure)

    correlations = frame.corr(numeric_only=True)["Class"].drop("Class")
    correlations = correlations.reindex(
        correlations.abs().sort_values().index
    )
    figure, axis = plt.subplots(figsize=(8, 8))
    correlations.plot.barh(ax=axis)
    axis.set(
        title="Feature correlation with Class",
        xlabel="Pearson correlation",
    )
    figure.tight_layout()
    correlations_path = output_dir / "eda_class_correlations.png"
    figure.savefig(correlations_path, dpi=160)
    plt.close(figure)
    return [distributions_path, correlations_path]


def plot_precision_recall_curves(
    y_true,
    model_probabilities: dict[str, np.ndarray],
    output_dir: Path = FIGURES_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 6))
    for model_name, probabilities in model_probabilities.items():
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        axis.plot(recall, precision, label=model_name)
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-recall curves",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="best")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    path = output_dir / "precision_recall_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_confusion_matrix(
    model_name: str,
    y_true,
    probabilities,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = (np.asarray(probabilities) >= DECISION_THRESHOLD).astype("int8")
    figure, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=["Legitimate", "Fraud"],
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title(f"{model_name} (threshold = {DECISION_THRESHOLD})")
    figure.tight_layout()
    filename = model_name.lower().replace(" ", "_") + "_confusion_matrix.png"
    path = output_dir / filename
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def plot_feature_importance(
    model_name: str,
    fitted_pipeline,
    output_dir: Path = FIGURES_DIR,
    top_n: int = 15,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    classifier = fitted_pipeline.named_steps["classifier"]
    feature_names = fitted_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    importances = classifier.feature_importances_
    order = np.argsort(importances)[-top_n:]

    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh(feature_names[order], importances[order], color="steelblue")
    axis.set(
        xlabel="Feature importance",
        title=f"{model_name} feature importance",
    )
    figure.tight_layout()
    path = output_dir / f"{model_name.lower().replace(' ', '_')}_feature_importance.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path
