import json

import joblib
import pandas as pd

from src.config import (
    CV_FOLDS,
    DECISION_THRESHOLD,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_SIZE,
)
from src.data import load_dataset
from src.evaluate import evaluate_predictions
from src.models import MODEL_NAMES, build_search
from src.plots import (
    plot_confusion_matrix,
    plot_eda_figures,
    plot_feature_importance,
    plot_precision_recall_curves,
)
from src.preprocess import remove_duplicates, split_data


def run_training() -> pd.DataFrame:
    raw_frame = load_dataset()
    plot_eda_figures(raw_frame)
    cleaned_frame = remove_duplicates(raw_frame)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_frame.to_csv(
        PROCESSED_DATA_DIR / "creditcard_deduplicated.csv",
        index=False,
    )
    data_split = split_data(cleaned_frame)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    model_probabilities = {}
    fitted_models = {}

    print(
        f"Loaded {len(raw_frame):,} rows; removed "
        f"{len(raw_frame) - len(cleaned_frame):,} duplicates."
    )
    print(
        f"Training rows: {len(data_split.X_train):,}; "
        f"test rows: {len(data_split.X_test):,}; "
        f"test fraud rate: {data_split.y_test.mean():.6f}."
    )

    for model_name in MODEL_NAMES:
        search = build_search(model_name)
        search.fit(data_split.X_train, data_split.y_train)
        fitted_pipeline = search.best_estimator_
        probabilities = fitted_pipeline.predict_proba(data_split.X_test)[:, 1]
        metrics = evaluate_predictions(data_split.y_test, probabilities)
        model_probabilities[model_name] = probabilities
        fitted_models[model_name] = fitted_pipeline
        model_path = MODELS_DIR / (
            model_name.lower().replace(" ", "_") + ".joblib"
        )
        joblib.dump(fitted_pipeline, model_path)
        rows.append(
            {
                "model": model_name,
                "cv_pr_auc": float(search.best_score_),
                **metrics,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            }
        )
        print(
            f"{model_name}: PR-AUC={metrics['pr_auc']:.6f}, "
            f"ROC-AUC={metrics['roc_auc']:.6f}, "
            f"precision={metrics['precision']:.6f}, "
            f"recall={metrics['recall']:.6f}, "
            f"F1={metrics['f1']:.6f}"
        )

    results = pd.DataFrame(rows).sort_values(
        "pr_auc", ascending=False
    ).reset_index(drop=True)
    results.to_csv(RESULTS_DIR / "model_metrics.csv", index=False)
    results_json = {
        "dataset_rows_before_deduplication": int(len(raw_frame)),
        "dataset_rows_after_deduplication": int(len(cleaned_frame)),
        "duplicates_removed": int(len(raw_frame) - len(cleaned_frame)),
        "train_rows": int(len(data_split.X_train)),
        "test_rows": int(len(data_split.X_test)),
        "test_fraud_rate": float(data_split.y_test.mean()),
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "cross_validation_folds": CV_FOLDS,
        "primary_metric": "PR-AUC (average precision)",
        "decision_threshold": DECISION_THRESHOLD,
        "imbalance_strategy": "Random undersampling on each training fold only",
        "models": rows,
    }
    with (RESULTS_DIR / "model_metrics.json").open("w") as file:
        json.dump(results_json, file, indent=2)

    plot_precision_recall_curves(data_split.y_test, model_probabilities)
    for model_name, fitted_pipeline in fitted_models.items():
        plot_confusion_matrix(
            model_name,
            data_split.y_test,
            model_probabilities[model_name],
        )
    for model_name in ("Random Forest", "XGBoost"):
        plot_feature_importance(model_name, fitted_models[model_name])

    print(f"\nMetrics: {RESULTS_DIR / 'model_metrics.csv'}")
    print(f"Figures: {FIGURES_DIR}")
    print(f"Fitted models: {MODELS_DIR}")
    return results


if __name__ == "__main__":
    run_training()
