from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    NUMERIC_COLUMNS_TO_SCALE,
    RANDOM_SEED,
    UNDERSAMPLING_RATIO,
)

MODEL_NAMES = (
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
)


def build_pipeline(model_name: str) -> Pipeline:
    if model_name == "Logistic Regression":
        classifier = LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            random_state=RANDOM_SEED,
        )
    elif model_name == "Decision Tree":
        classifier = DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
    elif model_name == "Random Forest":
        classifier = RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=RANDOM_SEED,
        )
    elif model_name == "XGBoost":
        classifier = XGBClassifier(
            n_estimators=100,
            eval_metric="logloss",
            n_jobs=1,
            random_state=RANDOM_SEED,
            tree_method="hist",
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("scale_time_amount", StandardScaler(), NUMERIC_COLUMNS_TO_SCALE),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "sampler",
                RandomUnderSampler(
                    sampling_strategy=UNDERSAMPLING_RATIO,
                    random_state=RANDOM_SEED,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def get_search_spaces() -> dict[str, dict[str, list]]:
    return {
        "Logistic Regression": {
            "classifier__C": [0.1, 1.0],
            "classifier__class_weight": [None, "balanced"],
        },
        "Decision Tree": {
            "classifier__max_depth": [4, None],
            "classifier__min_samples_leaf": [2, 8],
        },
        "Random Forest": {
            "classifier__max_depth": [None, 16],
            "classifier__min_samples_leaf": [1, 3],
        },
        "XGBoost": {
            "classifier__max_depth": [3, 5],
            "classifier__scale_pos_weight": [1.0, 2.0],
        },
    }


def build_search(model_name: str):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    return GridSearchCV(
        estimator=build_pipeline(model_name),
        param_grid=get_search_spaces()[model_name],
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
