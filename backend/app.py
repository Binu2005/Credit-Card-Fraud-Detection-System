import json
import csv
import io
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.config import (
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.data import load_dataset
from src.models import MODEL_NAMES
from src.preprocess import split_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODEL_FILES = {
    name: MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib"
    for name in MODEL_NAMES
}

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Local batch scoring API for the trained fraud classification models.",
    version="1.0.0",
)
app.mount(
    "/assets",
    StaticFiles(directory=FRONTEND_DIR / "assets"),
    name="assets",
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "All models"
    threshold: float = Field(default=DECISION_THRESHOLD, ge=0.0, le=1.0)
    records: list[dict[str, float]] = Field(min_length=1, max_length=500)


@lru_cache(maxsize=len(MODEL_FILES))
def load_model(model_name: str):
    model_path = MODEL_FILES.get(model_name)
    if model_path is None:
        raise ValueError(f"Unknown model: {model_name}")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Fitted model not found at {model_path}. Run `make train` first."
        )
    return joblib.load(model_path)


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health():
    available = [
        name for name, path in MODEL_FILES.items() if path.is_file()
    ]
    return {"status": "ok", "available_models": available}


@app.get("/api/models")
def models():
    return {
        "models": [
            {"name": name, "available": MODEL_FILES[name].is_file()}
            for name in MODEL_NAMES
        ],
        "feature_columns": FEATURE_COLUMNS,
        "default_threshold": DECISION_THRESHOLD,
    }


@app.get("/api/metrics")
def metrics():
    metrics_path = RESULTS_DIR / "model_metrics.json"
    if not metrics_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Metrics are unavailable. Run `make train` first.",
        )
    return json.loads(metrics_path.read_text())


@app.get("/api/sample-data", include_in_schema=False)
def sample_data():
    sample_split = split_data(load_dataset())
    sample = sample_split.X_test.head(100).copy()
    sample["Class"] = sample_split.y_test.head(100)
    buffer = io.StringIO()
    sample.to_csv(buffer, index=False, quoting=csv.QUOTE_MINIMAL)
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="creditcard_sample.csv"'
        },
    )


@app.post("/api/predict")
def predict(request: PredictionRequest):
    if request.model == "All models":
        selected_models = MODEL_NAMES
    elif request.model in MODEL_FILES:
        selected_models = (request.model,)
    else:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model. Choose All models or one of: {', '.join(MODEL_NAMES)}.",
        )
    unavailable_models = [
        name for name in selected_models if not MODEL_FILES[name].is_file()
    ]
    if unavailable_models:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Models are not fitted: {', '.join(unavailable_models)}. "
                "Run `make train` first."
            ),
        )

    records = pd.DataFrame(request.records)
    missing_columns = sorted(set(FEATURE_COLUMNS).difference(records.columns))
    allowed_columns = set(FEATURE_COLUMNS) | {"Class"}
    extra_columns = sorted(set(records.columns).difference(allowed_columns))
    if missing_columns or extra_columns:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_columns": missing_columns,
                "extra_columns": extra_columns,
            },
        )
    actual_labels = None
    if "Class" in records.columns:
        actual_labels = records["Class"]
        if not actual_labels.isin([0, 1]).all():
            raise HTTPException(
                status_code=422,
                detail="Class labels, when provided, must be 0 or 1.",
            )
    records = records.loc[:, FEATURE_COLUMNS]
    if not np.isfinite(records.to_numpy()).all():
        raise HTTPException(
            status_code=422,
            detail="Feature values must be finite numbers.",
        )

    prediction_rows = []
    for model_name in selected_models:
        try:
            fitted_model = load_model(model_name)
        except (OSError, ValueError, ImportError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        probabilities = fitted_model.predict_proba(records)[:, 1]
        predicted_labels = probabilities >= request.threshold
        prediction_rows.extend(
            {
                "row": index + 1,
                "model": model_name,
                "fraud_probability": float(probability),
                "prediction": "Fraud" if is_fraud else "Legitimate",
                **(
                    {
                        "actual_label": (
                            "Fraud" if int(actual_labels.iloc[index]) == 1 else "Legitimate"
                        )
                    }
                    if actual_labels is not None
                    else {}
                ),
            }
            for index, (probability, is_fraud) in enumerate(
                zip(probabilities, predicted_labels, strict=True)
            )
        )
    return {
        "model": request.model,
        "models": list(selected_models),
        "threshold": request.threshold,
        "count": len(records),
        "has_actual_labels": actual_labels is not None,
        "predictions": prediction_rows,
    }
