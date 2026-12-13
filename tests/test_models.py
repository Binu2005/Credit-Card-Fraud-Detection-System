import pytest
import pandas as pd

from src.models import MODEL_NAMES, build_pipeline


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_model_pipeline_smoke_fit(creditcard_frame, model_name):
    fraud = creditcard_frame.loc[creditcard_frame["Class"] == 1].sample(
        n=30,
        random_state=17,
    )
    legitimate = creditcard_frame.loc[creditcard_frame["Class"] == 0].sample(
        n=120,
        random_state=17,
    )
    sample = pd.concat([fraud, legitimate]).sample(frac=1, random_state=17)
    X = sample.drop(columns="Class")
    y = sample["Class"]

    pipeline = build_pipeline(model_name)
    pipeline.fit(X, y)
    probabilities = pipeline.predict_proba(X)[:, 1]

    assert probabilities.shape == (len(sample),)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
