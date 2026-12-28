"""API tests against a small model trained on synthetic data.

The real dataset is not in this repository, so these check the service's
behaviour, not the model's accuracy.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.api.app import create_app, load_model, parse_components, predict_matrix

N = 50


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """A tiny XGBoost model on synthetic SVD-shaped features."""
    from xgboost import XGBClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, N))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)  # a signal it can learn
    clf = XGBClassifier(n_estimators=12, max_depth=3, verbosity=0)
    clf.fit(X, y)
    path = tmp_path_factory.mktemp("models") / "XGBoost_model.pkl"
    joblib.dump(clf, path)
    return clf, path


@pytest.fixture
def client(model):
    return create_app(model=model[0], n_components=N).test_client()


def record(seed=1):
    return np.random.default_rng(seed).normal(size=N).round(4).tolist()


def test_health_is_ok_when_a_model_is_loaded(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["n_components"] == N


def test_health_reports_a_missing_model(tmp_path):
    app = create_app(model_path=tmp_path / "absent.pkl", n_components=N)
    response = app.test_client().get("/health")
    assert response.status_code == 503 and response.get_json()["status"] == "no model"


def test_predict_one_record(client):
    body = client.post("/predict", json={"components": record()}).get_json()
    assert 0.0 <= body["readmission_probability"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["risk"] in ("low", "high")


def test_predict_a_batch(client):
    body = client.post("/predict", json={"instances": [record(1), record(2), record(3)]}
                       ).get_json()
    assert body["count"] == 3 and len(body["predictions"]) == 3


def test_a_bare_list_is_accepted(client):
    assert "prediction" in client.post("/predict", json=record()).get_json()


def test_the_sample_input_in_the_repository_is_usable(client):
    sample = Path("tests/sample_input.json")
    if not sample.exists():
        pytest.skip("no sample file")
    payload = json.loads(sample.read_text())
    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize("payload,fragment", [
    ({"components": [1.0, 2.0]}, "exactly 50"),
    ({"components": []}, "No records"),
    ({"wrong_key": [1]}, "components"),
    ({"components": ["a"] * N}, "number"),
    ({"components": [float("nan")] * N}, "finite"),
])
def test_bad_input_is_rejected_with_a_readable_message(client, payload, fragment):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert fragment in response.get_json()["error"]


def test_a_body_that_is_not_json_is_rejected(client):
    assert client.post("/predict", data="not json",
                       content_type="text/plain").status_code == 400


def test_an_oversized_batch_is_rejected(client):
    response = client.post("/predict", json={"instances": [record()] * 1001})
    assert response.status_code == 400 and "At most" in response.get_json()["error"]


def test_a_missing_model_gives_503_not_a_crash(tmp_path):
    app = create_app(model_path=tmp_path / "absent.pkl", n_components=N)
    response = app.test_client().post("/predict", json={"components": record()})
    assert response.status_code == 503 and "dvc pull" in response.get_json()["error"]


def test_load_model_names_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="dvc pull"):
        load_model(tmp_path / "absent.pkl")


def test_a_saved_model_loads_from_disk(model):
    assert hasattr(load_model(model[1]), "predict")


def test_the_threshold_decides_the_label(model):
    class AlwaysHalfish:
        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 0.4), np.full(len(X), 0.6)])

    matrix = np.zeros((1, N))
    assert predict_matrix(AlwaysHalfish(), matrix, 0.5)[0]["prediction"] == 1
    assert predict_matrix(AlwaysHalfish(), matrix, 0.7)[0]["prediction"] == 0


def test_a_model_without_probabilities_still_works():
    class LabelsOnly:
        def predict(self, X):
            return np.ones(len(X))

    assert predict_matrix(LabelsOnly(), np.zeros((2, N)), 0.5)[0]["prediction"] == 1


def test_parse_accepts_one_row_or_many():
    assert parse_components({"components": [0.0] * N}, N).shape == (1, N)
    assert parse_components({"instances": [[0.0] * N] * 4}, N).shape == (4, N)
