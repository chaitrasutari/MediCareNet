"""Flask API for readmission predictions.

The trained model is not in git, it is tracked by DVC, so the API reports a
clear error instead of crashing when the file is missing.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request

log = logging.getLogger(__name__)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "src/models/XGBoost_model.pkl"))
# The model is trained on TruncatedSVD components, not on raw columns.
N_COMPONENTS = int(os.getenv("N_COMPONENTS", 50))
THRESHOLD = float(os.getenv("DECISION_THRESHOLD", 0.5))
MAX_BATCH = int(os.getenv("MAX_BATCH", 1000))


def load_model(path: Path = MODEL_PATH):
    """Load the model, or raise with the command that fetches it."""
    if not path.exists():
        raise FileNotFoundError(
            f"No model at {path}. It is tracked by DVC: run `dvc pull`, or train "
            f"one with `python src/models/train.py`."
        )
    return joblib.load(path)


def parse_components(payload, n_components: int) -> np.ndarray:
    """Read one or many SVD vectors from a request body.

    Accepts `{"components": [...]}`, `{"instances": [[...], [...]]}`, or a bare
    list. Raises ValueError with a readable message on anything else.
    """
    if isinstance(payload, dict):
        raw = payload.get("instances", payload.get("components"))
        if raw is None and any(key.startswith("component_") for key in payload):
            # The {"component_0": ..., "component_1": ...} form used by
            # tests/sample_input.json and docs/api_spec.md.
            try:
                indexed = sorted(((int(k.split("_", 1)[1]), v)
                                  for k, v in payload.items()
                                  if k.startswith("component_")))
            except ValueError as exc:
                raise ValueError("Component keys must be numbered, as in "
                                 "component_0.") from exc
            if [i for i, _ in indexed] != list(range(len(indexed))):
                raise ValueError("Component numbers must run from 0 with no gaps.")
            raw = [value for _, value in indexed]
        if raw is None:
            raise ValueError("Send 'components' for one record or 'instances' for many.")
    else:
        raw = payload
    if raw and not isinstance(raw[0], (list, tuple)):
        raw = [raw]
    if not raw:
        raise ValueError("No records were sent.")
    if len(raw) > MAX_BATCH:
        raise ValueError(f"At most {MAX_BATCH} records per request.")
    try:
        matrix = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Every value must be a number: {exc}") from exc
    if matrix.ndim != 2 or matrix.shape[1] != n_components:
        raise ValueError(f"Each record needs exactly {n_components} values, "
                         f"got shape {list(matrix.shape)}.")
    if not np.isfinite(matrix).all():
        raise ValueError("Values must be finite: no NaN and no infinity.")
    return matrix


def predict_matrix(model, matrix: np.ndarray, threshold: float) -> list[dict]:
    """Probabilities when the model has them, labels otherwise."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(matrix)[:, 1]
    else:
        probabilities = model.predict(matrix).astype(float)
    return [
        {
            "readmission_probability": round(float(p), 4),
            "prediction": int(p >= threshold),
            "risk": "high" if p >= threshold else "low",
        }
        for p in probabilities
    ]


def create_app(model=None, model_path: Path = MODEL_PATH,
               n_components: int = N_COMPONENTS) -> Flask:
    """Build the app. `model` is injectable, which is how the tests run."""
    app = Flask(__name__)
    app.config.update(MODEL=model, MODEL_PATH=model_path,
                      N_COMPONENTS=n_components, THRESHOLD=THRESHOLD)

    def model_or_load():
        if app.config["MODEL"] is None:
            app.config["MODEL"] = load_model(app.config["MODEL_PATH"])
        return app.config["MODEL"]

    @app.get("/health")
    def health():
        ready = app.config["MODEL"] is not None or app.config["MODEL_PATH"].exists()
        return jsonify({"status": "ok" if ready else "no model",
                        "model_path": str(app.config["MODEL_PATH"]),
                        "n_components": app.config["N_COMPONENTS"],
                        "threshold": app.config["THRESHOLD"]}), 200 if ready else 503

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Send a JSON body."}), 400
        try:
            matrix = parse_components(payload, app.config["N_COMPONENTS"])
            model = model_or_load()
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        try:
            results = predict_matrix(model, matrix, app.config["THRESHOLD"])
        except Exception as exc:  # a shape the model itself rejects
            log.exception("Prediction failed")
            return jsonify({"error": f"The model rejected the input: {exc}"}), 400
        if len(results) == 1:
            return jsonify(results[0])
        return jsonify({"count": len(results), "predictions": results})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
