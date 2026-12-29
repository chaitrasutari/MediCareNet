"""Gradio demo of the MediCareNet prediction API.

The model served here is trained on synthetic data, not on hospital records:
the real one is tracked by DVC and is not committed. The demo exists to show
the service and its input contract, and it says so on screen rather than
implying clinical accuracy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))  # make_demo_model lives beside this file

from src.api.app import parse_components, predict_matrix  # noqa: E402

N_COMPONENTS = 50
REAL_MODEL = HERE.parent / "src" / "models" / "XGBoost_model.pkl"
DEMO_MODEL = HERE / "demo_model.pkl"

def load_model():
    """The real model if it is there, otherwise a freshly built demo one.

    demo_model.pkl is not committed, because .gitignore excludes *.pkl and a
    pickle built by another library version may not load anyway. Training it
    here takes a second or two and always matches the installed xgboost.
    """
    if REAL_MODEL.exists():
        return joblib.load(REAL_MODEL), True
    if DEMO_MODEL.exists():
        try:
            return joblib.load(DEMO_MODEL), False
        except Exception as exc:                      # version skew, bad file
            print(f"Could not load {DEMO_MODEL}: {exc}. Rebuilding it.")
    from make_demo_model import main as build

    writable = DEMO_MODEL if os.access(HERE, os.W_OK) else Path("/tmp/demo_model.pkl")
    return joblib.load(build(out=writable)), False


model, USING_REAL = load_model()

PROVENANCE = (
    "**Serving the real DVC-tracked model.**" if USING_REAL else
    "**Serving a demo model trained on synthetic data.** The real model is "
    "tracked by DVC and is not committed, so every number below describes an "
    "invented relationship, not hospital readmission risk."
)


def random_patient(seed_text: str) -> str:
    """A reproducible random component vector, so the demo has input to play with."""
    seed = abs(hash(seed_text)) % (2**32) if seed_text else None
    rng = np.random.default_rng(seed)
    return ", ".join(str(v) for v in rng.normal(size=N_COMPONENTS).round(3))


def predict(vector_text: str, threshold: float):
    """Parse a component vector and run it through the same code as the API."""
    try:
        values = [float(v) for v in vector_text.replace("\n", ",").split(",")
                  if v.strip()]
    except ValueError:
        return {}, "Every value must be a number, separated by commas."
    try:
        matrix = parse_components({"components": values}, N_COMPONENTS)
    except ValueError as exc:
        return {}, f"{exc}"

    result = predict_matrix(model, matrix, threshold)[0]
    probability = result["readmission_probability"]
    verdict = (f"**{result['risk'].upper()} risk** — predicted probability "
               f"{probability:.1%}, threshold {threshold:.2f}, so the API returns "
               f"`prediction: {result['prediction']}`.")
    return {"Readmitted within 30 days": probability,
            "Not readmitted": 1 - probability}, verdict


NOTES = f"""
### What this is

{PROVENANCE}

### Why the input looks like this

The pipeline one-hot encodes the clinical columns and then reduces them with
TruncatedSVD to 50 components, so the deployed model takes those 50 numbers
rather than age, medications and diagnoses. That is a real consequence of the
design: the API cannot be fed raw clinical values, which is a trade-off worth
knowing about before choosing dimensionality reduction in a model that
clinicians need to interpret.

### The threshold matters more than the model here

Readmission data is heavily imbalanced, so moving the threshold changes who gets
flagged far more than small changes in the model do. In a hospital, that choice
is about how many follow-up calls the team can afford to make, not about
statistics.

### Pipeline

`cleaned EHR → features → one-hot → TruncatedSVD(50) → XGBoost → Flask API`,
with MLflow tracking the experiments and DVC versioning the data and models.
"""

with gr.Blocks(title="MediCareNet") as demo:
    gr.Markdown("# MediCareNet\nPredicts 30-day hospital readmission from an "
                "EHR feature vector.")
    gr.Markdown(PROVENANCE)

    with gr.Row():
        with gr.Column(scale=3):
            vector = gr.Textbox(label=f"{N_COMPONENTS} SVD components, comma separated",
                                lines=6, value=random_patient("example"))
            with gr.Row():
                shuffle = gr.Button("Generate another vector")
                run = gr.Button("Predict", variant="primary")
            threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05,
                                  label="Decision threshold",
                                  info="Lower flags more patients for follow-up")
        with gr.Column(scale=2):
            scores = gr.Label(label="Predicted probability", num_top_classes=2)
            verdict = gr.Markdown()

    gr.Markdown(NOTES)

    run.click(predict, [vector, threshold], [scores, verdict])
    shuffle.click(lambda: random_patient(""), None, vector)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
