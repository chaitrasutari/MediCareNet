"""Streamlit demo of the MediCareNet readmission API.

The model served here is trained on synthetic data: the real one is tracked by
DVC and is not committed. The demo shows the service, its input contract and
the threshold trade-off, and says so on screen rather than implying clinical
accuracy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from src.api.app import parse_components, predict_matrix  # noqa: E402

N_COMPONENTS = 50
REAL_MODEL = HERE.parent / "src" / "models" / "XGBoost_model.pkl"
DEMO_MODEL = HERE / "demo_model.pkl"

st.set_page_config(page_title="MediCareNet", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Preparing the model…")
def load_model():
    """The real model if present, otherwise one trained on synthetic data."""
    if REAL_MODEL.exists():
        return joblib.load(REAL_MODEL), True
    if DEMO_MODEL.exists():
        try:
            return joblib.load(DEMO_MODEL), False
        except Exception:
            pass
    from make_demo_model import main as build

    target = DEMO_MODEL if os.access(HERE, os.W_OK) else Path("/tmp/demo_model.pkl")
    return joblib.load(build(out=target)), False


model, using_real = load_model()

st.title("MediCareNet")
st.caption("Predicts 30-day hospital readmission from an EHR feature vector.")

if using_real:
    st.info("Serving the real DVC-tracked model.")
else:
    st.warning("**Serving a model trained on synthetic data.** The real model is "
               "tracked by DVC and is not committed, so every number below "
               "describes an invented relationship, not readmission risk.")


def random_patient(seed: int) -> list[float]:
    return list(np.random.default_rng(seed).normal(size=N_COMPONENTS).round(3))


if "seed" not in st.session_state:
    st.session_state.seed = 7

left, right = st.columns([3, 2], gap="large")

with left:
    if st.button("Generate another patient"):
        st.session_state.seed += 1
    values = random_patient(st.session_state.seed)
    st.text_area(f"{N_COMPONENTS} SVD components", value=", ".join(map(str, values)),
                 height=140, disabled=True,
                 help="The model takes reduced components, not raw clinical columns")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05,
                          help="Lower flags more patients for follow-up")

with right:
    matrix = parse_components({"components": values}, N_COMPONENTS)
    result = predict_matrix(model, matrix, threshold)[0]
    probability = result["readmission_probability"]

    st.metric("Predicted probability of readmission", f"{probability:.1%}")
    st.progress(min(probability, 1.0))
    if result["prediction"]:
        st.error(f"**HIGH risk** — above the {threshold:.2f} threshold, so the "
                 f"API returns `prediction: 1`.")
    else:
        st.success(f"**LOW risk** — below the {threshold:.2f} threshold, so the "
                   f"API returns `prediction: 0`.")

    # Where the threshold would flip this patient.
    sweep = pd.DataFrame({
        "Threshold": [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)],
    })
    sweep["Flagged"] = (probability >= sweep["Threshold"]).map({True: "yes", False: "no"})
    with st.expander("What the threshold does to this patient"):
        st.dataframe(sweep, hide_index=True, height=240, width="stretch")

st.divider()
st.markdown("""
### Why the input looks like this

The pipeline one-hot encodes the clinical columns and reduces them with
TruncatedSVD to 50 components, so the deployed model takes those 50 numbers
rather than age, medications and diagnoses. That is a real consequence of the
design: the API cannot be fed raw clinical values, which is worth knowing
before choosing dimensionality reduction for a model clinicians need to read.

### The threshold matters more than the model here

Readmission data is heavily imbalanced, so moving the threshold changes who
gets flagged far more than small changes in the model do. In a hospital that
choice is about how many follow-up calls the team can afford, not statistics.

`cleaned EHR → features → one-hot → TruncatedSVD(50) → XGBoost → Flask API`,
with MLflow tracking the experiments and DVC versioning data and models.
""")
