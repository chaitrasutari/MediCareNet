# MediCareNet

Predicts 30-day hospital readmission from EHR data, served as a Flask API and
containerized. Experiments are tracked with MLflow, and data and models are
versioned with DVC.

```
cleaned EHR ──> features ──> one-hot ──> TruncatedSVD (50) ──> XGBoost ──> API
                   │                          │                  │
                 DVC                        DVC               MLflow
```

## What is here

| Part | Where |
|---|---|
| Preprocessing and features | `src/models/preprocess.py` |
| Training, tuning, MLflow logging | `src/models/train.py` |
| Flask API | `src/api/app.py`, entry point `app.py` |
| Pipeline stages | `dvc.yaml` |
| Notebooks: validation, EDA, features, training | `notebooks/` |
| Tests | `tests/test_api.py` |

## Demo

![A prediction at the default threshold, the same patient cleared at 0.90, then a new patient](demo/demo.gif)

*The served model is trained on synthetic data, as the banner in the recording says.*

`demo/streamlit_app.py` serves predictions and lets you move the decision
threshold. It deploys to Streamlit Community Cloud for free. **It serves a
model trained on synthetic data**, built by `demo/make_demo_model.py` at
startup, because the real model is tracked by DVC and not committed; the app
says so on screen. If `src/models/XGBoost_model.pkl` is present it loads that
instead.

## Run the API

The model is tracked by DVC, not committed, so fetch or train it first:

```bash
pip install -r requirements.txt
dvc pull                      # or: python src/models/train.py --input ... --model_out ...
python app.py                 # http://localhost:5000
```

Or `docker compose up --build`.

The model takes 50 TruncatedSVD components, not raw clinical columns, so the
API expects that vector. One record:

```bash
curl -X POST http://localhost:5000/predict \
  -H 'Content-Type: application/json' -d @tests/sample_input.json
```

```json
{"readmission_probability": 0.2137, "prediction": 0, "risk": "low"}
```

A batch, with `{"instances": [[...], [...]]}`, returns
`{"count": 2, "predictions": [...]}`. Three input shapes are accepted: a bare
list, `{"components": [...]}`, and the numbered `{"component_0": ...}` form.

`GET /health` reports whether a model is loaded, and returns 503 when there is
none, so a container without `dvc pull` fails visibly rather than at the first
prediction.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `src/models/XGBoost_model.pkl` | Where the model is read from |
| `N_COMPONENTS` | `50` | Values expected per record |
| `DECISION_THRESHOLD` | `0.5` | Probability above which a record is high risk |
| `MAX_BATCH` | `1000` | Largest batch per request |

## Data

The dataset is *Diabetes 130-US hospitals, 1999–2008* from the UCI repository.
It is not redistributed here. Put `cleaned_data.csv` under `data/processed/`
and run `dvc repro` to rebuild the features and the model.

## Model performance

**Not reproduced in this repository.** The numbers in `docs/model_report.md`
come from MLflow runs on a local machine, and CI cannot verify them because the
dataset is not committed. To see them for yourself:

```bash
dvc repro && mlflow ui     # http://localhost:5000
```

Treat any figure quoted elsewhere as unverified until it is regenerated from
that run. Readmission data is heavily imbalanced, so accuracy is a poor measure
here; F1 and ROC-AUC on a held-out split are the ones to report.

## Test

```bash
pytest
```

19 tests. They train a small XGBoost model on synthetic data and check the
service: single and batch prediction, all three input shapes, the threshold, a
model without `predict_proba`, and the errors for wrong lengths, non-numeric
values, NaN, oversized batches, a non-JSON body and a missing model file. They
check the API's behaviour, not the model's accuracy.

## Notes and limits

- The DVC remote in `.dvc/config` is a local Windows path, so `dvc pull` works
  only on the machine that created it. A shared remote such as S3 would make it
  work anywhere.
- The deploy workflow builds the image and smoke-tests it. Pushing to EC2 is
  still manual, as described in `docs/deployment_guide.md`.
- The API has no authentication and no audit log, so it is not fit for real
  patient data as it stands.
- A readmission model predicts a statistical pattern, not a clinical judgment.
