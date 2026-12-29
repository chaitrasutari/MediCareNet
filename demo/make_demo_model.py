"""Train the demo model used by the Space.

This is NOT the model described in the project. It is trained on synthetic data
with a known, invented relationship, purely so the demo has something to serve.
Any number it produces says nothing about real readmission risk. The real model
is tracked by DVC and trained on the UCI diabetes dataset.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from xgboost import XGBClassifier

N_COMPONENTS = 50
OUT = Path(__file__).resolve().parent / "demo_model.pkl"


def main(seed: int = 7, out: Path | None = None) -> Path:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(4000, N_COMPONENTS))
    # An invented rule: the first few components drive risk, plus noise.
    logit = 1.4 * X[:, 0] + 0.9 * X[:, 1] - 0.7 * X[:, 2] + 0.3 * rng.normal(size=4000)
    probability = 1 / (1 + np.exp(-logit))
    y = (rng.random(4000) < probability).astype(int)

    model = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.1,
                          subsample=0.9, eval_metric="logloss", verbosity=0)
    model.fit(X[:3000], y[:3000])

    from sklearn.metrics import f1_score, roc_auc_score

    held_out = model.predict_proba(X[3000:])[:, 1]
    print(f"On synthetic held-out data: ROC-AUC {roc_auc_score(y[3000:], held_out):.3f}, "
          f"F1 {f1_score(y[3000:], (held_out >= 0.5).astype(int)):.3f}")
    print("These numbers describe invented data, not hospital readmissions.")
    out = Path(out or OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    main()
