import json, joblib
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.pkl"
METRICS_PATH = OUT / "metrics.json"

def save(model, metrics: dict):
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def train_and_eval(X, y, model):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "rmse": rmse(yte, pred),
        "mae": float(mean_absolute_error(yte, pred)),
        "n_test": int(len(yte)),
    }
    save(model, metrics)
    print(metrics)

def main():
    # TODO: set DATASET below per project
    DATASET = "cali_housing"

    if DATASET == "cali_housing":
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        X, y = d.data, d.target
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        train_and_eval(X, y, model)

    elif DATASET == "diabetes":
        from sklearn.datasets import load_diabetes
        d = load_diabetes()
        X, y = d.data, d.target
        model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        train_and_eval(X, y, model)

    elif DATASET == "synthetic":
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=6000, n_features=30, noise=15.0, random_state=42)
        model = GradientBoostingRegressor(random_state=42)
        train_and_eval(X, y, model)

    else:
        raise ValueError("Unknown DATASET")

if __name__ == "__main__":
    main()
