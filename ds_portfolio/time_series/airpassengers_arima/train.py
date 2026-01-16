import json
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def mape(y, yhat):
    y, yhat = np.array(y), np.array(yhat)
    return float(np.mean(np.abs((y - yhat) / np.maximum(1e-9, y))) * 100.0)

def main():
    df = sns.load_dataset("flights")
    df["date"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"].astype(str) + "-01")
    y = df.sort_values("date").set_index("date")["passengers"].astype(float)

    n_test = 24
    ytr, yte = y[:-n_test], y[-n_test:]

    model = ARIMA(ytr, order=(2, 1, 2)).fit()
    fc = model.forecast(steps=n_test)

    metrics = {
        "mape": mape(yte, fc),
        "n_test": n_test,
        "order": [2, 1, 2],
        "note": "AirPassengers dataset missing in this statsmodels version; used seaborn flights instead."
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
