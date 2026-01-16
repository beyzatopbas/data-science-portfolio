import json
from pathlib import Path
import numpy as np
from statsmodels.tsa.arima.model import ARIMA

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def mape(y, yhat):
    y, yhat = np.array(y), np.array(yhat)
    return float(np.mean(np.abs((y - yhat) / np.maximum(1e-9, y))) * 100.0)

def main():
    rng = np.random.default_rng(42)
    n = 240
    t = np.arange(n)
    y = 100 + 0.2*t + 10*np.sin(2*np.pi*t/12) + rng.normal(0, 3, size=n)

    n_test = 24
    ytr, yte = y[:-n_test], y[-n_test:]

    model = ARIMA(ytr, order=(2,1,2)).fit()
    fc = model.forecast(steps=n_test)

    metrics = {"mape": mape(yte, fc), "n_test": n_test, "order": [2,1,2]}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
