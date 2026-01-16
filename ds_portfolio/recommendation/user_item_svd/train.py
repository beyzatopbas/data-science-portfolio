import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def main():
    rng = np.random.default_rng(42)
    n_users, n_items = 800, 500
    k = 20

    # low-rank ground truth + noise
    U = rng.normal(size=(n_users, k))
    V = rng.normal(size=(n_items, k))
    R = U @ V.T + 0.3 * rng.normal(size=(n_users, n_items))

    # holdout mask
    mask = rng.random(size=R.shape) < 0.05
    R_train = R.copy()
    R_train[mask] = 0.0

    # SVD on train matrix
    Uhat, s, VhatT = np.linalg.svd(R_train, full_matrices=False)
    kk = 30
    R_pred = (Uhat[:, :kk] * s[:kk]) @ VhatT[:kk, :]

    rmse = float(np.sqrt(np.mean((R_pred[mask] - R[mask]) ** 2)))
    metrics = {"rmse_holdout": rmse, "n_users": n_users, "n_items": n_items, "k_used": kk}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
