import json
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def main():
    rng = np.random.default_rng(42)
    n_users, n_items = 1200, 800

    # implicit clicks (sparse-ish)
    clicks = (rng.random((n_users, n_items)) < 0.02).astype(np.float32)

    # item-item similarity
    S = cosine_similarity(clicks.T, clicks.T)
    np.fill_diagonal(S, 0.0)

    # evaluate hit-rate@10 on a synthetic holdout click per user
    holdout = []
    for u in range(n_users):
        items = np.where(clicks[u] == 1)[0]
        if len(items) > 0:
            holdout.append((u, int(items[-1])))
            clicks[u, items[-1]] = 0  # remove for testing

    hits = 0
    K = 10
    for u, true_i in holdout[:5000]:
        user_profile = clicks[u]
        scores = user_profile @ S  # item-item scoring
        topk = np.argpartition(scores, -K)[-K:]
        if true_i in topk:
            hits += 1

    hit_rate = float(hits / max(1, len(holdout[:5000])))
    metrics = {"hit_rate_at_10": hit_rate, "n_users": n_users, "n_items": n_items}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
