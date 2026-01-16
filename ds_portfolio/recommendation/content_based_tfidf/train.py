import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def main():
    # synthetic items
    rng = np.random.default_rng(42)
    genres = ["action","drama","comedy","sci-fi","romance","thriller","fantasy","crime"]
    items = []
    for i in range(500):
        g = rng.choice(genres, size=3, replace=False)
        desc = " ".join(list(g) + ["movie"]*5)
        items.append(desc)

    vec = TfidfVectorizer()
    X = vec.fit_transform(items)
    S = cosine_similarity(X, X)
    np.fill_diagonal(S, 0.0)

    # metric: average top-10 similarity
    top10 = np.sort(S, axis=1)[:, -10:]
    metrics = {"avg_top10_similarity": float(top10.mean()), "n_items": 500}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
