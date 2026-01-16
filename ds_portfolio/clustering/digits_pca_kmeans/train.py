import json
from pathlib import Path
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def save(metrics: dict):
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def main():
    DATASET = "digits_pca_kmeans"

    if DATASET == "iris_kmeans":
        from sklearn.datasets import load_iris
        d = load_iris()
        X = StandardScaler().fit_transform(d.data)
        labels = KMeans(n_clusters=3, random_state=42, n_init="auto").fit_predict(X)
        sil = float(silhouette_score(X, labels))
        metrics = {"silhouette": sil, "n": int(X.shape[0])}
        save(metrics); print(metrics)

    elif DATASET == "blobs_dbscan":
        from sklearn.datasets import make_blobs
        X, _ = make_blobs(n_samples=2500, centers=6, cluster_std=1.2, random_state=42)
        X = StandardScaler().fit_transform(X)
        labels = DBSCAN(eps=0.35, min_samples=10).fit_predict(X)
        core_mask = labels != -1
        if core_mask.sum() > 10 and len(set(labels[core_mask])) > 1:
            sil = float(silhouette_score(X[core_mask], labels[core_mask]))
        else:
            sil = float("nan")
        metrics = {"silhouette_core": sil, "noise_points": int((labels == -1).sum()), "n": int(X.shape[0])}
        save(metrics); print(metrics)

    elif DATASET == "digits_pca_kmeans":
        from sklearn.datasets import load_digits
        d = load_digits()
        X = StandardScaler().fit_transform(d.data)
        Xp = PCA(n_components=20, random_state=42).fit_transform(X)
        labels = KMeans(n_clusters=10, random_state=42, n_init="auto").fit_predict(Xp)
        sil = float(silhouette_score(Xp, labels))
        metrics = {"silhouette": sil, "n": int(X.shape[0]), "pca_components": 20}
        save(metrics); print(metrics)

    else:
        raise ValueError("Unknown DATASET")

if __name__ == "__main__":
    main()
