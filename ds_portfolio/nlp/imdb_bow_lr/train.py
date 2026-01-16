import json, joblib
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.pkl"
METRICS_PATH = OUT / "metrics.json"

def save(model, metrics):
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def vectorize(seqs, vocab_size=20000):
    X = np.zeros((len(seqs), vocab_size), dtype=np.float32)
    for i, s in enumerate(seqs):
        s = [w for w in s if w < vocab_size]
        X[i, s] = 1.0
    return X

def main():
    (xtr, ytr), (xte, yte) = tf.keras.datasets.imdb.load_data(num_words=20000)
    X = np.vstack([vectorize(xtr), vectorize(xte)])
    y = np.concatenate([ytr, yte])
    Xtr, Xte, ytr2, yte2 = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = LogisticRegression(max_iter=2000)
    model.fit(Xtr, ytr2)
    pred = model.predict(Xte)
    acc = float(accuracy_score(yte2, pred))
    metrics = {"accuracy": acc, "vocab_size": 20000, "n_test": int(len(yte2))}
    save(model, metrics)
    print(metrics)

if __name__ == "__main__":
    main()
