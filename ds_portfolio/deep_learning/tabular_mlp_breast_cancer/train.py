import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.h5"
METRICS_PATH = OUT / "metrics.json"

def main():
    d = load_breast_cancer()
    X, y = d.data, d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xtr.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(Xtr, ytr, epochs=10, batch_size=64, validation_split=0.1, verbose=0)
    loss, acc = model.evaluate(Xte, yte, verbose=0)

    model.save(MODEL_PATH)
    metrics = {"test_loss": float(loss), "test_accuracy": float(acc)}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
