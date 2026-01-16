import json
from pathlib import Path
import tensorflow as tf

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.h5"
METRICS_PATH = OUT / "metrics.json"

def main():
    (xtr, _), (xte, _) = tf.keras.datasets.mnist.load_data()
    xtr = (xtr/255.0).reshape(-1, 784)
    xte = (xte/255.0).reshape(-1, 784)

    inp = tf.keras.layers.Input(shape=(784,))
    enc = tf.keras.layers.Dense(128, activation="relu")(inp)
    enc = tf.keras.layers.Dense(32, activation="relu")(enc)
    dec = tf.keras.layers.Dense(128, activation="relu")(enc)
    out = tf.keras.layers.Dense(784, activation="sigmoid")(dec)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    model.fit(xtr, xtr, epochs=5, batch_size=256, validation_split=0.1, verbose=0)
    loss = model.evaluate(xte, xte, verbose=0)

    model.save(MODEL_PATH)
    metrics = {"test_reconstruction_mse": float(loss)}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
