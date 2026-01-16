import json
from pathlib import Path
import tensorflow as tf

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.h5"
METRICS_PATH = OUT / "metrics.json"

def save(metrics: dict, model):
    model.save(MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def build_cnn(input_shape, n_classes):
    return tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, 3, activation="relu", input_shape=input_shape),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])

def main():
    DATASET = "fashion_mnist"
    epochs = 2

    if DATASET == "mnist":
        (xtr, ytr), (xte, yte) = tf.keras.datasets.mnist.load_data()
        xtr = (xtr/255.0)[..., None]; xte = (xte/255.0)[..., None]
        model = build_cnn((28,28,1), 10)

    elif DATASET == "fashion_mnist":
        (xtr, ytr), (xte, yte) = tf.keras.datasets.fashion_mnist.load_data()
        xtr = (xtr/255.0)[..., None]; xte = (xte/255.0)[..., None]
        model = build_cnn((28,28,1), 10)

    elif DATASET == "cifar10":
        (xtr, ytr), (xte, yte) = tf.keras.datasets.cifar10.load_data()
        ytr = ytr.squeeze(); yte = yte.squeeze()
        xtr = xtr/255.0; xte = xte/255.0
        model = build_cnn((32,32,3), 10)

    else:
        raise ValueError("Unknown DATASET")

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(xtr, ytr, epochs=epochs, batch_size=128, validation_split=0.1, verbose=1)
    loss, acc = model.evaluate(xte, yte, verbose=0)
    metrics = {"test_loss": float(loss), "test_accuracy": float(acc), "epochs": epochs}
    save(metrics, model)
    print(metrics)

if __name__ == "__main__":
    main()
