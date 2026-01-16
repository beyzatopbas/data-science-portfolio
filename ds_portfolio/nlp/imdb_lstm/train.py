import json
from pathlib import Path
import tensorflow as tf

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.h5"
METRICS_PATH = OUT / "metrics.json"

def save(metrics, model):
    model.save(MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def main():
    vocab = 20000
    maxlen = 200
    epochs = 2

    (xtr, ytr), (xte, yte) = tf.keras.datasets.imdb.load_data(num_words=vocab)
    xtr = tf.keras.preprocessing.sequence.pad_sequences(xtr, maxlen=maxlen)
    xte = tf.keras.preprocessing.sequence.pad_sequences(xte, maxlen=maxlen)

    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(vocab, 64, input_length=maxlen),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(xtr, ytr, epochs=epochs, batch_size=128, validation_split=0.1, verbose=1)
    loss, acc = model.evaluate(xte, yte, verbose=0)
    metrics = {"test_loss": float(loss), "test_accuracy": float(acc), "epochs": epochs, "maxlen": maxlen}
    save(metrics, model)
    print(metrics)

if __name__ == "__main__":
    main()
