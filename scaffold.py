# scaffold.py
from __future__ import annotations
from pathlib import Path

ROOT = Path("ds_portfolio")

PROJECTS = [
  # Regression
  ("regression", "cali_housing_rf", "sk_reg"),
  ("regression", "diabetes_ridge", "sk_reg"),
  ("regression", "synthetic_gbr", "sk_reg"),

  # Classification
  ("classification", "breast_cancer_lr", "sk_clf"),
  ("classification", "wine_rf", "sk_clf"),
  ("classification", "digits_svc", "sk_clf"),

  # Clustering
  ("clustering", "iris_kmeans", "sk_cluster"),
  ("clustering", "blobs_dbscan", "sk_cluster"),
  ("clustering", "digits_pca_kmeans", "sk_cluster"),

  # Computer Vision
  ("computer_vision", "mnist_cnn", "keras_cv"),
  ("computer_vision", "fashion_mnist_cnn", "keras_cv"),
  ("computer_vision", "cifar10_cnn", "keras_cv"),

  # NLP
  ("nlp", "imdb_bow_lr", "nlp_imdb_bow"),
  ("nlp", "newsgroups_tfidf_svc", "nlp_newsgroups"),
  ("nlp", "imdb_lstm", "nlp_imdb_lstm"),

  # Recommendation
  ("recommendation", "content_based_tfidf", "recsys_content"),
  ("recommendation", "user_item_svd", "recsys_svd"),
  ("recommendation", "item_item_cf", "recsys_itemitem"),

  # Time Series
  ("time_series", "airpassengers_arima", "ts_air"),
  ("time_series", "flights_arima", "ts_flights"),
  ("time_series", "synthetic_seasonal_forecast", "ts_synth"),

  # Visualization
  ("visualization", "viz_tips_eda", "viz"),
  ("visualization", "viz_titanic_eda", "viz"),
  ("visualization", "viz_flights_eda", "viz"),

  # Deep Learning
  ("deep_learning", "tabular_mlp_breast_cancer", "dl_tabular_clf"),
  ("deep_learning", "mnist_autoencoder", "dl_autoencoder"),
  ("deep_learning", "diabetes_mlp_reg", "dl_tabular_reg"),
]

REQ = """numpy
pandas
scikit-learn
joblib
matplotlib
seaborn
statsmodels
scipy
tensorflow
"""

SK_REG = r'''import json, joblib
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.pkl"
METRICS_PATH = OUT / "metrics.json"

def save(model, metrics: dict):
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def train_and_eval(X, y, model):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "rmse": rmse(yte, pred),
        "mae": float(mean_absolute_error(yte, pred)),
        "n_test": int(len(yte)),
    }
    save(model, metrics)
    print(metrics)

def main():
    # TODO: set DATASET below per project
    DATASET = "__DATASET__"

    if DATASET == "cali_housing":
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        X, y = d.data, d.target
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        train_and_eval(X, y, model)

    elif DATASET == "diabetes":
        from sklearn.datasets import load_diabetes
        d = load_diabetes()
        X, y = d.data, d.target
        model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        train_and_eval(X, y, model)

    elif DATASET == "synthetic":
        from sklearn.datasets import make_regression
        X, y = make_regression(n_samples=6000, n_features=30, noise=15.0, random_state=42)
        model = GradientBoostingRegressor(random_state=42)
        train_and_eval(X, y, model)

    else:
        raise ValueError("Unknown DATASET")

if __name__ == "__main__":
    main()
'''

SK_CLF = r'''import json, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.pkl"
METRICS_PATH = OUT / "metrics.json"

def save(model, metrics: dict):
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def train_and_eval(X, y, model):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "accuracy": float(accuracy_score(yte, pred)),
        "f1_macro": float(f1_score(yte, pred, average="macro")),
        "n_test": int(len(yte)),
    }
    save(model, metrics)
    print(metrics)

def main():
    DATASET = "__DATASET__"

    if DATASET == "breast_cancer":
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer()
        X, y = d.data, d.target
        model = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=2000))])
        train_and_eval(X, y, model)

    elif DATASET == "wine":
        from sklearn.datasets import load_wine
        d = load_wine()
        X, y = d.data, d.target
        model = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)
        train_and_eval(X, y, model)

    elif DATASET == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        X, y = d.data, d.target
        model = Pipeline([("scaler", StandardScaler()), ("svc", LinearSVC())])
        train_and_eval(X, y, model)

    else:
        raise ValueError("Unknown DATASET")

if __name__ == "__main__":
    main()
'''

SK_CLUSTER = r'''import json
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
    DATASET = "__DATASET__"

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
'''

KERAS_CV = r'''import json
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
    DATASET = "__DATASET__"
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
'''

NLP_IMDB_BOW = r'''import json, joblib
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
'''

NLP_NEWSGROUPS = r'''import json, joblib
from pathlib import Path
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.pkl"
METRICS_PATH = OUT / "metrics.json"

def save(model, metrics):
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

def main():
    data = fetch_20newsgroups(subset="all", remove=("headers","footers","quotes"))
    Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=60000, ngram_range=(1,2), stop_words="english")),
        ("clf", LinearSVC())
    ])
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "accuracy": float(accuracy_score(yte, pred)),
        "f1_macro": float(f1_score(yte, pred, average="macro")),
        "n_test": int(len(yte)),
    }
    save(model, metrics)
    print(metrics)

if __name__ == "__main__":
    main()
'''

NLP_IMDB_LSTM = r'''import json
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
'''

RECSYS_CONTENT = r'''import json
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
'''

RECSYS_SVD = r'''import json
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
'''

RECSYS_ITEMITEM = r'''import json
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
'''

TS_AIR = r'''import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def mape(y, yhat):
    y, yhat = np.array(y), np.array(yhat)
    return float(np.mean(np.abs((y - yhat) / np.maximum(1e-9, y))) * 100.0)

def main():
    d = sm.datasets.airpassengers.load_pandas().data
    # columns may vary; try common names
    if "airpassengers" in d.columns:
        y = d["airpassengers"].astype(float)
    else:
        y = d.iloc[:, -1].astype(float)
    y.index = pd.date_range("1949-01-01", periods=len(y), freq="MS")

    n_test = 24
    ytr, yte = y[:-n_test], y[-n_test:]

    model = ARIMA(ytr, order=(2,1,2)).fit()
    fc = model.forecast(steps=n_test)

    metrics = {"mape": mape(yte, fc), "n_test": n_test, "order": [2,1,2]}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
'''

TS_FLIGHTS = r'''import json
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def mape(y, yhat):
    y, yhat = np.array(y), np.array(yhat)
    return float(np.mean(np.abs((y - yhat) / np.maximum(1e-9, y))) * 100.0)

def main():
    df = sns.load_dataset("flights")
    # make a monthly series
    df["date"] = pd.to_datetime(df["year"].astype(str) + "-" + df["month"].astype(str) + "-01")
    y = df.sort_values("date").set_index("date")["passengers"].astype(float)

    n_test = 24
    ytr, yte = y[:-n_test], y[-n_test:]

    model = ARIMA(ytr, order=(2,1,2)).fit()
    fc = model.forecast(steps=n_test)

    metrics = {"mape": mape(yte, fc), "n_test": n_test, "order": [2,1,2]}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
'''

TS_SYNTH = r'''import json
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
'''

VIZ = r'''import json
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "metrics.json"

def savefig(name):
    p = OUT / name
    plt.tight_layout()
    plt.savefig(p, dpi=150)
    plt.close()

def main():
    DATASET = "__DATASET__"
    if DATASET == "tips":
        df = sns.load_dataset("tips")
        sns.histplot(df["total_bill"]); savefig("total_bill_hist.png")
        sns.scatterplot(data=df, x="total_bill", y="tip", hue="time"); savefig("bill_vs_tip.png")
        summary = {"rows": int(len(df)), "cols": list(df.columns)}
    elif DATASET == "titanic":
        df = sns.load_dataset("titanic")
        sns.countplot(data=df, x="survived"); savefig("survived_count.png")
        sns.boxplot(data=df, x="class", y="age"); savefig("age_by_class.png")
        summary = {"rows": int(len(df)), "cols": list(df.columns), "missing_age": int(df["age"].isna().sum())}
    elif DATASET == "flights":
        df = sns.load_dataset("flights")
        sns.lineplot(data=df, x="year", y="passengers"); savefig("passengers_by_year.png")
        pivot = df.pivot(index="month", columns="year", values="passengers")
        sns.heatmap(pivot); savefig("heatmap_month_year.png")
        summary = {"rows": int(len(df)), "cols": list(df.columns)}
    else:
        raise ValueError("Unknown DATASET")

    METRICS_PATH.write_text(json.dumps(summary, indent=2))
    print(summary)

if __name__ == "__main__":
    main()
'''

DL_TAB_CLF = r'''import json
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
'''

DL_AUTOENC = r'''import json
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
'''

DL_TAB_REG = r'''import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

OUT = Path(__file__).resolve().parent
MODEL_PATH = OUT / "model.h5"
METRICS_PATH = OUT / "metrics.json"

def main():
    d = load_diabetes()
    X, y = d.data, d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xtr.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(Xtr, ytr, epochs=20, batch_size=64, validation_split=0.1, verbose=0)
    pred = model.predict(Xte, verbose=0).squeeze()

    rmse = float(np.sqrt(mean_squared_error(yte, pred)))
    mae = float(mean_absolute_error(yte, pred))

    model.save(MODEL_PATH)
    metrics = {"rmse": rmse, "mae": mae}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
'''

TEMPLATES = {
  "sk_reg": SK_REG,
  "sk_clf": SK_CLF,
  "sk_cluster": SK_CLUSTER,
  "keras_cv": KERAS_CV,
  "nlp_imdb_bow": NLP_IMDB_BOW,
  "nlp_newsgroups": NLP_NEWSGROUPS,
  "nlp_imdb_lstm": NLP_IMDB_LSTM,
  "recsys_content": RECSYS_CONTENT,
  "recsys_svd": RECSYS_SVD,
  "recsys_itemitem": RECSYS_ITEMITEM,
  "ts_air": TS_AIR,
  "ts_flights": TS_FLIGHTS,
  "ts_synth": TS_SYNTH,
  "viz": VIZ,
  "dl_tabular_clf": DL_TAB_CLF,
  "dl_autoencoder": DL_AUTOENC,
  "dl_tabular_reg": DL_TAB_REG,
}

DATASET_REPLACEMENTS = {
  # regression
  "cali_housing_rf": ("sk_reg", "cali_housing"),
  "diabetes_ridge": ("sk_reg", "diabetes"),
  "synthetic_gbr": ("sk_reg", "synthetic"),
  # classification
  "breast_cancer_lr": ("sk_clf", "breast_cancer"),
  "wine_rf": ("sk_clf", "wine"),
  "digits_svc": ("sk_clf", "digits"),
  # clustering
  "iris_kmeans": ("sk_cluster", "iris_kmeans"),
  "blobs_dbscan": ("sk_cluster", "blobs_dbscan"),
  "digits_pca_kmeans": ("sk_cluster", "digits_pca_kmeans"),
  # cv
  "mnist_cnn": ("keras_cv", "mnist"),
  "fashion_mnist_cnn": ("keras_cv", "fashion_mnist"),
  "cifar10_cnn": ("keras_cv", "cifar10"),
  # nlp
  "imdb_bow_lr": ("nlp_imdb_bow", None),
  "newsgroups_tfidf_svc": ("nlp_newsgroups", None),
  "imdb_lstm": ("nlp_imdb_lstm", None),
  # recsys
  "content_based_tfidf": ("recsys_content", None),
  "user_item_svd": ("recsys_svd", None),
  "item_item_cf": ("recsys_itemitem", None),
  # ts
  "airpassengers_arima": ("ts_air", None),
  "flights_arima": ("ts_flights", None),
  "synthetic_seasonal_forecast": ("ts_synth", None),
  # viz
  "viz_tips_eda": ("viz", "tips"),
  "viz_titanic_eda": ("viz", "titanic"),
  "viz_flights_eda": ("viz", "flights"),
  # dl
  "tabular_mlp_breast_cancer": ("dl_tabular_clf", None),
  "mnist_autoencoder": ("dl_autoencoder", None),
  "diabetes_mlp_reg": ("dl_tabular_reg", None),
}

def write_project(cat: str, name: str, kind: str):
    d = ROOT / cat / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "README.md").write_text(f"# {cat}/{name}\n\nRun:\n```bash\npython train.py\n```\n")
    template_key, dataset = DATASET_REPLACEMENTS[name]
    content = TEMPLATES[template_key]
    if dataset is not None:
        content = content.replace("__DATASET__", dataset)
    (d / "train.py").write_text(content)

def main():
    ROOT.mkdir(exist_ok=True)
    (ROOT / "requirements.txt").write_text(REQ)
    for cat, name, kind in PROJECTS:
        write_project(cat, name, kind)
    print(f"Created {len(PROJECTS)} projects under {ROOT}/")
    print("Next:")
    print("  1) python -m venv .venv && source .venv/bin/activate  (or Windows equivalent)")
    print("  2) pip install -r ds_portfolio/requirements.txt")
    print("  3) cd ds_portfolio/<category>/<project> && python train.py")

if __name__ == "__main__":
    main()
