import json, joblib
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
