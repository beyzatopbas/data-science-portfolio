import json, joblib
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
    DATASET = "breast_cancer"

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
