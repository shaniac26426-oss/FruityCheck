"""Training dan evaluasi KNN FruityCheck (satu model per jenis buah)."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATASETS = {"Apel": "apple_quality.csv",
            "Pisang": "banana_quality.csv",
            "Jeruk": "orange_quality.csv"}
ORANGE_GOOD_MIN = 4  # skor jeruk 1-5; >= 4 dianggap Good (tulis alasannya di laporan)


def load(fruit, path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    target = next(c for c in df.columns if c.lower().startswith("quality"))
    df = df.drop(columns=[c for c in df.columns if c.lower() in ("a_id", "id")])

    if fruit == "Jeruk":
        score = pd.to_numeric(df[target], errors="coerce")
        y = pd.Series(np.where(score >= ORANGE_GOOD_MIN, "Good", "Bad"), index=df.index)
        y[score.isna()] = np.nan
    else:
        y = df[target].astype("string").str.strip().str.capitalize()
    X = df.drop(columns=[target])

    for c in X.columns:  # kolom yang mayoritas angka dipaksa numerik
        num = pd.to_numeric(X[c], errors="coerce")
        if num.notna().mean() > 0.9:
            X[c] = num

    keep = y.isin(["Good", "Bad"]) & X.notna().any(axis=1)
    data = X[keep].assign(_y=y[keep].astype(str)).drop_duplicates()
    return data.drop(columns="_y"), data["_y"]


def build_pipeline(X):
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    return Pipeline([("pre", pre), ("knn", KNeighborsClassifier(metric="euclidean"))])


def manual_knn(model, X_train, y_train, row, k):
    """Hitung KNN dengan rumus Euclidean, untuk validasi terhadap scikit-learn."""
    A = model["pre"].transform(X_train)
    b = model["pre"].transform(row)[0]
    d = np.sqrt(((A - b) ** 2).sum(axis=1))
    idx = np.argsort(d)[:k]
    tetangga = pd.DataFrame({"jarak": d[idx], "label": y_train.iloc[idx].values})
    return tetangga, tetangga["label"].mode()[0]


def main():
    out = ROOT / "model"
    out.mkdir(exist_ok=True)
    bundle = {}

    for fruit, filename in DATASETS.items():
        path = ROOT / "dataset" / filename
        if not path.exists():
            print(f"[lewati] {filename} belum ada di folder dataset/")
            continue

        X, y = load(fruit, path)
        print(f"\n===== {fruit}: {len(X)} sampel =====")
        print(y.value_counts().to_string())

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        ks = list(range(1, 32, 2))
        search = GridSearchCV(build_pipeline(X), {"knn__n_neighbors": ks},
                              cv=cv, scoring="f1_macro")
        search.fit(X_train, y_train)  # data uji tidak dipakai untuk memilih K
        model, k = search.best_estimator_, search.best_params_["knn__n_neighbors"]

        pred = model.predict(X_test)
        base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test)
        metrics = {
            "K terbaik": k,
            "F1 macro (cross-validation)": float(search.best_score_),
            "Accuracy (data uji)": float(accuracy_score(y_test, pred)),
            "F1 macro (data uji)": float(f1_score(y_test, pred, average="macro")),
            "Accuracy baseline": float(accuracy_score(y_test, base)),
        }
        for name, value in metrics.items():
            print(f"{name}: {value if name == 'K terbaik' else round(value, 4)}")
        print(classification_report(y_test, pred, zero_division=0))

        tetangga, hasil = manual_knn(model, X_train, y_train, X_test.iloc[[0]], k)
        print("Validasi manual (1 data uji):")
        print(tetangga.to_string(index=False))
        print(f"manual = {hasil}, scikit-learn = {pred[0]}, asli = {y_test.iloc[0]}")

        labels = ["Bad", "Good"]
        plt.figure(figsize=(4, 3))
        sns.heatmap(confusion_matrix(y_test, pred, labels=labels), annot=True, fmt="d",
                    cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Prediksi"); plt.ylabel("Asli"); plt.title(f"Confusion Matrix {fruit}")
        plt.tight_layout(); plt.savefig(out / f"cm_{fruit.lower()}.png", dpi=150); plt.close()

        plt.figure(figsize=(6, 3))
        plt.plot(ks, search.cv_results_["mean_test_score"], marker="o")
        plt.xlabel("K"); plt.ylabel("F1 macro (CV)"); plt.title(f"Pemilihan K - {fruit}")
        plt.tight_layout(); plt.savefig(out / f"k_{fruit.lower()}.png", dpi=150); plt.close()

        features = {}
        for c in X_train.columns:
            if pd.api.types.is_numeric_dtype(X_train[c]):
                s = X_train[c]
                features[c] = ("num", float(s.min()), float(s.max()), float(s.median()))
            else:
                features[c] = ("cat", sorted(X_train[c].dropna().astype(str).unique()))
        bundle[fruit] = {"model": model, "features": features, "metrics": metrics}

    if not bundle:
        raise SystemExit("Tidak ada dataset. Letakkan file CSV di folder dataset/.")
    joblib.dump(bundle, out / "knn_fruitycheck.pkl")
    print(f"\nModel tersimpan di {out / 'knn_fruitycheck.pkl'}")


if __name__ == "__main__":
    main()
