# src/train_model.py
import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import matplotlib.pyplot as plt

from .data_loader import load_data

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_data.csv"
MODEL_PATH = ROOT / "model.pkl"
STATIC_PATH = ROOT / "static"
STATIC_PATH.mkdir(exist_ok=True)


def train_and_save_model(data_path: str = None):
    data_path = data_path or DATA_PATH
    df = load_data(data_path)

    X = df[["age", "study_hours", "previous_grade", "absences"]]
    y = df["passed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

    # save model
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    # performance graph
    plt.figure(figsize=(6, 4))
    passed = df[df["passed"] == 1]
    failed = df[df["passed"] == 0]
    plt.scatter(failed["study_hours"], failed["previous_grade"], label="failed", alpha=0.7)
    plt.scatter(passed["study_hours"], passed["previous_grade"], label="passed", marker="x", alpha=0.9)
    plt.xlabel("Study hours per week")
    plt.ylabel("Previous grade")
    plt.legend()
    out_img = STATIC_PATH / "performance_graph.png"
    plt.tight_layout()
    plt.savefig(out_img)
    plt.close()
    print(f"Saved performance graph to {out_img}")


if __name__ == "__main__":
    train_and_save_model()
