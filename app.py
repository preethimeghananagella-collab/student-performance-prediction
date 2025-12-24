# app.py
from flask import Flask, render_template, request, redirect, url_for, session
import joblib
import numpy as np
from pathlib import Path

app = Flask(__name__)
app.secret_key = "mysecretkey123"
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"

# Load model (if exists)
model = None
if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
else:
    print("model.pkl not found. Please run: python src/train_model.py")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # read form fields
    try:
        age = float(request.form.get("age", 18))
        study_hours = float(request.form.get("study_hours", 5))
        previous_grade = float(request.form.get("previous_grade", 50))
        absences = float(request.form.get("absences", 0))
    except ValueError:
        return "Invalid input", 400

    features = np.array([[age, study_hours, previous_grade, absences]])

    if model is None:
        return "Model not available. Please run training script first.", 500

    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    proba_pass = float(proba[1]) if len(proba) > 1 else (1.0 if pred == 1 else 0.0)

    result = {
        "prediction": int(pred),
        "probability": round(proba_pass, 3),
        "age": age,
        "study_hours": study_hours,
        "previous_grade": previous_grade,
        "absences": absences,
    }

    return render_template("result.html", **result)


if __name__ == "__main__":
    # for local development
    app.run(debug=True)
