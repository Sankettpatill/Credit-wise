import io
import math

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

import scoring
from ml import data, predict

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 1_000_000  # 1 MB uploads
MAX_BATCH = 5000
SCORE_RULES = {"on_time": (0, 100), "late_payments": (0, 50), "utilisation": (0, 100),
               "credit_age": (0, 50), "secured_loans": (0, 20), "unsecured_accounts": (0, 30),
               "enquiries": (0, 30)}


def read(rules):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValueError("Send the form data as JSON.")
    out = {}
    for name, (low, high) in rules.items():
        label = name.replace("_", " ")
        try:
            value = float(body[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Please enter a number for {label}.")
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{label.capitalize()} must be between {low:,} and {high:,}.")
        out[name] = value
    return out


@app.errorhandler(ValueError)
def bad_input(err):
    return jsonify(error=str(err)), 400


@app.get("/")
def home():
    return render_template("home.html")


@app.get("/predict")
def predict_page():
    return render_template("predict.html")


@app.get("/score")
def score_page():
    return render_template("score.html")


@app.get("/emi")
def emi_page():
    return render_template("emi.html")


@app.get("/batch")
def batch_page():
    return render_template("batch.html")


@app.get("/insights")
def insights():
    return render_template("insights.html", m=predict.bundle()["metrics"])


@app.get("/api/metrics")
def api_metrics():
    return jsonify(predict.bundle()["metrics"])


@app.get("/health")
def health():
    return jsonify(status="ok", model=predict.bundle()["best"])


@app.post("/api/predict")
def api_predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValueError("Send the form data as JSON.")
    return jsonify(predict.assess({k: body[k] for k in data.INPUTS if k in body}))


@app.post("/api/batch")
def api_batch():
    file = request.files.get("file")
    if not file:
        raise ValueError("Choose a CSV file first.")
    try:
        df = pd.read_csv(io.BytesIO(file.read()), nrows=MAX_BATCH + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        raise ValueError("That file could not be read as a CSV.")
    if len(df) > MAX_BATCH:
        raise ValueError(f"Upload at most {MAX_BATCH:,} rows.")
    return jsonify(rows=predict.assess_batch(df))


@app.get("/sample.csv")
def sample_csv():
    text = data.generate(25, seed=5)[data.INPUTS].to_csv(index=False)
    return Response(text, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=sample.csv"})


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="The file is larger than 1 MB."), 413


@app.post("/api/score")
def api_score():
    return jsonify(scoring.analyse(read(SCORE_RULES)))


predict.bundle()  # load (or train) the model at startup

if __name__ == "__main__":
    app.run(debug=False, port=5000)
