"""Flask interface for the locally trained, trusted breast cancer model."""

import hashlib
import json
import logging
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

from model_config import CLASS_LABELS, FEATURES, FIELDS


ROOT = Path(__file__).resolve().parent
metadata = json.loads((ROOT / "model_metadata.json").read_text())
model_bytes = (ROOT / "model.pkl").read_bytes()
if hashlib.sha256(model_bytes).hexdigest() != metadata["model_sha256"]:
    raise RuntimeError("Model artifact does not match its recorded checksum.")
if metadata["features"] != FEATURES:
    raise RuntimeError("Model artifact has an unexpected feature order.")
# The file is our own versioned training output, never a user-supplied pickle.
model = pickle.loads(model_bytes)  # nosec B301: fixed, trusted repository artifact
if model.n_features_in_ != len(FEATURES):
    raise RuntimeError("Model artifact has an unexpected input count.")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8192
logging.basicConfig(level=logging.INFO)


@app.after_request
def response_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self'; form-action 'self'; "
        "frame-ancestors 'none'; base-uri 'self'"
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index():
    return render_template("index.html", fields=FIELDS, values={}, error=None, prediction=None)


@app.get("/health")
def health():
    return {"status": "ok", "model": "XGBoost"}


@app.post("/predict")
def predict():
    values = {name: request.form.get(name, "") for name in FEATURES}
    try:
        if set(request.form) != set(FEATURES):
            raise ValueError("Provide all nine measurements and no additional fields.")
        if any(len(request.form.getlist(name)) != 1 for name in FEATURES):
            raise ValueError("Provide each measurement exactly once.")
        numbers = []
        for field in FIELDS:
            value = values[field["name"]].strip()
            # Cytology scores are single integers 1-10; bound before parsing.
            if len(value) > 2 or not value.isascii() or not value.isdecimal():
                raise ValueError(f"{field['label']} must be a whole number from 1 to 10.")
            number = int(value)
            if not 1 <= number <= 10:
                raise ValueError(f"{field['label']} must be a whole number from 1 to 10.")
            numbers.append(number)
    except ValueError as error:
        app.logger.info("Prediction request rejected: invalid measurements")
        return render_template(
            "index.html", fields=FIELDS, values=values,
            error=str(error), prediction=None,
        ), 400
    inputs = pd.DataFrame([numbers], columns=FEATURES)
    prediction = CLASS_LABELS[int(model.predict(inputs)[0])]
    app.logger.info("Prediction completed")
    return render_template(
        "index.html", fields=FIELDS, values=values,
        error=None, prediction=prediction,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
