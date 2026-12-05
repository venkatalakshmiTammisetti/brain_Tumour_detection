import json
import os

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request

from preprocess import preprocess_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "brain_tumor_model.keras")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit
model = tf.keras.models.load_model(MODEL_PATH, compile=False)


def predict(file_bytes):
    image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    batch = np.expand_dims(preprocess_image(image), axis=0)
    score = float(model.predict(batch, verbose=0)[0][0])
    tumor = score >= 0.5
    return {
        "tumor": tumor,
        "label": "Tumor Detected" if tumor else "No Tumor Detected",
        "confidence": f"{(score if tumor else 1 - score) * 100:.2f}",
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    file = request.files.get("image")
    data = file.read() if file else b""
    result = predict(data) if data else None
    if result is None:
        return jsonify(error="Invalid image"), 400
    return jsonify(result)


@app.route("/performance")
def performance():
    with open(METRICS_PATH) as f:
        return render_template("performance.html", m=json.load(f))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
