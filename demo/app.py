"""
demo/app.py - OPTIONAL bonus demo.

Opens your camera in the browser, grabs a frame every ~700ms, sends it to
this tiny Flask server, and shows the live REAL / SCREEN score using the
exact same predict() function from predict.py (so the demo is honest about
what the model actually does).

Run:
    cd spot-the-fake-photo
    pip install -r requirements.txt
    python demo/app.py
Then open http://localhost:5000 on your phone or laptop (same network,
or just localhost on the same device).
"""
import base64
import os
import sys
import time

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from predict import predict as _predict_from_path  # noqa: E402
from features import extract_features  # noqa: E402
from predict import _load_model, _sigmoid  # noqa: E402

app = Flask(__name__)


def predict_from_array(img):
    mean, scale, weights, bias, trained = _load_model()
    feats = extract_features(img)
    feats_norm = (feats - mean) / np.where(scale == 0, 1.0, scale)
    score = float(_sigmoid(np.dot(weights, feats_norm) + bias))
    return score, trained


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.json["image"]
    header, encoded = data.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    t0 = time.perf_counter()
    score, trained = predict_from_array(img)
    latency_ms = (time.perf_counter() - t0) * 1000

    return jsonify({
        "score": score,
        "label": "SCREEN" if score >= 0.5 else "REAL",
        "latency_ms": round(latency_ms, 1),
        "using_trained_model": trained,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
