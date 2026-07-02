#!/usr/bin/env python3

import json
import os
import sys
import time

import numpy as np

from features import extract_features, load_image

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")

# Hand-tuned fallback weights (used only if model.json doesn't exist yet).
# Order matches features.FEATURE_NAMES (10-dimensional MobileNetV2 pooling features).
DEFAULT_MEAN = np.array([
    0.7986471897922456,
    0.7369045277979845,
    0.6801561513294776,
    0.7120659096942593,
    0.6379637919055919,
    0.8470298458977292,
    1.0244142262885967,
    1.143785188595454,
    0.6896780875201026,
    0.6786069564521313
], dtype=np.float32)
DEFAULT_SCALE = np.array([
    0.6995007584987899,
    0.5941381614364121,
    0.426348351039888,
    0.6295176705428384,
    0.5803343935602927,
    0.7351979220257505,
    0.8128225226213022,
    0.6808499737321774,
    0.5612849686770853,
    0.4643440071263604
], dtype=np.float32)
DEFAULT_WEIGHTS = np.array([
    0.16556724084846444,
    -0.17881669878214493,
    0.18505102165853127,
    0.19324190536723554,
    0.2516484809345964,
    -0.16152825747148636,
    0.1903763597997021,
    0.19656638130775198,
    -0.1790531352652422,
    -0.18608201492095236
], dtype=np.float32)
DEFAULT_BIAS = 0.05644098109026988


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH) as f:
            m = json.load(f)
        return (np.array(m["scaler_mean"], dtype=np.float32),
                np.array(m["scaler_scale"], dtype=np.float32),
                np.array(m["weights"], dtype=np.float32),
                float(m["bias"]),
                True)
    return DEFAULT_MEAN, DEFAULT_SCALE, DEFAULT_WEIGHTS, DEFAULT_BIAS, False


def predict(image_path):
    mean, scale, weights, bias, trained = _load_model()
    img = load_image(image_path)
    feats = extract_features(img)
    feats_norm = (feats - mean) / np.where(scale == 0, 1.0, scale)
    score = float(_sigmoid(np.dot(weights, feats_norm) + bias))
    return score, trained


def main():
    if len(sys.argv) != 2:
        print("Usage: python predict.py some_image.jpg", file=sys.stderr)
        sys.exit(1)
    path = sys.argv[1]
    t0 = time.perf_counter()
    score, trained = predict(path)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"{score:.4f}")
    print(f"# latency: {elapsed_ms:.1f} ms | model: "
          f"{'trained (model.json)' if trained else 'default weights (untrained)'}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
