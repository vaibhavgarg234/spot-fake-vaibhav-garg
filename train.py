
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from features import extract_features, load_image, FEATURE_NAMES

IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def list_images(folder):
    paths = []
    for ext in IMG_EXTS:
        paths.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(paths)


def build_dataset(real_dir, screen_dir):
    X, y, paths = [], [], []
    for p in list_images(real_dir):
        try:
            X.append(extract_features(load_image(p)))
            y.append(0)
            paths.append(p)
        except Exception as e:
            print(f"  [skip] {p}: {e}")
    for p in list_images(screen_dir):
        try:
            X.append(extract_features(load_image(p)))
            y.append(1)
            paths.append(p)
        except Exception as e:
            print(f"  [skip] {p}: {e}")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="real")
    ap.add_argument("--screen", default="screen")
    ap.add_argument("--out", default="model.json")
    args = ap.parse_args()

    print(f"Scanning '{args.real}/' and '{args.screen}/' ...")
    X, y, paths = build_dataset(args.real, args.screen)
    n_real = int((y == 0).sum())
    n_screen = int((y == 1).sum())
    print(f"Found {n_real} real photos, {n_screen} screen photos.")

    if n_real < 10 or n_screen < 10:
        print("Need at least ~10 images per class (ideally ~50) to train "
              "a meaningful model. Aborting - predict.py will use its "
              "default weights instead.")
        sys.exit(1)

    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, confusion_matrix

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    n_splits = min(5, n_real, n_screen)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    
    # Tune regularization strength C to avoid overfitting
    clf_cv = LogisticRegressionCV(class_weight="balanced", cv=cv, max_iter=1000, Cs=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 5.0, 10.0])
    clf_cv.fit(Xs, y)
    best_C = float(clf_cv.C_[0])
    
    clf_honest = LogisticRegression(class_weight="balanced", C=best_C, max_iter=1000)
    y_pred_cv = cross_val_predict(clf_honest, Xs, y, cv=cv)
    cv_acc = accuracy_score(y, y_pred_cv)
    cm = confusion_matrix(y, y_pred_cv)

    print(f"\n{n_splits}-fold cross-validated accuracy: {cv_acc*100:.1f}%")
    print(f"Optimal regularization parameter C: {best_C}")
    print("Confusion matrix (rows=true, cols=pred) [real, screen]:")
    print(cm)

    # final model trained on ALL data, for shipping
    clf = LogisticRegression(class_weight="balanced", C=best_C, max_iter=1000)
    clf.fit(Xs, y)

    model = {
        "feature_names": FEATURE_NAMES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "weights": clf.coef_[0].tolist(),
        "bias": float(clf.intercept_[0]),
        "cv_accuracy": cv_acc,
        "n_real": n_real,
        "n_screen": n_screen,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(args.out, "w") as f:
        json.dump(model, f, indent=2)
    print(f"\nSaved trained model to {args.out}")
    print("predict.py will automatically use it from now on.")


if __name__ == "__main__":
    main()
