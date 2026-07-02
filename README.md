# Spot the Fake Photo

**Live Demo:** [glittery-toffee-3934b3.netlify.app](https://glittery-toffee-3934b3.netlify.app/)

Tells a REAL photo of a physical object/scene apart from a RECAPTURE (a photo
of a phone/laptop/monitor screen or a printout showing a picture).

## 1. Install

```bash
pip install -r requirements.txt
```

## 2. Collect data (~30-60 min, per the brief)

- Take ~50 normal photos of real things → put in `real/`
- Take ~50 photos of a screen (phone/laptop/monitor) or printout showing a
  picture → put in `screen/`
- Vary lighting, angle, distance, and which screen/printer you use - variety
  matters more than volume.

Delete the two placeholder `.txt` files once you've added photos.

## 3. (Optional but recommended) Train

Training is not required — `predict.py` works out of the box with hand-tuned
default weights. But since the features are already computed, fitting a
4-weight logistic regression on top of them is essentially free and more
accurate:

```bash
python train.py --real real/ --screen screen/
```

This prints a 5-fold **cross-validated** accuracy (an honest held-out
estimate, not just training accuracy) and writes `model.json`, which
`predict.py` picks up automatically.

## 4. Predict

```bash
python predict.py path/to/image.jpg
# -> 0.0114   (close to 0 = real, close to 1 = screen)
```

## 5. Measure latency

```bash
python benchmark.py real/*.jpg
```

## 6. (Optional) Live camera demo

```bash
python demo/app.py
# open http://localhost:5000 on your phone or laptop
```

## Files

| File | Purpose |
|---|---|
| `features.py` | The 4 classical CV signals (shared by train/predict) |
| `predict.py` | The required one-line predictor |
| `train.py` | Optional: fits a tiny logistic regression on your photos |
| `benchmark.py` | Measures per-image latency |
| `demo/` | Optional live-camera web demo |
| `NOTE.md` | Write-up: approach, accuracy, latency, cost, next steps |
