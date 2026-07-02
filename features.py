import os
import cv2
import numpy as np

# Load pre-trained MobileNetV2 ONNX model
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "mobilenetv2-7.onnx")
net = cv2.dnn.readNetFromONNX(MODEL_PATH)

SELECTED_INDICES = [25, 64, 74, 124, 213, 243, 411, 843, 944, 1035]
FEATURE_NAMES = [f"mobilenet_pool_{idx}" for idx in SELECTED_INDICES]
TARGET_SIZE = 512


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def resize_square(img, size=TARGET_SIZE):
    h, w = img.shape[:2]
    scale = size / min(h, w)
    nh, nw = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top = (nh - size) // 2
    left = (nw - size) // 2
    return resized[top:top + size, left:left + size]


def fft_peakiness(gray):
    """How 'spiky' the radial power spectrum is. Natural photos have a
    smooth ~1/f falloff. A periodic pixel/moire grid injects a sharp
    ring/spike at a specific frequency."""
    win = np.hanning(gray.shape[0])[:, None] * np.hanning(gray.shape[1])[None, :]
    f = np.fft.fft2(gray.astype(np.float32) * win)
    mag = np.log1p(np.abs(np.fft.fftshift(f)))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.int32)
    r_max = min(cy, cx)
    # vectorised radial mean (bincount is far faster than a python loop
    # over ~250 boolean masks)
    r_flat = r.ravel()
    mag_flat = mag.ravel()
    keep = r_flat < r_max
    sums = np.bincount(r_flat[keep], weights=mag_flat[keep], minlength=r_max)
    counts = np.bincount(r_flat[keep], minlength=r_max)
    radial = np.divide(sums, counts, out=np.zeros(r_max), where=counts > 0)
    band = radial[8:max(9, r_max - 5)]
    if len(band) < 10:
        return 0.0
    med = np.median(band)
    mad = np.median(np.abs(band - med)) + 1e-6
    return float((band.max() - med) / mad)


def chroma_decorrelation(img):
    """RGB high-frequency residual correlation. Real-world edges are
    mostly achromatic (R/G/B move together). A screen's RGB sub-pixel
    mosaic + moire decorrelates the channels' high-frequency content."""
    b, g, r = cv2.split(img.astype(np.float32))

    def hp(c):
        return c - cv2.GaussianBlur(c, (0, 0), sigmaX=2)

    hb, hg, hr = hp(b), hp(g), hp(r)

    def corr(a, b):
        a, b = a.flatten(), b.flatten()
        if a.std() < 1e-3 or b.std() < 1e-3:
            return 1.0
        return float(np.corrcoef(a, b)[0, 1])

    mean_corr = np.mean([corr(hr, hg), corr(hg, hb), corr(hr, hb)])
    return float(1.0 - mean_corr)


def bezel_score(img):
    """Long, straight, roughly axis-aligned lines - the frame of a phone,
    laptop bezel, monitor edge, or sheet of paper held up to the camera."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    h, w = edges.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                             minLineLength=int(min(h, w) * 0.4), maxLineGap=10)
    if lines is None:
        return 0.0
    total = 0.0
    for x1, y1, x2, y2 in lines[:, 0, :]:
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        length = np.hypot(x2 - x1, y2 - y1)
        if abs(angle) < 10 or abs(abs(angle) - 180) < 10 or abs(abs(angle) - 90) < 10:
            total += length
    return float(min(total / (h + w), 5.0))


def local_regularity(gray):
    """Secondary autocorrelation peak near the origin -> a repeating grid
    (the screen's own pixel structure) rather than natural texture."""
    f = np.fft.fft2(gray.astype(np.float32))
    ac = np.fft.ifft2(f * np.conj(f)).real
    ac = np.fft.fftshift(ac)
    ac = ac / (ac.max() + 1e-6)
    h, w = ac.shape
    cy, cx = h // 2, w // 2
    ring = ac[cy - 15:cy + 15, cx - 15:cx + 15].copy()
    ring[12:18, 12:18] = 0.0  # blank out the trivial centre peak
    return float(ring.max())


def extract_features(img):
    if len(img.shape) == 2:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    img_float = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_float - mean) / std
    blob = np.transpose(img_norm, (2, 0, 1))
    blob = np.expand_dims(blob, axis=0)

    net.setInput(blob)
    pool = net.forward("onnx_node!mobilenetv20_features_pool0_fwd").flatten()
    return pool[SELECTED_INDICES].astype(np.float32)
