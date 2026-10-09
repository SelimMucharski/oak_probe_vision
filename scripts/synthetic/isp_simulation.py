import cv2, numpy as np


def _haze_map(h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    m = np.zeros((h, w), np.float32)
    for cx in (rng.uniform(-0.05, 0.15) * w, rng.uniform(0.85, 1.05) * w):
        r = rng.uniform(0.15, 0.35) * w
        m += np.exp(-((xx - cx) ** 2 + (yy - h * rng.uniform(1.0, 1.15)) ** 2) / (2 * r * r))
    m += 0.4 * np.clip((yy / h - 0.65) / 0.35, 0, 1) ** 2
    return np.clip(m, 0, 1)


def apply(img, rng):
    h, w = img.shape[:2]
    x = (img.astype(np.float32) / 255.0) ** 2.2

    low_light = rng.random() < 0.1
    mean = float(x.mean()) + 1e-4
    target = rng.uniform(0.05, 0.10) if low_light else rng.uniform(0.11, 0.24)
    gain = float(np.clip(target / mean, 0.25, 12.0))
    x = x * gain

    wb = rng.uniform(-0.12, 0.12)
    x = x * np.array([1 + wb + rng.uniform(-0.03, 0.03), 1.0, 1 - wb + rng.uniform(-0.03, 0.03)])
    if rng.random() < 0.5:
        luma = x.mean(2, keepdims=True)
        tint = np.array([1.0, 0.85, 0.95]) * rng.uniform(0.0, 0.25)
        x = x + (1 - np.clip(luma * 4, 0, 1)) ** 2 * tint * luma.mean()

    if rng.random() < 0.7:
        a = rng.uniform(0.03, 0.18) * _haze_map(h, w, rng)[..., None]
        veil = min(1.0, float(x.mean()) * rng.uniform(2.0, 4.0)) * np.array([1.0, 0.98, 0.95])
        x = x * (1 - a) + a * veil

    x = 255.0 * np.clip(x, 0, 1) ** (1 / 2.2)

    read = rng.uniform(0.8, 2.5) * np.sqrt(np.clip(gain, 0.5, 12.0)) * (1.8 if low_light else 1.0)
    shot = rng.uniform(0.2, 0.6) * (2.0 if low_light else 1.0)
    sigma = np.sqrt(read ** 2 + shot * np.maximum(x.mean(2, keepdims=True), 0))
    x = x + rng.normal(0, 1, (h, w, 1)) * sigma
    x = x + rng.normal(0, 1, x.shape) * sigma * 0.4

    x8 = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.8:
        strength = rng.uniform(0.2, 0.6) + (0.4 if low_light or gain > 4 else 0.0)
        x8 = cv2.edgePreservingFilter(x8, flags=cv2.RECURS_FILTER,
                                      sigma_s=10 + 50 * strength, sigma_r=0.05 + 0.25 * strength)
    x = x8.astype(np.float32)

    amount = rng.uniform(0.5, 3.0)
    radius = rng.uniform(0.8, 1.8)
    x = x + amount * (x - cv2.GaussianBlur(x, (0, 0), radius))
    return np.clip(x, 0, 255).astype(np.uint8)
