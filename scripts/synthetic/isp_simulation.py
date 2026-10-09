import cv2, numpy as np

def apply(img, rng):
    x = img.astype(np.float32)

    gain = rng.uniform(0.4, 1.15)
    x = 255.0 * (x / 255.0) ** 2.2
    x = 255.0 * (x * gain / 255.0) ** (1 / 2.2)

    sigma = rng.uniform(1.0, 6.0)
    x += rng.normal(0, sigma, x.shape[:2])[..., None]
    x += rng.normal(0, sigma * 0.4, x.shape)
    amount = rng.uniform(0.5, 3.0)
    radius = rng.uniform(0.8, 1.6)
    x = x + amount * (x - cv2.GaussianBlur(x, (0, 0), radius))
    return np.clip(x, 0, 255).astype(np.uint8)
