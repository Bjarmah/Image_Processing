import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------- 1. FUNCTIONS ----------
def gaussian_kernel(size, sigma):
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return k / k.sum()

def convolve(img, kernel):
    # correlation with zero-flipped kernel is fine for symmetric/antisymmetric use below
    return cv2.filter2D(img, cv2.CV_64F, kernel, borderType=cv2.BORDER_REPLICATE)

def non_max_suppression(mag, angle):
    h, w = mag.shape
    out = np.zeros_like(mag)
    angle = np.rad2deg(angle) % 180
    padded = np.pad(mag, 1)

    # neighbours along the gradient direction (4 sectors)
    m = padded[1:-1, 1:-1]
    right, left = padded[1:-1, 2:], padded[1:-1, :-2]
    up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
    ul, dr = padded[:-2, :-2], padded[2:, 2:]
    ur, dl = padded[:-2, 2:], padded[2:, :-2]

    s0 = (angle < 22.5) | (angle >= 157.5)          # horizontal gradient
    s45 = (angle >= 22.5) & (angle < 67.5)          # diagonal /
    s90 = (angle >= 67.5) & (angle < 112.5)         # vertical gradient
    s135 = (angle >= 112.5) & (angle < 157.5)       # diagonal \

    keep = (
        (s0 & (m >= left) & (m >= right)) |
        (s45 & (m >= ur) & (m >= dl)) |
        (s90 & (m >= up) & (m >= down)) |
        (s135 & (m >= ul) & (m >= dr))
    )
    out[keep] = m[keep]
    return out

def hysteresis(nms, low, high):
    strong = nms >= high
    weak = (nms >= low) & ~strong
    edges = strong.copy()
    kernel = np.ones((3, 3), np.uint8)
    while True:
        grown = cv2.dilate(edges.astype(np.uint8), kernel).astype(bool)
        new = edges | (grown & weak)
        if new.sum() == edges.sum():
            break
        edges = new
    return edges

def my_canny(gray, sigma=1.4, size=5, low_ratio=0.04, high_ratio=0.12):
    img = gray.astype(np.float64)

    # Step 1: Gaussian smoothing
    smooth = convolve(img, gaussian_kernel(size, sigma))

    # Step 2: gradient (Sobel)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = kx.T
    gx = convolve(smooth, kx)
    gy = convolve(smooth, ky)
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)

    # Step 3: non-maximum suppression
    nms = non_max_suppression(mag, angle)

    # Step 4: double threshold + hysteresis
    high = high_ratio * nms.max()
    low = low_ratio * nms.max()
    edges = hysteresis(nms, low, high)

    return mag, nms, (edges * 255).astype(np.uint8)

# ---------- 2. LOAD + RUN ----------
names = ["giant.png", "lena.jpg"]
fig, ax = plt.subplots(2, 5, figsize=(20, 8.5))

for row, name in enumerate(names):
    gray = cv2.imread(str(INPUT_DIR / name), cv2.IMREAD_GRAYSCALE)
    mag, nms, edges = my_canny(gray)
    reference = cv2.Canny(gray, 50, 150)
    stem = name.split('.')[0]

    print(f"{stem}: edge pixels (own Canny) = {np.count_nonzero(edges)}, "
          f"(cv2.Canny) = {np.count_nonzero(reference)}")

    panels = [
        (gray, f"{stem.capitalize()} (Grayscale)"),
        (mag / mag.max() * 255, "Gradient Magnitude"),
        (nms / nms.max() * 255, "After Non-Max Suppression"),
        (edges, "Own Canny (Hysteresis)"),
        (reference, "OpenCV Canny (reference)"),
    ]
    for col, (im, title) in enumerate(panels):
        ax[row, col].imshow(im, cmap='gray', vmin=0, vmax=255)
        ax[row, col].set_title(title)

    cv2.imwrite(str(RESULTS_DIR / f"Q5_{stem}_Canny.png"), edges)

for a in ax.ravel():
    a.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "Q5_Canny_Edge_Detection.png", dpi=300)
plt.show()
