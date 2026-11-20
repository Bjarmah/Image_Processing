import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------- 1. LOAD IMAGES (grayscale) ----------
names = ["giant.png", "lena.bmp"]
images = {n: cv2.imread(str(INPUT_DIR / n), cv2.IMREAD_GRAYSCALE) for n in names}

# ---------- 2. EDGE DETECTION ----------
def sobel_edges(gray):
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    return np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8)

def laplace_edges(gray):
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap = np.abs(lap)
    return np.clip(lap / lap.max() * 255, 0, 255).astype(np.uint8)

# ---------- 3. RESULTS PLOT ----------
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
for row, name in enumerate(names):
    gray = images[name]
    sobel = sobel_edges(gray)
    laplace = laplace_edges(gray)

    ax[row, 0].imshow(gray, cmap='gray', vmin=0, vmax=255)
    ax[row, 0].set_title(f"{name.split('.')[0].capitalize()} (Grayscale)")
    ax[row, 1].imshow(sobel, cmap='gray', vmin=0, vmax=255)
    ax[row, 1].set_title("Sobel Edge Detection")
    ax[row, 2].imshow(laplace, cmap='gray', vmin=0, vmax=255)
    ax[row, 2].set_title("Laplacian Edge Detection")

    stem = name.split('.')[0]
    cv2.imwrite(str(RESULTS_DIR / f"Q4_{stem}_Sobel.png"), sobel)
    cv2.imwrite(str(RESULTS_DIR / f"Q4_{stem}_Laplacian.png"), laplace)

for a in ax.ravel():
    a.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "Q4_Edge_Detection.png", dpi=300)
plt.show()