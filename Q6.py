import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------- 1. FUNCTIONS ----------
def gaussian_lowpass(shape, d0):
    rows, cols = shape
    u = np.fft.fftshift(np.fft.fftfreq(rows)) * rows
    v = np.fft.fftshift(np.fft.fftfreq(cols)) * cols
    D2 = u[:, None] ** 2 + v[None, :] ** 2
    return np.exp(-D2 / (2 * d0**2))

def to_uint8(a):
    return np.clip(a, 0, 255).astype(np.uint8)

# ---------- 2. PARAMETERS ----------
d0 = 30        # cut-off radius (pixels from the centre of the spectrum)
k = 1.5        # high-boost gain for sharpening

names = ["giant.png", "lena.bmp"]
fig, ax = plt.subplots(2, 6, figsize=(24, 8.5))

for row, name in enumerate(names):
    gray = cv2.imread(str(INPUT_DIR / name), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    stem = name.split('.')[0]

    # ---------- 3. FFT ----------
    F = np.fft.fftshift(np.fft.fft2(gray))
    spectrum = np.log1p(np.abs(F))

    # ---------- 4. SMOOTHING (low-pass) ----------
    LP = gaussian_lowpass(gray.shape, d0)
    smoothed = np.real(np.fft.ifft2(np.fft.ifftshift(F * LP)))

    # ---------- 5. SHARPENING (high-pass, high-boost) ----------
    HP = 1 - LP
    high_freq = np.real(np.fft.ifft2(np.fft.ifftshift(F * HP)))
    sharpened = gray + k * high_freq

    # ---------- 6. PLOT ----------
    panels = [
        (gray, f"{stem.capitalize()} (Grayscale)"),
        (spectrum, "FFT Magnitude Spectrum (log)"),
        (smoothed, f"Smoothed (Gaussian LPF, D0={d0})"),
        (np.abs(high_freq), f"High-Pass Component (D0={d0})"),
        (sharpened, f"Sharpened (High-boost, k={k})"),
        (np.log1p(np.abs(F * LP)), "Spectrum after Low-Pass"),
    ]
    for col, (im, title) in enumerate(panels):
        if col in (1, 5):
            ax[row, col].imshow(im, cmap='gray')
        elif col == 3:
            ax[row, col].imshow(im, cmap='gray', vmin=0, vmax=np.percentile(im, 99))
        else:
            ax[row, col].imshow(np.clip(im, 0, 255), cmap='gray', vmin=0, vmax=255)
        ax[row, col].set_title(title)

    cv2.imwrite(str(RESULTS_DIR / f"Q6_{stem}_Smoothed.png"), to_uint8(smoothed))
    cv2.imwrite(str(RESULTS_DIR / f"Q6_{stem}_Sharpened.png"), to_uint8(sharpened))

for a in ax.ravel():
    a.axis("off")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "Q6_FFT_Smoothing_Sharpening.png", dpi=300)
plt.show()
