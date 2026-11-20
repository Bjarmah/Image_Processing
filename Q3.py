import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------- 1. FUNCTIONS ----------
def psnr(ref, test):
    mse = np.mean((ref - test) ** 2)
    return 10 * np.log10(255**2 / mse)

def apply_freq(img, F):
    return np.real(np.fft.ifft2(np.fft.fft2(img, axes=(0, 1)) * F, axes=(0, 1)))

# ---------- 2. LOAD IMAGE ----------
image_path = INPUT_DIR / "giant.png"
original = Image.open(image_path).convert("RGB")
original_array = np.array(original, np.float32)
height, width, channels = original_array.shape

print("Original Minimum pixel value:", original_array.min())
print("Original Maximum pixel value:", original_array.max())
print("Image Shape:", original_array.shape)

# ---------- 3. BLUR ----------
fy = np.fft.fftfreq(height)[:, None]
fx = np.fft.fftfreq(width)[None, :]
H = np.exp(-2 * (np.pi * 2.0) ** 2 * (fx**2 + fy**2))[:, :, None]

blurred = np.clip(apply_freq(original_array, H), 0, 255)

# ---------- 4. ADD NOISE ----------
# a. Salt and pepper
noise_density = 0.05
salt_pepper_noise = blurred.copy()
random_values = np.random.rand(height, width)
salt_pepper_noise[random_values < noise_density / 2] = 255
salt_pepper_noise[(random_values >= noise_density / 2) & (random_values < noise_density)] = 0

# b. Gaussian
gaussian_noisy = np.clip(blurred + np.random.normal(0, 25, blurred.shape), 0, 255)

# ---------- 5. NOISE COMPARISON PLOT ----------
fig, ax = plt.subplots(1, 4, figsize=(20, 5))
panels = [
    (original_array,     "Original (reference)"),
    (blurred,            f"Blurred\nPSNR: {psnr(original_array, blurred):.2f} dB"),
    (salt_pepper_noise,  f"Blurred + Salt and Pepper\nPSNR: {psnr(original_array, salt_pepper_noise):.2f} dB"),
    (gaussian_noisy,     f"Blurred + Gaussian\nPSNR: {psnr(original_array, gaussian_noisy):.2f} dB"),
]
for a, (im, title) in zip(ax, panels):
    a.imshow(im.astype(np.uint8))
    a.set_title(title)
    a.axis("off")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "Q3_Noise_Comparison.png", dpi=300)
plt.show()

# ---------- 6. RESTORATION FILTERS ----------
inverse_W = np.where(H >= 0.1, 1 / H, 0)
wiener_W = H / (H**2 + 0.01)

# ---------- 7. RESTORE + PSNR ----------
restored = {}
print("\n=== PSNR Results (dB) ===")
for noise_name, noisy in [("Salt & Pepper", salt_pepper_noise), ("Gaussian", gaussian_noisy)]:
    print(f"{noise_name} noisy:    {psnr(original_array, noisy):.2f}")
    for filter_name, W in [("Inverse", inverse_W), ("Wiener", wiener_W)]:
        result = np.clip(apply_freq(noisy, W), 0, 255)
        restored[(noise_name, filter_name)] = result
        print(f"{noise_name} + {filter_name}: {psnr(original_array, result):.2f}")

# ---------- 8. RESULTS PLOT ----------
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
for row, (noise_name, noisy) in enumerate([("Salt & Pepper", salt_pepper_noise),
                                           ("Gaussian", gaussian_noisy)]):
    ax[row, 0].imshow(noisy.astype(np.uint8))
    ax[row, 0].set_title(f"{noise_name} noisy\nPSNR: {psnr(original_array, noisy):.2f} dB")
    for col, filter_name in enumerate(["Inverse", "Wiener"], start=1):
        img = restored[(noise_name, filter_name)]
        ax[row, col].imshow(img.astype(np.uint8))
        ax[row, col].set_title(f"{noise_name} + {filter_name}\nPSNR: {psnr(original_array, img):.2f} dB")
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "Q3_Denoising_Results.png", dpi=300)
plt.show()