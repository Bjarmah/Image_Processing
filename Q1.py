import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# 1. Define project directories
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


image_path = INPUT_DIR / "distorted_barbara.png"

image = Image.open(image_path).convert("L")

x = np.array(image)
low_pix = np.percentile(x, 1)
high_pix = np.percentile(x, 99)

num_dark = np.sum(x < low_pix)
num_bright = np.sum(x > high_pix)
print(f"Pixels darker than 48: {num_dark}")
print(f"Pixels brighter than 147: {num_bright}")

print(f"Original Low Percentile: {low_pix}")
print(f"Original Maximum pixel value: {high_pix}")

stretched = (x.astype(float) - low_pix) / (high_pix - low_pix) * 255
stretched = np.clip(stretched, 0, 255).astype(np.uint8)

print(f"Stretched Minimum pixel value: {np.min(stretched)}")
print(f"Stretched Maximum pixel value: {np.max(stretched)}")

fig, ax = plt.subplots(2, 2, figsize=(9, 7))

#Original
ax[0, 0].imshow(x, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Original Image')

ax[1, 0].hist(x.ravel(), bins=256, range=(0, 256), color='gray')
ax[1, 0].set_xlabel('Pixel Value')
ax[1, 0].set_ylabel('Frequency')
ax[1, 0].set_title('Histogram of Original Image')

#Stretched
ax[0, 1].imshow(stretched, cmap='gray', vmin=0, vmax=255)
ax[0, 1].set_title('Stretched Image')

ax[1, 1].hist(stretched.ravel(), bins=256, range=(0, 256), color='gray')
ax[1, 1].set_xlabel('Pixel Value')
ax[1, 1].set_ylabel('Frequency')
ax[1, 1].set_title('Histogram of Stretched Image')

plt.tight_layout()
plt.savefig(RESULTS_DIR / "Q1.png", dpi=300)
Image.fromarray(stretched).save(RESULTS_DIR / "Q1_Barbara_Restored-Stretched.png")
plt.show()