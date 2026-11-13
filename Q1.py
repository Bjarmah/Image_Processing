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
min_pixel = np.min(x)
max_pixel = np.max(x)

print(f"Original Minimum pixel value: {min_pixel}")
print(f"Original Maximum pixel value: {max_pixel}")

stretched = (x.astype(float) - min_pixel) / (max_pixel - min_pixel) * 255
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
plt.show()