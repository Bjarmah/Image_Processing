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


x = np.tile(np.linspace(100, 150, 256), (256, 1))
x = x + np.random.default_rng(0).normal(0, 2, x.shape)
x = np.clip(x, 0, 255).astype(np.uint8)

fig, ax = plt.subplots(2, 2, figsize=(9, 7))

ax[0, 0].imshow(x, cmap='gray', vmin=0, vmax=255)
ax[0, 0].set_title('Original Image')
ax[1, 0].hist(x.ravel(), bins=256, range=(0, 256), color='gray')
ax[1, 0].set_title('Histogram of Original Image')


plt.tight_layout()
plt.savefig('Q1.png', dpi=300) 
plt.show()