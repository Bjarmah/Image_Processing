import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"

image_path = INPUT_DIR / "giant.png"
RESULTS_DIR.mkdir(exist_ok=True)

original = Image.open(image_path).convert("RGB")
original_array = np.array(original, np.float32)

print(f"Original Minimum pixel value: ",original_array.min())
print(f"Original Maximum pixel value: ",original_array.max())
print("Image Shape: ", original_array.shape)

img_Copy = original_array.copy()

noise_density = 0.05
salt_pepper_noise = original_array.copy()
height, width, channels = salt_pepper_noise.shape

random_values = np.random.rand(height, width)
salt_mask = random_values < (noise_density / 2)

pepper_mask = (random_values >= (noise_density / 2)) & (random_values < noise_density)
salt_pepper_noise[salt_mask] = 255
salt_pepper_noise[pepper_mask] = 0


noise = np.random.normal(0, 25, original_array.shape)
gaussian_noisy = original_array.copy() + noise
gaussian_noisy = np.clip(gaussian_noisy, 0, 255)

fig, ax = plt.subplots(1, 3, figsize= (15, 5))
ax[0].imshow(original)
ax[0].set_title("Original Image")
ax[0].axis("off")

ax[1].imshow(salt_pepper_noise.astype(np.uint8))
ax[1].set_title("Salt and Pepper Noise")
ax[1].axis("off")

ax[2].imshow(gaussian_noisy.astype(np.uint8))
ax[2].set_title("Gaussian Noise")


plt.tight_layout()
plt.show()
plt.savefig(RESULTS_DIR / "Q3_Salt_and_Pepper_Noise.png", dpi=300)


