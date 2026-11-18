import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"

image_path = INPUT_DIR / "giant.png"

original = Image.open(image_path).convert("RGB")
original_array = np.array(original, np.float32)

print(f"Original Minimum pixel value: ",original_array.min())
print(f"Original Maximum pixel value: ",original_array.max())
print("Image Shape: ", original_array.shape)

noise_density = 0.05
salt_pepper_noise = original_array.copy()
height, width, channels = salt_pepper_noise.shape

random_values = np.random.rand(height, width)
salt_mask = random_values < (noise_density / 2)

pepper_mask = (random_values >= (noise_density / 2)) & (random_values < noise_density)
salt_pepper_noise[salt_mask] = 255
salt_pepper_noise[pepper_mask] = 0

plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(salt_pepper_noise.astype(np.uint8))
plt.title("Salt and Pepper Noise")
plt.axis("off")
plt.show()

plt.tight_layout()
plt.savefig(RESULTS_DIR / "Q3_Salt_and_Pepper_Noise.png", dpi=300)
plt.show()