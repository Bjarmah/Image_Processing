import cv2
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
RESULTS_DIR = BASE_DIR / "results"
image_path = INPUT_DIR / "peppers_256.bmp"


image = cv2.imread(str(image_path))

original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

gaussian_kernel = (21, 21)
gaussian_sigma = 1.5
gaussian_blurred = cv2.GaussianBlur(original, gaussian_kernel, gaussian_sigma)

median_kernel = 5
median_filtered = cv2.medianBlur(original, median_kernel)

fig, ax = plt.subplots(1, 3, figsize=(9, 7))

ax[0].imshow(original)
ax[0].set_title('Original Image')

ax[1].imshow(gaussian_blurred)
ax[1].set_title(f"Gaussian Blurred {gaussian_kernel} sigma={gaussian_sigma}")

ax[2].imshow(median_filtered)
ax[2].set_title(f"Median Filtered {median_kernel}x{median_kernel}")

cv2.imwrite(str(RESULTS_DIR / "Gaussian_Blurred.png"),cv2.cvtColor(gaussian_blurred, cv2.COLOR_RGB2BGR))
cv2.imwrite(str(RESULTS_DIR / "Median_Filtered.png"),cv2.cvtColor(median_filtered, cv2.COLOR_RGB2BGR))



plt.tight_layout()

plt.savefig(RESULTS_DIR / "Q2.png", dpi=300)

plt.show()

