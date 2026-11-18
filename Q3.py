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




