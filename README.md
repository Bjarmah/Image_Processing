# Classical Image Processing & DSP Lab

Six standalone Python scripts implementing core spatial-domain and frequency-domain image processing operations with NumPy, OpenCV, Pillow, and Matplotlib—from histogram contrast stretching and frequency-domain Wiener restoration to a from-scratch Canny edge detector and 2D-FFT low-pass/high-boost filtering.

## Modules

| Script | Topic | Implementation Highlights | Output Figures |
| :--- | :--- | :--- | :--- |
| `Q1.py` | Contrast Stretching | 1st–99th percentile linear contrast stretching on `distorted_barbara.png` with before/after intensity histograms. | `results/Q1.png`, `results/Q1_Barbara_Restored-Stretched.png` |
| `Q2.py` | Spatial Smoothing | Gaussian blur (`21×21`, $\sigma = 1.5$) vs. `5×5` median filtering on `peppers_256.bmp`. | `results/Q2.png`, `results/Gaussian_Blurred.png`, `results/Median_Filtered.png` |
| `Q3.py` | Blur & Noise Restoration | Frequency-domain Gaussian blur + salt-and-pepper (5% density) and additive Gaussian ($\sigma = 25$) noise on `giant.png`, restored via truncated Inverse (`H >= 0.1`) and Wiener ($K = 0.01$) filters evaluated by PSNR (dB). | `results/Q3_Noise_Comparison.png`, `results/Q3_Salt_and_Pepper_Noise.png` |
| `Q4.py` | Gradient & Second-Order Edges | `3×3` Sobel gradient magnitude and `3×3` Laplacian magnitude after Gaussian pre-smoothing on `giant.png` and `lena.bmp`. | `results/Q4_Edge_Detection.png` |
| `Q5.py` | From-Scratch Canny Edge Detector | Custom Gaussian kernel (`5×5`, $\sigma = 1.4$), Sobel gradients, 4-sector non-maximum suppression, and iterative double-threshold hysteresis compared side-by-side with `cv2.Canny(50, 150)`. | `results/Q5_Canny_Edge_Detection.png` |
| `Q6.py` | 2D-FFT Filtering | Centered 2D-FFT magnitude spectrum, Gaussian low-pass smoothing ($D_0 = 30$), and high-boost sharpening ($k = 1.5$) via `np.fft.fft2` / `ifft2`. | `results/Q6_FFT_Smoothing_Sharpening.png` |

## Sample Outputs

**From-Scratch Canny vs. OpenCV Reference (`Q5.py`)**

![Canny Edge Detection Comparison](results/Q5_Canny_Edge_Detection.png)

**2D-FFT Low-Pass Smoothing & High-Boost Sharpening (`Q6.py`)**

![2D-FFT Filtering Comparison](results/Q6_FFT_Smoothing_Sharpening.png)

## Running Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r Requirements.txt

python Q1.py
python Q5.py
python Q6.py
```

Each script reads from `input/` and writes its figures to `results/`.

---

Interactive browser pixel-kernel lab & full portfolio: [benedict-armah.vercel.app/#vision-lab](https://benedict-armah.vercel.app/#vision-lab)
