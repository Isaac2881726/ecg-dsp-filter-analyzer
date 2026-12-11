# ECG Digital Signal Processing & Spectral Analyzer

A Python digital signal processing (DSP) pipeline that isolates clean electrocardiography (ECG) waveforms from severe real-world noise—including **0.3 Hz respiration baseline wander**, **50 Hz mains powerline hum**, and **broadband white noise**—using zero-phase IIR filtering and Fast Fourier Transform (FFT) spectral analysis.

## Key Results
* **Net SNR Improvement:** Improved Signal-to-Noise Ratio from **4.26 dB** to **17.45 dB** (**+13.19 dB gain**).
* **50 Hz Mains Rejection:** Attenuated 50 Hz powerline interference by **>99%** using a high-Q ($Q = 30$) IIR notch filter.
* **Zero Phase Distortion:** Applied forward-backward filtering (`filtfilt` / `sosfiltfilt`) to preserve QRS complex timing and detect heart rate within **0.1 BPM** of ground truth (72.0 BPM).

## Signal Processing Architecture
1. **Signal Synthesis:** Models P, Q, R, S, and T wave morphology sampled at $f_s = 500\text{ Hz}$, corrupted with low-frequency drift, 50 Hz interference, and Gaussian noise.
2. **Cascaded Filter Stage:**
   * **50 Hz IIR Notch Filter** ($Q = 30$) to eliminate powerline interference without eroding adjacent frequencies.
   * **4th-Order Butterworth Bandpass Filter** ($0.8\text{ Hz} - 40\text{ Hz}$) to remove baseline wander and high-frequency muscle/thermal noise.
3. **Spectral & Time-Domain Validation:** Evaluates frequency attenuation via single-sided FFT and verifies R-peak retention via automated peak detection.

## Visual Verification

### Time-Domain Denoising
![Time Domain Comparison](ecg_time_domain.png)

### FFT Frequency Spectrum (0–100 Hz)
![FFT Spectrum](ecg_fft_spectrum.png)

### Cascaded Filter Frequency Response
![Filter Frequency Response](filter_frequency_response.png)

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run simulation and generate plots
python ecg_filter_analysis.py

# 3. Run automated verification tests
pytest
