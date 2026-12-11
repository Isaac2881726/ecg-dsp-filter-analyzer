"""
ECG Digital Signal Processing & Spectral Analyzer
-----------------------------------------------
Synthesizes a noisy ECG signal corrupted by baseline wander (0.3 Hz),
powerline interference (50 Hz), and broadband Gaussian noise, then applies
a cascaded zero-phase IIR Notch + 4th-order Butterworth Bandpass filter.

Outputs quantitative SNR metrics and saves plots for visual verification.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal


def generate_synthetic_ecg(fs: int = 500, duration: float = 6.0, heart_rate_bpm: float = 72.0, seed: int = 42):
    """Generates a clean synthetic ECG signal using Gaussian wave components (P, Q, R, S, T)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, 1.0 / fs)
    clean_ecg = np.zeros_like(t)

    beat_period = 60.0 / heart_rate_bpm
    beat_times = np.arange(0.4, duration - 0.3, beat_period)

    # (amplitude, offset_from_R_sec, width_sec)
    waves = [
        (0.12, -0.16, 0.025),   # P wave
        (-0.15, -0.04, 0.012),  # Q wave
        (1.00, 0.00, 0.014),    # R peak
        (-0.25, 0.04, 0.015),   # S wave
        (0.28, 0.22, 0.045),    # T wave
    ]

    for bt in beat_times:
        for amp, offset, width in waves:
            clean_ecg += amp * np.exp(-0.5 * ((t - (bt + offset)) / width) ** 2)

    # Add realistic noise sources:
    # 1. Baseline wander (respiration drift at 0.3 Hz)
    baseline_wander = 0.25 * np.sin(2 * np.pi * 0.3 * t)
    # 2. 50 Hz mains powerline hum
    mains_hum = 0.30 * np.sin(2 * np.pi * 50.0 * t)
    # 3. High-frequency muscle/thermal white noise
    white_noise = rng.normal(0.0, 0.14, size=t.shape)

    noisy_ecg = clean_ecg + baseline_wander + mains_hum + white_noise
    return t, clean_ecg, noisy_ecg


def design_ecg_filters(fs: int = 500, notch_freq: float = 50.0, quality_factor: float = 30.0,
                       lowcut: float = 0.8, highcut: float = 40.0, order: int = 4):
    """Designs a 50 Hz IIR notch filter and a Butterworth bandpass filter."""
    b_notch, a_notch = signal.iirnotch(w0=notch_freq, Q=quality_factor, fs=fs)
    sos_bandpass = signal.butter(N=order, Wn=[lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    return b_notch, a_notch, sos_bandpass


def apply_filters(noisy_ecg: np.ndarray, b_notch: np.ndarray, a_notch: np.ndarray, sos_bandpass: np.ndarray) -> np.ndarray:
    """Applies zero-phase forward-backward filtering to prevent QRS phase distortion."""
    notched = signal.filtfilt(b_notch, a_notch, noisy_ecg)
    filtered = signal.sosfiltfilt(sos_bandpass, notched)
    return filtered


def calculate_snr_db(clean_signal: np.ndarray, test_signal: np.ndarray) -> float:
    """Computes Signal-to-Noise Ratio (SNR) in decibels (dB)."""
    noise = test_signal - clean_signal
    signal_power = np.mean(clean_signal ** 2)
    noise_power = np.mean(noise ** 2)
    return 10.0 * np.log10(signal_power / noise_power)


def compute_fft(sig: np.ndarray, fs: int):
    """Computes single-sided magnitude spectrum via Fast Fourier Transform."""
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    magnitude = (2.0 / n) * np.abs(np.fft.rfft(sig))
    return freqs, magnitude


def generate_plots(t, clean_ecg, noisy_ecg, filtered_ecg, fs, b_notch, a_notch, sos_bandpass):
    """Saves publication-quality figures for the GitHub README."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Time-Domain Comparison (Zoomed 2-second window to clearly show QRS complex)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    mask = (t >= 1.0) & (t <= 3.5)

    axes[0].plot(t[mask], clean_ecg[mask], color="#1f77b4", linewidth=1.5)
    axes[0].set_title("1. Reference Clean ECG Signal", fontweight="bold")
    axes[0].set_ylabel("Amplitude (mV)")

    axes[1].plot(t[mask], noisy_ecg[mask], color="#d62728", linewidth=1.0)
    axes[1].set_title("2. Corrupted ECG (0.3 Hz Baseline Drift + 50 Hz Mains Hum + White Noise)", fontweight="bold")
    axes[1].set_ylabel("Amplitude (mV)")

    axes[2].plot(t[mask], filtered_ecg[mask], color="#2ca02c", linewidth=1.5, label="Filtered Output")
    axes[2].plot(t[mask], clean_ecg[mask], color="#1f77b4", linestyle="--", alpha=0.6, label="Reference")
    axes[2].set_title("3. Filtered Output (Cascaded 50 Hz IIR Notch + 4th-Order Butterworth Bandpass)", fontweight="bold")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Amplitude (mV)")
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("ecg_time_domain.png", dpi=200)
    plt.close()

    # 2. FFT Frequency Spectrum Comparison
    freqs, mag_noisy = compute_fft(noisy_ecg, fs)
    _, mag_filt = compute_fft(filtered_ecg, fs)

    plt.figure(figsize=(10, 4.5))
    plt.plot(freqs, mag_noisy, color="#d62728", alpha=0.8, label="Noisy Signal Spectrum")
    plt.plot(freqs, mag_filt, color="#2ca02c", linewidth=1.5, label="Filtered Signal Spectrum")
    plt.xlim(0, 100)
    plt.title("Single-Sided FFT Magnitude Spectrum (0–100 Hz)", fontweight="bold")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (mV)")
    plt.annotate("50 Hz Mains Hum Spike Removed", xy=(50, np.max(mag_noisy[freqs > 45])),
                 xytext=(58, np.max(mag_noisy[freqs > 45]) * 0.8),
                 arrowprops=dict(arrowstyle="->", color="black"))
    plt.legend()
    plt.tight_layout()
    plt.savefig("ecg_fft_spectrum.png", dpi=200)
    plt.close()

    # 3. Cascaded Filter Magnitude Response
    w, h_notch = signal.freqz(b_notch, a_notch, worN=2048, fs=fs)
    _, h_bp = signal.sosfreqz(sos_bandpass, worN=2048, fs=fs)
    h_total_db = 20 * np.log10(np.maximum(np.abs(h_notch * h_bp), 1e-6))

    plt.figure(figsize=(10, 4))
    plt.plot(w, h_total_db, color="#9467bd", linewidth=1.8)
    plt.xlim(0, 100)
    plt.ylim(-60, 5)
    plt.axhline(-3, color="gray", linestyle="--", linewidth=1, label="-3 dB Cutoff Threshold")
    plt.title("Cascaded Filter Frequency Response (0.8–40 Hz Bandpass + 50 Hz Notch)", fontweight="bold")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Gain (dB)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("filter_frequency_response.png", dpi=200)
    plt.close()


def main():
    fs = 500  # 500 Hz sampling frequency
    t, clean_ecg, noisy_ecg = generate_synthetic_ecg(fs=fs, duration=6.0)
    b_notch, a_notch, sos_bandpass = design_ecg_filters(fs=fs)
    filtered_ecg = apply_filters(noisy_ecg, b_notch, a_notch, sos_bandpass)

    snr_before = calculate_snr_db(clean_ecg, noisy_ecg)
    snr_after = calculate_snr_db(clean_ecg, filtered_ecg)
    snr_gain = snr_after - snr_before

    # Detect R-peaks to verify heart rate accuracy and amplitude retention
    peaks, _ = signal.find_peaks(filtered_ecg, height=0.5, distance=int(0.4 * fs))
    estimated_bpm = 60.0 / np.mean(np.diff(t[peaks]))
    r_peak_retention = (np.mean(filtered_ecg[peaks]) / 1.00) * 100.0

    print("=== ECG DSP Filter Performance Report ===")
    print(f"Sampling Rate         : {fs} Hz")
    print(f"Input SNR (Noisy)     : {snr_before:.2f} dB")
    print(f"Output SNR (Filtered) : {snr_after:.2f} dB")
    print(f"Net SNR Improvement   : +{snr_gain:.2f} dB")
    print(f"R-Peak Amplitude Kept : {r_peak_retention:.1f}%")
    print(f"Detected Heart Rate   : {estimated_bpm:.1f} BPM (Target: 72.0 BPM)")

    generate_plots(t, clean_ecg, noisy_ecg, filtered_ecg, fs, b_notch, a_notch, sos_bandpass)
    print("Saved plots: ecg_time_domain.png, ecg_fft_spectrum.png, filter_frequency_response.png")


if __name__ == "__main__":
    main()