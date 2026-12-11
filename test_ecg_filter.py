import numpy as np
from ecg_filter_analysis import (
    generate_synthetic_ecg,
    design_ecg_filters,
    apply_filters,
    calculate_snr_db,
    compute_fft,
)


def test_snr_improvement():
    fs = 500
    _, clean, noisy = generate_synthetic_ecg(fs=fs, duration=6.0)
    b_n, a_n, sos_bp = design_ecg_filters(fs=fs)
    filtered = apply_filters(noisy, b_n, a_n, sos_bp)

    snr_before = calculate_snr_db(clean, noisy)
    snr_after = calculate_snr_db(clean, filtered)
    assert snr_after - snr_before > 10.0, "Filter should improve SNR by at least 10 dB"


def test_50hz_attenuation():
    fs = 500
    _, _, noisy = generate_synthetic_ecg(fs=fs, duration=6.0)
    b_n, a_n, sos_bp = design_ecg_filters(fs=fs)
    filtered = apply_filters(noisy, b_n, a_n, sos_bp)

    freqs, mag_noisy = compute_fft(noisy, fs)
    _, mag_filt = compute_fft(filtered, fs)

    idx_50hz = np.argmin(np.abs(freqs - 50.0))
    attenuation_ratio = mag_filt[idx_50hz] / mag_noisy[idx_50hz]
    assert attenuation_ratio < 0.02, "50 Hz mains interference must be attenuated by >98%"