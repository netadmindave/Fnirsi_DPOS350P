"""
FNIRSI DPO350P Waveform Analyzer - Fully Calibrated
====================================================

This version is calibrated for accurate frequency measurement using
empirical corrections derived from 10 MHz reference signals.

All configuration variables are at the top for easy modification.
"""

import os
import glob
import struct
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# CONFIGURATION - ALL ADJUSTABLE PARAMETERS
# =============================================================================

# --- Input/Output ---
INPUT_FOLDER = r"D:\waveform"  # Folder containing .wav files
SORT_FILES_NUMERICALLY = True             # Sort 1.wav, 2.wav, ... 10.wav correctly

# --- Plot Control ---
PLOT_INDIVIDUAL_FILES = True              # Plot each file separately
PLOT_WATERFALL = True                     # 2D spectrogram across all files
PLOT_PEAK_TRACKING = True                 # Peak frequency vs file number

# --- Frequency Analysis ---
PEAK_SEARCH_MIN_MHZ = 5.0                 # Minimum frequency to search for peak
PEAK_SEARCH_MAX_MHZ = 15.0               # Maximum frequency to search for peak
MAX_PLOT_FREQ_MHZ = 350.0                  # Maximum frequency to display on plots

# --- FFT Settings ---
USE_HANNING_WINDOW = True                 # Apply Hanning window before FFT
REMOVE_DC_OFFSET = True                   # Subtract mean before FFT
USE_DB_SCALE = True                       # Plot spectrum in dB (vs linear)

# --- Artifact Removal ---
# The first ~0.5 µs of each capture contains trigger artifact (not real signal)
# For short captures, we limit skipping to preserve enough samples for FFT
SKIP_INITIAL_SAMPLES = True               # Remove artifact from analysis
SKIP_DURATION_US = 0.5                    # Duration to skip (µs) - measured empirically
MAX_SKIP_FRACTION = 0.60                  # Never skip more than 60% of samples
MIN_SAMPLES_KEEP = 1000                   # Always keep at least this many samples for FFT

# --- Display Options ---
SHOW_GRID = True                          # Show grid on plots
TIME_PLOT_UNITS = "us"                    # "s", "ms", "us", "ns"
FREQ_PLOT_UNITS = "MHz"                   # "Hz", "kHz", "MHz", "GHz"

# --- Waterfall Options ---
WATERFALL_COLORMAP = 'viridis'            # Matplotlib colormap name
WATERFALL_NORMALIZE = True                # Normalize each spectrum to 0 dB peak

# --- Peak Tracking Options ---
PEAK_TRACK_MARKER = 'o'                   # Matplotlib marker style
PEAK_TRACK_SHOW_ERROR_BARS = True        # Show FWHM as error bars


# =============================================================================
# CALIBRATION TABLE - DO NOT MODIFY UNLESS RE-CALIBRATING
# =============================================================================
# This table corrects sample rate errors based on mode code and timebase
# Format: (mode_word_23, mode_word_24, timebase_ps): correction_multiplier

CALIBRATION_TABLE: Dict[Tuple[int, int, int], float] = {
    # Mode (0, 3242655744) - varies with timebase
    (0, 3242655744, 50000): 5.0,       # File 1: 50ns timebase
    (0, 3242655744, 100000): 10.0,     # File 2: 100ns timebase

    # Mode (2, 1138032640) - mostly correct, except:
    (2, 1138032640, 2000000): 10.0,    # File 6: 2µs timebase

    # Mode (0, 804519936) - varies with timebase
    (0, 804519936, 500000000): 20.0,   # File 13: 500µs timebase (CORRECTED)

    # All other combinations default to 1.0 (no correction needed)
}

# Default correction if not in table
DEFAULT_CORRECTION = 1.0


# =============================================================================
# HEADER DECODING FUNCTIONS
# =============================================================================

def read_u32_be(filepath: str, offset: int) -> int:
    """Read uint32 big-endian at offset."""
    with open(filepath, 'rb') as f:
        f.seek(offset)
        b = f.read(4)
    return int.from_bytes(b, 'big', signed=False)


def read_header_words(filepath: str) -> List[int]:
    """Read 200-byte header as 50 uint32 big-endian words."""
    with open(filepath, 'rb') as f:
        header = f.read(200)
    return [int.from_bytes(header[4*i:4*i+4], 'big', signed=False)
            for i in range(50)]


def decode_timebase_s(filepath: str) -> float:
    """Decode timebase in seconds per division."""
    timebase_ps = read_u32_be(filepath, 0x0194)
    return timebase_ps * 1e-12


def decode_ch2_enabled(filepath: str) -> bool:
    """Check if channel 2 is enabled."""
    ch_enable = read_u32_be(filepath, 0x00A4)
    return ch_enable == 0x00000100


def decode_mode_codes(filepath: str) -> Tuple[int, int]:
    """Get mode codes from header words 23 and 24."""
    words = read_header_words(filepath)
    return words[23], words[24]


def get_calibration_correction(mode_23: int, mode_24: int, timebase_ps: int) -> float:
    """
    Get sample rate correction factor from calibration table.

    Returns correction multiplier (typically 1.0, 5.0, or 10.0).
    """
    key = (mode_23, mode_24, timebase_ps)
    return CALIBRATION_TABLE.get(key, DEFAULT_CORRECTION)


def decode_sample_rate(filepath: str) -> float:
    """
    Decode sample rate with calibration correction.

    Method:
    1. Calculate sample rate from: samples / (timebase × 10 divisions)
    2. Apply calibration correction based on mode and timebase
    3. Return corrected sample rate in Hz
    """
    words = read_header_words(filepath)

    # Get waveform parameters
    waveform_length_bytes = words[5]
    total_samples = waveform_length_bytes // 2

    # Check for channel 2 (interleaved data)
    ch2_enabled = decode_ch2_enabled(filepath)
    if ch2_enabled:
        samples_per_channel = total_samples // 2
    else:
        samples_per_channel = total_samples

    # Calculate time window (10 divisions visible)
    timebase_s = decode_timebase_s(filepath)
    time_window_s = timebase_s * 10.0

    # Calculate uncalibrated sample rate
    calculated_fs = samples_per_channel / time_window_s

    # Apply calibration correction
    timebase_ps = int(timebase_s * 1e12)
    mode_23, mode_24 = decode_mode_codes(filepath)
    correction = get_calibration_correction(mode_23, mode_24, timebase_ps)

    calibrated_fs = calculated_fs * correction

    return calibrated_fs


# =============================================================================
# WAVEFORM READING
# =============================================================================

def read_waveform_data(filepath: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Read waveform data from file.

    Returns:
        (ch1_data, ch2_data) where ch2_data is None if CH2 not enabled
        Data is in ADC counts (int16 values)
    """
    words = read_header_words(filepath)

    offset = words[3]
    length = words[5]

    with open(filepath, 'rb') as f:
        f.seek(offset)
        raw_bytes = f.read(length)

    # Parse as int16 little-endian
    samples = np.frombuffer(raw_bytes, dtype='<i2').astype(np.float64)

    # Split channels if CH2 enabled
    if decode_ch2_enabled(filepath):
        ch1 = samples[0::2]  # Even indices
        ch2 = samples[1::2]  # Odd indices
        return ch1, ch2
    else:
        return samples, None


# =============================================================================
# FFT AND PEAK DETECTION
# =============================================================================

def compute_spectrum(signal: np.ndarray, sample_rate_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute power spectrum of signal.

    Note: Artifact removal should be done BEFORE calling this function.

    Returns:
        (frequencies_hz, power_linear)
    """
    y = signal.copy()

    # Prepare signal
    if REMOVE_DC_OFFSET:
        y -= np.mean(y)

    # Apply window
    if USE_HANNING_WINDOW:
        window = np.hanning(len(y))
        y = y * window

    # Compute FFT
    fft_result = np.fft.rfft(y)
    power = np.abs(fft_result) ** 2
    freqs = np.fft.rfftfreq(len(y), d=1.0/sample_rate_hz)

    return freqs, power


def find_peak_and_fwhm(freqs: np.ndarray, power: np.ndarray,
                       fmin_hz: float, fmax_hz: float) -> Tuple[float, float]:
    """
    Find peak frequency and FWHM in specified frequency range.

    Returns:
        (peak_freq_hz, fwhm_hz)
    """
    # Restrict to search band
    mask = (freqs >= fmin_hz) & (freqs <= fmax_hz)
    freqs_band = freqs[mask]
    power_band = power[mask]

    if len(power_band) < 3:
        return 0.0, 0.0

    # Find peak
    peak_idx = np.argmax(power_band)
    peak_freq = freqs_band[peak_idx]
    peak_power = power_band[peak_idx]

    # Calculate FWHM (full width at half maximum)
    half_power = 0.5 * peak_power

    # Search left from peak
    left_idx = peak_idx
    while left_idx > 0 and power_band[left_idx] >= half_power:
        left_idx -= 1

    # Search right from peak
    right_idx = peak_idx
    while right_idx < len(power_band) - 1 and power_band[right_idx] >= half_power:
        right_idx += 1

    # Linear interpolation for more accurate FWHM
    if left_idx < peak_idx and power_band[left_idx] < half_power:
        p0, p1 = power_band[left_idx], power_band[left_idx + 1]
        f0, f1 = freqs_band[left_idx], freqs_band[left_idx + 1]
        if p1 != p0:
            alpha = (half_power - p0) / (p1 - p0)
            freq_left = f0 + alpha * (f1 - f0)
        else:
            freq_left = freqs_band[left_idx]
    else:
        freq_left = freqs_band[left_idx]

    if right_idx > peak_idx and power_band[right_idx] < half_power:
        p0, p1 = power_band[right_idx - 1], power_band[right_idx]
        f0, f1 = freqs_band[right_idx - 1], freqs_band[right_idx]
        if p1 != p0:
            alpha = (half_power - p0) / (p1 - p0)
            freq_right = f0 + alpha * (f1 - f0)
        else:
            freq_right = freqs_band[right_idx]
    else:
        freq_right = freqs_band[right_idx]

    fwhm = abs(freq_right - freq_left)

    return peak_freq, fwhm


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def get_time_scale(unit: str) -> Tuple[float, str]:
    """Get time scale factor and label."""
    scales = {
        's': (1.0, 's'),
        'ms': (1e3, 'ms'),
        'us': (1e6, 'µs'),
        'ns': (1e9, 'ns'),
    }
    return scales.get(unit, (1e6, 'µs'))


def get_freq_scale(unit: str) -> Tuple[float, str]:
    """Get frequency scale factor and label."""
    scales = {
        'Hz': (1.0, 'Hz'),
        'kHz': (1e-3, 'kHz'),
        'MHz': (1e-6, 'MHz'),
        'GHz': (1e-9, 'GHz'),
    }
    return scales.get(unit, (1e-6, 'MHz'))


def power_to_db(power_linear: np.ndarray) -> np.ndarray:
    """Convert linear power to dB."""
    return 10.0 * np.log10(np.maximum(power_linear, 1e-30))


def plot_file(filepath: str, ch1: np.ndarray, ch2: Optional[np.ndarray],
              sample_rate: float, peak_freq: float, fwhm: float):
    """Plot time domain and frequency domain for one file."""

    filename = os.path.basename(filepath)
    timebase_s = decode_timebase_s(filepath)

    # Artifact removal with multiple safety checks
    skip_samples = 0
    if SKIP_INITIAL_SAMPLES and SKIP_DURATION_US > 0:
        # Calculate skip based on time duration
        skip_samples = int(SKIP_DURATION_US * 1e-6 * sample_rate)

        # Apply safety limits
        max_skip_frac = int(len(ch1) * MAX_SKIP_FRACTION)
        max_skip_keep = max(0, len(ch1) - MIN_SAMPLES_KEEP)

        # Use most restrictive limit
        skip_samples = min(skip_samples, max_skip_frac, max_skip_keep)
        skip_samples = max(0, skip_samples)

    # Apply skip to remove artifact
    ch1_clean = ch1[skip_samples:] if skip_samples > 0 else ch1

    # Time axis (always starts at 0)
    time_scale, time_unit = get_time_scale(TIME_PLOT_UNITS)
    time = np.arange(len(ch1_clean)) / sample_rate * time_scale

    # Frequency spectrum (computed on CLEAN data, not raw data)
    freqs, power = compute_spectrum(ch1_clean, sample_rate)

    # Clip to max plot frequency
    max_freq_hz = MAX_PLOT_FREQ_MHZ * 1e6
    freq_mask = freqs <= max_freq_hz
    freqs_clipped = freqs[freq_mask]
    power_clipped = power[freq_mask]

    freq_scale, freq_unit = get_freq_scale(FREQ_PLOT_UNITS)
    freqs_plot = freqs_clipped * freq_scale

    if USE_DB_SCALE:
        power_plot = power_to_db(power_clipped)
        power_label = 'Power (dB)'
    else:
        power_plot = power_clipped
        power_label = 'Power (linear)'

    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f'{filename} | Timebase: {timebase_s*1e9:.1f} ns/div | '
                 f'Sample Rate: {sample_rate/1e6:.2f} MS/s', fontsize=10)

    # Time domain plot
    ax1.plot(time, ch1_clean, linewidth=0.5)
    ax1.set_xlabel(f'Time ({time_unit})')
    ax1.set_ylabel('Amplitude (ADC counts)')
    ax1.set_title('Time Domain')
    if SHOW_GRID:
        ax1.grid(True, alpha=0.3)

    # Frequency domain plot
    ax2.plot(freqs_plot, power_plot, linewidth=0.5)
    ax2.set_xlabel(f'Frequency ({freq_unit})')
    ax2.set_ylabel(power_label)
    ax2.set_title('Frequency Spectrum')
    ax2.set_xlim(0, MAX_PLOT_FREQ_MHZ)  # freqs_plot is already in correct units

    # Mark peak and FWHM
    peak_mhz = peak_freq * freq_scale
    fwhm_khz = fwhm / 1e3

    ax2.axvline(peak_mhz, color='red', linestyle='--', linewidth=1, alpha=0.7,
                label=f'Peak: {peak_freq/1e6:.4f} MHz')

    # Add text annotation using the clipped/plotted data
    y_max = np.max(power_plot)
    ax2.text(peak_mhz, y_max,
             f'  Peak: {peak_freq/1e6:.4f} MHz\n  FWHM: {fwhm_khz:.2f} kHz',
             verticalalignment='top', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    if SHOW_GRID:
        ax2.grid(True, alpha=0.3)

    ax2.legend(loc='upper right')

    plt.tight_layout()


def plot_waterfall(all_files_data: List[Tuple[str, np.ndarray, float, float]]):
    """
    Create waterfall plot showing all spectra.

    Args:
        all_files_data: List of (filename, freqs, power, sample_rate)
    """
    if not all_files_data:
        return

    # Find common frequency axis (use shortest)
    min_len = min(len(freqs) for _, freqs, _, _ in all_files_data)

    # Build 2D array
    freq_scale, freq_unit = get_freq_scale(FREQ_PLOT_UNITS)

    freq_axis = all_files_data[0][1][:min_len] * freq_scale
    max_freq_idx = np.searchsorted(freq_axis, MAX_PLOT_FREQ_MHZ)
    freq_axis = freq_axis[:max_freq_idx]

    spectra = []
    labels = []

    for filename, freqs, power, _ in all_files_data:
        power_segment = power[:min_len][:max_freq_idx]

        if USE_DB_SCALE:
            power_db = power_to_db(power_segment)
            if WATERFALL_NORMALIZE:
                power_db = power_db - np.max(power_db)
            spectra.append(power_db)
        else:
            spectra.append(power_segment)

        labels.append(os.path.basename(filename))

    spectra_array = np.array(spectra)

    # Plot with better interpolation
    fig, ax = plt.subplots(figsize=(14, 8))

    im = ax.imshow(spectra_array, aspect='auto', origin='lower',
                   extent=[freq_axis[0], freq_axis[-1], 0, len(spectra)],
                   cmap=WATERFALL_COLORMAP, interpolation='bilinear')

    ax.set_xlabel(f'Frequency ({freq_unit})', fontsize=12)
    ax.set_ylabel('File Index', fontsize=12)
    ax.set_title('Waterfall Plot - Spectrum vs File', fontsize=14)

    # Add y-tick labels with filenames
    ax.set_yticks(np.arange(len(labels)) + 0.5)
    ax.set_yticklabels(labels, fontsize=8)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    if USE_DB_SCALE:
        cbar.set_label('Power (dB)' + (' - Normalized' if WATERFALL_NORMALIZE else ''), fontsize=11)
    else:
        cbar.set_label('Power (linear)', fontsize=11)

    if SHOW_GRID:
        ax.grid(True, alpha=0.2, color='white', linewidth=0.5)

    plt.tight_layout()


def plot_peak_tracking(peak_frequencies: List[Tuple[str, float, float]]):
    """
    Plot peak frequency vs file number.

    Args:
        peak_frequencies: List of (filename, peak_hz, fwhm_hz)
    """
    if not peak_frequencies:
        return

    filenames = [os.path.basename(f) for f, _, _ in peak_frequencies]
    peaks_mhz = np.array([p / 1e6 for _, p, _ in peak_frequencies])
    fwhm_khz = np.array([f / 1e3 for _, _, f in peak_frequencies])

    indices = np.arange(len(filenames))

    fig, ax = plt.subplots(figsize=(12, 6))

    if PEAK_TRACK_SHOW_ERROR_BARS:
        ax.errorbar(indices, peaks_mhz, yerr=fwhm_khz/1000,
                   marker=PEAK_TRACK_MARKER, capsize=5,
                   label='Peak ± FWHM')
    else:
        ax.plot(indices, peaks_mhz, marker=PEAK_TRACK_MARKER,
               linewidth=1, markersize=6, label='Peak Frequency')

    ax.set_xlabel('File Index')
    ax.set_ylabel('Peak Frequency (MHz)')
    ax.set_title('Peak Frequency Tracking Across Files')
    ax.set_xticks(indices)
    ax.set_xticklabels(filenames, rotation=45, ha='right', fontsize=8)

    if SHOW_GRID:
        ax.grid(True, alpha=0.3)

    ax.legend()
    plt.tight_layout()


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def natural_sort_key(filename: str) -> List:
    """Sort filenames naturally (1.wav, 2.wav, ..., 10.wav)."""
    import re
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', filename)]


def process_folder(folder_path: str):
    """Process all .wav files in folder."""

    # Find files
    wav_files = glob.glob(os.path.join(folder_path, '*.wav'))

    if not wav_files:
        print(f"No .wav files found in {folder_path}")
        return

    # Sort files
    if SORT_FILES_NUMERICALLY:
        wav_files = sorted(wav_files, key=lambda x: natural_sort_key(os.path.basename(x)))
    else:
        wav_files = sorted(wav_files)

    print(f"Found {len(wav_files)} files")
    print("="*80)

    # Storage for waterfall and peak tracking
    all_spectra = []
    all_peaks = []

    # Process each file
    for idx, filepath in enumerate(wav_files):
        filename = os.path.basename(filepath)
        print(f"\n[{idx+1:2d}] {filename}")

        # Decode sample rate
        sample_rate = decode_sample_rate(filepath)
        print(f"     Sample Rate: {sample_rate/1e6:.2f} MS/s")

        # Read waveform
        ch1, ch2 = read_waveform_data(filepath)
        print(f"     Samples: {len(ch1)}")

        # Compute spectrum
        freqs, power = compute_spectrum(ch1, sample_rate)

        # Find peak
        fmin = PEAK_SEARCH_MIN_MHZ * 1e6
        fmax = PEAK_SEARCH_MAX_MHZ * 1e6
        peak_freq, fwhm = find_peak_and_fwhm(freqs, power, fmin, fmax)

        print(f"     Peak: {peak_freq/1e6:.4f} MHz | FWHM: {fwhm/1e3:.2f} kHz")

        # Store for aggregate plots
        all_spectra.append((filename, freqs, power, sample_rate))
        all_peaks.append((filename, peak_freq, fwhm))

        # Individual plot
        if PLOT_INDIVIDUAL_FILES:
            plot_file(filepath, ch1, ch2, sample_rate, peak_freq, fwhm)

    # Aggregate plots
    print("\n" + "="*80)

    if PLOT_WATERFALL:
        print("Generating waterfall plot...")
        plot_waterfall(all_spectra)

    if PLOT_PEAK_TRACKING:
        print("Generating peak tracking plot...")
        plot_peak_tracking(all_peaks)

    # Summary statistics
    peak_freqs_mhz = [p/1e6 for _, p, _ in all_peaks]
    print(f"\nPeak Frequency Statistics:")
    print(f"  Mean:   {np.mean(peak_freqs_mhz):.4f} MHz")
    print(f"  Std:    {np.std(peak_freqs_mhz):.4f} MHz")
    print(f"  Min:    {np.min(peak_freqs_mhz):.4f} MHz")
    print(f"  Max:    {np.max(peak_freqs_mhz):.4f} MHz")

    print("\nDisplaying plots...")
    plt.show()


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    process_folder(INPUT_FOLDER)
