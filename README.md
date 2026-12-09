# FNIRSI DPOS350P waveform decoder

Decodes the `.wav` waveform files saved by the FNIRSI DPOS350P handheld oscilloscope (they are not audio files)
and turns them into calibrated time traces and spectra.

## What it does

- Reads the 200-byte header (50 big-endian `uint32` words): data offset, data length, timebase, CH2 enable and
  mode codes.
- Reads the samples (little-endian `int16` ADC counts). When CH2 is on, the two channels are interleaved.
- Works out the sample rate as $f_s = N / (10 \cdot t_{div})$ (ten visible divisions), then applies an
  empirical per-mode correction measured against a 10 MHz reference.
- Skips the trigger artifact at the start of each capture (about 0.5 µs, capped so the FFT keeps at least
  1000 samples).
- Runs a Hann-windowed FFT and reports the peak frequency and FWHM inside a search window (5–15 MHz by default).
- Plots each file (trace and spectrum), a waterfall across all files, and the peak frequency against file number.

## Usage

```
pip install numpy matplotlib
python decoding.py
```

Set `INPUT_FOLDER` at the top of `decoding.py` to the folder of `.wav` files copied from the scope. Every option
(search window, FFT window, dB scale, units, which plots to draw) is a constant in the configuration block at the
top of the file.

## Limitations

The calibration table covers the timebases and modes measured so far. Check any other setting against a known
reference before trusting absolute frequencies.
