from __future__ import annotations

from pathlib import Path
import csv
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, firwin, filtfilt, coherence, resample_poly


# ----------------------------- user settings -----------------------------

USE_FIRST_HALF_ONLY = True
MAX_ANALYSIS_SECONDS = None       # e.g. 12.0, or None
ALIGN_SIGNALS = True
DOWNSAMPLE_TO_HZ = None           # enough for envelope modulation analysis up to 25 Hz
OCTAVE_BANDS = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
MOD_MIN_HZ = 0.25
MOD_MAX_HZ = 25.0
MIN_COHERENCE = 0.3

STIMULI_DIR = r"\Stimuli"
USE_FIRST_HALF_ONLY = True
SEARCH_MARGIN_S = 2.0          # Suchfenster für Alignment
PRE_ROLL_S = 0.05              # etwas vor dem gefundenen Start mitnehmen
POST_ROLL_S = 0.05             # etwas nach dem Stimulusende mitnehmen

# ------------------------------------------------------------------------

import re


def extract_sentence_number(filename: str) -> str:
    m = re.search(r"Satz_(\d{2})", filename)
    if not m:
        raise ValueError(f"Keine Satznummer im Dateinamen gefunden: {filename}")
    return m.group(1)


def find_stimulus_file(sentence_number: str) -> Path:
    stim_dir = Path(STIMULI_DIR)
    matches = sorted(stim_dir.glob(f"{sentence_number} *.wav"))
    if not matches:
        raise FileNotFoundError(f"Kein Stimulus für Satz_{sentence_number} gefunden.")
    return matches[0]


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    data, fs = sf.read(str(path), always_2d=True)
    data = data.mean(axis=1).astype(np.float64)
    return data, int(fs)


def resample_if_needed(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x
    from math import gcd
    g = gcd(fs_in, fs_out)
    up = fs_out // g
    down = fs_in // g
    return resample_poly(x, up, down)


def find_best_channel_and_segment(stimulus: np.ndarray, recording_stereo: np.ndarray, fs: int) -> tuple[np.ndarray, int, int]:
    """
    Wählt den Kanal mit der höchsten Korrelation zum Originalstimulus.
    Gibt zurück:
    - passenden Stimulusabschnitt am Messplatz
    - Kanalindex
    - Lag in Samples
    """
    best = None

    # Alle vorhandenen Kanäle prüfen
    for ch in range(recording_stereo.shape[1]):
        x = preprocess_channel(recording_stereo[:, ch])
        s = preprocess_channel(stimulus)

        if len(x) == 0 or len(s) == 0:
            continue

        # Suchsignal muss mindestens so lang sein wie der Stimulus
        min_needed = len(s)
        # Stimulus kann überall innerhalb des Suchfensters auftreten
        n = min(len(x), len(s) + int(round(SEARCH_MARGIN_S * fs)))

        if n < min_needed:
            continue

        x_search = x[:n]

        corr = np.correlate(x_search, s, mode="valid")
        lag = int(np.argmax(np.abs(corr)))
        score = float(np.max(np.abs(corr)))

        if best is None or score > best["score"]:
            best = {"ch": ch, "lag": lag, "score": score}

    if best is None:
        raise ValueError(
                "Kein gültiger Stimulusabschnitt gefunden – Aufnahme erste Hälfte vermutlich zu kurz, zu leise oder Stimulus nicht enthalten."
             )
    ch = best["ch"]
    lag = best["lag"]
    
    start = max(0, lag - int(round(PRE_ROLL_S * fs)))
    stop = min(len(recording_stereo), lag + len(stimulus) + int(round(POST_ROLL_S * fs)))

    segment = recording_stereo[start:stop, ch].astype(np.float64)
    if segment.size == 0:
        raise ValueError("Extrahierter Stimulusabschnitt ist leer.")
    return segment, ch, lag

def read_wav_stereo(path: Path) -> tuple[np.ndarray, int]:
    data, fs = sf.read(str(path), always_2d=True)
    if data.shape[1] < 2:
        raise ValueError("WAV is not stereo.")
    return data[:, :2].astype(np.float64), int(fs)


def normalize_peak(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    peak = np.max(np.abs(x))
    if peak < eps:
        return x.copy()
    return x / peak


def preprocess_channel(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - np.mean(x)
    x = normalize_peak(x)
    return x


def limit_to_first_half(data: np.ndarray) -> np.ndarray:
    n = data.shape[0] // 2
    return data[:n, :]


def limit_duration(data: np.ndarray, fs: int, max_seconds: float | None) -> np.ndarray:
    if max_seconds is None:
        return data
    n = min(len(data), int(round(max_seconds * fs)))
    return data[:n]


def align_by_xcorr(ref: np.ndarray, deg: np.ndarray, fs: int, max_shift_s: float = 0.5) -> tuple[np.ndarray, np.ndarray, int]:
    n = min(len(ref), len(deg))
    ref = ref[:n]
    deg = deg[:n]

    max_shift = min(int(round(max_shift_s * fs)), n - 1)
    corr = np.correlate(deg, ref, mode="full")
    lags = np.arange(-len(ref) + 1, len(deg))
    sel = (lags >= -max_shift) & (lags <= max_shift)
    lag = int(lags[sel][np.argmax(corr[sel])])

    if lag > 0:
        deg = deg[lag:]
        ref = ref[:len(deg)]
    elif lag < 0:
        ref = ref[-lag:]
        deg = deg[:len(ref)]

    n = min(len(ref), len(deg))
    return ref[:n], deg[:n], lag


def octave_band_envelope(x: np.ndarray, fs: int, fc: float) -> np.ndarray:
    nyq = fs / 2.0

    if fc < OCTAVE_BANDS[-1]:
        f1 = fc / np.sqrt(2.0)
        f2 = fc * np.sqrt(2.0)
        if f2 >= nyq:
            f2 = nyq * 0.98
        if f1 <= 0:
            f1 = 1.0
        sos = butter(6, [f1 / nyq, f2 / nyq], btype="bandpass", output="sos")
    else:
        f1 = min(fc / np.sqrt(2.0), nyq * 0.98)
        sos = butter(6, f1 / nyq, btype="highpass", output="sos")

    y = sosfiltfilt(sos, x)
    env = y ** 2

    numtaps = max(31, int(round(0.0166 * fs)))
    if numtaps % 2 == 0:
        numtaps += 1
    b = firwin(numtaps=numtaps, cutoff=25.0, fs=fs)
    env = filtfilt(b, [1.0], env)
    return env


def make_third_octave_centers(min_freq: float = MOD_MIN_HZ, max_freq: float = MOD_MAX_HZ) -> np.ndarray:
    freqs = []
    f = float(min_freq)
    while f <= max_freq * 1.0001:
        freqs.append(f)
        f *= 10 ** 0.1
    return np.array(freqs, dtype=float)


def third_octave_rms(values: np.ndarray, freqs: np.ndarray, centers: np.ndarray) -> np.ndarray:
    out = []
    for fc in centers:
        f1 = fc / (2 ** (1 / 6))
        f2 = fc * (2 ** (1 / 6))
        idx = (freqs >= f1) & (freqs <= f2)
        if not np.any(idx):
            out.append(np.nan)
        else:
            out.append(np.sqrt(np.mean(values[idx] ** 2)))
    return np.array(out, dtype=float)


def third_octave_root_sum(values: np.ndarray, freqs: np.ndarray, centers: np.ndarray) -> np.ndarray:
    out = []
    for fc in centers:
        f1 = fc / (2 ** (1 / 6))
        f2 = fc * (2 ** (1 / 6))
        idx = (freqs >= f1) & (freqs <= f2)
        if not np.any(idx):
            out.append(np.nan)
        else:
            out.append(np.sqrt(np.sum(values[idx])))
    return np.array(out, dtype=float)


def calc_sti_from_audio(reference: np.ndarray, degraded: np.ndarray, fs: int) -> float:
    ref = preprocess_channel(reference)
    deg = preprocess_channel(degraded)

    if ALIGN_SIGNALS:
        ref, deg, _ = align_by_xcorr(ref, deg, fs)

    if DOWNSAMPLE_TO_HZ is not None and fs > DOWNSAMPLE_TO_HZ:
        up = 1
        down = int(round(fs / DOWNSAMPLE_TO_HZ))
        ref = resample_poly(ref, up, down)
        deg = resample_poly(deg, up, down)
        fs = int(round(fs * up / down))

    centers = make_third_octave_centers()
    modulations = []
    coherences_13 = []

    for fc in OCTAVE_BANDS:
        ref_env = octave_band_envelope(ref, fs, fc)
        deg_env = octave_band_envelope(deg, fs, fc)

        nperseg = min(len(ref_env), max(256, 2 ** int(np.floor(np.log2(len(ref_env) // 4 if len(ref_env) >= 1024 else 256)))))
        if nperseg < 256:
            raise ValueError("Signal too short for stable STI estimate.")

        f_coh, cxy = coherence(ref_env, deg_env, fs=fs, nperseg=nperseg)
        cxy = np.clip(cxy, 0.0, 1.0)

        # Practical simplification:
        # Modulation = sqrt(Kohärenz), Kohärenz bleibt für die Maskierung erhalten
        mtf_13 = third_octave_rms(np.sqrt(cxy), f_coh, centers)
        coh_13 = third_octave_rms(cxy, f_coh, centers)

        modulations.append(mtf_13)
        coherences_13.append(coh_13)

    modulations = np.array(modulations, dtype=float)
    coherences_13 = np.array(coherences_13, dtype=float)

    mask = coherences_13 < MIN_COHERENCE
    modulations = np.clip(modulations, 1e-6, 0.99)
    snr = 10.0 * np.log10(modulations / (1.0 - modulations))
    snr = np.clip(snr, -15.0, 15.0)
    snr = np.where(mask, np.nan, snr)

    snr_counts = np.sum(~np.isnan(snr), axis=1)

    valid_octave_bands = snr_counts > 0
    if not np.any(valid_octave_bands):
        raise ValueError("No valid octave bands remain after masking.")

    octave_band_snr = np.nanmean(snr, axis=1)

    # Grundgewichte pro Oktave
    base_w = np.array([0.129, 0.143, 0.114, 0.114, 0.186, 0.171, 0.143], dtype=float)
    octave_band_snr = octave_band_snr[valid_octave_bands]
    snr_counts = snr_counts[valid_octave_bands]
    w = base_w[valid_octave_bands]
    alpha = 7.0 * (snr_counts / np.sum(snr_counts))
    sti = (np.sum(alpha * w * octave_band_snr) + 15.0) / 30.0

    return float(np.clip(sti, 0.0, 1.0))


def process_file(path: Path) -> dict:
    data, fs = read_wav_stereo(path)

    if USE_FIRST_HALF_ONLY:
        data = limit_to_first_half(data)

    sentence_number = extract_sentence_number(path.name)
    stim_path = find_stimulus_file(sentence_number)

    stimulus, fs_stim = read_wav_mono(stim_path)
    stimulus = resample_if_needed(stimulus, fs_stim, fs)

    segment, best_channel, lag = find_best_channel_and_segment(stimulus, data, fs)

    sti = calc_sti_from_audio(stimulus, segment, fs)

    return {
        "file": path.name,
        "stimulus_file": stim_path.name,
        "satz": sentence_number,
        "best_channel": best_channel + 1,
        "lag_samples": lag,
        "fs_hz": fs,
        "stimulus_seconds": len(stimulus) / fs,
        "segment_seconds": len(segment) / fs,
        "sti": sti,
    }

def main() -> None:
    folder = Path(__file__).resolve().parent
    wav_files = sorted(folder.glob("*.wav"))

    if not wav_files:
        print("No WAV files found.")
        return

    results = []
    errors = []

    for wav_path in wav_files:
        try:
            res = process_file(wav_path)
            results.append(res)
            print(f"{wav_path.name}: STI = {res['sti']:.4f}")
        except Exception as e:
            errors.append({"file": wav_path.name, "error": str(e)})
            print(f"{wav_path.name}: ERROR -> {e}")

    out_csv = folder / "sti_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file", "stimulus_file", "satz", "best_channel",
                "lag_samples", "fs_hz", "stimulus_seconds",
                "segment_seconds", "sti"
        ]
        )
        writer.writeheader()
        writer.writerows(results)

    if errors:
        err_csv = folder / "sti_errors.csv"
        with err_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "error"])
            writer.writeheader()
            writer.writerows(errors)

    print(f"\nDone. Results saved to: {out_csv}")


if __name__ == "__main__":
    main()
