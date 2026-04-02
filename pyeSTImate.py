from __future__ import annotations

from pathlib import Path
import csv
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, firwin, filtfilt, coherence, resample_poly


# ----------------------------- user settings -----------------------------

# Whether to limit the analysis to the first half of each recorded WAV file.
# Setting this to False allows the algorithm to search the entire recording
# for the stimulus.  Limiting to the first half risks excluding the stimulus
# if it starts later in the recording.
USE_FIRST_HALF_ONLY = False
MAX_ANALYSIS_SECONDS = None       # e.g. 12.0, or None
ALIGN_SIGNALS = False
DOWNSAMPLE_TO_HZ = None           # enough for envelope modulation analysis up to 25 Hz
OCTAVE_BANDS = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
MOD_MIN_HZ = 0.25
MOD_MAX_HZ = 25.0
# Coherence threshold below which modulation bins are discarded.  Higher
# thresholds (e.g. 0.5 or 0.6) produce lower STI values for acoustically
# degraded recordings by masking more modulation frequencies.  A threshold
# around 0.5 has been found to yield more realistic separation between the
# different test rooms in this dataset.
# Coherence threshold below which modulation bins are discarded.  A higher
# threshold will mask more modulation frequencies and tends to decrease the
# computed STI for recordings with poorer transmission quality.  A moderate
# threshold (e.g. 0.5) provides more differentiation between the rooms in
# our data set.
# Lower coherence threshold: a more aggressive masking of modulation bins generally
# yields lower STI values for degraded recordings.  A moderate threshold such as
# 0.5–0.6 may provide more differentiation between rooms.  Here we set it to 0.5.
MIN_COHERENCE = 0.5

# Maximum length of the stimulus (in seconds) used for alignment and STI calculation.
# If a stimulus file is longer than this duration, it will be trimmed from the
# start.  A shorter reference prevents the algorithm from incorrectly
# correlating the recorded student repetition with the original stimulus.
STIMULUS_TRIM_SECONDS: float | None = 3.0

# Directory where the original stimulus recordings reside.  Point this to the
# ``Stimuli`` subfolder relative to this script.  A relative path is used so
# that the script works regardless of the current working directory.
STIMULI_DIR = "Stimuli"

# Whether to limit the analysis to the first half of each recorded WAV file.
USE_FIRST_HALF_ONLY = True
SEARCH_MARGIN_S = 2.0          # Suchfenster für Alignment
PRE_ROLL_S = 0.05              # etwas vor dem gefundenen Start mitnehmen
POST_ROLL_S = 0.05             # etwas nach dem Stimulusende mitnehmen

# Länge des reinen Rauschsegments zu Beginn (Sekunden)
NOISE_DURATION_S: float = 0.45
# Verlängerung des Sprachsegments zur Erfassung des Nachhalls (Sekunden)
SPEECH_TAIL_S: float = 0.1

# ------------------------------------------------------------------------

import re

def calc_snr_based_sti(noise: np.ndarray, speech: np.ndarray, fs: int) -> float:
    """
    Berechnet eine STI-nahe Kennzahl aus dem Verhältnis von Signal- und Rauschleistung
    für jedes Oktavband. Zunächst werden pro Band die quadratischen Hüllkurven von
    Rauschsegment und Sprachsegment gebildet. Anschließend wird pro Band ein
    Signal-Rausch-Verhältnis bestimmt und auf die [0,1]-Skala abgebildet.
    """
    noise = preprocess_channel(noise)
    speech = preprocess_channel(speech)

    # optionales Downsampling
    if DOWNSAMPLE_TO_HZ is not None and fs > DOWNSAMPLE_TO_HZ:
        up, down = 1, int(round(fs / DOWNSAMPLE_TO_HZ))
        noise = resample_poly(noise, up, down)
        speech = resample_poly(speech, up, down)
        fs = int(round(fs * up / down))

    mtf_bands = []
    for fc in OCTAVE_BANDS:
        noise_env = octave_band_envelope(noise, fs, fc)
        speech_env = octave_band_envelope(speech, fs, fc)
        if len(noise_env) == 0 or len(speech_env) == 0:
            mtf_bands.append(np.nan)
            continue

        E_noise = float(np.mean(noise_env))
        E_speech = float(np.mean(speech_env))
        E_signal = max(E_speech - E_noise, 1e-12)
        snr_lin = E_signal / max(E_noise, 1e-12)
        snr_db = np.clip(10.0 * np.log10(snr_lin), -15.0, 15.0)
        mtf = 1.0 / (1.0 + 10.0 ** (-snr_db / 10.0))
        mtf_bands.append(mtf)

    mtf_bands = np.nan_to_num(np.array(mtf_bands, dtype=float), nan=0.0)
    w = np.array([0.129, 0.143, 0.114, 0.114, 0.186, 0.171, 0.143], dtype=float)
    return float(np.clip(np.sum(w * mtf_bands), 0.0, 1.0))

def calc_snr_coh_sti(reference: np.ndarray, noise: np.ndarray, speech: np.ndarray, fs: int) -> float:
    """
    Kombiniert Hüllkurven-Kohärenz (zwischen Referenzstimulus und Aufnahme) mit dem
    Signal-Rausch-Verhältnis. Für jedes Oktavband wird zunächst die
    Kohärenz-basierte Modulationsübertragung (MTF) bestimmt. Parallel dazu wird
    aus den quadratischen Hüllkurven das Energieverhältnis zwischen Signal+Rauschen
    und Rauschen berechnet. Das produkt der beiden Beiträge ergibt den MTF je Band,
    der anschließend mit IEC-Gewichten gemittelt wird.
    """
    ref = preprocess_channel(reference)
    noise = preprocess_channel(noise)
    speech = preprocess_channel(speech)

    # optionales Downsampling
    if DOWNSAMPLE_TO_HZ is not None and fs > DOWNSAMPLE_TO_HZ:
        up, down = 1, int(round(fs / DOWNSAMPLE_TO_HZ))
        ref    = resample_poly(ref, up, down)
        noise  = resample_poly(noise, up, down)
        speech = resample_poly(speech, up, down)
        fs = int(round(fs * up / down))

    centers = make_third_octave_centers()
    mtf_bands = []
    for fc in OCTAVE_BANDS:
        ref_env   = octave_band_envelope(ref,    fs, fc)
        noise_env = octave_band_envelope(noise,  fs, fc)
        speech_env= octave_band_envelope(speech, fs, fc)

        if min(len(ref_env), len(noise_env), len(speech_env)) < 256:
            mtf_bands.append(np.nan)
            continue

        # Kohärenz (Modulationsübertragung ohne Rauschen)
        nperseg = min(len(ref_env), max(256, 2 ** int(np.floor(
            np.log2(len(ref_env) // 4 if len(ref_env) >= 1024 else 256)))))
        f_coh, cxy = coherence(ref_env, speech_env, fs=fs, nperseg=nperseg)
        cxy = np.clip(cxy, 0.0, 1.0)
        mtf_env = third_octave_rms(cxy, f_coh, centers)
        mtf_env_mean = float(np.nanmean(mtf_env)) if np.any(np.isfinite(mtf_env)) else 0.0

        # Rauschbeitrag
        E_noise  = float(np.mean(noise_env))
        E_speech = float(np.mean(speech_env))
        E_signal = max(E_speech - E_noise, 1e-12)
        snr_lin  = E_signal / max(E_noise, 1e-12)
        snr_mtf  = snr_lin / (1.0 + snr_lin)

        mtf_bands.append(mtf_env_mean * snr_mtf)

    mtf_bands = np.nan_to_num(np.array(mtf_bands, dtype=float), nan=0.0)
    w = np.array([0.129, 0.143, 0.114, 0.114, 0.186, 0.171, 0.143], dtype=float)
    return float(np.clip(np.sum(w * mtf_bands), 0.0, 1.0))

def extract_sentence_number(filename: str) -> str:
    m = re.search(r"Satz_(\d{2})", filename)
    if not m:
        raise ValueError(f"Keine Satznummer im Dateinamen gefunden: {filename}")
    return m.group(1)


def find_stimulus_file(sentence_number: str) -> Path:
    # Search for the stimulus file inside the `Stimuli` directory located next
    # to this script.  Using ``__file__`` here makes the lookup independent of
    # the current working directory when the script is invoked.
    stim_dir = Path(__file__).resolve().parent / STIMULI_DIR
    matches = sorted(stim_dir.glob(f"{sentence_number} *.wav"))
    if not matches:
        raise FileNotFoundError(f"Kein Stimulus für Satz_{sentence_number} gefunden.")
    return matches[0]


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    data, fs = sf.read(str(path), always_2d=True)
    data = data.mean(axis=1).astype(np.float64)
    return data, int(fs)

# --- Helper functions ----------------------------------------------------

def detect_speech_bounds(signal: np.ndarray, fs: int, noise_offset_s: float = 0.0, threshold_ratio: float = 0.05) -> tuple[int, int]:
    """
    Detect the start and end sample indices of the main speech portion within
    a stimulus signal.  The detection is based on a simple amplitude
    threshold: the first and last samples whose absolute value exceed a
    fraction of the maximum absolute value.  An optional ``noise_offset_s``
    allows ignoring an initial segment (e.g. an excitation sweep or noise) when
    searching for the start.  ``threshold_ratio`` defines the fraction of
    the peak amplitude used as the threshold.

    Parameters
    ----------
    signal: np.ndarray
        Mono audio array.
    fs: int
        Sampling rate in Hz.
    noise_offset_s: float
        Duration in seconds to skip before searching for the start.
    threshold_ratio: float
        Fraction of the maximum absolute sample value used as threshold.

    Returns
    -------
    (start_idx, end_idx) : tuple of ints
        Start and end indices of the detected speech segment.
    """
    abs_sig = np.abs(signal)
    if abs_sig.size == 0:
        return 0, len(signal)
    max_val = np.max(abs_sig)
    if max_val == 0:
        return 0, len(signal)
    thresh = threshold_ratio * max_val
    start_search_idx = int(round(noise_offset_s * fs))
    # Bound index to array length
    if start_search_idx >= len(signal):
        start_search_idx = 0
    # Find first sample above threshold after noise_offset_s
    start_idx = start_search_idx
    for i in range(start_search_idx, len(signal)):
        if abs_sig[i] >= thresh:
            start_idx = i
            break
    # Find last sample above threshold scanning backwards
    end_idx = len(signal)
    for i in range(len(signal) - 1, -1, -1):
        if abs_sig[i] >= thresh:
            end_idx = i + 1  # slice endpoint is exclusive
            break
    # Ensure valid ordering
    if end_idx <= start_idx:
        start_idx = 0
        end_idx = len(signal)
    return start_idx, end_idx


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
    Find the channel and segment within ``recording_stereo`` that best match the
    provided stimulus.  The function performs a cross-correlation between
    each channel of the recording and the stimulus (both preprocessed) over
    the entire available length and selects the channel/lag with the highest
    absolute correlation.  It then extracts a segment of the recording of the
    same length as the stimulus (or shorter if the recording ends before
    the full stimulus length) starting at the detected lag.  A small
    preroll/postroll can be added via ``PRE_ROLL_S``/``POST_ROLL_S``.

    Returns a tuple consisting of the extracted segment (matching the
    stimulus length or trimmed), the channel index (0-based), and the lag in
    samples.  If no valid correlation peak is found, a ``ValueError`` is
    raised.
    """
    if stimulus.size == 0:
        raise ValueError("Stimulus is empty.")

    # Preprocess the stimulus once outside the loop
    s = preprocess_channel(stimulus)
    if len(s) == 0:
        raise ValueError("Stimulus contains no valid samples after preprocessing.")

    # Determine which microphone channel is the far microphone based on signal
    # energy.  The near microphone placed at the loudspeaker will generally
    # record a much higher RMS level than the far microphone.  We choose the
    # channel with the lower RMS as the far channel to be used for STI.
    energies = [float(np.sqrt(np.mean(recording_stereo[:, ch] ** 2))) for ch in range(recording_stereo.shape[1])]
    # Index of far channel (lowest RMS).  If both channels have identical
    # energy, choose the second channel by default (index 1).
    if energies[0] < energies[1]:
        far_ch = 0
    elif energies[1] < energies[0]:
        far_ch = 1
    else:
        far_ch = 1

    x_raw = recording_stereo[:, far_ch]
    x = preprocess_channel(x_raw)
    # Compute cross-correlation between the far-channel recording and the
    # stimulus to find the alignment lag.  When the recording is shorter
    # than the stimulus we swap the signals to ensure a valid correlation.
    if len(x) < len(s):
        corr = np.correlate(s, x, mode="valid")
        lag = -int(np.argmax(np.abs(corr)))
    else:
        corr = np.correlate(x, s, mode="valid")
        lag = int(np.argmax(np.abs(corr)))

    # Clip lag to non-negative range
    if lag < 0:
        lag = 0

    x_len = len(x_raw)
    s_len = len(stimulus)

    # Determine start/stop indices for the segment, adding preroll/postroll
    start = max(0, lag - int(round(PRE_ROLL_S * fs)))
    # Base stop index at the end of the stimulus overlap
    stop = lag + s_len + int(round(POST_ROLL_S * fs))
    if stop > x_len:
        stop = x_len

    segment = recording_stereo[start:stop, far_ch].astype(np.float64)
    if segment.size == 0:
        raise ValueError("Extrahierter Stimulusabschnitt ist leer.")
    return segment, far_ch, lag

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
    """
    Apply minimal preprocessing to an audio channel.  The original
    implementation normalised each channel to unit peak amplitude, which
    removed legitimate level differences between the reference and degraded
    signals.  Those level differences can carry useful information about the
    transmission path (e.g. distance attenuation, reverberation and noise).
    Therefore this function now simply converts the data to float and
    removes any DC offset, without further normalisation.
    """
    x = x.astype(np.float64)
    # Remove DC offset
    x = x - np.mean(x)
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
        # Use the raw coherence as modulation.  This avoids taking the
        # square root of the coherence, which tended to overestimate the
        # modulation transfer in earlier versions of this script.  Using the
        # raw coherence as a proxy for the modulation transfer typically
        # yields lower STI values and provides more dynamic range between
        # good and poor transmission conditions.  The same coherence array
        # ``cxy`` is also used for masking.
        mtf_13 = third_octave_rms(cxy, f_coh, centers)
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

    # 1) Originalstimulus laden und echte Sprachgrenzen bestimmen
    stimulus_raw, fs_stim = read_wav_mono(stim_path)
    stim_start_idx, stim_end_idx = detect_speech_bounds(
        stimulus_raw,
        fs_stim,
        noise_offset_s=0.3,
        threshold_ratio=0.05
    )

    stim_speech = stimulus_raw[stim_start_idx:stim_end_idx]
    stim_duration_s = len(stim_speech) / fs_stim

    # Für kohärenz-/referenzbasierte Verfahren auf Aufnahme-Samplerate bringen
    stimulus_resampled = resample_if_needed(stim_speech, fs_stim, fs)

    # 2) Kanalidentifikation: leiser Kanal = Fernmikrofon
    rms_ch0 = float(np.sqrt(np.mean(data[:, 0] ** 2)))
    rms_ch1 = float(np.sqrt(np.mean(data[:, 1] ** 2)))

    if rms_ch0 <= rms_ch1:
        far_channel = 0
    else:
        far_channel = 1

    # 3) Rauschsegment: erste 0,45 s
    noise_samples = int(round(NOISE_DURATION_S * fs))
    noise_samples = min(noise_samples, data.shape[0])
    noise_segment = data[:noise_samples, far_channel].astype(np.float64)

    # 4) Nutzsegment:
    #    Start = 0,45 s
    #    Ende  = 0,45 s + Stimulusdauer + Nachhallzugabe
    speech_start = noise_samples
    speech_len = int(round((stim_duration_s + SPEECH_TAIL_S) * fs))
    speech_end = min(speech_start + speech_len, data.shape[0])

    speech_segment = data[speech_start:speech_end, far_channel].astype(np.float64)

    # 5) STI-nahe Bewertung
    # Variante A: nur SNR-basiert
    # sti = calc_snr_based_sti(noise_segment, speech_segment, fs)

    # Variante B: Referenz + Rauschen + Nutzsignal kombiniert
    if len(noise_segment) == 0 or len(speech_segment) == 0 or len(stimulus_resampled) == 0:
        sti = 0.0
    else:
        sti = calc_snr_coh_sti(
            stimulus_resampled,
            noise_segment,
            speech_segment,
            fs
        )

    return {
        "file": path.name,
        "stimulus_file": stim_path.name,
        "satz": sentence_number,
        "far_channel": far_channel + 1,
        "fs_hz": fs,
        "stimulus_seconds": float(len(stimulus_resampled)) / float(fs),
        "segment_seconds": float(len(speech_segment)) / float(fs),
        "sti": float(np.clip(sti, 0.0, 1.0)),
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
                "file", "stimulus_file", "satz", "far_channel",
                "fs_hz", "stimulus_seconds",
                "segment_seconds", "sti"
            ],
            delimiter=';'
        )
        writer.writeheader()
        for row in results:
            row["sti"] = f"{row['sti']:.4f}".replace('.', ',')
            row["stimulus_seconds"] = f"{row['stimulus_seconds']:.3f}".replace('.', ',')
            row["segment_seconds"] = f"{row['segment_seconds']:.3f}".replace('.', ',')

            writer.writerow(row)

    if errors:
        err_csv = folder / "sti_errors.csv"
        with err_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "error"])
            writer.writeheader()
            writer.writerows(errors)

    print(f"\nDone. Results saved to: {out_csv}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Debug helper
#
# The following function can be used during debugging to visualise time signals.
# It generates a simple waveform plot of a one-dimensional numpy array and
# saves it as a PNG file.  The x-axis is time in seconds and the y-axis is
# amplitude.  Usage example:
#
#    from pyeSTImate import plot_signal
#    data, fs = soundfile.read('myrecording.wav')
#    plot_signal(data[:,0], fs, title='Channel 1', outfile='ch1.png')
#
# The function returns the path to the saved image file.

def plot_signal(x: np.ndarray, fs: int, title: str = "signal", outfile: str = "signal_plot.png") -> str:
    """Save a waveform plot of a signal to an image file.

    Parameters
    ----------
    x: np.ndarray
        1D array containing the signal samples.
    fs: int
        Sampling rate in Hz.
    title: str
        Title of the plot.
    outfile: str
        Filename for the saved PNG image.

    Returns
    -------
    str
        The filename of the saved image.
    """
    import matplotlib.pyplot as plt
    t = np.arange(len(x), dtype=float) / float(fs)
    plt.figure(figsize=(10, 4))
    plt.plot(t, x)
    plt.title(title)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()
    return outfile
