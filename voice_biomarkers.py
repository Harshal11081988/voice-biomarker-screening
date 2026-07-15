"""
voice_biomarkers.py
=====================
Extracts acoustic voice biomarkers studied in speech science and
neurological voice research: jitter (pitch instability), shimmer
(amplitude instability), pause structure, and speech rate variability.

These four measures are genuinely used in published research on
Parkinson's disease, depression-related psychomotor slowing, and
vocal fold pathology -- but this module computes RAW ACOUSTIC
MEASUREMENTS ONLY. It does not, and should not, output a diagnosis,
a named-condition risk score, or any "you may have X" style result.
See README for the full rationale.

⚠️ Research-inspired educational tool, not a medical device or
diagnostic aid. Cannot detect, screen for, or rule out any condition.
"""

import numpy as np
import librosa

TARGET_SR = 22050
FMIN = 65   # Hz, covers low male voices
FMAX = 400  # Hz, covers high female/child voices


def load_audio(path, target_sr=TARGET_SR):
    """Load an audio file, resampled to a consistent sample rate, mono."""
    y, sr = librosa.load(path, sr=target_sr, mono=True)
    if len(y) < sr * 2:
        raise ValueError("Recording too short (need at least 2 seconds of audio).")
    return y, sr


def extract_f0_contour(y, sr, fmin=FMIN, fmax=FMAX):
    """
    Estimate the fundamental frequency (pitch) contour using the
    probabilistic YIN algorithm (librosa.pyin) -- a well-established,
    fully local pitch tracker requiring no external model download.

    Returns:
        f0: array of F0 values per frame (NaN where unvoiced)
        voiced_flag: boolean array, True where a pitch was detected
        times: time (s) of each frame center
    """
    f0, voiced_flag, voiced_prob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr)
    times = librosa.times_like(f0, sr=sr)
    return f0, voiced_flag, times


def compute_jitter(f0, voiced_flag):
    """
    Jitter (local, %): average absolute difference between consecutive
    pitch-period lengths, divided by the average period, expressed as
    a percentage. Computed only over consecutive VOICED frames (a gap
    into/out of silence isn't a real pitch perturbation).

    Returns None if there isn't enough continuous voiced signal.
    """
    valid = voiced_flag & ~np.isnan(f0) & (f0 > 0)
    periods = []
    prev_voiced = False
    for i in range(len(f0)):
        if valid[i]:
            period = 1.0 / f0[i]
            if prev_voiced:
                periods.append(period)
            else:
                periods.append(period)
            prev_voiced = True
        else:
            prev_voiced = False
            periods.append(None)

    # Build consecutive-voiced period pairs only
    diffs = []
    period_vals = []
    for i in range(1, len(periods)):
        if periods[i] is not None and periods[i - 1] is not None:
            diffs.append(abs(periods[i] - periods[i - 1]))
            period_vals.append(periods[i])

    if len(diffs) < 5:
        return None

    mean_period = np.mean(period_vals)
    jitter_pct = (np.mean(diffs) / mean_period) * 100.0
    return float(jitter_pct)


def compute_shimmer(y, sr, f0, voiced_flag, times, frame_length=2048, hop_length=512):
    """
    Shimmer (local, %): average absolute difference between consecutive
    cycle-amplitude estimates, divided by the average amplitude,
    expressed as a percentage.

    Amplitude is sampled using an RMS window sized to roughly ONE pitch
    period (derived from the detected mean F0), not the F0 contour's
    own (much coarser) frame spacing -- shimmer is a cycle-to-cycle
    phenomenon, and a window spanning many cycles (as pyin's default
    ~93ms analysis frame does) averages the perturbation away before
    it can be measured.
    """
    valid_f0 = f0[voiced_flag & ~np.isnan(f0) & (f0 > 0)]
    if len(valid_f0) < 5:
        return None
    mean_f0 = float(np.median(valid_f0))

    period_samples = max(int(round(sr / mean_f0)), 8)
    cycle_hop = period_samples
    cycle_frame = period_samples * 2  # slight overlap smooths noise without losing cycle resolution

    amp = librosa.feature.rms(y=y, frame_length=cycle_frame, hop_length=cycle_hop)[0]
    amp_times = librosa.times_like(amp, sr=sr, hop_length=cycle_hop)

    # Restrict to the time range actually covered by voiced speech, so
    # silence at the start/end doesn't dilute the perturbation estimate.
    voiced_times = times[voiced_flag & ~np.isnan(f0) & (f0 > 0)]
    if len(voiced_times) == 0:
        return None
    in_range = (amp_times >= voiced_times.min()) & (amp_times <= voiced_times.max())
    amp_voiced = amp[in_range]

    if len(amp_voiced) < 6:
        return None

    diffs = np.abs(np.diff(amp_voiced))
    mean_amp = np.mean(amp_voiced)
    if mean_amp <= 0:
        return None
    shimmer_pct = (np.mean(diffs) / mean_amp) * 100.0
    return float(shimmer_pct)


def compute_pause_metrics(y, sr, top_db=30):
    """
    Detect voiced (non-silent) vs. paused segments using an energy
    threshold, and summarize pause structure.

    Returns:
        pause_ratio: fraction of total duration that is silence/pause
        num_pauses: number of distinct pause segments
        voiced_duration_s, total_duration_s
    """
    intervals = librosa.effects.split(y, top_db=top_db)
    total_duration = len(y) / sr
    voiced_duration = sum((end - start) for start, end in intervals) / sr
    pause_duration = total_duration - voiced_duration
    pause_ratio = pause_duration / total_duration if total_duration > 0 else 0.0
    num_pauses = max(len(intervals) - 1, 0)

    return {
        "pause_ratio": float(pause_ratio),
        "num_pauses": int(num_pauses),
        "voiced_duration_s": float(voiced_duration),
        "total_duration_s": float(total_duration),
        "intervals": intervals,
    }


def compute_speech_rate_variability(intervals, sr):
    """
    Approximate speech rate variability using the coefficient of
    variation (SD/mean) of voiced-segment durations -- a proxy for how
    consistent speech "chunks" are, which relates to articulation
    rate regularity. Not a syllable-level rate measure.

    Returns None if fewer than 3 voiced segments were found.
    """
    if len(intervals) < 3:
        return None
    durations = [(end - start) / sr for start, end in intervals]
    mean_dur = np.mean(durations)
    if mean_dur <= 0:
        return None
    cv = (np.std(durations) / mean_dur) * 100.0
    return float(cv)


# NOTE ON THESE NUMBERS: this implementation's jitter/shimmer are computed
# from windowed pitch/amplitude estimates, not true pitch-synchronous cycle
# marking (which is what clinical tools like Praat use). Validation against
# synthetic audio with a KNOWN 10x jitter/shimmer difference showed this
# pipeline's computed values come out systematically much smaller than -- and
# not linearly comparable to -- standard clinical reference thresholds.
# CONCLUSION: do not compare these numbers to published clinical cutoffs.
# They ARE valid for comparing your own recordings against each other over
# time (same pipeline, same bias, so relative change is meaningful), which
# is the intended use of this tool. Absolute clinical bands are omitted
# from the UI for this reason -- see README for the full explanation.
REFERENCE_BANDS = {
    "jitter_pct": {"label": "Jitter (pitch stability)"},
    "shimmer_pct": {"label": "Shimmer (amplitude stability)"},
}


def analyze_voice(path):
    """
    Run the full pipeline on an audio file and return a summary dict.
    Any metric that couldn't be reliably computed is returned as None
    with the reason left for the caller/UI to explain.
    """
    y, sr = load_audio(path)
    f0, voiced_flag, times = extract_f0_contour(y, sr)

    jitter_pct = compute_jitter(f0, voiced_flag)
    shimmer_pct = compute_shimmer(y, sr, f0, voiced_flag, times)
    pause_info = compute_pause_metrics(y, sr)
    rate_cv = compute_speech_rate_variability(pause_info["intervals"], sr)

    voiced_ratio = np.sum(voiced_flag) / len(voiced_flag) if len(voiced_flag) > 0 else 0.0

    return {
        "jitter_pct": jitter_pct,
        "shimmer_pct": shimmer_pct,
        "pause_ratio": pause_info["pause_ratio"],
        "num_pauses": pause_info["num_pauses"],
        "voiced_duration_s": pause_info["voiced_duration_s"],
        "total_duration_s": pause_info["total_duration_s"],
        "rate_variability_cv": rate_cv,
        "voiced_ratio": float(voiced_ratio),
        "f0": f0,
        "voiced_flag": voiced_flag,
        "times": times,
        "y": y,
        "sr": sr,
    }
