"""
test_pipeline.py
==================
Generates SYNTHETIC voice audio with controlled, known acoustic
properties (jitter, shimmer, pause structure) and runs it through
voice_biomarkers.py to verify the pipeline behaves correctly before
shipping. Not part of the deployed app -- a build-time sanity check.

Note on validation approach: because jitter/shimmer are computed on
WINDOWED pitch/amplitude estimates (not raw per-cycle values), exact
numeric recovery of injected values isn't expected -- windowing
smooths cycle-to-cycle detail. What we validate instead is DIRECTION:
a synthetic voice with deliberately higher injected instability must
produce a measurably higher computed jitter/shimmer than one with
lower injected instability. That's the property the real app depends on.
"""

import numpy as np
import soundfile as sf
import tempfile
import os
from voice_biomarkers import analyze_voice, compute_pause_metrics, compute_speech_rate_variability

SR = 22050


def generate_voice_cycle(period_s, amplitude, sr, n_harmonics=6):
    """One glottal-pulse-like cycle: sum of harmonics with 1/k falloff."""
    n_samples = max(int(period_s * sr), 2)
    t = np.arange(n_samples) / sr
    f0 = 1.0 / period_s
    cycle = np.zeros(n_samples)
    for k in range(1, n_harmonics + 1):
        cycle += (1.0 / k) * np.sin(2 * np.pi * f0 * k * t)
    peak = np.max(np.abs(cycle))
    if peak > 0:
        cycle = cycle / peak * amplitude
    return cycle


def generate_synthetic_voice(mean_f0, jitter_d_ratio, mean_amp, shimmer_a_ratio, n_cycles, sr=SR):
    """
    Build a synthetic voiced signal with deterministic alternating
    period/amplitude perturbation, giving an exact, controllable
    target jitter/shimmer (in the idealized per-cycle sense; the
    pipeline's windowed estimate will differ, see module docstring).
    """
    mean_period = 1.0 / mean_f0
    d = jitter_d_ratio * mean_period
    a = shimmer_a_ratio * mean_amp
    chunks = []
    for i in range(n_cycles):
        period = mean_period + (d if i % 2 == 0 else -d)
        amp = mean_amp + (a if i % 2 == 0 else -a)
        chunks.append(generate_voice_cycle(period, amp, sr))
    voice = np.concatenate(chunks)
    # Add a touch of broadband noise -- pure harmonic tones are unrealistically
    # clean and can confuse pitch trackers tuned for real voice statistics.
    voice += np.random.normal(0, 0.01, len(voice))
    target_jitter_pct = 200 * jitter_d_ratio
    target_shimmer_pct = 200 * shimmer_a_ratio
    return voice, target_jitter_pct, target_shimmer_pct


def save_temp_wav(y, sr):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(tmp.name, y, sr)
    return tmp.name


def test_jitter_shimmer_direction():
    print("=== Jitter/Shimmer direction test ===")
    low_voice, low_j_target, low_s_target = generate_synthetic_voice(
        mean_f0=150, jitter_d_ratio=0.003, mean_amp=0.5, shimmer_a_ratio=0.01, n_cycles=450
    )
    high_voice, high_j_target, high_s_target = generate_synthetic_voice(
        mean_f0=150, jitter_d_ratio=0.03, mean_amp=0.5, shimmer_a_ratio=0.08, n_cycles=450
    )

    low_path = save_temp_wav(low_voice, SR)
    high_path = save_temp_wav(high_voice, SR)

    low_result = analyze_voice(low_path)
    high_result = analyze_voice(high_path)

    print(f"  Low condition  -- target jitter ~{low_j_target:.2f}%, computed: {low_result['jitter_pct']}")
    print(f"  High condition -- target jitter ~{high_j_target:.2f}%, computed: {high_result['jitter_pct']}")
    print(f"  Low condition  -- target shimmer ~{low_s_target:.2f}%, computed: {low_result['shimmer_pct']}")
    print(f"  High condition -- target shimmer ~{high_s_target:.2f}%, computed: {high_result['shimmer_pct']}")

    assert low_result["jitter_pct"] is not None, "jitter should be computable on synthetic voice"
    assert high_result["jitter_pct"] is not None, "jitter should be computable on synthetic voice"
    assert high_result["jitter_pct"] > low_result["jitter_pct"], (
        f"High-jitter condition should score higher jitter than low ({high_result['jitter_pct']} vs {low_result['jitter_pct']})"
    )

    assert low_result["shimmer_pct"] is not None, "shimmer should be computable on synthetic voice"
    assert high_result["shimmer_pct"] is not None, "shimmer should be computable on synthetic voice"
    assert high_result["shimmer_pct"] > low_result["shimmer_pct"], (
        f"High-shimmer condition should score higher shimmer than low ({high_result['shimmer_pct']} vs {low_result['shimmer_pct']})"
    )

    os.remove(low_path)
    os.remove(high_path)
    print("  PASSED\n")


def test_pause_ratio():
    print("=== Pause ratio test ===")
    voice_chunk, _, _ = generate_synthetic_voice(
        mean_f0=150, jitter_d_ratio=0.005, mean_amp=0.5, shimmer_a_ratio=0.02, n_cycles=300
    )
    silence_1s = np.zeros(SR)

    # Pattern: voice, silence, voice, silence -> known pause ratio
    full = np.concatenate([voice_chunk, silence_1s, voice_chunk, silence_1s])
    voice_dur = len(voice_chunk) / SR
    total_dur = len(full) / SR
    expected_pause_ratio = (2 * 1.0) / total_dur

    pause_info = compute_pause_metrics(full, SR, top_db=30)
    print(f"  Expected pause ratio: {expected_pause_ratio:.3f}, computed: {pause_info['pause_ratio']:.3f}")

    assert abs(pause_info["pause_ratio"] - expected_pause_ratio) < 0.12, (
        f"Computed pause ratio {pause_info['pause_ratio']:.3f} too far from expected {expected_pause_ratio:.3f}"
    )
    print("  PASSED\n")


def test_rate_variability_direction():
    print("=== Speech rate variability direction test ===")
    short_voice, _, _ = generate_synthetic_voice(150, 0.005, 0.5, 0.02, n_cycles=150)  # ~1s
    silence_gap = np.zeros(int(0.4 * SR))

    # Regular pattern: same-length bursts -> low CV
    regular = np.concatenate([short_voice, silence_gap] * 6)

    # Irregular pattern: alternating short/long bursts -> high CV
    long_voice, _, _ = generate_synthetic_voice(150, 0.005, 0.5, 0.02, n_cycles=450)  # ~3s
    irregular_chunks = []
    for i in range(6):
        irregular_chunks.append(short_voice if i % 2 == 0 else long_voice)
        irregular_chunks.append(silence_gap)
    irregular = np.concatenate(irregular_chunks)

    regular_pauses = compute_pause_metrics(regular, SR, top_db=30)
    irregular_pauses = compute_pause_metrics(irregular, SR, top_db=30)

    regular_cv = compute_speech_rate_variability(regular_pauses["intervals"], SR)
    irregular_cv = compute_speech_rate_variability(irregular_pauses["intervals"], SR)

    print(f"  Regular-duration bursts CV: {regular_cv:.1f}%")
    print(f"  Irregular-duration bursts CV: {irregular_cv:.1f}%")

    assert regular_cv is not None and irregular_cv is not None
    assert irregular_cv > regular_cv, "Irregular burst durations should show higher rate-variability CV"
    print("  PASSED\n")


if __name__ == "__main__":
    test_jitter_shimmer_direction()
    test_pause_ratio()
    test_rate_variability_direction()
    print("ALL PIPELINE CHECKS PASSED")
