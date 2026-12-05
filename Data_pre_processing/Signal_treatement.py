import numpy as np
import pandas as pd
from pathlib import Path
from math import gcd
import soundfile as sf

from scipy.signal import butter, resample_poly, sosfiltfilt

def bandpass_filter(signal, lowcut=25, highcut=400, fs=2000, order=4):
    sos = butter(
        order,
        [lowcut, highcut],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, signal)

base_path = Path(__file__).resolve().parents[1] / "Dataset"

def z_score_normalization(signal, eps=1e-8):
    mean = np.mean(signal)
    std = np.std(signal)

    signal = (signal - mean) / (std + eps)

    return signal

def min_max_normalization(signal):
    shifted = signal - signal.min()
    amplitude_range = shifted.max()
    if amplitude_range == 0:
        return shifted
    return 2 * (shifted / amplitude_range) - 1


def split_signals_and_build(
    data: pd.DataFrame, segment_duration: int = 5, expected_sample_rate: int = 2000,
    overlap: float = 2.5, *, tail_rule: str = "end_aligned", normalisation: str = "z-score",
    target_sample_rate: int | None = None,
):
    """Filter, optionally resample, and normalise each recording before windowing."""
    if segment_duration <= 0 or not 0 <= overlap < segment_duration:
        raise ValueError("Overlap must be nonnegative and shorter than a positive window.")
    if tail_rule not in {"end_aligned", "legacy"}:
        raise ValueError(f"Unknown tail rule: {tail_rule}")
    normalizers = {"z-score": z_score_normalization, "min-max": min_max_normalization}
    if normalisation not in normalizers:
        raise ValueError(f"Unknown normalisation: {normalisation!r}. Choose 'z-score' or 'min-max'.")
    normalize = normalizers[normalisation]

    if target_sample_rate is None:
        target_sample_rate = expected_sample_rate
    if not 800 < target_sample_rate <= expected_sample_rate:
        raise ValueError("Target sample rate must exceed 800 Hz and be no higher than the input rate.")
    divisor = gcd(expected_sample_rate, target_sample_rate)
    up = target_sample_rate // divisor
    down = expected_sample_rate // divisor
    segment_size = segment_duration * target_sample_rate
    overlap_size = int(overlap * target_sample_rate)
    hop = segment_size - overlap_size
    
    segments_data = []

    for _, row in data.iterrows():
        path = Path(base_path) / row["folder name"] / (row["file"] + ".wav")

        signal, sample_rate = sf.read(path)

        # Ensure the recording has the expected sampling rate
        if sample_rate != expected_sample_rate:
            raise ValueError(
                f"{path}: expected {expected_sample_rate} Hz, "
                f"got {sample_rate} Hz"
            )
        if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
            raise ValueError(f"{path}: expected nonempty, finite mono audio")

        # 1. Filtering
        signal = bandpass_filter(
            signal,
            lowcut=25,
            highcut=400,
            fs=sample_rate
        )

        # 2. Polyphase resampling applies an anti-aliasing low-pass before decimation.
        if up != down:
            signal = resample_poly(signal, up, down)

        # 3. Recording-level normalization
        signal = normalize(signal)

        if tail_rule == "legacy":
            starts = range(0, len(signal), hop)
        else:
            last_start = max(0, len(signal) - segment_size)
            starts = list(range(0, last_start + 1, hop))
            if starts[-1] != last_start:
                starts.append(last_start)

        for start in starts:
            segment = signal[start:start + segment_size]

            original_length = len(segment)

            if original_length < segment_size:
                segment = np.pad(
                    segment,
                    (0, segment_size - original_length),
                    mode="constant",
                    constant_values=0
                )

            segments_data.append({
                "file": row["file"],
                "class": row["class"],
                "sure": row["sure"],
                "folder name": row["folder name"],
                "start_sample": start,
                "valid_samples": original_length,
                "signal": segment,
            })

    return pd.DataFrame(segments_data, columns=[
        "file", "class", "sure", "folder name", "start_sample", "valid_samples", "signal",
    ])
