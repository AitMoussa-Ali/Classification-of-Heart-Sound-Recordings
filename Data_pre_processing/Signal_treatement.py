import numpy as np
import pandas as pd
from pathlib import Path
import soundfile as sf

from scipy.signal import butter, sosfiltfilt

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
    return shifted / amplitude_range


def split_signals_and_build(
    data: pd.DataFrame, segment_duration: int = 5, expected_sample_rate: int = 2000,
    overlap: float = 2.5, *, tail_rule: str = "end_aligned", normalisation: str = "z-score",
):
    """Normalise each filtered recording before extracting its windows."""
    if segment_duration <= 0 or not 0 <= overlap < segment_duration:
        raise ValueError("Overlap must be nonnegative and shorter than a positive window.")
    if tail_rule not in {"end_aligned", "legacy"}:
        raise ValueError(f"Unknown tail rule: {tail_rule}")
    normalizers = {"z-score": z_score_normalization, "min-max": min_max_normalization}
    if normalisation not in normalizers:
        raise ValueError(f"Unknown normalisation: {normalisation!r}. Choose 'z-score' or 'min-max'.")
    normalize = normalizers[normalisation]

    segment_size = segment_duration * expected_sample_rate
    overlap_size = int(overlap * expected_sample_rate)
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
            fs=expected_sample_rate
        )

        # 2. Recording-level normalization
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
