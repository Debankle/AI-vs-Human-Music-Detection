import librosa
import numpy as np

from aihumanmusic.extraction.mels import ExtractionConfig

N_CONTRAST_BANDS = 6


def _summarise(name: str, values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError(f"{name} has no finite values.")
    q10, median, q90 = np.quantile(values, [0.10, 0.50, 0.90])
    return {
        f"{name}_mean": float(np.mean(values, dtype=np.float64)),
        f"{name}_std": float(np.std(values, dtype=np.float64)),
        f"{name}_q10": float(q10),
        f"{name}_median": float(median),
        f"{name}_q90": float(q90),
    }


def compute_features(waveform: np.ndarray, cfg: ExtractionConfig) -> dict[str, float]:
    sr, n_fft, hop = cfg.sample_rate, cfg.n_fft, cfg.hop_length
    spectrum = np.abs(librosa.stft(waveform, n_fft=n_fft, hop_length=hop))

    per_frame = {
        "rms": librosa.feature.rms(y=waveform, frame_length=n_fft, hop_length=hop)[0],
        "spectral_centroid": librosa.feature.spectral_centroid(S=spectrum, sr=sr)[0],
        "spectral_flatness": librosa.feature.spectral_flatness(S=spectrum)[0],
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(S=spectrum, sr=sr)[0],
        "spectral_rolloff": librosa.feature.spectral_rolloff(S=spectrum, sr=sr)[0],
        "zero_crossing_rate": librosa.feature.zero_crossing_rate(
            waveform, frame_length=n_fft, hop_length=hop
        )[0],
    }
    contrast = librosa.feature.spectral_contrast(
        S=spectrum, sr=sr, n_bands=N_CONTRAST_BANDS
    )
    for band, values in enumerate(contrast):
        per_frame[f"spectral_contrast_band_{band}"] = values

    features = {}
    for name, values in per_frame.items():
        features.update(_summarise(name, values))
    return features
