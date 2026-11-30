import json
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np


@dataclass(frozen=True)
class ExtractionConfig:
    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    fmin: float = 0.0
    fmax: float | None = None
    log: bool = True
    dtype: str = "float32"

    def save_or_check(self, root: Path) -> None:
        path = root / "config.json"
        if not path.exists():
            path.write_text(json.dumps(asdict(self), indent=4))
        elif json.loads(path.read_text()) != asdict(self):
            raise ValueError(
                f"{path} holds different parameters. Use a new version folder, e.g. extracted/v2."
            )


def compute_mel(waveform: np.ndarray, config: ExtractionConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    if config.log:
        mel = librosa.power_to_db(mel, ref=1.0, top_db=None)
    return mel.astype(config.dtype, copy=False)
