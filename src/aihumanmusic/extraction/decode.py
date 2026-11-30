from __future__ import annotations

import io

import av
import numpy as np

from aihumanmusic.data.schemas import AudioSource


def decode(audio: AudioSource, sample_rate) -> tuple[np.ndarray, dict]:

    source = io.BytesIO(audio) if isinstance(audio, bytes) else str(audio)
    chunks = []

    with av.open(source) as container:
        if not container.streams.audio:
            raise ValueError("File has no audio stream.")
        stream = container.streams.audio[0]
        codec = stream.codec_context
        rate = codec.sample_rate or stream.rate
        info = {
            "codec": codec.name,
            "orig_sr": int(rate) if rate else None,
            "channels": len(codec.layout.channels) if codec.layout else None,
        }

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
        for frame in container.decode(stream):  # pyright: ignore[reportAttributeAccessIssue]
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError("Audio decoded to zero samples.")

    waveform = np.concatenate(chunks).astype(np.float32, copy=False)
    waveform = np.nan_to_num(waveform, copy=False)
    info["duration_s"] = len(waveform) / sample_rate
    return waveform, info
