from dataclasses import dataclass
from pathlib import Path

from aihumanmusic.labels import Label

AudioSource = Path | bytes


@dataclass(frozen=True, slots=True)
class AudioTrack:
    id: int
    label: Label
    audio: AudioSource
    model: str | None = None


def audio_source(cell: dict) -> AudioSource:
    if cell.get("bytes") is not None:
        return cell["bytes"]
    if cell.get("path"):
        return Path(cell["path"])
    raise ValueError("Audio cell has neither bytes nor a path.")


class InvalidAudioFileError(Exception):
    """Raised when a downloaded audio file is invalid."""
