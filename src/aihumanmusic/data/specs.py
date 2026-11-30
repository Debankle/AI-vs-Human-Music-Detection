from dataclasses import dataclass
from pathlib import Path

from aihumanmusic.paths import HF_DATASETS_CACHE


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str
    description: str = ""
    license: str | None = None


@dataclass(frozen=True, slots=True)
class HuggingFaceLoadSpec:
    repo_id: str
    split: str = "train"
    config: str | None = None
    revision: str = "main"
    cache_dir: Path = HF_DATASETS_CACHE
    token_env: str = "HF_TOKEN"


@dataclass(frozen=True, slots=True)
class HuggingFaceSnapshotSpec:
    repo_id: str
    local_dir: Path
    allow_patterns: tuple[str, ...]
    revision: str = "main"
    token_env: str = "HF_TOKEN"
    split: str = "train"


@dataclass(frozen=True, slots=True)
class ProcessedDatasetSpec:
    name: str
    root_dir: Path
