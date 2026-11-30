import os
from pathlib import Path


def _path(env: str, default: Path) -> Path:
    return Path(os.getenv(env, str(default))).expanduser()


DATA_ROOT = _path("DATA_ROOT", Path(__file__).resolve().parents[2] / "data")
RAW_ROOT = _path("RAW_ROOT", DATA_ROOT / "raw")
PROCESSED_ROOT = _path("PROCESSED_ROOT", DATA_ROOT / "processed")
EXTRACTED_ROOT = _path("EXTRACTED_ROOT", DATA_ROOT / "extracted")
OUTPUTS_ROOT = _path("OUTPUTS_ROOT", DATA_ROOT / "outputs")

HF_DATASETS_CACHE = _path("HF_DATASETS_CACHE", DATA_ROOT / "huggingface" / "datasets")
HF_HUB_CACHE = _path("HF_HUB_CACHE", DATA_ROOT / "huggingface" / "hub")
