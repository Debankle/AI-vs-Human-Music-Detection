from pathlib import Path

from aihumanmusic.config import VERSION
from aihumanmusic.data.datasets.aime import AIMEDataset
from aihumanmusic.data.datasets.haim import HAIMDataset
from aihumanmusic.data.datasets.jamendo_max_caps import JamendoMaxCapsDataset
from aihumanmusic.data.datasets.sleepyjesse import SleepyJesseDataset
from aihumanmusic.extraction.mels import ExtractionConfig
from aihumanmusic.extraction.pipeline import extract

SAVED_DATASETS = [
    SleepyJesseDataset(),
    AIMEDataset(),
    HAIMDataset(),
    JamendoMaxCapsDataset(),
]


def extract_all():
    for dataset in SAVED_DATASETS:
        extract(dataset, ExtractionConfig(), Path("extracted") / VERSION, workers=8)


if __name__ == "__main__":
    extract_all()
