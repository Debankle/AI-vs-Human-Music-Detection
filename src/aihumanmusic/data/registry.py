from aihumanmusic.data.datasets.aime import AIMEDataset
from aihumanmusic.data.datasets.free_music_archive_large import FreeMusicArchiveLargeDataset
from aihumanmusic.data.datasets.haim import HAIMDataset
from aihumanmusic.data.datasets.jamendo_max_caps import JamendoMaxCapsDataset
from aihumanmusic.data.datasets.sleepyjesse import SleepyJesseDataset
from aihumanmusic.data.datasets.sonics import SONICSDataset

DATASETS = [
    SleepyJesseDataset,
    AIMEDataset,
    HAIMDataset,
    JamendoMaxCapsDataset,
    SONICSDataset,
    FreeMusicArchiveLargeDataset,
]

RAW_DATASETS = [dataset() for dataset in DATASETS]


def download_all():
    for dataset in RAW_DATASETS:
        print(f"\nDownloading {dataset.name}...")
        dataset.download()


if __name__ == "__main__":
    download_all()
