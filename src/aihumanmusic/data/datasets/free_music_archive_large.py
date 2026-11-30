from __future__ import annotations

from datasets import Dataset, load_dataset

from aihumanmusic.data.datasets.base import HuggingFaceSnapshotDataset
from aihumanmusic.data.schemas import AudioTrack, Label, audio_source
from aihumanmusic.data.specs import DatasetSpec, HuggingFaceSnapshotSpec, ProcessedDatasetSpec
from aihumanmusic.paths import HF_DATASETS_CACHE, PROCESSED_ROOT, RAW_ROOT


class FreeMusicArchiveLargeDataset(HuggingFaceSnapshotDataset):
    REPO_ID = "benjamin-paine/free-music-archive-large"
    REVISION = "main"

    def __init__(self) -> None:
        name = "free_music_archive_large"
        raw_dir = RAW_ROOT / name

        super().__init__(
            spec=DatasetSpec(
                name=name,
                description="Human music from the Free Music Archive Large dataset.",
                license="CC; individual track licences are provided in source metadata.",
            ),
            source_spec=HuggingFaceSnapshotSpec(
                repo_id=self.REPO_ID,
                revision=self.REVISION,
                local_dir=raw_dir,
                allow_patterns=("data/*.parquet",),
            ),
            processed_spec=ProcessedDatasetSpec(
                name=name,
                root_dir=PROCESSED_ROOT / name,
            ),
        )

        self.raw_dir = raw_dir
        self.data_dir = raw_dir / "data"

    def load(self) -> Dataset:
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"{self.name} has not been downloaded: {self.data_dir}.")

        parquet_files = sorted(self.data_dir.glob("train-*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(
                f"No FMA Parquet shards found in {self.data_dir}. Expected files named train-*.parquet."
            )

        return load_dataset(
            "parquet",
            data_files={"train": [str(path) for path in parquet_files]},
            split="train",
            cache_dir=str(HF_DATASETS_CACHE),
        )

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        return AudioTrack(
            id=index,
            label=Label.HUMAN,
            audio=audio_source(row["audio"]),
            model=None,
        )


if __name__ == "__main__":
    FreeMusicArchiveLargeDataset().download()
