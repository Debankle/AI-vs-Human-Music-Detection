import os
from collections.abc import Iterator

from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download

from aihumanmusic.data.schemas import AudioTrack
from aihumanmusic.data.specs import (
    DatasetSpec,
    HuggingFaceLoadSpec,
    HuggingFaceSnapshotSpec,
    ProcessedDatasetSpec,
)
from aihumanmusic.paths import HF_DATASETS_CACHE


class RawDataset:
    def __init__(
        self,
        spec: DatasetSpec,
        processed_spec: ProcessedDatasetSpec,
    ):
        self.spec = spec
        self.processed_spec = processed_spec

    @property
    def name(self) -> str:
        return self.spec.name

    def download(self) -> None:
        raise NotImplementedError

    def iter_tracks(self) -> Iterator[AudioTrack]:
        raise NotImplementedError


class HuggingFaceDataset(RawDataset):
    def load(self):
        raise NotImplementedError

    def iter_tracks(self) -> Iterator[AudioTrack]:
        dataset = self.load().cast_column("audio", Audio(decode=False))
        self.num_tracks = len(dataset)
        for index, row in enumerate(dataset):
            yield self.row_to_track(row, index)

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        raise NotImplementedError(f"{self.name} must implement row_to_track()")


class HuggingFaceLoadDataset(HuggingFaceDataset):
    def __init__(
        self,
        spec: DatasetSpec,
        source_spec: HuggingFaceLoadSpec,
        processed_spec: ProcessedDatasetSpec,
    ):
        super().__init__(spec, processed_spec)
        self.source_spec = source_spec

    def load(self):
        kwargs = {
            "path": self.source_spec.repo_id,
            "split": self.source_spec.split,
            "revision": self.source_spec.revision,
            "cache_dir": str(self.source_spec.cache_dir),
        }

        if self.source_spec.config is not None:
            kwargs["name"] = self.source_spec.config

        token = os.getenv(self.source_spec.token_env)
        if token:
            kwargs["token"] = token

        return load_dataset(**kwargs)  # pyright: ignore[reportArgumentType, reportCallIssue] -- its fine

    def download(self) -> None:
        dataset = self.load()

        try:
            count = len(dataset)
        except TypeError:
            count = "unknown"

        print(f"Downloaded {self.name}: {count} rows")
        print(dataset.features)

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        raise NotImplementedError(f"{self.name} must implement row_to_track()")


class HuggingFaceSnapshotDataset(HuggingFaceDataset):
    def __init__(
        self,
        spec: DatasetSpec,
        source_spec: HuggingFaceSnapshotSpec,
        processed_spec: ProcessedDatasetSpec,
    ):
        super().__init__(spec, processed_spec)
        self.source_spec = source_spec

    def download(self) -> None:
        token = os.getenv(self.source_spec.token_env)

        path = snapshot_download(
            repo_id=self.source_spec.repo_id,
            repo_type="dataset",
            revision=self.source_spec.revision,
            local_dir=str(self.source_spec.local_dir),
            allow_patterns=list(self.source_spec.allow_patterns),
            token=token,
        )

        print(f"Downloaded {self.name} to {path}")

    def load(self):
        local_dir = self.source_spec.local_dir

        if not local_dir.is_dir():
            raise FileNotFoundError(f"{self.name} has not been downloaded: {local_dir}")

        return load_dataset(
            path=str(local_dir),
            split=self.source_spec.split,
            cache_dir=str(HF_DATASETS_CACHE),
        )

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        raise NotImplementedError(f"{self.name} must implement row_to_track()")
