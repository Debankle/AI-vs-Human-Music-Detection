# Columns: audio, tracK_id, label, generator, subset, metadata

import csv
import json
from pathlib import Path

from datasets import Audio, Dataset

from aihumanmusic.data.datasets.base import HuggingFaceSnapshotDataset
from aihumanmusic.data.schemas import AudioTrack, Label, audio_source
from aihumanmusic.data.specs import DatasetSpec, HuggingFaceSnapshotSpec, ProcessedDatasetSpec
from aihumanmusic.paths import PROCESSED_ROOT, RAW_ROOT

DOWNLOAD_PARTS = {
    "acestep": True,
    "musicgen": True,
    "lyria": True,
}

SOURCE_PATTERNS = {
    "acestep": "A_full_generation/A2_fake/acestep/**",
    "musicgen": "A_full_generation/A2_fake/musicgen/**",
    "lyria": "A_full_generation/A2_fake/lyria-pro3/**",
}


class HAIMDataset(HuggingFaceSnapshotDataset):
    REPO_ID = "mippia/HAIM"

    def __init__(self):
        name = "haim"

        patterns = tuple(pattern for source_name, pattern in SOURCE_PATTERNS.items() if DOWNLOAD_PARTS[source_name])

        if not patterns:
            raise ValueError("No HAIM sources selected for download")

        super().__init__(
            spec=DatasetSpec(
                name=name,
                description="Human-AI Music dataset",
            ),
            source_spec=HuggingFaceSnapshotSpec(
                repo_id=self.REPO_ID,
                local_dir=RAW_ROOT / name,
                allow_patterns=patterns,
            ),
            processed_spec=ProcessedDatasetSpec(
                name=name,
                root_dir=PROCESSED_ROOT / name,
            ),
        )

    def load(self) -> Dataset:
        root = self.source_spec.local_dir
        if not root.is_dir():
            raise FileNotFoundError(f"{self.name} has not been downloaded: {root}")
        root = root.resolve()

        meta_files = sorted(
            p
            for p in root.rglob("metadata.*")
            if p.suffix in {".csv", ".jsonl"} and ".cache" not in p.relative_to(root).parts
        )

        rows, seen, missing = [], set(), 0

        for meta_path in meta_files:
            for rec in self._read_metadata(meta_path):
                file_name = rec.get("file_name") or rec.get("filename")
                if not file_name or Path(file_name).suffix.lower() != ".mp3":
                    continue

                audio_path = (meta_path.parent / file_name).resolve()
                if audio_path in seen:
                    continue
                if not audio_path.is_file():
                    missing += 1
                    continue
                seen.add(audio_path)

                rel = audio_path.relative_to(root).parts
                rows.append(
                    {
                        "audio": str(audio_path),
                        "track_id": str(rec.get("track_id") or audio_path.stem),
                        "label": rel[1],
                        "generator": rel[2],
                        "subset": "/".join(rel[3:-1]) or None,
                        "metadata": json.dumps(rec, ensure_ascii=False),
                    }
                )

        if missing:
            print(f"{self.name}: {missing} metadata rows had no audio file on disk")

        return Dataset.from_list(rows).cast_column("audio", Audio())

    @staticmethod
    def _read_metadata(path):
        with path.open(encoding="utf-8", newline="") as file:
            if path.suffix == ".csv":
                yield from csv.DictReader(file)
            else:
                for line in file:
                    if line.strip():
                        yield json.loads(line)

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        assert row["label"] == "A2_fake"
        return AudioTrack(
            id=index,
            label=Label.AI,
            audio=audio_source(row["audio"]),
            model=row["generator"],
        )


if __name__ == "__main__":
    HAIMDataset().download()
