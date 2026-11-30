from __future__ import annotations

import csv
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from datasets import Dataset

from aihumanmusic.data.datasets.base import HuggingFaceSnapshotDataset
from aihumanmusic.data.schemas import AudioTrack, Label, audio_source
from aihumanmusic.data.specs import DatasetSpec, HuggingFaceSnapshotSpec, ProcessedDatasetSpec
from aihumanmusic.paths import PROCESSED_ROOT, RAW_ROOT


class SONICSDataset(HuggingFaceSnapshotDataset):
    REPO_ID = "awsaf49/sonics"
    REVISION = "main"

    def __init__(self) -> None:
        name = "sonics"
        raw_dir = RAW_ROOT / name

        super().__init__(
            spec=DatasetSpec(
                name=name,
                description="AI-generated music from the SONICS dataset.",
                license="CC-BY-NC-4.0",
            ),
            source_spec=HuggingFaceSnapshotSpec(
                repo_id=self.REPO_ID,
                revision=self.REVISION,
                local_dir=raw_dir,
                allow_patterns=("fake_songs/*.zip", "fake_songs.csv"),
            ),
            processed_spec=ProcessedDatasetSpec(
                name=name,
                root_dir=PROCESSED_ROOT / name,
            ),
        )

        self.raw_dir = raw_dir
        self.archive_dir = raw_dir / "fake_songs"
        self.audio_dir = raw_dir / "audio"
        self.metadata_path = raw_dir / "fake_songs.csv"
        self.extraction_marker_dir = raw_dir / ".extracted"

    def download(self) -> None:
        super().download()
        self._extract_audio()

    def _extract_audio(self) -> None:
        archives = sorted(self.archive_dir.glob("part_*.zip"))
        if not archives:
            raise FileNotFoundError(f"No SONICS ZIP archives found in {self.archive_dir}")

        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.extraction_marker_dir.mkdir(parents=True, exist_ok=True)
        audio_root = self.audio_dir.resolve()

        for archive_path in archives:
            marker = self.extraction_marker_dir / f"{archive_path.stem}.complete"
            if marker.is_file():
                continue

            with zipfile.ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue

                    relative = PurePosixPath(member.filename)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(f"Unsafe path in {archive_path.name}: {member.filename!r}")

                    parts = relative.parts
                    if parts and parts[0] == "fake_songs":
                        parts = parts[1:]
                    if not parts or Path(parts[-1]).suffix.lower() != ".mp3":
                        continue

                    destination = self.audio_dir.joinpath(*parts).resolve()
                    if not destination.is_relative_to(audio_root):
                        raise ValueError(f"Archive member escapes audio directory: {member.filename!r}")

                    if destination.is_file() and destination.stat().st_size == member.file_size:
                        continue

                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, destination.open("wb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)

            marker.write_text("ok\n", encoding="utf-8")

    def load(self) -> Dataset:
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"SONICS metadata not found: {self.metadata_path}")

        audio_by_name: dict[str, list[Path]] = {}
        for audio_path in self.audio_dir.rglob("*.mp3"):
            audio_by_name.setdefault(audio_path.name, []).append(audio_path)

        rows: list[dict[str, str | int]] = []
        missing = 0

        with self.metadata_path.open("r", encoding="utf-8", newline="") as file:
            for index, record in enumerate(csv.DictReader(file)):
                filename = (record.get("filename") or "").strip()
                if not filename:
                    missing += 1
                    continue

                basename = Path(filename).name
                if not basename.lower().endswith(".mp3"):
                    basename += ".mp3"

                matches = audio_by_name.get(basename, [])
                if not matches:
                    missing += 1
                    continue
                if len(matches) > 1:
                    raise ValueError(f"Multiple SONICS audio files match {basename!r}: {matches}")

                source = (record.get("source") or "").strip()
                algorithm = (record.get("algorithm") or "").strip()
                model = ":".join(value for value in (source, algorithm) if value)

                rows.append(
                    {
                        "id": index,
                        "audio": str(matches[0]),
                        "model": model or "SONICS",
                    }
                )

        if missing:
            print(f"{self.name}: skipped {missing:,} metadata rows without audio files")
        if not rows:
            raise RuntimeError(f"No SONICS audio rows could be loaded from {self.metadata_path}")

        return Dataset.from_list(rows)

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        return AudioTrack(
            id=int(row["id"]),
            label=Label.AI,
            audio=audio_source(row["audio"]),
            model=row["model"],
        )


if __name__ == "__main__":
    SONICSDataset().download()
