# Columns: id, duration, audio, metadata

from __future__ import annotations

import json
import os
import random
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from datasets import Audio, Dataset
from huggingface_hub import HfApi, hf_hub_download
from tqdm.auto import tqdm

from aihumanmusic.data.datasets.base import HuggingFaceDataset
from aihumanmusic.data.schemas import AudioTrack, InvalidAudioFileError, Label, audio_source
from aihumanmusic.data.specs import DatasetSpec, ProcessedDatasetSpec
from aihumanmusic.paths import HF_HUB_CACHE, PROCESSED_ROOT, RAW_ROOT

DOWNLOAD_ERRORS = (
    OSError,
    HTTPException,
    InvalidAudioFileError,
)


class JamendoMaxCapsDataset(HuggingFaceDataset):
    REPO_ID = "amaai-lab/JamendoMaxCaps"
    REVISION = "main"

    MIN_DURATION = 20.0
    MAX_DURATION = 240.0
    SAMPLE_SIZE = 18_000
    RANDOM_SEED = 42

    def __init__(self):
        name = "jamendo_max_caps"

        super().__init__(
            spec=DatasetSpec(
                name=name,
                description="Filtered human instrumental music from JamendoMaxCaps.",
                license="CC-BY-SA-3.0",
            ),
            processed_spec=ProcessedDatasetSpec(
                name=name,
                root_dir=PROCESSED_ROOT / name,
            ),
        )

        self.raw_dir = RAW_ROOT / name
        self.audio_dir = self.raw_dir / "audio"

        self.selection_path = self.raw_dir / "selected_metadata.jsonl"
        self.manifest_path = self.raw_dir / "selection.json"
        self.downloaded_path = self.raw_dir / "downloaded_metadata.jsonl"
        self.failures_path = self.raw_dir / "download_failures.jsonl"

        self.token = os.getenv("HF_TOKEN")
        self.api = HfApi(token=self.token)

    def download(
        self,
        *,
        sample_size: int = SAMPLE_SIZE,
        min_duration: float = MIN_DURATION,
        max_duration: float = MAX_DURATION,
        seed: int = RANDOM_SEED,
        workers: int = 4,
        resample: bool = False,
    ) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        selected = self._get_selection(
            sample_size=sample_size,
            min_duration=min_duration,
            max_duration=max_duration,
            seed=seed,
            resample=resample,
        )

        print(f"Downloading {len(selected)} selected tracks.")

        downloaded: list[dict] = []
        failures: list[dict] = []

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(self._download_track, record): record for record in selected}

            progress = tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Downloading {self.name}",
                unit="track",
            )

            for future in progress:
                record = futures[future]

                try:
                    path = future.result()

                except DOWNLOAD_ERRORS as exc:
                    failures.append(
                        {
                            "id": record["id"],
                            "error": str(exc),
                        }
                    )

                else:
                    downloaded.append(
                        {
                            **record,
                            "local_audio_path": str(path.relative_to(self.raw_dir)),
                        }
                    )

                progress.set_postfix(failed=len(failures))

        downloaded.sort(key=lambda row: str(row["id"]))
        failures.sort(key=lambda row: str(row["id"]))

        self._write_jsonl(self.downloaded_path, downloaded)
        self._write_jsonl(self.failures_path, failures)

        print(f"Finished: {len(downloaded)} downloaded, {len(failures)} failed.")

    def _get_selection(
        self,
        *,
        sample_size: int,
        min_duration: float,
        max_duration: float,
        seed: int,
        resample: bool,
    ) -> list[dict]:
        config = {
            "repo_id": self.REPO_ID,
            "revision": self.REVISION,
            "sample_size": sample_size,
            "min_duration": min_duration,
            "max_duration": max_duration,
            "seed": seed,
        }

        if not resample and self.selection_path.exists() and self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text())

            if manifest["config"] != config:
                raise ValueError(
                    "Existing selection uses different parameters. Pass resample=True to create a new selection."
                )

            return list(self._read_jsonl(self.selection_path))

        selected, eligible_count = self._select_metadata(
            sample_size=sample_size,
            min_duration=min_duration,
            max_duration=max_duration,
            seed=seed,
        )

        self._write_jsonl(self.selection_path, selected)

        manifest = {
            "config": config,
            "eligible_tracks": eligible_count,
            "selected_tracks": len(selected),
        }

        temporary_path = self.manifest_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(manifest, indent=4))
        temporary_path.replace(self.manifest_path)

        return selected

    def _select_metadata(
        self,
        *,
        sample_size: int,
        min_duration: float,
        max_duration: float,
        seed: int,
    ) -> tuple[list[dict], int]:
        filenames = self.api.list_repo_files(repo_id=self.REPO_ID, repo_type="dataset", revision=self.REVISION)

        date_pattern = re.compile(r"\d{4}-\d{2}-\d{2}\.jsonl")

        metadata_files = sorted(
            filename for filename in filenames if "/" not in filename and date_pattern.fullmatch(filename)
        )

        if not metadata_files:
            raise RuntimeError("No date-sharded metadata JSONL files found.")

        rng = random.Random(seed)
        reservoir = []
        seen_ids = set()
        eligible_count = 0

        for filename in tqdm(
            metadata_files,
            desc="Reading metadata",
            unit="shard",
        ):
            local_path = hf_hub_download(
                repo_id=self.REPO_ID,
                repo_type="dataset",
                filename=filename,
                revision=self.REVISION,
                cache_dir=str(HF_HUB_CACHE),
                token=self.token,
            )

            with Path(local_path).open(encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue

                    record = json.loads(line)

                    track_id = str(record.get("id", "")).strip()

                    if not track_id or track_id in seen_ids:
                        continue

                    try:
                        duration = float(record["duration"])
                    except KeyError, TypeError, ValueError, OverflowError:
                        continue

                    if not min_duration < duration < max_duration:
                        continue

                    if record.get("audiodownload_allowed") is not True:
                        continue

                    url = record.get("audiodownload")

                    if not isinstance(url, str) or not url.startswith("https://"):
                        continue

                    seen_ids.add(track_id)
                    eligible_count += 1

                    if len(reservoir) < sample_size:
                        reservoir.append(record)
                    else:
                        index = rng.randrange(eligible_count)

                        if index < sample_size:
                            reservoir[index] = record

        if eligible_count < sample_size:
            raise RuntimeError(f"Only {eligible_count} eligible tracks found; {sample_size} requested.")

        rng.shuffle(reservoir)

        print(f"Found {eligible_count} eligible unique tracks; selected {len(reservoir)}")

        return reservoir, eligible_count

    def _download_track(self, record: dict) -> Path:
        track_id = str(record["id"])
        destination = self.audio_dir / f"{track_id}.mp3"
        temporary_path = destination.with_suffix(".mp3.part")

        if self._looks_like_mp3(destination):
            return destination

        destination.unlink(missing_ok=True)

        try:
            request = Request(
                record["audiodownload"],
                headers={"User-Agent": "aihumanmusic/0.1"},
            )
        except ValueError as exc:
            raise URLError(f"Invalid download URL for track {track_id}: {exc}") from exc

        for attempt in range(3):
            try:
                with (
                    urlopen(request, timeout=90) as response,
                    temporary_path.open("wb") as output,
                ):
                    shutil.copyfileobj(
                        response,
                        output,
                        length=1024 * 1024,
                    )

                if not self._looks_like_mp3(temporary_path):
                    raise InvalidAudioFileError("Downloaded file is not a valid-looking MP3.")

                temporary_path.replace(destination)
                return destination

            except DOWNLOAD_ERRORS as exc:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    exc.add_note(f"Could not remove temporary file {temporary_path}: {cleanup_error}")

                if attempt == 2:
                    raise

                time.sleep(2**attempt)

        raise RuntimeError(f"Could not download track {track_id}.")

    @staticmethod
    def _looks_like_mp3(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size < 1024:
            return False

        with path.open("rb") as file:
            header = file.read(3)

        return header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0)

    @staticmethod
    def _read_jsonl(path: Path):
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)

    @staticmethod
    def _write_jsonl(path: Path, records: list[dict]) -> None:
        temporary_path = path.with_suffix(path.suffix + ".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        temporary_path.replace(path)

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        return AudioTrack(id=index, label=Label.HUMAN, audio=audio_source(row["audio"]))

    def load(self) -> Dataset:
        if not self.downloaded_path.is_file():
            raise FileNotFoundError(f"{self.name} has not been downloaded: {self.downloaded_path}")

        rows = []
        for record in self._read_jsonl(self.downloaded_path):
            audio_path = self.raw_dir / record["local_audio_path"]

            if not audio_path.is_file():
                continue

            rows.append(
                {
                    "id": str(record["id"]),
                    "duration": float(record["duration"]),
                    "audio": str(audio_path),
                    "metadata": json.dumps(record, ensure_ascii=False),
                }
            )

        return Dataset.from_list(rows).cast_column("audio", Audio())


if __name__ == "__main__":
    JamendoMaxCapsDataset().download(resample=True)
