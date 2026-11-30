import json
from functools import partial
from itertools import chain
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from av.error import FFmpegError
from datasets import disable_progress_bars
from librosa.util.exceptions import ParameterError
from tqdm import tqdm

from aihumanmusic.data.schemas import AudioTrack
from aihumanmusic.extraction.decode import decode
from aihumanmusic.extraction.features import compute_features
from aihumanmusic.extraction.mels import ExtractionConfig, compute_mel

disable_progress_bars()


def read_records(path: Path) -> dict[int, dict]:
    records = {}
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                records[record["id"]] = record
    return records


def analyse_one(track: AudioTrack, config: ExtractionConfig) -> dict:
    try:
        waveform, _ = decode(track.audio, config.sample_rate)
        return {
            "id": track.id,
            "label": int(track.label),
            **compute_features(waveform, config),
        }
    except (ValueError, OSError, FFmpegError) as exc:
        return {"id": track.id, "error": f"{type(exc).__name__}: {exc}"}


def extract_one(track: AudioTrack, config: ExtractionConfig, out: Path) -> dict:
    try:
        waveform, info = decode(track.audio, config.sample_rate)
        mel = compute_mel(waveform, config)
        path = f"mels/{track.id}.npy"
        np.save(out / path, mel)
        return {
            "id": track.id,
            "label": int(track.label),
            "model": track.model,
            "path": path,
            "frames": mel.shape[1],
            "info": info,
        }
    except (ValueError, OSError, FFmpegError, ParameterError) as exc:
        return {"id": track.id, "error": f"{type(exc).__name__}: {exc}"}


def _single_threaded() -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def _run(dataset, work, out: Path, stem: str, workers: int, needs_file: bool) -> None:
    path = out / f"{stem}.jsonl"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    done = {
        i
        for i, r in read_records(path).items()
        if not needs_file or (out / r["path"]).is_file()
    }
    tracks = dataset.iter_tracks()
    first = next(tracks, None)
    todo = (
        t
        for t in chain([first] if first is not None else [], tracks)
        if t.id not in done
    )

    failed = 0
    with (
        path.open("a", encoding="utf-8") as records,
        (out / f"{stem}_failures.jsonl").open("w", encoding="utf-8") as failures,
    ):
        if text and not text.endswith("\n"):
            records.write("\n")
        with get_context("spawn").Pool(workers, initializer=_single_threaded) as pool:
            progress = tqdm(
                pool.imap_unordered(work, todo),
                total=dataset.num_tracks,
                initial=len(done),
                desc=f"{dataset.name} {stem}",
                unit=" track",
            )
            for result in progress:
                file = failures if "error" in result else records
                file.write(json.dumps(result, ensure_ascii=False) + "\n")
                file.flush()
                failed += "error" in result
                progress.set_postfix(failed=failed)


def extract(dataset, config: ExtractionConfig, root: Path, workers: int = 4) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config.save_or_check(root)
    out = root / dataset.name
    (out / "mels").mkdir(parents=True, exist_ok=True)
    _run(
        dataset,
        partial(extract_one, config=config, out=out),
        out,
        "records",
        workers,
        needs_file=True,
    )


def analyse(dataset, config: ExtractionConfig, root: Path, workers: int = 4) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config.save_or_check(root)
    out = root / dataset.name
    out.mkdir(parents=True, exist_ok=True)
    _run(
        dataset,
        partial(analyse_one, config=config),
        out,
        "features",
        workers,
        needs_file=False,
    )
