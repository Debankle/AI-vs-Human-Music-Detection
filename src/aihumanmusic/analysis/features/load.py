import numpy as np
import pandas as pd

from aihumanmusic.config import VERSION
from aihumanmusic.extraction.pipeline import read_records
from aihumanmusic.paths import EXTRACTED_ROOT

INFO = ["codec", "orig_sr", "channels", "duration_s"]
LOG_FEATURES = ("rms", "spectral_flatness")


def load_features() -> tuple[pd.DataFrame, list[str]]:
    frames = []
    for folder in sorted((EXTRACTED_ROOT / VERSION).iterdir()):
        if not (folder / "features.jsonl").exists():
            continue
        table = pd.DataFrame(list(read_records(folder / "features.jsonl").values()))
        records = pd.json_normalize(list(read_records(folder / "records.jsonl").values()))
        records = records.rename(columns=lambda name: name.removeprefix("info."))
        records = records.reindex(columns=["id", "model", *INFO])
        frames.append(table.merge(records, on="id", how="left").assign(dataset=folder.name))

    data = pd.concat(frames, ignore_index=True)
    data["model"] = data["model"].fillna("n/a")
    features = [c for c in data.columns if c not in {"id", "label", "dataset", "model", *INFO}]
    data = data.dropna(subset=features)
    for column in features:
        if column.startswith(LOG_FEATURES):
            data[column] = np.log10(data[column].clip(lower=1e-6))
    return data, features
