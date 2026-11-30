from typing import Any

import pandas as pd

from aihumanmusic.labels import Label


def label_name(label: Any) -> str:
    return Label(int(label)).name.lower()


def has_both_classes(frame: pd.DataFrame) -> bool:
    return frame.groupby("label").ngroups >= 2
