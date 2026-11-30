from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata

from aihumanmusic.labels import Label


def effect(human: np.ndarray, ai: np.ndarray) -> dict[str, float]:
    n_human, n_ai = len(human), len(ai)

    pooled_std = np.sqrt(((n_human - 1) * human.var(ddof=1) + (n_ai - 1) * ai.var(ddof=1)) / (n_human + n_ai - 2))
    ranks = rankdata(np.concatenate([ai, human]))

    return {
        "cohens_d": (ai.mean() - human.mean()) / pooled_std if pooled_std > 0 else np.nan,
        "auc": (ranks[:n_ai].sum() - n_ai * (n_ai + 1) / 2) / (n_ai * n_human),
        "ks": cast(float, ks_2samp(human, ai)[0]),
    }


def compare(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    human = frame[frame["label"] == Label.HUMAN]
    ai = frame[frame["label"] == Label.AI]

    rows = [
        {
            "feature": feature,
            "human_mean": human[feature].mean(),
            "ai_mean": ai[feature].mean(),
            **effect(np.asarray(human[feature]), np.asarray(ai[feature])),
        }
        for feature in features
    ]

    return pd.DataFrame(rows).sort_values("cohens_d", key=abs, ascending=False, ignore_index=True)
