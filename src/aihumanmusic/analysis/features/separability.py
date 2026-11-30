from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from aihumanmusic.analysis.features.classes import has_both_classes
from aihumanmusic.labels import Label


def run(data: pd.DataFrame, features: list[str], out: Path) -> None:
    rows: list[dict[str, object]] = []

    for corpus, corpus_data in data.groupby("dataset"):
        if not has_both_classes(corpus_data):
            continue

        # Within the corpus: out-of-fold probabilities from 5-fold cross-validation.
        folds = StratifiedKFold(5, shuffle=True, random_state=0)
        model = HistGradientBoostingClassifier(random_state=0)

        probabilities = cast(
            NDArray[np.float64],
            cross_val_predict(
                model,
                corpus_data[features],
                corpus_data["label"],
                cv=folds,
                method="predict_proba",
            ),
        )

        within = probabilities[:, int(Label.AI)]

        others = data[data["dataset"] != corpus]
        other_corpora_model = HistGradientBoostingClassifier(random_state=0).fit(others[features], others["label"])
        unseen = other_corpora_model.predict_proba(corpus_data[features])[:, 1]

        rows.append(
            {
                "corpus": corpus,
                "tracks": len(corpus_data),
                "auc_within_corpus": roc_auc_score(corpus_data["label"], within),
                "auc_trained_on_other_corpora": roc_auc_score(corpus_data["label"], unseen),
            }
        )

    scores = pd.DataFrame(rows)
    scores.to_csv(out / "separability.csv", index=False)

    print(scores.round(3).to_string(index=False))
