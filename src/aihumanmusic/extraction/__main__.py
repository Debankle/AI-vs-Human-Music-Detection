import sys

from aihumanmusic.config import VERSION
from aihumanmusic.data.registry import DATASETS
from aihumanmusic.extraction.mels import ExtractionConfig
from aihumanmusic.extraction.pipeline import analyse, extract
from aihumanmusic.paths import EXTRACTED_ROOT

STEPS = {"extract": extract, "analyse": analyse}

if __name__ == "__main__":
    step, *names = sys.argv[1:] or ["extract"]
    for cls in DATASETS:
        dataset = cls()
        if not names or dataset.name in names:
            STEPS[step](
                dataset, ExtractionConfig(), EXTRACTED_ROOT / VERSION, workers=8
            )
