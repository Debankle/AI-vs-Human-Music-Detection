# Columns: id, model, description, audio

from aihumanmusic.data.datasets.base import HuggingFaceLoadDataset
from aihumanmusic.data.schemas import AudioTrack, Label, audio_source
from aihumanmusic.data.specs import (
    DatasetSpec,
    HuggingFaceLoadSpec,
    ProcessedDatasetSpec,
)
from aihumanmusic.paths import PROCESSED_ROOT


class AIMEDataset(HuggingFaceLoadDataset):
    REPO_ID = "disco-eth/AIME"

    def __init__(self):
        name = "aime"

        super().__init__(
            spec=DatasetSpec(
                name=name,
                description="AI Music Evaluation dataset",
            ),
            source_spec=HuggingFaceLoadSpec(
                repo_id=self.REPO_ID,
                split="train",
            ),
            processed_spec=ProcessedDatasetSpec(
                name=name,
                root_dir=PROCESSED_ROOT / name,
            ),
        )

    def row_to_track(self, row: dict, index: int) -> AudioTrack:
        return AudioTrack(
            id=index,
            label=Label.HUMAN if row["model"] == "MTG-Jamendo" else Label.AI,
            audio=audio_source(row["audio"]),
            model=row["model"],
        )


if __name__ == "__main__":
    AIMEDataset().download()
