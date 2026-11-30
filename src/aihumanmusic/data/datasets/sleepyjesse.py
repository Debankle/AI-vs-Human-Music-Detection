# Columns: audio, source, ai_generated

from aihumanmusic.data.datasets.base import HuggingFaceLoadDataset
from aihumanmusic.data.schemas import AudioTrack, Label, audio_source
from aihumanmusic.data.specs import DatasetSpec, HuggingFaceLoadSpec, ProcessedDatasetSpec
from aihumanmusic.paths import PROCESSED_ROOT


class SleepyJesseDataset(HuggingFaceLoadDataset):
    REPO_ID = "SleepyJesse/ai_music_large"

    def __init__(self):
        name = "sleepyjesse"

        super().__init__(
            spec=DatasetSpec(
                name=name,
                description="AI and human music from SleepyJesse",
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
            label=Label(int(row["ai_generated"])),
            audio=audio_source(row["audio"]),
        )


def overlap_test():
    """Check whether there are any samples in this that also exist in the subset of FreeMusicArchive"""
    import hashlib

    from datasets import Audio

    from aihumanmusic.data.datasets.free_music_archive_large import FreeMusicArchiveLargeDataset

    def add_hash(batch):
        return {"h": [hashlib.sha1(a["bytes"]).hexdigest() for a in batch["audio"]]}

    x = FreeMusicArchiveLargeDataset().load()
    y = SleepyJesseDataset().load()

    x = x.cast_column("audio", Audio(decode=False))
    y = y.cast_column("audio", Audio(decode=False))

    x_h = x.map(add_hash, batched=True, batch_size=256, num_proc=4, remove_columns=x.column_names)["h"]
    y_h = y.map(add_hash, batched=True, batch_size=256, num_proc=4, remove_columns=y.column_names)["h"]

    x_set = set(x_h)
    y_real = [i for i, ex in enumerate(y["ai_generated"]) if not ex]

    overlap_idx = [i for i in y_real if y_h[i] in x_set]
    print(len(x_h))
    print(len(y_h))
    print(f"{len(overlap_idx)} / {len(y_real)} real y clips are also in x")


if __name__ == "__main__":
    # overlap_test()
    SleepyJesseDataset().download()
