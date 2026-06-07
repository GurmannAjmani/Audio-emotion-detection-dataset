"""
Uploads dataset/ to HuggingFace as a soundfolder dataset.
No torchcodec or FFmpeg required — files are uploaded as-is.
"""

import csv
import io
from pathlib import Path

from huggingface_hub import HfApi

DATASET_DIR = Path(r"C:\Users\gurma\Desktop\projs\scopy\dataset")
TRANSLATIONS_CSV = DATASET_DIR / "translations.csv"
HF_REPO = "RapidOrc121/audio-emotion-detection-dataset"

README = """\
---
language:
  - en
  - hi
license: cc-by-4.0
task_categories:
  - audio-classification
  - automatic-speech-recognition
tags:
  - audio
  - speech
  - emotion
  - hindi
  - english
---

# Audio Emotion Detection Dataset

Speech clips in English and Hindi annotated with emotion labels and ASR transcripts.
Audio is sourced from public YouTube videos and trimmed to approximately 60 seconds per clip.
Noise reduction is applied via noisereduce and silero-vad.

## Emotions (5 classes)

| Label   | Description                        |
|---------|------------------------------------|
| angry   | Aggressive, confrontational speech |
| calm    | Relaxed, measured delivery         |
| excited | Energetic, enthusiastic speech     |
| neutral | Flat affect, informational tone    |
| sad     | Sorrowful, downcast delivery       |

## Languages (2 classes)

| Label   | |
|---------|--------|
| english |   |
| hindi   |   |

## Columns

| Column     | Type       | Description                         |
|------------|------------|-------------------------------------|
| audio      | Audio      | 16 kHz mono WAV                     |
| emotion    | ClassLabel | emotion categories                  |
| language   | ClassLabel | english or hindi                    |
| transcript | string     | ASR transcript                      |

## Usage

```python
from datasets import load_dataset

ds = load_dataset("RapidOrc121/audio-emotion-detection-dataset")
```
"""

api = HfApi()
api.create_repo(repo_id=HF_REPO, repo_type="dataset", exist_ok=True)

rows = []
with TRANSLATIONS_CSV.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        audio_path = DATASET_DIR / row["filepath"]
        if audio_path.exists():
            rows.append({
                "file_name": row["filepath"],
                "emotion": row["emotion"],
                "language": row["lang"],
                "transcript": row["transcript"],
            })

buf = io.StringIO()
writer = csv.DictWriter(buf, fieldnames=["file_name", "emotion", "language", "transcript"])
writer.writeheader()
writer.writerows(rows)
metadata_bytes = buf.getvalue().encode("utf-8")

print(f"Uploading metadata.csv ({len(rows)} rows) ...")
api.upload_file(
    path_or_fileobj=metadata_bytes,
    path_in_repo="metadata.csv",
    repo_id=HF_REPO,
    repo_type="dataset",
)

print("Uploading README.md ...")
api.upload_file(
    path_or_fileobj=README.encode("utf-8"),
    path_in_repo="README.md",
    repo_id=HF_REPO,
    repo_type="dataset",
)

audio_files = [DATASET_DIR / r["file_name"] for r in rows]
print(f"Uploading {len(audio_files)} audio files ...")
api.upload_folder(
    folder_path=str(DATASET_DIR),
    path_in_repo="",
    repo_id=HF_REPO,
    repo_type="dataset",
    ignore_patterns=["translations.csv"],
)

print(f"Done. Dataset at https://huggingface.co/datasets/{HF_REPO}")
