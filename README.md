# Audio Emotion Detection Dataset

A speech emotion dataset of ~60 minutes of audio across English and Hindi, sourced from public YouTube videos. Each clip is approximately 60 seconds, annotated with an emotion label and an ASR transcript.

HuggingFace dataset: https://huggingface.co/datasets/RapidOrc121/audio-emotion-detection-dataset

---

## Dataset overview

- 60 audio clips total (~30 minutes English, ~30 minutes Hindi)
- Single-speaker segments extracted and cleaned from YouTube
- Transcribed using Sarvam AI (saaras:v3 ASR model)
- Output format: 16 kHz mono WAV

---

## Labels

### Emotions (5 classes)

| Label   | Description                        |
|---------|------------------------------------|
| angry   | Aggressive, confrontational speech |
| calm    | Relaxed, measured delivery         |
| excited | Energetic, enthusiastic speech     |
| neutral | Flat affect, informational tone    |
| sad     | Sorrowful, downcast delivery       |

### Languages (2 classes)

| Label   | BCP-47 |
|---------|--------|
| english | en-IN  |
| hindi   | hi-IN  |

---

## Dataset columns

| Column     | Type   | Description                              |
|------------|--------|------------------------------------------|
| audio      | Audio  | 16 kHz mono WAV, up to 60s per clip      |
| emotion    | string | One of 5 emotion labels                  |
| language   | string | english or hindi                         |
| transcript | string | ASR transcript via Sarvam saaras:v3      |

---

## Pipeline

1. Source YouTube URLs, timestamps, emotion labels, and language stored in `sources.csv`
2. Audio downloaded and clipped using `yt-dlp` and `ffmpeg`, with a 20-second padding buffer around each timestamp
3. Audio normalized to mono 16 kHz float32
4. Background noise removed using `noisereduce` in non-stationary mode (70% reduction)
5. Speech segments detected using Silero VAD; best segments stitched to a target of 60 seconds
6. Each clip transcribed in 29-second chunks via Sarvam ASR API and stitched together
7. Flattened to `clip_N.wav` naming and uploaded to Hugging Face

---

## Usage

```python
from datasets import load_dataset

ds = load_dataset("RapidOrc121/audio-emotion-detection-dataset")
```

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r req.txt
```

Add your Sarvam API key to a `.env` file:

```
SARVAM_API_KEY=your_key_here
```

---

## Files

- `sources.csv` - source YouTube URLs, timestamps, emotion and language labels
- `download_ytmp3_source.py` - downloads and clips audio from YouTube
- `noise_filter.py` - noise reduction and VAD-based speech trimming
- `transcriber.py` - ASR transcription via Sarvam API
- `flatten_dataset.py` - copies cleaned audio into flat `dataset/` folder
- `hub_push.py` - uploads dataset and README to Hugging Face
- `dataset/` - final flat audio files and metadata CSV
