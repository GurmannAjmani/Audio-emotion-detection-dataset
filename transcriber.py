import csv
import json
import os
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from sarvamai import SarvamAI
from tqdm import tqdm

load_dotenv()

CLEANED_DATASET   = r"C:\Users\gurma\Desktop\projs\sarvam\cleaned_dataset"
TRANSLATIONS_CSV  = r"C:\Users\gurma\Desktop\projs\sarvam\translations.csv"
ERROR_LOG         = r"C:\Users\gurma\Desktop\projs\sarvam\translation_errors.txt"
SKIP_EXISTING     = True    
CLIPS_PER_LANG    = 0       

CHUNK_SECONDS     = 30    
REQUEST_DELAY     = 2       

SARVAM_API_KEY    = os.getenv("SARVAM_API_KEY", "")
ASR_MODEL         = "saaras:v3"

LANG_CODE = {"hindi": "hi-IN", "english": "en-IN"}


def load_done_paths(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return {row["file_path"] for row in csv.DictReader(f) if row.get("file_path")}


def write_csv_row(csv_path: Path, row: dict, write_header: bool) -> None:
    fieldnames = ["file_path", "emotion", "language", "transcript"]
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


def log_error(log_path: Path, label: str, error: str) -> None:
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {label}\n  {error}\n\n")


def split_into_chunks(samples: np.ndarray, sr: int, chunk_s: int) -> list[np.ndarray]:
    """Split audio samples into chunks of at most chunk_s seconds."""
    chunk_len = sr * chunk_s
    return [samples[i : i + chunk_len] for i in range(0, len(samples), chunk_len)]

def transcribe_clip(
    client: SarvamAI,
    audio_path: Path,
    language_code: str,
    log_path: Path,
) -> str | None:
    samples, sr = sf.read(str(audio_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    chunks = split_into_chunks(samples, sr, CHUNK_SECONDS)
    tqdm.write(f"  → {len(chunks)} chunk(s), calling API per chunk ...")

    parts: list[str] = []

    for i, chunk in enumerate(chunks):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            sf.write(str(tmp_path), chunk, sr, subtype="PCM_16")

            with tmp_path.open("rb") as f:
                response = client.speech_to_text.transcribe(
                    file=f,
                    model=ASR_MODEL,
                    language_code=language_code,
                )

            text = (response.transcript or "").strip()
            tqdm.write(f"    chunk {i+1}/{len(chunks)}: {text[:70]!r}")
            parts.append(text)

        except Exception as e:
            err = f"chunk {i+1} failed: {e}"
            tqdm.write(f"    chunk {i+1}/{len(chunks)}: {err}")
            log_error(log_path, str(audio_path.name), err)
            parts.append("")  # preserve chunk order; skip blank parts on stitch

        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink()

        time.sleep(REQUEST_DELAY)

    full = " ".join(p for p in parts if p).strip()
    return full if full else None

def main() -> None:
    if not SARVAM_API_KEY:
        print("ERROR: SARVAM_API_KEY not set in .env")
        return

    client = SarvamAI(api_subscription_key=SARVAM_API_KEY)
    root = Path(CLEANED_DATASET)
    csv_path = Path(TRANSLATIONS_CSV)
    log_path = Path(ERROR_LOG)

    audio_files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac"}
    )
    if not audio_files:
        print(f"No audio files found in {root}")
        return

    done = load_done_paths(csv_path) if SKIP_EXISTING else set()
    to_process = [p for p in audio_files if str(p.relative_to(root)) not in done]

    if CLIPS_PER_LANG > 0:
        counts: dict[str, int] = defaultdict(int)
        limited = []
        for p in to_process:
            parts = p.relative_to(root).parts
            lang = parts[1].lower() if len(parts) >= 3 else "unknown"
            if counts[lang] < CLIPS_PER_LANG:
                limited.append(p)
                counts[lang] += 1
        to_process = limited

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    limit_str = f"{CLIPS_PER_LANG}/lang" if CLIPS_PER_LANG > 0 else "all"

    print(f"\ntranslator.py")
    print(f"  dataset    : {root}")
    print(f"  to process : {len(to_process)}  |  skipped: {len(done)}  |  limit: {limit_str}")
    print(f"  chunk size : {CHUNK_SECONDS}s per API call  |  delay: {REQUEST_DELAY}s")
    print(f"  output     : {csv_path}")
    print(f"  error log  : {log_path}")
    print()

    ok = errors = 0

    with tqdm(to_process, unit="clip", dynamic_ncols=True) as pbar:
        for audio_path in pbar:
            rel = audio_path.relative_to(root)
            parts = rel.parts
            emotion = parts[0] if len(parts) >= 3 else "unknown"
            lang_folder = parts[1].lower() if len(parts) >= 3 else "unknown"
            lang_code = LANG_CODE.get(lang_folder, "en-IN")

            pbar.set_description(f"{emotion}/{lang_folder}/{audio_path.name[:30]}")
            tqdm.write(f"\n── {rel}")

            transcript = transcribe_clip(client, audio_path, lang_code, log_path)

            if transcript is None:
                tqdm.write(f"  all chunks failed for {audio_path.name}")
                log_error(log_path, str(rel), "all chunks failed")
                errors += 1
                continue

            tqdm.write(f"  [{lang_folder}] {audio_path.name[:40]}  ->  {transcript[:80]!r}")
            ok += 1

            write_csv_row(
                csv_path,
                {
                    "file_path": str(rel),
                    "emotion": emotion,
                    "language": lang_folder,
                    "transcript": transcript,
                },
                write_header=write_header,
            )
            write_header = False

    print(f"\n{'─'*50}")
    print(f"Done.  ok={ok}  errors={errors}")
    print(f"  CSV       : {csv_path}")
    if log_path.exists() and log_path.stat().st_size > 0:
        print(f"  Error log : {log_path}")
    print()


if __name__ == "__main__":
    main()
