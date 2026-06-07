

from datetime import datetime
from pathlib import Path
import csv
import re

import numpy as np
import soundfile as sf
import torch
from pydub import AudioSegment
from tqdm import tqdm

INPUT_PATH          = r"C:\Users\gurma\Desktop\projs\sarvam\dataset_1"
OUTPUT_ROOT         = r"C:\Users\gurma\Desktop\projs\sarvam\cleaned_dataset"
INPUT_ROOT          = r"C:\Users\gurma\Desktop\projs\sarvam\dataset_1"
CSV_PATH            = r"C:\Users\gurma\Desktop\projs\sarvam\down.csv"
SKIP_EXISTING       = True

TARGET_SECONDS      = 60

# Noise reduction
NR_STATIONARY       = False    # False = non-stationary (handles bg music & varying noise)
                               # True  = stationary (steady hum/fan only)
NR_PROP_DECREASE    = 0.70    # strength 0-1; raise to 0.95 for more aggression

# VAD (silero-vad)
VAD_THRESHOLD       = 0.4    # 0-1; raise if noise is still detected as speech
VAD_MIN_SPEECH_MS   = 250      # discard speech bursts shorter than this
VAD_MIN_SILENCE_MS  = 100      # gaps shorter than this are merged into speech

OUTPUT_SR           = 16_000   # 16 kHz mono
OUTPUT_EXT          = ".wav"
LOG_DIR             = r"C:\Users\gurma\Desktop\projs\sarvam"

USE_GPU             = torch.cuda.is_available()


def is_no_trim(comment: str) -> bool:
    return (comment or "").strip().upper() == "NA"


def load_no_trim_indices(csv_path: Path) -> set[int]:
    """Row indices where comments == NA (keep full 60s clip, no VAD trim)."""
    if not csv_path.exists():
        return set()
    indices: set[int] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            if is_no_trim(row.get("comments", "")):
                indices.add(i)
    return indices


def row_index_from_filename(path: Path) -> int | None:
    """Parse 0005_... → 5 from clip filename."""
    m = re.match(r"^(\d+)_", path.name)
    return int(m.group(1)) if m else None


def find_audio_files(path: Path) -> list[Path]:
    path = path.resolve()
    if path.is_file():
        return [path]
    exts = {".wav", ".mp3", ".flac", ".m4a"}
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def resolve_input_root(input_path: Path, input_root: Path) -> Path:
    input_path = input_path.resolve()
    if input_root:
        return Path(input_root).resolve()
    return input_path if input_path.is_dir() else input_path.parent


def relative_out_path(src: Path, in_root: Path, out_root: Path) -> Path:
    try:
        rel = src.relative_to(in_root)
    except ValueError:
        rel = Path(src.name)
    return Path(out_root) / rel.parent / (src.stem + OUTPUT_EXT)


def load_mono_16k(path: Path) -> tuple[np.ndarray, int]:
    audio = AudioSegment.from_file(str(path))
    audio = audio.set_channels(1).set_frame_rate(OUTPUT_SR)
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
    return samples, OUTPUT_SR


def noisereduce_enhance(samples: np.ndarray, sr: int) -> np.ndarray:
    import noisereduce as nr

    if NR_STATIONARY:
        noise_profile = samples[: int(sr * 0.5)] if len(samples) > int(sr * 0.5) else samples
        return nr.reduce_noise(y=samples, sr=sr, y_noise=noise_profile, prop_decrease=NR_PROP_DECREASE)
    else:
        return nr.reduce_noise(y=samples, sr=sr, stationary=False, prop_decrease=NR_PROP_DECREASE)


def run_silero_vad(samples: np.ndarray, sr: int) -> list[dict]:
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
        verbose=False,
    )
    get_speech_timestamps, _, _, _, _ = utils

    tensor = torch.tensor(samples)
    if USE_GPU:
        model = model.cuda()
        tensor = tensor.cuda()

    return get_speech_timestamps(
        tensor,
        model,
        threshold=VAD_THRESHOLD,
        sampling_rate=sr,
        min_speech_duration_ms=VAD_MIN_SPEECH_MS,
        min_silence_duration_ms=VAD_MIN_SILENCE_MS,
        return_seconds=True,
    )


def pick_best_segments(
    timestamps: list[dict], samples: np.ndarray, sr: int, target_s: float
) -> np.ndarray:
    """Greedily pick longest segments up to target_s, then stitch in time order."""
    ranked = sorted(timestamps, key=lambda t: t["end"] - t["start"], reverse=True)
    budget = target_s
    chosen = []
    for seg in ranked:
        if budget <= 0:
            break
        dur = seg["end"] - seg["start"]
        if dur > budget:
            seg = {"start": seg["start"], "end": seg["start"] + budget}
        chosen.append(seg)
        budget -= seg["end"] - seg["start"]

    chosen.sort(key=lambda t: t["start"])
    pieces = [samples[int(s["start"] * sr): int(s["end"] * sr)] for s in chosen]
    return np.concatenate(pieces) if pieces else samples


def write_failure_log(
    failures: list[tuple[str, str]],
    log_dir: Path,
) -> Path | None:
    """Write noise_filter-{timestamp}.txt with failed files and errors."""
    if not failures:
        return None

    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"noise_filter-{ts}.txt"

    lines = [
        f"noise_filter failures — {datetime.now().isoformat(timespec='seconds')}",
        f"total failures: {len(failures)}",
        "",
    ]
    for file_path, err in failures:
        lines.extend([f"file: {file_path}", f"error: {err}", ""])

    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path


def save_wav(samples: np.ndarray, sr: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), samples, sr, subtype="PCM_16")


def process_file(src: Path, out_path: Path, no_trim: bool = False) -> None:
    label = src.name
    nr_mode = "non-stationary/music" if not NR_STATIONARY else "stationary"

    # Step 1: noisereduce
    tqdm.write(f"  [{label}]  Step 1/4  noisereduce ({nr_mode}) ...")
    samples, sr = load_mono_16k(src)
    try:
        samples = noisereduce_enhance(samples, sr)
    except Exception as e:
        tqdm.write(f"  [{label}]  noisereduce failed ({e}), using original")

    if no_trim:
        actual_s = len(samples) / sr
        tqdm.write(f"  [{label}]  NA row - skipping VAD/trim, saving full {actual_s:.1f}s")
        save_wav(samples, sr, out_path)
        try:
            rel = out_path.relative_to(Path(OUTPUT_ROOT).parent)
        except ValueError:
            rel = out_path.name
        tqdm.write(f"  [{label}]  saved {actual_s:.1f}s -> {rel}")
        return

    # Step 2: silero-vad
    tqdm.write(f"  [{label}]  Step 2/3  silero-vad (speech detection) ...")
    try:
        timestamps = run_silero_vad(samples, sr)
        total_speech = sum(t["end"] - t["start"] for t in timestamps)
        tqdm.write(
            f"  [{label}]  found {len(timestamps)} speech segment(s), "
            f"{total_speech:.1f}s total"
        )
    except Exception as e:
        tqdm.write(f"  [{label}]  VAD failed ({e}), using full audio")
        timestamps = [{"start": 0.0, "end": len(samples) / sr}]

    # Step 3: pick best segments and save
    tqdm.write(f"  [{label}]  Step 3/3  selecting best {TARGET_SECONDS}s + saving ...")
    out_samples = pick_best_segments(timestamps, samples, sr, TARGET_SECONDS)
    actual_s = len(out_samples) / sr
    save_wav(out_samples, sr, out_path)
    try:
        rel = out_path.relative_to(Path(OUTPUT_ROOT).parent)
    except ValueError:
        rel = out_path.name
    tqdm.write(f"  [{label}]  saved {actual_s:.1f}s -> {rel}")


def main() -> None:
    device_str = f"cuda ({torch.cuda.get_device_name(0)})" if USE_GPU else "cpu"
    input_path = Path(INPUT_PATH)
    input_root = resolve_input_root(input_path, Path(INPUT_ROOT))
    out_root = Path(OUTPUT_ROOT)
    no_trim_indices = load_no_trim_indices(Path(CSV_PATH))

    print(f"\nnoise_filter.py")
    print(f"  input      : {input_path}")
    print(f"  input root : {input_root}")
    print(f"  output     : {out_root}")
    print(f"  csv        : {CSV_PATH}")
    print(f"  target len : {TARGET_SECONDS}s  (NA rows: keep full clip)")
    print(f"  no-trim    : {len(no_trim_indices)} row(s) from CSV")
    print(f"  skip exist : {SKIP_EXISTING}")
    print(f"  nr mode    : {'non-stationary (music)' if not NR_STATIONARY else 'stationary'}")
    print(f"  device     : {device_str}")
    print()

    files = find_audio_files(input_path)
    if not files:
        print("No audio files found.")
        return

    already_done, to_process = [], []
    for src in files:
        out = relative_out_path(src, input_root, out_root)
        if SKIP_EXISTING and out.exists():
            already_done.append((src, out))
        else:
            to_process.append(src)

    if already_done:
        print(f"Skipping {len(already_done)} already-cleaned file(s):")
        for src, _ in already_done[:10]:
            try:
                print(f"  {src.relative_to(input_root)}")
            except ValueError:
                print(f"  {src.name}")
        if len(already_done) > 10:
            print(f"  ... and {len(already_done) - 10} more")
    print(f"Processing {len(to_process)} file(s).\n")

    failures = []
    with tqdm(to_process, desc="Files", unit="file", dynamic_ncols=True) as pbar:
        for src in pbar:
            out = relative_out_path(src, input_root, out_root)
            try:
                rel = src.relative_to(input_root)
            except ValueError:
                rel = Path(src.name)
            pbar.set_description(f"{rel}")
            tqdm.write(f"\n── {rel} ─────────────────────────────")
            row_idx = row_index_from_filename(src)
            no_trim = row_idx in no_trim_indices if row_idx is not None else False
            try:
                process_file(src, out, no_trim=no_trim)
            except Exception as e:
                tqdm.write(f"  FAILED: {rel}  ->  {e}")
                failures.append((str(rel), str(e)))

    print(f"\n{'─'*50}")
    print(
        f"Done.  processed={len(to_process)}  "
        f"skipped={len(already_done)}  failed={len(failures)}"
    )
    if failures:
        print("\nFailed files:")
        for name, err in failures:
            print(f"  {name}")
            print(f"    {err}")

    log_path = write_failure_log(failures, Path(LOG_DIR))
    if log_path:
        print(f"\nFailure log: {log_path}")
    print()


if __name__ == "__main__":
    main()
