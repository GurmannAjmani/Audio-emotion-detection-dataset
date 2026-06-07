
import csv
import shutil
from pathlib import Path

from tqdm import tqdm

CLEANED_DATASET  = Path(r"C:\Users\gurma\Desktop\projs\sarvam\cleaned_dataset")
TRANSLATIONS_CSV = Path(r"C:\Users\gurma\Desktop\projs\sarvam\translations.csv")
OUTPUT_DIR       = Path(r"C:\Users\gurma\Desktop\projs\sarvam\dataset")
OUTPUT_CSV       = OUTPUT_DIR / "dataset.csv"

def load_translations(csv_path: Path) -> dict:
    rows = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["file_path"].replace("\\", "/")
            rows[key] = row
    return rows

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        p for p in CLEANED_DATASET.rglob("*")
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac"}
    )
    if not audio_files:
        print(f"No audio files found in {CLEANED_DATASET}")
        return

    translations = load_translations(TRANSLATIONS_CSV)

    fieldnames = ["filepath", "emotion", "lang", "transcript"]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, src in enumerate(tqdm(audio_files, unit="file", desc="Copying"), start=1):
            new_name = f"clip_{idx}{src.suffix.lower()}"
            dst = OUTPUT_DIR / new_name
            shutil.copy2(src, dst)

            rel = src.relative_to(CLEANED_DATASET).as_posix()
            meta = translations.get(rel, {})
            writer.writerow({
                "filepath":   new_name,
                "emotion":    meta.get("emotion", ""),
                "lang":       meta.get("language", ""),
                "transcript": meta.get("transcript", ""),
            })

    print(f"\nDone.  {len(audio_files)} file(s) → {OUTPUT_DIR}")
    print(f"CSV  → {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
