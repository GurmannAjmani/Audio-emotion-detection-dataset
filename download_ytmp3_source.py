
import argparse
import csv
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tqdm import tqdm


def parse_timestamp(value: str) -> float:
    """Parse m:ss, mm:ss, or h:mm:ss."""
    s = str(value).strip()
    if not s:
        raise ValueError("empty timestamp")
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)

    parts = s.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"unsupported timestamp: {value!r}")


def format_ts(seconds: float) -> str:
    total = int(round(seconds))
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    if hh:
        return f"{hh}:{mm:02d}:{ss:02d}"
    return f"{mm}:{ss:02d}"


def extract_video_id(url: str) -> str:
    m = re.search(r"[?&]v=([^&\s#]+)", url)
    if m:
        vid = m.group(1)
        if len(vid) != 11:
            raise ValueError(
                f"Invalid YouTube video ID {vid!r} ({len(vid)} chars) in {url!r} — must be exactly 11"
            )
        return vid
    for pat in (
        r"/shorts/([\w-]{11})",
        r"/live/([\w-]{11})",
        r"youtu\.be/([\w-]{11})",
    ):
        m = re.search(pat, url)
        if m:
            return m.group(1)
    raise ValueError(f"Could not extract YouTube video ID from {url!r}")


def sanitize_lang(lang: str) -> str:
    s = (lang or "").strip().lower()
    if "hin" in s:
        return "hindi"
    if "eng" in s:
        return "english"
    return re.sub(r"[^a-z0-9]+", "", s) or "unknown"


def sanitize_emotion(emotion: str) -> str:
    s = (emotion or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "", s) or "unknown"


def is_no_trim(comment: str) -> bool:
    """CSV comments == NA → exact 60s clip, no padding or later trimming."""
    return (comment or "").strip().upper() == "NA"


@dataclass(frozen=True)
class ClipRow:
    index: int
    url: str
    video_id: str
    start_s: float
    end_s: float
    emotion_dir: str
    language_dir: str
    no_trim: bool


def load_clip_rows(csv_path: Path, pad_s: float) -> list[ClipRow]:
    rows: list[ClipRow] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            url = (r.get("ytlink") or "").strip()
            if not url:
                continue

            start_s = parse_timestamp(r["Timestamp_start"])
            end_s = parse_timestamp(r["timestamp_end"])
            if end_s <= start_s:
                raise ValueError(
                    f"CSV row {i}: timestamp_end must be after Timestamp_start "
                    f"({r['Timestamp_start']} -> {r['timestamp_end']})"
                )

            no_trim = is_no_trim(r.get("comments", ""))
            if not no_trim:
                start_s = max(0.0, start_s - pad_s)
                end_s = end_s + pad_s

            rows.append(
                ClipRow(
                    index=i,
                    url=url,
                    video_id=extract_video_id(url),
                    start_s=start_s,
                    end_s=end_s,
                    emotion_dir=sanitize_emotion(r.get("Emotion", "")),
                    language_dir=sanitize_lang(r.get("Language", "")),
                    no_trim=no_trim,
                )
            )
    return rows


def run_ytdlp(url: str, source_dir: Path, verbose: bool) -> Path:
    source_dir.mkdir(parents=True, exist_ok=True)
    vid = extract_video_id(url)
    out_file = source_dir / f"ytmp3_{vid}.mp3"
    out_template = str(source_dir / f"ytmp3_{vid}.%(ext)s")

    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--newline",
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "0",
        "-o",
        out_template,
        url,
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    output_lines: list[str] = []

    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        output_lines.append(line)
        if verbose:
            tqdm.write(f"  {vid} | {line}")
            continue
        lower = line.lower()
        if "[download]" in lower and "%" in line:
            tqdm.write(f"  {vid} | {line}")
        elif "[extractaudio]" in lower:
            tqdm.write(f"  {vid} | Converting to MP3...")

    if proc.wait() != 0:
        tail = "\n    ".join(output_lines[-5:]) if output_lines else "(no output)"
        raise RuntimeError(f"yt-dlp failed for {vid}:\n    {tail}")

    if not out_file.exists():
        raise FileNotFoundError(f"Expected output not found: {out_file}")
    return out_file


def clip_mp3(
    src: Path,
    start_s: float,
    end_s: float,
    out_path: Path,
    fmt: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.01, end_s - start_s)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(src),
        "-t",
        f"{duration:.3f}",
    ]

    if fmt == "wav":
        cmd += ["-ar", "16000", "-ac", "1", str(out_path)]
    else:
        cmd += ["-codec:a", "libmp3lame", "-q:a", "0", str(out_path)]

    subprocess.run(cmd, check=True)


def write_failure_log(
    failures: list[tuple[str, str, str]],
    log_dir: Path,
) -> Path | None:
    """Write ytmp3_download-{timestamp}.txt with failed URLs and errors."""
    if not failures:
        return None

    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"ytmp3_download-{ts}.txt"

    lines = [
        f"ytmp3 download failures — {datetime.now().isoformat(timespec='seconds')}",
        f"total failures: {len(failures)}",
        "",
    ]
    for stage, url, err in failures:
        lines.extend([f"[{stage}]", f"url: {url}", f"error: {err}", ""])

    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path


def clip_output_path(out_root: Path, row: ClipRow, fmt: str) -> Path:
    start_i = int(round(row.start_s))
    end_i = int(round(row.end_s))
    return (
        out_root
        / row.emotion_dir
        / row.language_dir
        / f"{row.index:04d}_{row.video_id}_{start_i:06d}_{end_i:06d}.{fmt}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download and clip YouTube audio from down.csv into dataset_1/{emotion}/{language}/."
    )
    ap.add_argument("--csv", default="down.csv", help="CSV with ytlink + timestamps (default: down.csv)")
    ap.add_argument("--source-dir", default="source", help="Full MP3 cache dir (default: source)")
    ap.add_argument(
        "--out-root",
        default="dataset_1",
        help="Output root (default: dataset_1) → dataset_1/{emotion}/{language}/",
    )
    ap.add_argument("--pad", type=float, default=20.0, help="Seconds before/after timestamps (default: 20)")
    ap.add_argument(
        "--format",
        default="wav",
        choices=["wav", "mp3"],
        help="Clipped output format (default: wav, 16kHz mono)",
    )
    ap.add_argument("--verbose", action="store_true", help="Show full yt-dlp output")
    ap.add_argument("--no-skip-existing", action="store_true", help="Re-download / re-clip existing files")
    ap.add_argument(
        "--log-dir",
        default=".",
        help="Directory for ytmp3_download-{timestamp}.txt on failures (default: .)",
    )
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    source_dir = Path(args.source_dir)
    out_root = Path(args.out_root)
    skip = not args.no_skip_existing

    rows = load_clip_rows(csv_path, pad_s=args.pad)
    if not rows:
        print("No rows in CSV.")
        return 1

    unique_urls: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if row.url not in seen:
            seen.add(row.url)
            unique_urls.append(row.url)

    tqdm.write(f"Phase 1: source MP3s → {source_dir.resolve()}/ytmp3_<id>.mp3")
    tqdm.write(f"         {len(unique_urls)} unique video(s) (skip if already cached)")
    tqdm.write("")

    failures: list[tuple[str, str, str]] = []
    src_ok, src_skip, src_fail = 0, 0, 0
    with tqdm(unique_urls, desc="Source MP3s", unit="vid", dynamic_ncols=True) as pbar:
        for i, url in enumerate(pbar, start=1):
            vid = extract_video_id(url)
            out_file = source_dir / f"ytmp3_{vid}.mp3"
            pbar.set_postfix_str(vid)

            if out_file.exists() and skip:
                tqdm.write(f"[{i}/{len(unique_urls)}] ytmp3_{vid}.mp3 — skipped (exists)")
                src_skip += 1
                continue

            tqdm.write(f"[{i}/{len(unique_urls)}] Downloading ytmp3_{vid}.mp3 ...")
            try:
                run_ytdlp(url, source_dir, verbose=args.verbose)
                tqdm.write(f"[{i}/{len(unique_urls)}] Saved ytmp3_{vid}.mp3")
                src_ok += 1
            except (RuntimeError, subprocess.CalledProcessError, FileNotFoundError, ValueError) as e:
                tqdm.write(f"[{i}/{len(unique_urls)}] Failed ytmp3_{vid}.mp3 ({e})")
                failures.append(("source download", url, str(e)))
                src_fail += 1

    tqdm.write("")
    tqdm.write(f"Phase 2: clips → {out_root.resolve()}/<emotion>/<language>/")
    no_trim_n = sum(1 for r in rows if r.no_trim)
    tqdm.write(
        f"         {len(rows)} clip(s), pad ±{args.pad:.0f}s "
        f"({no_trim_n} NA row(s) use exact timestamps)"
    )
    tqdm.write("")

    clip_ok, clip_skip, clip_fail = 0, 0, 0
    with tqdm(rows, desc="Clipping", unit="clip", dynamic_ncols=True) as pbar:
        for row in pbar:
            out_path = clip_output_path(out_root, row, args.format)
            dur = row.end_s - row.start_s
            pbar.set_postfix_str(f"{row.emotion_dir}/{row.language_dir}")

            if out_path.exists() and skip:
                tqdm.write(
                    f"[{row.index}/{len(rows)}] {row.video_id} "
                    f"({row.emotion_dir}/{row.language_dir}) — skipped ({out_path.name})"
                )
                clip_skip += 1
                continue

            src_mp3 = source_dir / f"ytmp3_{row.video_id}.mp3"
            if not src_mp3.exists():
                err = f"missing source {src_mp3.name}"
                tqdm.write(
                    f"[{row.index}/{len(rows)}] {row.video_id} — "
                    f"{err}"
                )
                failures.append(("clip (missing source)", row.url, err))
                clip_fail += 1
                continue

            tqdm.write(
                f"[{row.index}/{len(rows)}] Clipping {row.video_id} "
                f"({row.emotion_dir}/{row.language_dir}) "
                f"{format_ts(row.start_s)}–{format_ts(row.end_s)} [{dur:.0f}s]"
                f"{' [NA: no pad]' if row.no_trim else ''} ..."
            )
            try:
                clip_mp3(src_mp3, row.start_s, row.end_s, out_path, args.format)
                tqdm.write(f"[{row.index}/{len(rows)}] Saved {out_path}")
                clip_ok += 1
            except subprocess.CalledProcessError as e:
                tqdm.write(f"[{row.index}/{len(rows)}] Clip failed ({e})")
                failures.append(("clip", row.url, str(e)))
                clip_fail += 1

    log_path = write_failure_log(failures, Path(args.log_dir))
    tqdm.write("")
    tqdm.write(
        f"Done.\n"
        f"  source: ok={src_ok} skip={src_skip} fail={src_fail}\n"
        f"  clips:  ok={clip_ok} skip={clip_skip} fail={clip_fail}\n"
        f"  output: {out_root.resolve()}"
    )
    if log_path:
        tqdm.write(f"  failure log: {log_path.resolve()}")
    return 0 if (src_fail == 0 and clip_fail == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
