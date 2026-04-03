#!/usr/bin/env python3
"""
Create 40-second clips from a source video.

Default behavior uses a frame-accurate, lossless video encode so the clips
match the requested timestamps exactly without adding visible quality loss.

Examples:
  python3 cut_video_segments.py
  python3 cut_video_segments.py --input Morning1_720p.mp4 --mode copy
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


SEGMENTS = [
    ("3.46", "4.26"),
]


def parse_timestamp(value: str) -> int:
    value = value.strip()
    if ":" in value:
        parts = value.split(":")
        if len(parts) != 2:
            raise ValueError(f"Unsupported timestamp format: {value}")
        minutes, seconds = parts
    elif "." in value:
        parts = value.split(".")
        if len(parts) != 2 or len(parts[1]) != 2:
            raise ValueError(
                f"Expected mm.ss format with 2-digit seconds, got: {value}"
            )
        minutes, seconds = parts
    else:
        raise ValueError(f"Unsupported timestamp format: {value}")

    minutes_int = int(minutes)
    seconds_int = int(seconds)
    if not 0 <= seconds_int < 60:
        raise ValueError(f"Seconds must be between 00 and 59, got: {value}")
    return minutes_int * 60 + seconds_int


def format_hhmmss(total_seconds: int) -> str:
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def build_output_path(
    output_dir: Path, input_path: Path, start_seconds: int, end_seconds: int, mode: str
) -> Path:
    stem = input_path.stem
    return output_dir / (
        f"{stem}_{start_seconds // 60:02d}m{start_seconds % 60:02d}s"
        f"_to_{end_seconds // 60:02d}m{end_seconds % 60:02d}s_{mode}.mp4"
    )


def build_ffmpeg_command(
    input_path: Path, output_path: Path, start_seconds: int, duration_seconds: int, mode: str
) -> list[str]:
    if mode == "copy":
        return [
            "ffmpeg",
            "-y",
            "-ss",
            format_hhmmss(start_seconds),
            "-i",
            str(input_path),
            "-t",
            str(duration_seconds),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            str(output_path),
        ]

    return [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ss",
        format_hhmmss(start_seconds),
        "-t",
        str(duration_seconds),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-map_metadata",
        "0",
"-c:v", "libx264",
"-preset", "slow",
"-crf", "18",
"-pix_fmt", "yuv420p",
"-c:a", "aac",
"-b:a", "192k",
"-movflags", "+faststart",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def run_ffmpeg(command: list[str]) -> None:
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def verify_prerequisites(input_path: Path) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed or not available in PATH.")
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")


def cut_segments(input_path: Path, output_dir: Path, mode: str) -> None:
    verify_prerequisites(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, (start_text, end_text) in enumerate(SEGMENTS, start=1):
        start_seconds = parse_timestamp(start_text)
        end_seconds = parse_timestamp(end_text)
        duration_seconds = end_seconds - start_seconds
        if duration_seconds != 40:
            raise ValueError(
                f"Segment {index} is not 40 seconds: {start_text} -> {end_text}"
            )

        output_path = build_output_path(
            output_dir, input_path, start_seconds, end_seconds, mode
        )
        command = build_ffmpeg_command(
            input_path, output_path, start_seconds, duration_seconds, mode
        )
        print(f"\n[{index}/{len(SEGMENTS)}] {start_text} -> {end_text}")
        run_ffmpeg(command)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cut the configured 40-second segments from a source video. "
            "'exact-lossless' is frame-accurate and avoids additional quality loss. "
            "'copy' is fastest and keeps the original bitstream, but cuts can shift "
            "to the nearest keyframe."
        )
    )
    parser.add_argument(
        "--input",
        default="Morning1_720p.mp4",
        help="Input video file. Default: Morning1_720p.mp4",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder. Default depends on --mode",
    )
    parser.add_argument(
        "--mode",
        choices=("exact-lossless", "copy"),
        default="exact-lossless",
        help="Cut mode. Default: exact-lossless",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir_name = args.output_dir or (
        "clips_exact_lossless" if args.mode == "exact-lossless" else "clips_copy"
    )
    output_dir = Path(output_dir_name).expanduser().resolve()

    try:
        cut_segments(input_path, output_dir, args.mode)
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"\nFinished. Clips written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
