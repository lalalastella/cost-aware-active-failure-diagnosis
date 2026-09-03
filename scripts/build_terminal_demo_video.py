#!/usr/bin/env python3
"""Render a narration-free terminal-style demo from committed saved artifacts."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "output" / "presentation" / "terminal-demo-baseline-vs-best.mp4"
WIDTH, HEIGHT = 1920, 1080
FPS = 15
BACKGROUND = "#0b1020"
PANEL = "#111827"
MUTED = "#94a3b8"
WHITE = "#f8fafc"
BLUE = "#60a5fa"
GREEN = "#4ade80"
RED = "#fb7185"
AMBER = "#fbbf24"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/SFNSMonoBold.ttf" if bold else "",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


TITLE_FONT = font(37, bold=True)
BODY_FONT = font(28)
SMALL_FONT = font(23)
BADGE_FONT = font(22, bold=True)


def replay_output() -> str:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_saved_demo.py"), "--no-pause"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    output = completed.stdout
    required = [
        "incident_021_v00",
        "configuration_error  [INCORRECT]",
        "resource_exhaustion  [CORRECT]",
        "2 actions / cost 3",
        "deterministic replay of committed held-out predictions",
    ]
    missing = [item for item in required if item not in output]
    if missing:
        raise RuntimeError(f"Saved demo validation failed; missing: {missing}")
    return output


def section(output: str, start: str, end: str | None) -> list[str]:
    body = output.split(start, 1)[1]
    if end:
        body = body.split(end, 1)[0]
    lines = [line.rstrip() for line in body.strip().splitlines()]
    if lines and set(lines[0]) == {"="}:
        lines.pop(0)
    return lines


def wrap_lines(lines: list[str], width: int = 96) -> list[str]:
    wrapped: list[str] = []
    for line in lines:
        if not line:
            wrapped.append("")
        else:
            wrapped.extend(
                textwrap.wrap(
                    line,
                    width=width,
                    subsequent_indent="  " if line.startswith("-") else "",
                    break_long_words=False,
                )
                or [""]
            )
    return wrapped


def line_color(line: str) -> str:
    if "[INCORRECT]" in line:
        return RED
    if "[CORRECT]" in line:
        return GREEN
    if line.startswith("Prediction") or line.startswith("Final prediction"):
        return BLUE
    if "cost" in line.lower() or line.startswith("Step "):
        return AMBER
    if line.startswith("Interpretation") or line.startswith("Observation"):
        return MUTED
    return WHITE


def frame(scene_title: str, lines: list[str], visible: int, scene_no: int) -> np.ndarray:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)

    draw.rounded_rectangle((62, 58, WIDTH - 62, HEIGHT - 58), radius=24, fill=PANEL)
    for i, color in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        draw.ellipse((96 + i * 42, 92, 118 + i * 42, 114), fill=color)
    draw.text((WIDTH - 495, 87), "SAVED HELD-OUT REPLAY", font=BADGE_FONT, fill=BLUE)
    draw.line((92, 145, WIDTH - 92, 145), fill="#334155", width=2)

    draw.text((104, 184), f"{scene_no}. {scene_title}", font=TITLE_FONT, fill=WHITE)
    draw.text(
        (104, 244),
        "incident_021_v00  |  fold 3  |  deterministic artifact replay",
        font=SMALL_FONT,
        fill=MUTED,
    )

    y = 310
    for line in lines[:visible]:
        draw.text((112, y), line, font=BODY_FONT, fill=line_color(line))
        y += 48
    if visible < len(lines):
        draw.rectangle((112, y + 5, 130, y + 37), fill=BLUE)

    draw.text(
        (104, HEIGHT - 105),
        "CS 175 — Cost-Aware Active Failure Diagnosis",
        font=SMALL_FONT,
        fill=MUTED,
    )
    draw.text(
        (WIDTH - 430, HEIGHT - 105),
        "Narration added in presentation",
        font=SMALL_FONT,
        fill=MUTED,
    )
    return np.asarray(image)


def parse_scenes(output: str, mode: str) -> list[tuple[str, list[str], float]]:
    core_scenes = [
        (
            "Incident evidence",
            wrap_lines(section(output, "1. Incident evidence", "2. Simple baseline")),
            7.0,
        ),
        (
            "Simple baseline — TF-IDF",
            wrap_lines(section(output, "2. Simple baseline: TF-IDF logistic regression", "3. Best measured run")),
            7.0,
        ),
        (
            "Best deployable path — Learned gate → Qwen 9B + RAG",
            wrap_lines(section(output, "3. Best deployable path: Learned gate -> Qwen 9B + RAG", "4. Cost-aware active diagnosis")),
            10.0,
        ),
    ]
    if mode == "short":
        return core_scenes
    return core_scenes + [
        (
            "Cost-aware active diagnosis",
            wrap_lines(section(output, "4. Cost-aware active diagnosis", "5. What this case demonstrates")),
            12.0,
        ),
        (
            "What this case demonstrates",
            wrap_lines(section(output, "5. What this case demonstrates", None)),
            10.0,
        ),
    ]


def render(output_path: Path, mode: str) -> None:
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise SystemExit(
            "imageio-ffmpeg is required. Install it in a temporary target and add that target to PYTHONPATH."
        ) from exc

    scenes = parse_scenes(replay_output(), mode=mode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output_path),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        quality=8,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for scene_no, (title, lines, duration) in enumerate(scenes, start=1):
            reveal_seconds = min(4.5, max(1.5, len(lines) * 0.42))
            total_frames = int(duration * FPS)
            for index in range(total_frames):
                elapsed = index / FPS
                visible = min(len(lines), int((elapsed / reveal_seconds) * (len(lines) + 1)))
                writer.send(frame(title, lines, visible, scene_no))
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--mode",
        choices=("short", "full"),
        default="short",
        help="short renders the three required demonstration scenes; full also includes active diagnosis and conclusions",
    )
    args = parser.parse_args()
    render(args.output.resolve(), mode=args.mode)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
