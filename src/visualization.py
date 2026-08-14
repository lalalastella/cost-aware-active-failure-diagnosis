"""Small dependency-free SVG figures for reports and diagnostic traces."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

from .simulator import EpisodeResult


COLORS = (
    "#2563eb",
    "#7c3aed",
    "#db2777",
    "#dc2626",
    "#ea580c",
    "#ca8a04",
    "#16a34a",
    "#0891b2",
)


def _write(path: str | Path, body: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(body, encoding="utf-8")
    return destination


def confusion_matrix_svg(
    matrix: Sequence[Sequence[int]],
    labels: Sequence[str],
    path: str | Path,
    title: str,
) -> Path:
    cell = 46
    left = 230
    top = 90
    width = left + cell * len(labels) + 30
    height = top + cell * len(labels) + 70
    peak = max(max(row) for row in matrix) or 1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="20" y="28" font-family="sans-serif" font-size="18" font-weight="bold">{html.escape(title)}</text>',
        f'<text x="20" y="46" font-family="sans-serif" font-size="10" fill="#4b5563">Rows are true labels; columns are predictions; n={sum(sum(row) for row in matrix)}</text>',
        f'<text x="{left + cell * len(labels) / 2}" y="54" text-anchor="middle" font-family="sans-serif" font-size="12">Predicted label</text>',
        f'<text x="18" y="{top + cell * len(labels) / 2}" transform="rotate(-90 18 {top + cell * len(labels) / 2})" text-anchor="middle" font-family="sans-serif" font-size="12">True label</text>',
    ]
    for index, label in enumerate(labels):
        short = label.replace("_", " ")
        y = top + index * cell + cell * 0.65
        x = left + index * cell + cell / 2
        parts.append(f'<text x="{left - 8}" y="{y}" text-anchor="end" font-family="sans-serif" font-size="9">{html.escape(short)}</text>')
        parts.append(f'<text x="{x}" y="{top - 8}" transform="rotate(-55 {x} {top - 8})" text-anchor="start" font-family="sans-serif" font-size="8">{html.escape(short)}</text>')
        for column, value in enumerate(matrix[index]):
            opacity = 0.08 + 0.82 * value / peak
            cx = left + column * cell
            cy = top + index * cell
            parts.append(f'<rect x="{cx}" y="{cy}" width="{cell - 1}" height="{cell - 1}" fill="#2563eb" fill-opacity="{opacity:.3f}"/>')
            parts.append(f'<text x="{cx + cell / 2}" y="{cy + cell * 0.62}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="{"white" if opacity > .55 else "#111827"}">{value}</text>')
    parts.append("</svg>")
    return _write(path, "\n".join(parts))


def diagnostic_trace_svg(
    episode: EpisodeResult,
    path: str | Path,
) -> Path:
    labels = list(episode.initial_diagnosis.probabilities)
    stages = [episode.initial_diagnosis, *(step.diagnosis_after for step in episode.steps)]
    width = 760
    height = 400
    chart_left, chart_top, chart_width, chart_height = 70, 60, 620, 250
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="24" y="28" font-family="sans-serif" font-size="18" font-weight="bold">Diagnostic trace: {html.escape(episode.incident_id)}</text>',
        f'<text x="24" y="46" font-family="sans-serif" font-size="10" fill="#4b5563">Root-cause probability after each paid diagnostic action</text>',
        f'<text x="18" y="{chart_top + chart_height / 2}" transform="rotate(-90 18 {chart_top + chart_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="10">Probability</text>',
    ]
    for tick in range(6):
        value = tick / 5
        y = chart_top + chart_height * (1 - value)
        parts.append(f'<line x1="{chart_left}" y1="{y}" x2="{chart_left + chart_width}" y2="{y}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{chart_left - 8}" y="{y + 4}" text-anchor="end" font-family="sans-serif" font-size="10">{value:.1f}</text>')
    denominator = max(1, len(stages) - 1)
    for label_index, label in enumerate(labels):
        points = []
        for stage_index, diagnosis in enumerate(stages):
            x = chart_left + chart_width * stage_index / denominator
            y = chart_top + chart_height * (1 - diagnosis.probabilities[label])
            points.append(f"{x:.1f},{y:.1f}")
        color = COLORS[label_index % len(COLORS)]
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{chart_left + chart_width + 8}" y="{chart_top + 12 + label_index * 14}" font-family="sans-serif" font-size="9" fill="{color}">{html.escape(label)}</text>')
    for stage_index in range(len(stages)):
        x = chart_left + chart_width * stage_index / denominator
        caption = "initial" if stage_index == 0 else episode.steps[stage_index - 1].selected_action
        parts.append(f'<text x="{x}" y="{chart_top + chart_height + 20}" transform="rotate(-25 {x} {chart_top + chart_height + 20})" text-anchor="end" font-family="sans-serif" font-size="9">{html.escape(caption)}</text>')
    parts.append(f'<text x="24" y="{height - 18}" font-family="sans-serif" font-size="11">True: {html.escape(episode.true_label)} | Final: {html.escape(episode.final_diagnosis.predicted_label)} | Cost: {episode.accumulated_cost}</text>')
    parts.append("</svg>")
    return _write(path, "\n".join(parts))
