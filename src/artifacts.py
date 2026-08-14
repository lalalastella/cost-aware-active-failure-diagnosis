"""Reproducible experiment artifact storage."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import DiagnosisResult, IncidentRecord


def _stable_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


@dataclass
class ExperimentRun:
    root: Path
    config: dict[str, Any]
    run_id: str | None = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.run_id is None:
            digest = hashlib.sha256(_stable_json(self.config).encode("utf-8")).hexdigest()[:10]
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.run_id = f"{stamp}_{digest}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.write_json(
            "manifest.json",
            {
                "run_id": self.run_id,
                "started_at": self.started_at,
                "config": self.config,
                "environment": {
                    "python": sys.version,
                    "platform": platform.platform(),
                },
            },
        )

    @property
    def path(self) -> Path:
        assert self.run_id is not None
        return self.root / self.run_id

    def write_json(self, relative_path: str, value: object) -> Path:
        destination = self.path / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return destination

    def write_text(self, relative_path: str, value: str) -> Path:
        destination = self.path / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(value, encoding="utf-8")
        return destination

    def write_predictions(
        self,
        relative_path: str,
        records: list[IncidentRecord],
        results: list[DiagnosisResult],
    ) -> Path:
        rows = [
            {
                "incident_id": record.incident_id,
                "base_scenario_id": record.base_scenario_id,
                "truth": record.root_cause.value,
                "predicted": result.predicted_label,
                "probabilities": result.probabilities,
                "supporting_evidence": list(result.supporting_evidence),
                "model_name": result.model_name,
                "error": result.error,
            }
            for record, result in zip(records, results)
        ]
        return self.write_json(relative_path, rows)

