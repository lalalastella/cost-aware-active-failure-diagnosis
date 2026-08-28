"""Exact-context diagnosis utilities for controlled RAG experiments."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from .classifiers import LABELS
from .llm import JsonCompletionClient, _validate_diagnosis_payload, diagnosis_prompt, diagnosis_schema
from .models import DiagnosisResult, Incident


CONTROLLED_PROMPT_VERSION = "controlled-rag-v1"


def render_controlled_context(cases: Sequence[dict[str, Any]]) -> str:
    """Render frozen A3 cases in the same format as the canonical RAG adapter."""

    return "\n".join(
        f"Case {index}: label={case['label']}; "
        f"useful_action={case['useful_action']}; result={case['key_observation']}"
        for index, case in enumerate(cases, start=1)
    )


def context_hash(cases: Sequence[dict[str, Any]]) -> str:
    canonical = json.dumps(list(cases), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def predict_with_context(
    client: JsonCompletionClient,
    incident: Incident,
    cases: Sequence[dict[str, Any]],
) -> DiagnosisResult:
    """Diagnose one incident with exactly the supplied ordered cases."""

    try:
        payload = client.complete_json(
            diagnosis_prompt(incident, render_controlled_context(cases)),
            diagnosis_schema(incident),
        )
        result = _validate_diagnosis_payload(payload, incident, client.model_name)
        return DiagnosisResult(
            result.probabilities,
            result.supporting_evidence,
            model_name=f"controlled_rag:{client.model_name}",
        )
    except Exception as exc:
        uniform = {label: 1.0 / len(LABELS) for label in LABELS}
        return DiagnosisResult(
            uniform,
            model_name=f"controlled_rag:{client.model_name}",
            error=f"{type(exc).__name__}: {exc}",
        )


def prediction_payload(
    incident_id: str,
    base_scenario_id: str,
    truth: str,
    result: DiagnosisResult,
) -> dict[str, Any]:
    return {
        "incident_id": incident_id,
        "base_scenario_id": base_scenario_id,
        "truth": truth,
        "predicted": result.predicted_label,
        "probabilities": result.probabilities,
        "supporting_evidence": list(result.supporting_evidence),
        "model_name": result.model_name,
        "error": result.error,
    }

