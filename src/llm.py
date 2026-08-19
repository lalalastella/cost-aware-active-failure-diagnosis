"""Provider-neutral, schema-validated instruction and RAG classifiers/policies."""

from __future__ import annotations

import hashlib
import json
import math
import urllib.error
import urllib.request
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from .classifiers import BaseClassifier, LABELS
from .features import incident_to_text, visible_evidence_lookup
from .models import DiagnosisResult, DiagnosticState, Incident, IncidentRecord
from .retrieval import TfidfRetriever


PROMPT_VERSION = "diagnosis-v5"
RAG_PROMPT_VERSION = "rag-diagnosis-v5"
ACTION_PROMPT_VERSION = "action-v1"


class JsonCompletionClient(Protocol):
    """Minimal interface for an API, local model, or deterministic test double."""

    model_name: str

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]: ...


class OllamaJsonClient:
    """Local Ollama adapter using only the Python standard library."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 120.0,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        num_predict: int = 512,
        seed: int = 175,
        think: bool = False,
    ) -> None:
        if num_ctx < 512:
            raise ValueError("num_ctx must be at least 512")
        if num_predict < 64:
            raise ValueError("num_predict must be at least 64")
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.seed = seed
        self.think = think

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(
                {
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "format": schema,
                    "stream": False,
                    # Reasoning models such as Qwen 3.5 may otherwise spend the
                    # response budget in a separate thinking field and leave
                    # message.content empty. Diagnosis needs only the JSON result.
                    "think": self.think,
                    "options": {
                        "temperature": self.temperature,
                        "num_ctx": self.num_ctx,
                        "num_predict": self.num_predict,
                        "seed": self.seed,
                    },
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"local Ollama request failed: {exc}") from exc
        message = payload.get("message", {})
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            thinking = message.get("thinking", "") if isinstance(message, dict) else ""
            thinking_length = len(thinking) if isinstance(thinking, str) else 0
            raise ValueError(
                "Ollama response contained no JSON in message.content "
                f"(done_reason={payload.get('done_reason')!r}, "
                f"thinking_chars={thinking_length}); disable thinking or increase num_ctx"
            )
        if payload.get("done_reason") == "length":
            raise ValueError(
                "Ollama reached its generation/context limit before completing JSON; "
                "use a stronger model or simplify the output contract"
            )
        try:
            decoded = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Ollama message.content was not valid JSON "
                f"(line={exc.lineno}, column={exc.colno})"
            ) from exc
        if not isinstance(decoded, dict):
            raise ValueError("Ollama JSON response must be an object")
        return decoded


@dataclass
class CompletionAudit:
    prompt_hash: str
    prompt_version: str
    model_name: str
    latency_seconds: float
    cache_hit: bool
    approximate_input_tokens: int
    error: str | None = None


class CachedJsonClient:
    """Wrap a provider client with a versioned disk cache and call audit log."""

    def __init__(
        self,
        client: JsonCompletionClient,
        cache_dir: str | Path,
        prompt_version: str,
    ) -> None:
        self.client = client
        self.model_name = client.model_name
        self.cache_dir = Path(cache_dir)
        self.prompt_version = prompt_version
        self.audits: list[CompletionAudit] = []

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        key_payload = json.dumps(
            {
                "model": self.model_name,
                "prompt_version": self.prompt_version,
                "prompt": prompt,
                "schema": schema,
            },
            sort_keys=True,
        )
        prompt_hash = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
        cache_path = self.cache_dir / f"{prompt_hash}.json"
        started = time.perf_counter()
        cache_hit = cache_path.exists()
        error: str | None = None
        try:
            if cache_hit:
                response = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                response = self.client.complete_json(prompt, schema)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps(response, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            return response
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.audits.append(
                CompletionAudit(
                    prompt_hash=prompt_hash,
                    prompt_version=self.prompt_version,
                    model_name=self.model_name,
                    latency_seconds=time.perf_counter() - started,
                    cache_hit=cache_hit,
                    approximate_input_tokens=max(1, len(prompt) // 4),
                    error=error,
                )
            )


DIAGNOSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["probabilities", "supporting_evidence"],
    "properties": {
        "probabilities": {
            "type": "object",
            "required": list(LABELS),
            "properties": {
                label: {"type": "number", "minimum": 0.0, "maximum": 1.0}
                for label in LABELS
            },
            "additionalProperties": False,
        },
        "supporting_evidence": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 3,
            "uniqueItems": True,
        },
    },
    "additionalProperties": False,
}


def diagnosis_schema(incident: Incident) -> dict[str, Any]:
    """Bind the generic output contract to this incident's visible evidence IDs."""

    return {
        **DIAGNOSIS_SCHEMA,
        "properties": {
            **DIAGNOSIS_SCHEMA["properties"],
            "supporting_evidence": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": sorted(visible_evidence_lookup(incident)),
                },
                "maxItems": 3,
                "uniqueItems": True,
            },
        },
    }


def _validate_diagnosis_payload(
    payload: dict[str, Any],
    incident: Incident,
    model_name: str,
) -> DiagnosisResult:
    if not isinstance(payload, dict):
        raise ValueError("LLM response must be a JSON object")
    probabilities = payload.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != set(LABELS):
        raise ValueError("LLM probabilities must contain exactly the eight labels")
    converted = {label: float(probabilities[label]) for label in LABELS}
    if any(not math.isfinite(value) or value < 0 for value in converted.values()):
        raise ValueError("LLM probabilities must be finite and non-negative")
    total = sum(converted.values())
    if total <= 0:
        raise ValueError("LLM probability sum must be positive")
    converted = {label: value / total for label, value in converted.items()}
    evidence = payload.get("supporting_evidence", [])
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        raise ValueError("supporting_evidence must be a list of evidence IDs")
    # The rendered incident shows identifiers as ``[logs.0]``. Models commonly
    # copy the delimiters even though the canonical identifier is ``logs.0``.
    # Accept both representations, but store one unambiguous internal form.
    canonical_evidence = [
        item[1:-1] if item.startswith("[") and item.endswith("]") else item
        for item in evidence
    ]
    valid_evidence = set(visible_evidence_lookup(incident))
    unsupported = set(canonical_evidence) - valid_evidence
    if unsupported:
        raise ValueError(f"unsupported evidence IDs: {sorted(unsupported)}")
    return DiagnosisResult(
        converted,
        tuple(dict.fromkeys(canonical_evidence)),
        model_name=f"llm:{model_name}",
    )


def diagnosis_prompt(incident: Incident, retrieved_context: str = "") -> str:
    context_section = (
        "\nHistorical training incidents (examples only; never cite their text "
        "as current supporting evidence):\n"
        f"{retrieved_context}\n"
        if retrieved_context
        else ""
    )
    return f"""You diagnose software-service incidents.
Return a JSON object with:
- probabilities: one probability for every allowed label, summing to 1
- supporting_evidence: at most three identifier names copied from incident
  brackets, but omit the bracket characters (for example logs.0, not [logs.0])

Allowed labels: {", ".join(LABELS)}
Do not infer from incident IDs; none are supplied. Do not invent evidence.
{context_section}
Current public incident:
{incident_to_text(incident)}
"""


class InstructionLLMClassifier(BaseClassifier):
    name = "instruction_llm"

    def __init__(self, client: JsonCompletionClient) -> None:
        self.client = client

    def fit(self, records: Sequence[IncidentRecord]) -> "InstructionLLMClassifier":
        return self

    def predict_one(self, incident: Incident) -> DiagnosisResult:
        try:
            payload = self.client.complete_json(
                diagnosis_prompt(incident),
                diagnosis_schema(incident),
            )
            return _validate_diagnosis_payload(payload, incident, self.client.model_name)
        except Exception as exc:
            uniform = {label: 1.0 / len(LABELS) for label in LABELS}
            return DiagnosisResult(
                uniform,
                model_name=f"llm:{self.client.model_name}",
                error=f"{type(exc).__name__}: {exc}",
            )


class RagLLMClassifier(InstructionLLMClassifier):
    name = "rag_llm"

    def __init__(self, client: JsonCompletionClient, k: int = 3) -> None:
        super().__init__(client)
        self.k = k
        self.retriever = TfidfRetriever()

    def fit(self, records: Sequence[IncidentRecord]) -> "RagLLMClassifier":
        self.retriever.fit(records)
        return self

    def predict_one(self, incident: Incident) -> DiagnosisResult:
        cases = self.retriever.retrieve(incident, self.k)
        context = "\n".join(
            (
                f"Case {index}: label={case.root_cause}; "
                f"useful_action={case.useful_action}; "
                f"result={case.key_observation}"
            )
            for index, case in enumerate(cases, start=1)
        )
        try:
            payload = self.client.complete_json(
                diagnosis_prompt(incident, context),
                diagnosis_schema(incident),
            )
            result = _validate_diagnosis_payload(payload, incident, self.client.model_name)
            return DiagnosisResult(
                result.probabilities,
                result.supporting_evidence,
                model_name=f"rag_llm:{self.client.model_name}",
            )
        except Exception as exc:
            uniform = {label: 1.0 / len(LABELS) for label in LABELS}
            return DiagnosisResult(
                uniform,
                model_name=f"rag_llm:{self.client.model_name}",
                error=f"{type(exc).__name__}: {exc}",
            )


ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["action_name"],
    "properties": {"action_name": {"type": "string"}},
    "additionalProperties": False,
}


class LLMActionPolicy:
    name = "llm_action"

    def __init__(
        self,
        client: JsonCompletionClient,
        retriever: TfidfRetriever | None = None,
        k: int = 3,
    ) -> None:
        self.client = client
        self.retriever = retriever
        self.k = k
        if retriever is not None:
            self.name = "rag_llm_action"

    def choose_action(
        self,
        state: DiagnosticState,
        diagnosis: DiagnosisResult,
    ) -> str | None:
        remaining = {action.action_name: action.cost for action in state.affordable_actions}
        if not remaining:
            return None
        context = ""
        if self.retriever is not None:
            cases = self.retriever.retrieve(state.incident, self.k)
            context = "\n".join(
                f"Historical label={case.root_cause}, useful_action={case.useful_action}"
                for case in cases
            )
        prompt = f"""Choose exactly one next diagnostic action.
Use current uncertainty and action cost. Return JSON with only action_name.
Current probabilities: {json.dumps(diagnosis.probabilities, sort_keys=True)}
Remaining actions and costs: {json.dumps(remaining, sort_keys=True)}
Historical context:
{context}
Public incident:
{incident_to_text(state.incident)}
"""
        payload = self.client.complete_json(prompt, ACTION_SCHEMA)
        action_name = payload.get("action_name") if isinstance(payload, dict) else None
        if action_name not in remaining:
            raise ValueError(f"LLM selected invalid action: {action_name}")
        return action_name
