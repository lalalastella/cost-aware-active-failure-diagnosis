"""Scenario-deduplicated TF-IDF retrieval and nearest-neighbor classification."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import mean
from typing import Sequence

from .classifiers import BaseClassifier, LABELS, SparseTfidfVectorizer, _normalize
from .features import FeatureMode, incident_to_text
from .models import DiagnosisResult, Incident, IncidentRecord, RetrievedCase


def _cosine(left: dict[int, float], right: dict[int, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(index, 0.0) for index, value in left.items())


class TfidfRetriever:
    """Indexes one centroid per training scenario to avoid variant duplication."""

    name = "tfidf_scenario_retriever"

    def __init__(self, feature_mode: FeatureMode = "full") -> None:
        self.feature_mode = feature_mode
        self.vectorizer = SparseTfidfVectorizer()
        self.records: list[IncidentRecord] = []
        self.vectors: list[dict[int, float]] = []

    def fit(self, records: Sequence[IncidentRecord]) -> "TfidfRetriever":
        if not records:
            raise ValueError("retriever training records must not be empty")
        grouped: dict[str, list[IncidentRecord]] = defaultdict(list)
        for record in records:
            grouped[record.base_scenario_id].append(record)
        # Prefer the clean paired variant as the auditable representative.
        self.records = [
            next(
                (record for record in values if record.variant_metadata.variant_type == "clean"),
                min(values, key=lambda record: record.variant_metadata.variant_index),
            )
            for _, values in sorted(grouped.items())
        ]
        texts = [incident_to_text(record.incident, self.feature_mode) for record in self.records]
        self.vectors = self.vectorizer.fit(texts).transform(texts)
        return self

    def retrieve(
        self,
        incident: Incident,
        k: int = 3,
        exclude_scenario_id: str | None = None,
    ) -> list[RetrievedCase]:
        if k < 1:
            raise ValueError("k must be positive")
        query = self.vectorizer.transform_one(incident_to_text(incident, self.feature_mode))
        scored = [
            (record, _cosine(query, vector))
            for record, vector in zip(self.records, self.vectors)
            if record.base_scenario_id != exclude_scenario_id
        ]
        scored.sort(key=lambda item: (-item[1], item[0].incident_id))
        return [
            RetrievedCase(
                incident_id=record.incident_id,
                base_scenario_id=record.base_scenario_id,
                root_cause=record.root_cause.value,
                similarity=score,
                useful_action=record.oracle.most_informative_action,
                key_observation=record.oracle.action_outcomes[
                    record.oracle.most_informative_action
                ].observation,
            )
            for record, score in scored[:k]
        ]


class TfidfNearestNeighborClassifier(BaseClassifier):
    """Weighted k-nearest-neighbor classification over TF-IDF retrieval vectors."""

    name = "tfidf_nearest_neighbor"

    def __init__(self, k: int = 5, feature_mode: FeatureMode = "full") -> None:
        self.k = k
        self.retriever = TfidfRetriever(feature_mode)

    def fit(self, records: Sequence[IncidentRecord]) -> "TfidfNearestNeighborClassifier":
        self.retriever.fit(records)
        return self

    def predict_one(self, incident: Incident) -> DiagnosisResult:
        cases = self.retriever.retrieve(incident, self.k)
        scores = {label: 1e-3 for label in LABELS}
        for rank, case in enumerate(cases, start=1):
            scores[case.root_cause] += max(case.similarity, 0.0) + 1.0 / (10 * rank)
        probabilities = _normalize(scores)
        evidence = tuple(case.incident_id for case in cases[:3])
        return DiagnosisResult(probabilities, evidence, self.name)


class OptionalSentenceTransformerRetriever:
    """Lazy optional semantic retriever; importing the project never downloads a model."""

    name = "sentence_transformer_scenario_retriever"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name

    def fit(self, records: Sequence[IncidentRecord]) -> "OptionalSentenceTransformerRetriever":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install the 'embeddings' project extra to use sentence-transformer retrieval"
            ) from exc
        grouped: dict[str, list[IncidentRecord]] = defaultdict(list)
        for record in records:
            grouped[record.base_scenario_id].append(record)
        self.records = [min(values, key=lambda item: item.variant_metadata.variant_index) for values in grouped.values()]
        self.model = SentenceTransformer(self.model_name)
        self.embeddings = self.model.encode(
            [incident_to_text(record.incident) for record in self.records],
            normalize_embeddings=True,
        )
        return self

    def retrieve(self, incident: Incident, k: int = 3) -> list[RetrievedCase]:
        query = self.model.encode([incident_to_text(incident)], normalize_embeddings=True)[0]
        scores = [
            (record, float(sum(a * b for a, b in zip(query, embedding))))
            for record, embedding in zip(self.records, self.embeddings)
        ]
        scores.sort(key=lambda item: -item[1])
        return [
            RetrievedCase(
                record.incident_id,
                record.base_scenario_id,
                record.root_cause.value,
                score,
                record.oracle.most_informative_action,
                record.oracle.action_outcomes[record.oracle.most_informative_action].observation,
            )
            for record, score in scores[:k]
        ]


class SentenceTransformerNearestNeighborClassifier(BaseClassifier):
    """Actual sentence-embedding kNN baseline, loaded only when requested."""

    name = "sentence_transformer_nearest_neighbor"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", k: int = 5) -> None:
        self.k = k
        self.retriever = OptionalSentenceTransformerRetriever(model_name)

    def fit(
        self,
        records: Sequence[IncidentRecord],
    ) -> "SentenceTransformerNearestNeighborClassifier":
        self.retriever.fit(records)
        return self

    def predict_one(self, incident: Incident) -> DiagnosisResult:
        cases = self.retriever.retrieve(incident, self.k)
        scores = {label: 1e-3 for label in LABELS}
        for rank, case in enumerate(cases, start=1):
            scores[case.root_cause] += max(case.similarity, 0.0) + 1.0 / (10 * rank)
        return DiagnosisResult(
            _normalize(scores),
            tuple(case.incident_id for case in cases[:3]),
            self.name,
        )


# Compatibility alias for earlier imports. Results use the precise TF-IDF name.
EmbeddingNearestNeighborClassifier = TfidfNearestNeighborClassifier
