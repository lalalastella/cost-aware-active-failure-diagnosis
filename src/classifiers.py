"""Common classifier interface and reproducible offline baselines."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from typing import Protocol, Sequence

from .features import FeatureMode, incident_to_text, visible_evidence_lookup
from .models import DiagnosisResult, Incident, IncidentRecord, ROOT_CAUSES


LABELS: tuple[str, ...] = tuple(cause.value for cause in ROOT_CAUSES)
TOKEN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9_.:/-]*|\d+")


class Classifier(Protocol):
    name: str

    def fit(self, records: Sequence[IncidentRecord]) -> "Classifier": ...

    def predict_one(self, incident: Incident) -> DiagnosisResult: ...

    def predict(self, incidents: Sequence[Incident]) -> list[DiagnosisResult]: ...


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in scores.values())
    if total <= 0:
        return {label: 1.0 / len(LABELS) for label in LABELS}
    return {label: max(0.0, scores.get(label, 0.0)) / total for label in LABELS}


def _softmax(scores: Sequence[float]) -> list[float]:
    peak = max(scores)
    values = [math.exp(value - peak) for value in scores]
    total = sum(values)
    return [value / total for value in values]


class BaseClassifier:
    name = "base"

    def predict(self, incidents: Sequence[Incident]) -> list[DiagnosisResult]:
        return [self.predict_one(incident) for incident in incidents]


class MajorityClassifier(BaseClassifier):
    name = "majority"

    def __init__(self) -> None:
        self.probabilities = {label: 1.0 / len(LABELS) for label in LABELS}

    def fit(self, records: Sequence[IncidentRecord]) -> "MajorityClassifier":
        if not records:
            raise ValueError("training records must not be empty")
        counts = Counter(record.root_cause.value for record in records)
        # Add-one smoothing keeps a valid eight-label distribution on small folds.
        self.probabilities = _normalize({label: counts[label] + 1.0 for label in LABELS})
        return self

    def predict_one(self, incident: Incident) -> DiagnosisResult:
        return DiagnosisResult(dict(self.probabilities), model_name=self.name)


RULE_TERMS: dict[str, dict[str, float]] = {
    "authentication_authorization": {
        "401": 4, "403": 3, "token": 3, "credential": 3, "scope": 4,
        "permission": 4, "denied": 2, "unauthorized": 4, "expired": 4,
        "api key": 4, "role binding": 4,
    },
    "configuration_error": {
        "configuration": 3, "configured": 3, "effective": 2, "manifest": 3,
        "environment variable": 3, "feature flag": 4, "endpoint": 2,
        "pool size": 2, "override": 3,
    },
    "network_communication": {
        "dns": 4, "tls": 4, "firewall": 4, "packet loss": 4, "route": 3,
        "connection reset": 3, "connect timeout": 3, "port": 2,
        "certificate authority": 3, "egress": 3,
    },
    "external_dependency_failure": {
        "503": 2, "degraded": 3, "outage": 4, "no leader": 4,
        "read-only": 4, "cluster": 2, "provider": 2, "dependency": 3,
        "unavailable primary": 4, "service unavailable": 3,
    },
    "resource_exhaustion": {
        "out of memory": 5, "memory limit": 4, "no space left": 5,
        "disk_percent=100": 5, "saturated": 4, "utilization is 100": 4,
        "throttled": 4, "idle=0": 3, "pool utilization": 3,
        "errno=28": 5, "cpu_percent=100": 4,
    },
    "timeout_performance_degradation": {
        "slow": 3, "latency": 3, "deadline exceeded": 4, "duration_ms": 2,
        "contention": 4, "row lock": 4, "serialization": 3,
        "p95": 2, "profile": 2, "throughput": 3,
    },
    "inconsistent_system_state": {
        "stale": 4, "replication lag": 4, "orphaned": 4, "state": 2,
        "cache": 1, "session": 3, "workflow": 3, "disagree": 4,
        "version conflict": 4, "already completed": 3,
    },
    "data_schema_mismatch": {
        "schema": 4, "required field": 4, "unexpected type": 4, "deserialize": 4,
        "enum": 4, "timestamp format": 4, "payload": 2, "field": 1,
        "validation": 2, "cannot parse": 4,
    },
}


class RuleBasedClassifier(BaseClassifier):
    name = "rules"

    def fit(self, records: Sequence[IncidentRecord]) -> "RuleBasedClassifier":
        if not records:
            raise ValueError("training records must not be empty")
        counts = Counter(record.root_cause.value for record in records)
        self.prior = _normalize({label: counts[label] + 1 for label in LABELS})
        return self

    def predict_one(self, incident: Incident) -> DiagnosisResult:
        text = incident_to_text(incident).lower()
        raw: dict[str, float] = {}
        hits_by_label: dict[str, list[str]] = defaultdict(list)
        for label in LABELS:
            score = math.log(self.prior.get(label, 1.0 / len(LABELS)) + 1e-12)
            for term, weight in RULE_TERMS[label].items():
                occurrences = text.count(term)
                if occurrences:
                    score += weight * min(occurrences, 2)
                    hits_by_label[label].append(term)
            raw[label] = score
        probabilities = dict(zip(LABELS, _softmax([raw[label] for label in LABELS])))
        winner = max(probabilities, key=probabilities.get)
        lookup = visible_evidence_lookup(incident)
        evidence = tuple(
            evidence_id
            for evidence_id, value in lookup.items()
            if any(term in value.lower() for term in hits_by_label[winner])
        )[:5]
        return DiagnosisResult(probabilities, evidence, self.name)


class SparseTfidfVectorizer:
    """Small deterministic word/bigram TF-IDF vectorizer."""

    def __init__(self, min_df: int = 1, max_features: int = 6000) -> None:
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []

    @staticmethod
    def tokenize(text: str) -> list[str]:
        words = [token.lower() for token in TOKEN_PATTERN.findall(text)]
        return words + [f"{left}__{right}" for left, right in zip(words, words[1:])]

    def fit(self, texts: Sequence[str]) -> "SparseTfidfVectorizer":
        document_frequency: Counter[str] = Counter()
        term_frequency: Counter[str] = Counter()
        for text in texts:
            tokens = self.tokenize(text)
            document_frequency.update(set(tokens))
            term_frequency.update(tokens)
        candidates = [
            token for token, count in document_frequency.items() if count >= self.min_df
        ]
        candidates.sort(key=lambda token: (-term_frequency[token], token))
        candidates = candidates[: self.max_features]
        self.vocabulary = {token: index for index, token in enumerate(candidates)}
        count = len(texts)
        self.idf = [
            math.log((1 + count) / (1 + document_frequency[token])) + 1.0
            for token in candidates
        ]
        return self

    def transform_one(self, text: str) -> dict[int, float]:
        counts = Counter(
            self.vocabulary[token]
            for token in self.tokenize(text)
            if token in self.vocabulary
        )
        values = {
            index: (1.0 + math.log(count)) * self.idf[index]
            for index, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in values.values()))
        return {index: value / norm for index, value in values.items()} if norm else {}

    def transform(self, texts: Sequence[str]) -> list[dict[int, float]]:
        return [self.transform_one(text) for text in texts]


class TfidfLogisticRegressionClassifier(BaseClassifier):
    """Multinomial logistic regression trained with deterministic sparse SGD."""

    name = "tfidf_logistic_regression"

    def __init__(
        self,
        feature_mode: FeatureMode = "full",
        epochs: int = 90,
        learning_rate: float = 0.25,
        l2: float = 1e-4,
        seed: int = 175,
        max_chars: int | None = None,
    ) -> None:
        self.feature_mode = feature_mode
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.l2 = l2
        self.seed = seed
        self.max_chars = max_chars
        self.vectorizer = SparseTfidfVectorizer()
        self.weights: list[defaultdict[int, float]] = [
            defaultdict(float) for _ in LABELS
        ]
        self.bias = [0.0 for _ in LABELS]
        self.label_index = {label: index for index, label in enumerate(LABELS)}

    def fit(self, records: Sequence[IncidentRecord]) -> "TfidfLogisticRegressionClassifier":
        if not records:
            raise ValueError("training records must not be empty")
        texts = [
            incident_to_text(record.incident, self.feature_mode, self.max_chars)
            for record in records
        ]
        vectors = self.vectorizer.fit(texts).transform(texts)
        targets = [self.label_index[record.root_cause.value] for record in records]
        self.weights = [defaultdict(float) for _ in LABELS]
        counts = Counter(targets)
        total = len(targets) + len(LABELS)
        self.bias = [math.log((counts[index] + 1) / total) for index in range(len(LABELS))]
        order = list(range(len(records)))
        rng = random.Random(self.seed)
        step = 0
        for epoch in range(self.epochs):
            rng.shuffle(order)
            rate = self.learning_rate / math.sqrt(1.0 + epoch * 0.12)
            for row in order:
                step += 1
                vector = vectors[row]
                scores = [
                    self.bias[class_index]
                    + sum(self.weights[class_index][column] * value for column, value in vector.items())
                    for class_index in range(len(LABELS))
                ]
                probabilities = _softmax(scores)
                for class_index in range(len(LABELS)):
                    error = probabilities[class_index] - float(targets[row] == class_index)
                    self.bias[class_index] -= rate * error
                    weights = self.weights[class_index]
                    for column, value in vector.items():
                        weights[column] -= rate * (
                            error * value + self.l2 * weights[column]
                        )
        return self

    def predict_one(self, incident: Incident) -> DiagnosisResult:
        vector = self.vectorizer.transform_one(
            incident_to_text(incident, self.feature_mode, self.max_chars)
        )
        scores = [
            self.bias[class_index]
            + sum(self.weights[class_index][column] * value for column, value in vector.items())
            for class_index in range(len(LABELS))
        ]
        probabilities = dict(zip(LABELS, _softmax(scores)))
        return DiagnosisResult(probabilities, model_name=self.name)
