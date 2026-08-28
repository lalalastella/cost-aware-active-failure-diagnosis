import copy

import pytest

from src.relevance_audit import (
    LABELS,
    PROTOCOL_VERSION,
    disagreement_packet,
    validate_annotations,
    validate_packets,
)


def _blind():
    return {"protocol_version": PROTOCOL_VERSION, "pairs": [{"pair_id": "c1a_001", "query": {}, "retrieved_demonstration": {}}]}


def _metadata():
    rows = []
    for index in range(32):
        rows.append({"pair_id": f"c1a_{index + 1:03d}", "query_incident_id": f"q{index}", "source_conditions": ["natural_top3"]})
    return {"query_count": 32, "pairs": rows}


def test_packet_validation_rejects_blind_leakage():
    blind = {"protocol_version": PROTOCOL_VERSION, "pairs": []}
    metadata = _metadata()
    for row in metadata["pairs"]:
        blind["pairs"].append({"pair_id": row["pair_id"], "query": {}, "retrieved_demonstration": {}})
    validate_packets(blind, metadata)
    leaked = copy.deepcopy(blind)
    leaked["pairs"][0]["similarity"] = 0.9
    with pytest.raises(ValueError, match="leaks"):
        validate_packets(leaked, metadata)


def test_annotation_validation_and_disagreement_packet():
    blind = _blind()
    a = {"protocol_version": PROTOCOL_VERSION, "annotations": [{"pair_id": "c1a_001", "label": LABELS[0], "confidence": 4, "rationale": "direct mechanism"}]}
    b = {"protocol_version": PROTOCOL_VERSION, "annotations": [{"pair_id": "c1a_001", "label": LABELS[1], "confidence": 3, "rationale": "partial mechanism"}]}
    validate_annotations(a, ["c1a_001"])
    packet = disagreement_packet(blind, a, b)
    assert packet["disagreement_count"] == 1
    bad = copy.deepcopy(a)
    bad["annotations"][0]["confidence"] = 6
    with pytest.raises(ValueError, match="confidence"):
        validate_annotations(bad, ["c1a_001"])
