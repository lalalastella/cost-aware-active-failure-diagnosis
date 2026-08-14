"""Canonical action catalog shared by every generated incident."""

from __future__ import annotations

from .models import DiagnosticAction, RootCause


ACTION_CATALOG: dict[str, tuple[int, str]] = {
    "inspect_recent_logs": (1, "Inspect focused recent application and infrastructure logs."),
    "check_service_health": (1, "Check health endpoints for involved services and dependencies."),
    "inspect_resource_usage": (1, "Inspect CPU, memory, disk, pool, and worker utilization."),
    "validate_credentials": (2, "Validate identity, token expiry, scopes, and permissions."),
    "validate_configuration": (2, "Compare effective configuration with the expected deployment."),
    "test_connectivity": (2, "Test DNS, route, port, firewall, and TLS connectivity."),
    "inspect_application_state": (2, "Compare cache, session, workflow, and persisted state."),
    "validate_payload_schema": (2, "Validate payload shape, types, versions, and encoding."),
    "profile_request": (3, "Profile stage-level latency and resource consumption."),
    "replay_request": (4, "Run a controlled end-to-end reproduction of the request."),
}


PRIMARY_ACTION_BY_CAUSE: dict[RootCause, str] = {
    RootCause.AUTHENTICATION_AUTHORIZATION: "validate_credentials",
    RootCause.CONFIGURATION_ERROR: "validate_configuration",
    RootCause.NETWORK_COMMUNICATION: "test_connectivity",
    RootCause.EXTERNAL_DEPENDENCY_FAILURE: "check_service_health",
    RootCause.RESOURCE_EXHAUSTION: "inspect_resource_usage",
    RootCause.TIMEOUT_PERFORMANCE_DEGRADATION: "profile_request",
    RootCause.INCONSISTENT_SYSTEM_STATE: "inspect_application_state",
    RootCause.DATA_SCHEMA_MISMATCH: "validate_payload_schema",
}


def standard_actions() -> list[DiagnosticAction]:
    return [
        DiagnosticAction(action_name=name, cost=cost, description=description)
        for name, (cost, description) in ACTION_CATALOG.items()
    ]


def neutral_observation(action_name: str) -> str:
    descriptions = {
        "inspect_recent_logs": "Recent logs contain no additional cause-specific signal.",
        "check_service_health": "All checked services report normal health.",
        "inspect_resource_usage": "Measured resources remain within their expected operating ranges.",
        "validate_credentials": "Credentials are valid, current, and sufficiently authorized.",
        "validate_configuration": "Effective configuration matches the expected deployment values.",
        "test_connectivity": "DNS, routing, ports, and TLS connectivity all succeed.",
        "inspect_application_state": "Cache, session, workflow, and persisted state are consistent.",
        "validate_payload_schema": "The payload conforms to the expected schema and version.",
        "profile_request": "The profile reveals no unexpected latency or resource bottleneck.",
        "replay_request": "The controlled replay provides no additional cause-specific signal.",
    }
    return descriptions[action_name]

