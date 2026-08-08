"""Expand the eight Week 1 pilots to the curated 32-scenario Week 2 catalog."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
CATALOG = ROOT / "data" / "base_scenarios.json"

COSTS = {
    "inspect_recent_logs": 1,
    "check_service_health": 1,
    "inspect_resource_usage": 1,
    "validate_credentials": 2,
    "validate_configuration": 2,
    "test_connectivity": 2,
    "inspect_application_state": 2,
    "validate_payload_schema": 2,
    "profile_request": 3,
    "replay_request": 4,
}


def scenario(
    scenario_id: str,
    title: str,
    label: str,
    logs: list[str],
    error: str,
    status: int | None,
    configuration: dict,
    resources: dict,
    health: dict,
    noise: str,
    action_outcomes: dict[str, str],
    informative: str,
    stack: str | None = None,
) -> dict:
    return {
        "base_scenario_id": scenario_id,
        "title": title,
        "root_cause": label,
        "initial_evidence": {
            "logs": logs,
            "error_message": error,
            "stack_trace": stack,
            "http_status": status,
            "configuration": configuration,
            "resource_usage": resources,
            "service_health": health,
        },
        "irrelevant_evidence": [noise],
        "actions": [
            {
                "action_name": name,
                "cost": COSTS[name],
                "observation_if_executed": observation,
            }
            for name, observation in action_outcomes.items()
        ],
        "most_informative_action": informative,
    }


ADDITIONAL_SCENARIOS = [
    scenario(
        "auth_002_missing_scope", "Token lacks invoice write scope", "authentication_authorization",
        ["invoice-api denied POST /invoices", "caller subject=report-worker"],
        "Invoice creation was rejected", 403,
        {"required_scope": "invoice.write", "audience": "invoice-api"},
        {"cpu_percent": 24, "memory_percent": 39}, {"invoice-api": "healthy"},
        "The invoice service was deployed two days ago.",
        {"inspect_recent_logs": "Denied calls share the same caller subject.", "check_service_health": "Invoice API is healthy for permitted callers.", "validate_credentials": "The token contains invoice.read but not invoice.write.", "replay_request": "A token with invoice.write succeeds while the original receives 403."},
        "validate_credentials",
    ),
    scenario(
        "auth_003_rotated_api_key", "Worker uses a revoked API key", "authentication_authorization",
        ["vendor response code=401 key_id=legacy-7", "nightly sync aborted"],
        "Vendor sync could not authenticate", 502,
        {"credential_alias": "vendor-sync-key", "rotation_enabled": True},
        {"cpu_percent": 16, "memory_percent": 33}, {"sync-worker": "healthy", "vendor": "healthy"},
        "The previous sync transferred fewer records than usual.",
        {"inspect_recent_logs": "Failures began at the credential rotation time.", "check_service_health": "Vendor status reports normal operation.", "validate_credentials": "The configured key ID was revoked after rotation.", "replay_request": "The replacement key succeeds and the legacy key is rejected."},
        "validate_credentials",
    ),
    scenario(
        "auth_004_service_account_binding", "Service account lost role binding", "authentication_authorization",
        ["object-store operation denied principal=exporter", "export job retrying"],
        "Export destination rejected the write", 403,
        {"service_account": "exporter", "bucket": "daily-exports"},
        {"cpu_percent": 21, "memory_percent": 35}, {"exporter": "healthy", "object-store": "healthy"},
        "The export contains one unusually large file.",
        {"inspect_recent_logs": "All writes by exporter are denied regardless of object size.", "check_service_health": "Object storage is available.", "validate_credentials": "Exporter identity is valid but has no writer role on the bucket.", "validate_configuration": "The target bucket name matches the deployment configuration."},
        "validate_credentials",
    ),
    scenario(
        "config_002_low_client_timeout", "Client timeout is below normal dependency latency", "configuration_error",
        ["pricing request cancelled at 250ms", "pricing server completed duration_ms=410"],
        "Pricing lookup timed out", 504,
        {"pricing_timeout_ms": 250, "recommended_timeout_ms": 1000},
        {"cpu_percent": 28, "memory_percent": 46}, {"pricing": "healthy"},
        "A pricing cache refresh ran earlier.",
        {"inspect_recent_logs": "The client cancels every request at exactly 250 ms.", "check_service_health": "Pricing is healthy with p95 latency of 430 ms.", "validate_configuration": "The deployment overrides the standard 1000 ms timeout with 250 ms.", "profile_request": "The dependency returns normally after the client deadline."},
        "validate_configuration",
    ),
    scenario(
        "config_003_missing_feature_flag", "Required checkout feature flag disabled", "configuration_error",
        ["checkout path unavailable flag=payment_v2", "fallback handler not registered"],
        "Checkout workflow is unavailable", 500,
        {"payment_v2": False, "release": "2026.08"},
        {"cpu_percent": 19, "memory_percent": 42}, {"checkout": "healthy"},
        "A deprecated UI flag remains enabled.",
        {"inspect_recent_logs": "Failures select the unregistered legacy handler.", "check_service_health": "Checkout instances pass health checks.", "validate_configuration": "Release 2026.08 requires payment_v2=true, but the effective value is false.", "replay_request": "The same request succeeds when the flag is enabled."},
        "validate_configuration",
    ),
    scenario(
        "config_004_bad_pool_size", "Database connection pool configured to zero", "configuration_error",
        ["database client initialized max_pool_size=0", "no connection available"],
        "Database operation could not start", 500,
        {"database_pool_size": 0, "environment": "test"},
        {"cpu_percent": 12, "memory_percent": 30}, {"database": "healthy"},
        "The database certificate expires next month.",
        {"inspect_recent_logs": "No connection attempts are emitted after client initialization.", "check_service_health": "Database accepts connections from other clients.", "validate_configuration": "An empty environment variable was parsed as pool size zero.", "test_connectivity": "Direct database connectivity succeeds."},
        "validate_configuration",
    ),
    scenario(
        "network_002_firewall_port", "Firewall blocks cache port after policy update", "network_communication",
        ["cache connect timeout address=cache.internal:6379", "request fell back to database"],
        "Cache connection timed out", 503,
        {"cache_host": "cache.internal", "cache_port": 6379},
        {"cpu_percent": 37, "memory_percent": 55}, {"cache": "healthy"},
        "Cache hit rate dipped during a prior deployment.",
        {"inspect_recent_logs": "Connections time out before any cache protocol response.", "check_service_health": "Cache is healthy within its own namespace.", "test_connectivity": "DNS resolves, but TCP port 6379 is denied by the new egress policy.", "validate_configuration": "Host and port match the cache service definition."},
        "test_connectivity",
    ),
    scenario(
        "network_003_tls_handshake", "TLS handshake fails through stale proxy", "network_communication",
        ["TLS handshake aborted unknown certificate authority", "proxy route=legacy-egress"],
        "Secure connection could not be established", 502,
        {"proxy": "legacy-egress", "tls_verify": True},
        {"cpu_percent": 20, "memory_percent": 40}, {"partner-api": "healthy"},
        "Partner API published new documentation.",
        {"inspect_recent_logs": "Failures occur during TLS negotiation before HTTP exchange.", "check_service_health": "Partner API reports normal availability.", "test_connectivity": "Direct TLS succeeds; the legacy proxy presents an expired intermediate certificate.", "validate_configuration": "The client still routes traffic through legacy-egress."},
        "test_connectivity",
    ),
    scenario(
        "network_004_packet_loss", "Cross-zone packet loss disrupts message broker", "network_communication",
        ["broker connection reset during publish", "publish retry succeeded zone=west-b"],
        "Message publication is intermittent", 503,
        {"broker_port": 9092, "acks": "all"},
        {"cpu_percent": 32, "memory_percent": 48}, {"broker": "healthy"},
        "One broker partition was rebalanced yesterday.",
        {"inspect_recent_logs": "Resets affect only clients in west-a.", "check_service_health": "Broker nodes are healthy.", "test_connectivity": "Cross-zone probes from west-a show 18 percent packet loss.", "replay_request": "Publishes from west-b succeed; identical west-a publishes intermittently reset."},
        "test_connectivity",
    ),
    scenario(
        "dependency_002_database_readonly", "Managed database enters read-only mode", "external_dependency_failure",
        ["database error cannot execute INSERT in a read-only transaction", "write queue growing"],
        "Updates cannot be saved", 503,
        {"database_role": "primary", "connection_mode": "read-write"},
        {"cpu_percent": 23, "memory_percent": 45}, {"app": "healthy", "database": "degraded"},
        "A read replica lag alert resolved earlier.",
        {"inspect_recent_logs": "All reads succeed while writes receive read-only errors.", "check_service_health": "Managed database reports a failover in progress and read-only primary.", "validate_configuration": "The application points to the documented primary endpoint.", "replay_request": "A controlled read succeeds and a controlled write is rejected by the database."},
        "check_service_health",
    ),
    scenario(
        "dependency_003_queue_unavailable", "Message queue cluster has no leader", "external_dependency_failure",
        ["publish rejected no leader for partition", "notification task retained locally"],
        "Notification could not be queued", 503,
        {"topic": "notifications", "acks": "all"},
        {"cpu_percent": 25, "memory_percent": 43}, {"notification-api": "healthy", "broker": "degraded"},
        "Email template cache was refreshed.",
        {"inspect_recent_logs": "Publish attempts reach the broker and receive no-leader responses.", "check_service_health": "Broker reports the notifications partition without a leader.", "test_connectivity": "All broker nodes are reachable.", "replay_request": "Publish continues to fail until broker leadership is restored."},
        "check_service_health",
    ),
    scenario(
        "dependency_004_search_cluster", "Search cluster rejects queries during outage", "external_dependency_failure",
        ["search response status=503 cluster_block_exception", "catalog search failed"],
        "Search is temporarily unavailable", 503,
        {"search_index": "products-v4", "timeout_ms": 3000},
        {"cpu_percent": 27, "memory_percent": 44}, {"catalog": "healthy", "search": "red"},
        "A product import added several new categories.",
        {"inspect_recent_logs": "Queries receive explicit cluster-block responses.", "check_service_health": "Search cluster health is red with unavailable primary shards.", "test_connectivity": "Search nodes accept TCP connections.", "validate_configuration": "The configured index exists and matches the current alias."},
        "check_service_health",
    ),
    scenario(
        "resource_002_disk_full", "Audit service exhausts local disk", "resource_exhaustion",
        ["write failed errno=28 no space left on device", "audit batch paused"],
        "Audit records cannot be persisted", 507,
        {"log_retention_days": 30, "volume_gb": 20},
        {"cpu_percent": 17, "memory_percent": 36, "disk_percent": 100}, {"audit-api": "degraded"},
        "A malformed audit record was skipped.",
        {"inspect_recent_logs": "Writes fail with errno 28 across multiple files.", "inspect_resource_usage": "The audit volume has zero free blocks; old logs occupy 92 percent.", "validate_configuration": "Retention is set to 30 days instead of the standard 7.", "replay_request": "A small write fails before content validation."},
        "inspect_resource_usage",
    ),
    scenario(
        "resource_003_connection_pool", "Database connection pool is saturated", "resource_exhaustion",
        ["connection checkout timed out active=20 idle=0", "requests waiting for pool"],
        "No database connection became available", 503,
        {"database_pool_size": 20, "checkout_timeout_ms": 1000},
        {"cpu_percent": 49, "memory_percent": 61, "db_connections": 20}, {"database": "healthy"},
        "One query logged a deprecated SQL warning.",
        {"inspect_recent_logs": "Pool checkout failures occur while all 20 connections remain active.", "inspect_resource_usage": "Pool utilization is 100 percent with a growing waiter queue.", "check_service_health": "Database is healthy and below its server connection limit.", "profile_request": "Several request paths retain connections during remote API calls."},
        "inspect_resource_usage",
    ),
    scenario(
        "resource_004_cpu_throttle", "Image worker is CPU throttled", "resource_exhaustion",
        ["image task exceeded worker heartbeat", "container throttled_seconds_total rising"],
        "Image processing worker stopped responding", 503,
        {"cpu_limit_cores": 0.25, "worker_threads": 8},
        {"cpu_percent": 100, "memory_percent": 52, "throttle_percent": 76}, {"image-api": "degraded"},
        "The source image uses an uncommon color profile.",
        {"inspect_recent_logs": "Heartbeat misses coincide with image transformations.", "inspect_resource_usage": "The container is throttled during 76 percent of scheduled CPU time.", "validate_configuration": "Eight worker threads share a 0.25-core CPU limit.", "profile_request": "Image decoding consumes CPU continuously but makes slow progress under throttling."},
        "inspect_resource_usage",
    ),
    scenario(
        "performance_002_lock_contention", "Order updates wait on database locks", "timeout_performance_degradation",
        ["update order waited 6120ms for row lock", "request deadline exceeded"],
        "Order update took too long", 504,
        {"request_timeout_ms": 5000, "transaction_isolation": "read_committed"},
        {"cpu_percent": 41, "memory_percent": 50}, {"orders-db": "healthy"},
        "An analytics query ran against a replica.",
        {"inspect_recent_logs": "Slow updates all wait on the same order row lock.", "check_service_health": "Database is available with normal CPU and storage latency.", "profile_request": "Nearly all request time is database lock wait, not execution.", "replay_request": "Concurrent updates reproduce the deadline; isolated updates complete quickly."},
        "profile_request",
    ),
    scenario(
        "performance_003_thread_contention", "Worker thread contention delays API", "timeout_performance_degradation",
        ["request queued worker_wait_ms=3300", "handler duration_ms=420"],
        "Request exceeded its service deadline", 504,
        {"worker_threads": 2, "request_timeout_ms": 3000},
        {"cpu_percent": 46, "memory_percent": 57}, {"api": "healthy"},
        "Response compression ratio changed slightly.",
        {"inspect_recent_logs": "Queue wait dominates execution time during bursts.", "inspect_resource_usage": "Both workers are busy while queued requests grow.", "validate_configuration": "Deployment has two workers instead of the standard eight.", "profile_request": "Requests wait 3.3 seconds for a worker and execute in under half a second."},
        "profile_request",
    ),
    scenario(
        "performance_004_large_payload", "Oversized response serialization is slow", "timeout_performance_degradation",
        ["serialized items=85000 duration_ms=6800", "gateway closed response stream"],
        "Export preview timed out", 504,
        {"page_limit": 100000, "gateway_timeout_ms": 5000},
        {"cpu_percent": 73, "memory_percent": 69}, {"export-api": "healthy"},
        "One returned record contains non-ASCII text.",
        {"inspect_recent_logs": "Only very large previews exceed the deadline.", "inspect_resource_usage": "CPU rises during serialization without reaching its limit.", "profile_request": "JSON serialization consumes 6.8 seconds for 85,000 items.", "replay_request": "A 1,000-item preview succeeds; the full preview times out reproducibly."},
        "profile_request",
    ),
    scenario(
        "state_002_replication_lag", "Replica serves stale account balance", "inconsistent_system_state",
        ["withdrawal rejected displayed_balance=120 stored_balance=40", "replica position behind primary"],
        "Balance changed before withdrawal completed", 409,
        {"read_preference": "replica", "consistency_window_ms": 5000},
        {"cpu_percent": 30, "memory_percent": 45}, {"account-api": "healthy", "database": "healthy"},
        "The customer refreshed the page twice.",
        {"inspect_recent_logs": "The displayed balance came from a replica before the debit was applied there.", "check_service_health": "Primary and replica are available.", "inspect_application_state": "Primary balance is 40; selected replica still reports 120 and lags by 11 seconds.", "replay_request": "A primary read returns 40 while an immediate replica read returns 120."},
        "inspect_application_state",
    ),
    scenario(
        "state_003_orphaned_workflow", "Workflow step disagrees with job record", "inconsistent_system_state",
        ["step finalize rejected job state=running", "workflow engine state=completed"],
        "Job cannot be finalized", 409,
        {"workflow": "document-import", "state_ttl_seconds": 3600},
        {"cpu_percent": 26, "memory_percent": 43}, {"workflow-engine": "healthy"},
        "The uploaded document filename contains spaces.",
        {"inspect_recent_logs": "Completion event was acknowledged but the job record update is absent.", "check_service_health": "Workflow and job services are healthy.", "inspect_application_state": "Workflow is completed at version 9; job record remains running at version 8.", "replay_request": "Finalization succeeds after reconciling the job record."},
        "inspect_application_state",
    ),
    scenario(
        "state_004_session_mismatch", "Session store and cookie versions disagree", "inconsistent_system_state",
        ["session version mismatch cookie=12 store=13", "cart update rejected"],
        "Shopping cart changed in another session", 409,
        {"session_ttl_seconds": 1800, "cookie_signing_version": 3},
        {"cpu_percent": 22, "memory_percent": 40}, {"cart-api": "healthy", "session-store": "healthy"},
        "A product in the cart changed price.",
        {"inspect_recent_logs": "Rejected requests carry cookie session version 12.", "check_service_health": "Cart API and session store are available.", "inspect_application_state": "Session store advanced to version 13, but the client retained a valid signed version-12 cookie.", "replay_request": "Request succeeds after refreshing the session cookie."},
        "inspect_application_state",
    ),
    scenario(
        "schema_002_missing_required_field", "Producer omits required currency field", "data_schema_mismatch",
        ["invoice event rejected missing field currency", "consumer retry scheduled"],
        "Invoice event could not be processed", None,
        {"producer_contract": "invoice-3.0", "consumer_contract": "invoice-2.4"},
        {"cpu_percent": 15, "memory_percent": 37}, {"producer": "healthy", "consumer": "degraded"},
        "The invoice memo is unusually long.",
        {"inspect_recent_logs": "All rejected events omit currency.", "check_service_health": "Producer, broker, and consumer are running.", "validate_payload_schema": "Consumer requires currency, while producer 3.0 removed it without a default.", "replay_request": "Adding currency makes the same event pass validation."},
        "validate_payload_schema",
    ),
    scenario(
        "schema_003_timestamp_format", "Timestamp format changes to epoch milliseconds", "data_schema_mismatch",
        ["parser expected RFC3339 at field created_at", "received numeric token"],
        "Event timestamp could not be parsed", None,
        {"consumer_contract": "events-5.1", "producer_contract": "events-5.2"},
        {"cpu_percent": 14, "memory_percent": 34}, {"event-consumer": "degraded"},
        "Event payload includes an optional debug tag.",
        {"inspect_recent_logs": "Parser errors point to numeric created_at values.", "check_service_health": "All event infrastructure is online.", "validate_payload_schema": "Producer emits epoch milliseconds; consumer accepts only RFC3339 strings.", "replay_request": "RFC3339 input succeeds while numeric input fails."},
        "validate_payload_schema",
    ),
    scenario(
        "schema_004_enum_version", "Consumer does not recognize new order status", "data_schema_mismatch",
        ["unknown enum value partially_refunded for order_status", "message moved to dead letter queue"],
        "Order event contains an unsupported value", None,
        {"consumer_contract": "orders-1.8", "producer_contract": "orders-2.0"},
        {"cpu_percent": 19, "memory_percent": 38}, {"producer": "healthy", "consumer": "degraded"},
        "The order contains a promotional discount.",
        {"inspect_recent_logs": "All rejected messages use the newly introduced status.", "check_service_health": "Producer, broker, and consumer processes are available.", "validate_payload_schema": "Producer 2.0 allows partially_refunded; consumer 1.8 enum does not.", "replay_request": "A legacy status succeeds and partially_refunded is rejected."},
        "validate_payload_schema",
    ),
]


def main() -> None:
    with CATALOG.open(encoding="utf-8") as source:
        pilots = json.load(source)
    pilots = [item for item in pilots if item["base_scenario_id"].split("_")[1] == "001"]
    catalog = pilots + ADDITIONAL_SCENARIOS
    if len(catalog) != 32:
        raise RuntimeError(f"expected 32 scenarios, found {len(catalog)}")
    CATALOG.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

