# Project Specification

Status: **Dataset contract v2 (leakage-safe experimental pipeline)**

This document defines the labels, data contract, diagnostic actions, costs, and
split policy for the synthetic incident dataset. Changes after dataset generation
must be documented with a reason and followed by dataset regeneration.

## Root-cause taxonomy

Labels use stable `snake_case` identifiers.

### 1. `authentication_authorization`

Failure to establish identity or obtain permission for an otherwise valid operation.

- Example: An expired OAuth token causes an API to return HTTP 401.
- Exclusion: A correct token sent to the wrong service URL is a configuration error.

### 2. `configuration_error`

An incorrect, missing, stale, or incompatible runtime setting causes the service to
behave incorrectly.

- Example: A deployment uses the production database name in a staging environment.
- Exclusion: A valid configuration cannot reach its target because of packet loss;
  that is a network communication failure.

### 3. `network_communication`

Failure in DNS, routing, transport, firewall, or connection establishment between
otherwise available components.

- Example: DNS resolution intermittently fails for an internal service hostname.
- Exclusion: The connection succeeds but the downstream service returns HTTP 503;
  that is an external dependency failure.

### 4. `external_dependency_failure`

A required service, database, queue, or third-party API is unavailable or unhealthy.

- Example: A payment provider health check reports an outage.
- Exclusion: The dependency is healthy but the client times out because its timeout
  value is too low; that is a configuration error.

### 5. `resource_exhaustion`

A finite compute resource such as memory, CPU, disk, connection pool, file
descriptors, or worker capacity is depleted.

- Example: A process is killed after memory usage reaches the container limit.
- Exclusion: CPU is moderately high only because a downstream request is slow; the
  downstream cause should be labeled instead.

### 6. `timeout_performance_degradation`

The system remains functionally available but latency, throughput, contention, or
slow execution exceeds an operational deadline.

- Example: A database query completes successfully but exceeds the API timeout.
- Exclusion: A request cannot open a TCP connection; that is network communication.

### 7. `inconsistent_system_state`

Components disagree about workflow, cache, session, replication, or lifecycle state,
causing an operation that is individually valid to fail.

- Example: A stale cache says an order is pending after the database marks it paid.
- Exclusion: A JSON field has the wrong type in every component; that is a data or
  schema mismatch.

### 8. `data_schema_mismatch`

The shape, type, version, encoding, or semantic contract of data differs between
producer, consumer, or stored representation.

- Example: A consumer expects `user_id` as an integer but receives a string UUID.
- Exclusion: The payload is valid but rejected because the caller lacks permission;
  that is authentication or authorization.

## Standard incident fields

| Field | Type | Meaning |
| --- | --- | --- |
| `incident_id` | string | Unique generated incident identifier |
| `base_scenario_id` | string | Stable parent scenario; unit of dataset splitting |
| `root_cause` | enum | Hidden ground truth stored only in the label artifact |
| `logs` | list[string] | Ordered application or infrastructure log excerpts |
| `error_message` | string/null | User-visible or top-level error |
| `stack_trace` | string/null | Optional stack trace excerpt |
| `http_status` | integer/null | Relevant HTTP response code |
| `configuration` | object | Non-secret configuration evidence |
| `resource_usage` | object | CPU, memory, disk, pool, or worker observations |
| `service_health` | object | Health summaries for involved services |
| `request_trace` | list[string] | Optional caller/service request path evidence |
| `available_actions` | list[DiagnosticAction] | Uniform visible action names, descriptions, and costs |
| `action_outcomes` | object | Private simulator mapping, never part of a public incident |
| `observations` | list[string] | Results accumulated during active diagnosis |

Secrets and real credentials must never appear in incidents. Optional evidence may
be missing. Public incident JSON, label JSON, and simulator oracle JSON are
separate artifacts. Feature builders must omit identifiers and must never accept a
label or oracle object.

## Diagnostic actions and normalized costs

Cost is an integer from 1 (cheap) to 5 (expensive), representing a combined estimate
of engineer time, execution latency, computational expense, and operational risk.
The same action name normally has the same cost across scenarios.

| Action | Cost | Typical evidence returned |
| --- | ---: | --- |
| `inspect_recent_logs` | 1 | Focused error and exception lines |
| `check_service_health` | 1 | Dependency health endpoint result |
| `inspect_resource_usage` | 1 | CPU, memory, disk, and pool utilization |
| `validate_credentials` | 2 | Token validity, scope, and expiry |
| `validate_configuration` | 2 | Effective configuration and mismatch report |
| `test_connectivity` | 2 | DNS, route, port, and TLS connection result |
| `inspect_application_state` | 2 | Cache/session/workflow consistency result |
| `validate_payload_schema` | 2 | Contract and field-level validation result |
| `profile_request` | 3 | Stage-level latency or resource profile |
| `replay_request` | 4 | Controlled end-to-end reproduction result |

Scenario authors may use a new action only after adding it to this table with a
stable name, cost, and definition. Generated incidents expose the complete catalog
so action availability cannot reveal a scenario's label. Future observations are
private until the simulator executes an action.

## Base-scenario requirements

Each base scenario contains one hidden root cause, initial evidence, at least one
misleading or irrelevant observation, three to five diagnostic actions, an outcome
for every action, and one `most_informative_action`. The root-cause label must not
appear verbatim in logs or error messages.

Week 1 uses one pilot scenario per label. Week 2 expands this to four validated base
scenarios per label (32 total), then generates approximately 10-12 variants per base
scenario.

## Dataset split rule

Split by `base_scenario_id`, **never by generated incident**. All variants descended
from one base scenario must remain in exactly one of train, validation, or test.
Use four stratified scenario-group folds. Each fold contains one scenario from
every root-cause label. For a single active split, one fold is test, the next is
validation, and the remaining two are training, producing a 16/8/8 scenario split.
Rotate the test fold for final cross-validation results. Generated incident IDs
must not influence assignment.

## Week 1 evaluation definitions

- Primary classification metric: macro F1.
- Additional classification metrics: accuracy, macro precision, macro recall,
  top-3 recall, and per-category confusion matrix.
- Retrieval metrics: Precision@K, Recall@K, and mean reciprocal rank.
- Active diagnosis metrics: final accuracy, number of actions, accumulated cost,
  and solved-within-budget rate.
