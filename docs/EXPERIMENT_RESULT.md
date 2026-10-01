# Experiment Result Contract v1

## Implementation

- Schema: contracts/experiment-result.v1.schema.json
- Validator: backend/experiments/validation.py
- Tests: tests/test_experiment_result.py

Fourteen result-validation tests passed.
The full project suite currently contains 119 passing tests.

## Purpose

This contract describes the terminal result of one experiment attempt.

It is separate from:
- The experiment request.
- Progress events such as queued and running.
- The detailed local demo record.

The AI service will produce this result for the platform.
Service integration is not implemented yet.

## Required Fields

- schema_version: "1.0"
- experiment_id: originating experiment UUID
- project_id: originating project UUID
- run_id: originating search-run UUID
- status: completed, failed, rejected, or cancelled
- finished_at: UTC timestamp ending in Z
- duration_seconds: finite, nonnegative elapsed attempt time
- validation_metrics: metric object or null
- error: error object or null

The service must copy identity fields from the validated request.
Schema validation alone does not check identity correspondence or ownership.

## Status Rules

completed:
- Execution and evaluation succeeded.
- validation_metrics contains accuracy and f1_macro.
- error must be null.

failed:
- Execution started but failed.
- validation_metrics must be null.
- error is required.

rejected:
- Pre-execution checks prevented execution.
- validation_metrics must be null.
- error is required.

cancelled:
- Execution stopped or was prevented from starting.
- validation_metrics must be null.
- error may contain a reason or be null.

Cancellation behavior is not implemented merely by defining this status.

## Metrics

Initial metric fields:
- accuracy
- f1_macro

Both must be finite numbers between 0 and 1.
Scores use fractions: 0.75 means 75 percent accuracy.

An unsuccessful attempt uses null metrics, not fabricated zero scores.
Additional metrics require an explicit contract update.

## Errors

An error object contains:
- code: uppercase machine-readable identifier.
- message: nonempty explanation, limited to 1000 characters.

Example code: INVALID_TRAINING_DATA.

Error codes will be finalized with the service implementation.
Platform-facing messages must not expose secrets, raw datasets,
or internal tracebacks.

## Timestamp Format

Accepted examples:
- 2026-09-27T12:00:00Z
- 2026-09-27T12:00:00.123456Z

Use uppercase T and Z.
Calendar-invalid dates and other timezone representations are rejected
by this implementation.

## Validation

Call validate_experiment_result(payload).

An empty list means the implemented result checks passed.
Otherwise, each error contains path, rule, and message.

Validation does not establish:
- That training actually happened.
- That reported metrics are truthful.
- That referenced records exist.
- That the caller owns the project.
- That runtime resource limits were enforced.

Those responsibilities belong to execution and platform components.

## Integration Boundary

The platform should use this contract for terminal results.
Detailed reproducibility metadata will be stored separately and linked
through experiment_id.

The current saved demo JSON is not an instance of this contract.
An AI service adapter will connect the existing ML flow to this result.