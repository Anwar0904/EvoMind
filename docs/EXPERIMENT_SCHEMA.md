# Experiment Contract

Status: initial design; executable validation is not implemented yet.
Contract version: 1.0

## Purpose
An experiment evaluates one pipeline configuration on one dataset
version using a fixed evaluation protocol and random seed.

A search run groups multiple experiments.

## Required Identity Fields
- schema_version: contract version, initially "1.0"
- experiment_id: unique UUID
- project_id: owning project UUID
- run_id: search run UUID
- dataset_version_id: immutable dataset version UUID
- pipeline_version_id: immutable pipeline configuration UUID
- evaluation_protocol_id: immutable split and metric configuration UUID
- random_seed: integer from 0 to 4294967295

Referenced configurations must remain retrievable and immutable.

## Lifecycle
Allowed statuses:
- queued
- running
- completed
- failed
- cancelled
- rejected

Allowed transitions:
- queued -> running, cancelled, rejected
- running -> completed, failed, cancelled

Terminal records are immutable.
A retry creates a new experiment linked by retry_of_experiment_id.

Rejected means validation prevented training.
Failed means execution started but did not finish successfully.
Cancelled means execution has stopped or was prevented from starting.

## Timestamps
Use UTC ISO 8601 timestamps:
- created_at: required
- started_at: null until execution starts
- finished_at: null until a terminal status is reached

## Results
- metrics: list, empty until results are available
- Each metric contains name, value, and split.
- Metric values must be finite numbers.
- Search-visible splits are train and validation.
- Failed or unavailable metrics are not replaced with zero.
- A completed experiment requires a valid primary validation metric.
- Test-set results belong to a separate final evaluation record.

## Resources
Record measured values when available:
- duration_seconds
- peak_memory_mb

Record configured limits separately:
- timeout_seconds
- memory_limit_mb
- cpu_threads

Unavailable measurements are null, not zero.

## Errors
error is null unless an error or rejection is recorded.
When present, it contains:
- code: stable machine-readable identifier
- message: explanation without secrets

Failed and rejected experiments require an error object.

## Lineage
- parent_experiment_ids: list of parent UUIDs, initially empty
- generation: nonnegative integer, initially 0
- retry_of_experiment_id: UUID or null

Multiple parents support evolutionary crossover.

## Reproducibility
Before execution, record:
- code_commit
- dependency_lock_hash
- execution_environment
- dataset fingerprint and split fingerprint through referenced records
- complete pipeline configuration through pipeline_version_id

LLM proposal provenance is recorded separately and linked when applicable.

## Validation Boundary
The platform checks identity and project access.
The AI worker checks pipeline validity and evaluation constraints.
Both use the same versioned contract.

This document describes the intended contract.
It does not mean execution, persistence, or validation already exists.