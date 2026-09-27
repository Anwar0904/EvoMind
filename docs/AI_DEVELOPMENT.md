# EvoMind AI Development

## Current State
- Milestone 0: Foundation — in progress.
- AI development branch: feature/ai-foundation.
- Verified locally: Python 3.13.5 on an Intel Mac.
- Experiment request schema validation: implemented.
- Configurable resource ceiling checks: implemented.
- Example experiment request: implemented and validated.
- Test suite: 64 tests covering requests, resource policies, pipelines, training inputs, and validated training.
- Experiment execution and platform integration: not implemented.
- Runtime resource enforcement: not implemented.

## Setup
Run all commands from the repository root.

Create a local environment:
```bash
python3 -m venv .venv
```

Activate on macOS or Linux:
```bash
source .venv/bin/activate
```

Activate on Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```

Install the recorded AI dependencies:
```bash
python -m pip install -r requirements-ai.txt
python -m pip check
```

Each developer creates their own environment.
The .venv folder is excluded from Git.
Cross-platform installation has not yet been verified.

## Tests
Run the complete current test suite:
```bash
python -m unittest discover -s tests -v
```

Expected: 64 tests pass.

### Request Schema Tests
- Valid request accepted.
- Missing required field rejected.
- Invalid UUID rejected.
- Invalid CPU thread values rejected.
- Unexpected field rejected.
- Duplicate parent IDs rejected.

### Resource Policy Tests
- Example request accepted.
- Requests at exact resource ceilings accepted.
- Requests exceeding each resource ceiling rejected.
- Custom resource policy applied.
- Invalid policy settings rejected.
- Malformed requests return schema errors before resource checks.

## Using the Submission Validator
This runnable example loads the synthetic example request.
Its IDs do not refer to actual database records.

```python
import json
from pathlib import Path

from backend.core.policy import (
    ResourcePolicy,
    validate_experiment_submission,
)

payload = json.loads(
    Path("contracts/examples/experiment-request.v1.json").read_text(
        encoding="utf-8"
    )
)

policy = ResourcePolicy()
errors = validate_experiment_submission(payload, policy)

if errors:
    print("Request rejected:", errors)
else:
    print("Schema and resource-policy checks passed.")
```

Validation follows this order:
1. Check required fields, types, UUID formats, and schema constraints.
2. If schema validation fails, return its errors immediately.
3. Compare requested resources against the configured ceilings.
4. Return an empty list if both stages pass.

An empty error list does not authorize execution.
It does not verify database records, project ownership, pipeline
compatibility, or the remaining search budget.

## Resource Policy
Default ceilings for small development runs:
- Timeout: 300 seconds.
- Memory: 1024 MB.
- CPU threads: 2.

Each ceiling must be a positive integer.
Booleans are not accepted as policy integers.

Configure different ceilings explicitly:
```python
from backend.core.policy import ResourcePolicy

policy = ResourcePolicy(
    max_timeout_seconds=120,
    max_memory_limit_mb=512,
    max_cpu_threads=1,
)
```

These settings are configured limits, not measurements of available
hardware resources.

The current implementation rejects requests exceeding these ceilings.
It does not reserve resources or enforce limits during training.
Runtime enforcement belongs to the future experiment worker.

## Important Files
- contracts/experiment-request.v1.schema.json:
  Machine-readable experiment request contract.
- contracts/examples/experiment-request.v1.json:
  Synthetic example request for validation and integration development.
- backend/core/validation.py:
  JSON Schema validation with UUID format checks.
- backend/core/policy.py:
  Configurable resource ceilings and submission validation.
- tests/test_experiment_request.py:
  Request schema tests.
- tests/test_resource_policy.py:
  Resource policy tests.
- docs/ARCHITECTURE.md:
  Planned architecture and component ownership.
- docs/EXPERIMENT_SCHEMA.md:
  Intended experiment record and lifecycle.
- requirements-ai.txt:
  Snapshot of installed AI dependency versions.

The experiment request schema is implemented.
The full experiment result record and lifecycle remain planned.

## Git Workflow
- Develop AI changes on feature branches.
- Keep secrets, local datasets, and generated artifacts out of Git.
- Run relevant tests before committing implementation changes.
- Commit related code, tests, contracts, and documentation together.
- Push commits to the working feature branch for review.
- Changes on a feature branch are not automatically merged into main.

## Next Work
1. Add a prediction entry point with consistent input normalization.
2. Implement remaining configuration and integration contracts.
3. Verify the first integration with the platform layer.
4. Complete remaining foundation requirements before closing Milestone 0.

## Pipeline Validation
The initial configuration supports tabular classification with
logistic regression, numeric imputation and optional scaling,
and categorical imputation with one-hot encoding.

Implemented files:
- contracts/pipeline.v1.schema.json
- contracts/examples/pipeline.v1.json
- backend/ml/validation.py
- tests/test_pipeline_validation.py

validate_pipeline(payload) returns structured errors.
An empty list means the configuration passes the implemented checks.

Checks cover required fields, supported choices, parameter constraints,
unexpected fields, and non-finite numbers.

Model construction, fitting, and prediction are implemented and tested
on synthetic data. Basic training-data checks are implemented. Broader dataset policies
and runtime resource enforcement remain pending.

## Initial Pipeline Builder
- Implementation: backend/ml/builder.py
- Tests: tests/test_pipeline_builder.py
- Verified packages: pandas 3.0.6 and scikit-learn 1.9.1

Eight builder tests cover:
- Training and prediction with missing values and unseen categories.
- Prediction leaving fitted preprocessing statistics unchanged.
- Unselected columns not affecting predictions.
- Numeric-only and categorical-only pipelines.
- Rejection of duplicate columns, empty selections, and invalid recipes.

This is a functional implementation check, not a research benchmark.
The complete experiment worker and platform integration remain pending.

## Validated Training
Implementation:
- backend/ml/data_validation.py
- backend/ml/training.py

Tests:
- tests/test_data_validation.py
- tests/test_feature_validation.py
- tests/test_training.py

Use train_classification_pipeline() to validate inputs before fitting.

Implemented checks include:
- Feature and target container types.
- Row counts and index alignment.
- Unique row indexes and feature names.
- Missing, unsupported, continuous, or single-class targets.
- Named target columns mistakenly included in features.
- Selected column existence and uniqueness.
- Supported numeric and text categorical values.
- Non-finite numeric feature values.
- Entirely missing selected training columns.

Missing feature cells are allowed.
Entirely missing selected training columns are rejected.
Target-name checking does not detect every form of data leakage.

Training copies selected columns and normalizes supported missing-value
representations before fitting. Caller data remains unchanged.

TrainingInputError exposes structured errors through its errors attribute.
Invalid pipeline recipes are rejected by the builder with ValueError.

The returned object is a fitted scikit-learn Pipeline.
A consistent prediction-normalization entry point is still pending.

Dataset splitting, evaluation, runtime resource enforcement, experiment
tracking, and platform integration remain pending.
