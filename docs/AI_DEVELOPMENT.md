# EvoMind AI Development

## Current State
- Milestone 0: Foundation — in progress.
- AI development branch: feature/ai-foundation.
- Verified locally: Python 3.13.5 on an Intel Mac.
- Experiment request validation: implemented.
- Six validator tests: passing.
- Experiment execution and platform integration: not implemented.

## Setup
Run from the repository root.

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
Cross-platform installation has not yet been verified.

## Tests
```bash
python -m unittest discover -s tests -v
```

Current coverage:
- Valid request accepted.
- Missing required field rejected.
- Invalid UUID rejected.
- Invalid CPU thread values rejected.
- Unexpected field rejected.
- Duplicate parent IDs rejected.

## Using the Validator
```python
from backend.core.validation import validate_experiment_request

errors = validate_experiment_request(payload)
if errors:
    # Reject the request and report structured errors.
    ...
else:
    # Continue with ownership, policy, and budget checks.
    ...
```

An empty error list means the request matches the schema.
It does not authorize execution or verify referenced database records.

## Important Files
- contracts/experiment-request.v1.schema.json: request format.
- backend/core/validation.py: validation implementation.
- tests/test_experiment_request.py: automated checks.
- docs/EXPERIMENT_SCHEMA.md: intended experiment lifecycle.
- requirements-ai.txt: installed dependency versions.

## Next Work
1. Add a reusable example request for platform integration.
2. Implement configurable execution policies and resource ceilings.
3. Define and validate the initial pipeline representation.
4. Complete remaining foundation requirements before closing Milestone 0.