# EvoMind Architecture

Status: planned architecture; implementation is in progress.

## Product
EvoMind discovers and optimizes tabular machine learning pipelines
using experiment memory, evolutionary search, and LLM guidance.

Whether this improves search is a research hypothesis to be tested.

## Ownership
AI Engineer:
- backend/ai: LLM provider adapters
- backend/agents: orchestration and specialized agents
- backend/ml: preprocessing and pipeline construction
- backend/experiments: controlled experiment execution
- backend/memory: experiment history retrieval
- backend/evolution: evolutionary search
- backend/evaluation: metrics and validation
- research: baselines, ablations, and research evaluation

Web and Systems Engineer:
- frontend: user interface and dashboards
- backend/api: platform HTTP endpoints
- backend/models: database entity definitions
- database migrations, authentication, and infrastructure
- docker: deployment configuration

Shared:
- contracts: versioned data schemas
- backend/core: configuration and logging
- docs, tests, and integration

## Integration
- Use one repository with separate feature branches.
- Shared schemas belong in contracts/.
- The platform API invokes AI services through documented interfaces.
- AI modules must work without a frontend or an HTTP request.
- Long experiments run in a separate worker.
- PostgreSQL stores structured metadata.
- Artifact storage holds datasets and trained models.
- Start with polling for experiment status.

## Execution Boundary
LLMs propose structured configurations.
Schema, policy, search-space, and budget checks validate proposals.
Only allowlisted pipeline components may execute.
LLMs cannot execute arbitrary Python or shell commands.

## Evaluation
- Fix the evaluation protocol before search.
- Fit preprocessing only on the training portion of each split.
- Use validation results for candidate selection.
- Keep test results unavailable to the search and planner.
- Record dataset version, code version, configuration, and seeds.
- Compare methods under explicit, comparable resource budgets.

## Development
- Local Python environment: .venv, excluded from Git.
- Current development interpreter: Python 3.13.5.
- Dependency compatibility requires installation and runtime checks.
- Heavy experiments may run on remote compute.
- Ollama is one optional provider behind an LLM interface.
- Never commit secrets, local datasets, or generated model artifacts.

## Web/System Persistence Layer
Next.js
   ↓
FastAPI
   ↓
SQLAlchemy
   ↓
Psycopg
   ↓
PostgreSQL

## Authentication Flow

Browser
  ↓
POST /api/v1/auth/login
  ↓
FastAPI
  ↓
Auth Service
  ↓
PostgreSQL User
  ↓
Argon2 password verification
  ↓
JWT issued
  ↓
HttpOnly cookie
  ↓
Protected requests
  ↓
get_current_user()

*Authentication mechanism:*
JWT access token

*Storage:*
HttpOnly cookie

*Password hashing:*
Argon2

*Token lifetime:*
60 minutes (development configuration)

*Production:*
Secure cookies must be enabled under HTTPS.