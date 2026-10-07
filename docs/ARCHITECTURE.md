# EvoMind Architecture

## 1. System Overview

**EvoMind** is an LLM-guided evolutionary AutoML research platform for autonomous machine-learning pipeline discovery and optimization.

The project focuses on supervised tabular machine-learning problems and investigates whether structured LLM feedback from prior experiments can improve evolutionary pipeline search efficiency under controlled computational budgets.

EvoMind is both:

1. a research engine for controlled AutoML experimentation, and
2. a Web/System platform that allows users to interact with that engine safely and reproducibly.

The Web application is not the research engine itself.

It is the product layer through which users can eventually:

```text
Create Project
      ↓
Upload Dataset
      ↓
Version Dataset
      ↓
Analyze Dataset
      ↓
Configure ML Problem
      ↓
Generate Pipelines
      ↓
Run Experiments
      ↓
Observe Evolution
      ↓
Inspect Agent Decisions
      ↓
Select Best Pipeline
      ↓
Register Model
      ↓
Generate Reports
```

---

# 2. Research Principle

The central EvoMind research question is not:

> Can an LLM generate machine-learning pipelines?

The research question is whether **LLM-guided feedback on previous experimental results improves evolutionary pipeline search under a fixed and comparable computational budget**.

The system architecture must therefore support:

- controlled experimentation
- reproducible dataset versions
- pipeline provenance
- experiment history
- generation lineage
- LLM decision provenance
- failures and rejected candidates
- comparable baselines
- fixed resource budgets
- final held-out evaluation

The software must support the research methodology rather than silently changing it.

---

# 3. Architectural Principles

EvoMind follows these core principles.

## 3.1 Contract-First Integration

Subsystems communicate through explicit and documented interfaces.

The Web/System layer must not depend on undocumented research-engine internals.

---

## 3.2 Research Engine Independence

The research engine must remain executable without:

- the frontend
- browser sessions
- an HTTP request
- the Web dashboard

This preserves reproducibility and allows experiments to run independently.

---

## 3.3 Exact Dataset Reproducibility

Research operations must use an exact immutable dataset version.

Avoid ambiguous references such as:

```text
use the latest dataset
```

Prefer:

```text
dataset_id
+
dataset_version_id
```

or an explicitly resolved immutable version.

---

## 3.4 Controlled Execution

LLMs may propose structured configurations.

They do not receive arbitrary shell or Python execution capability.

All executable ML configurations must pass:

- schema validation
- policy validation
- search-space validation
- component allowlists
- budget checks

---

## 3.5 No Fake System State

The platform must never invent:

- experiment metrics
- pipeline results
- model performance
- agent activity
- evolution history
- LLM decisions

Displayed system state must originate from actual backend or research-engine operations.

---

# 4. High-Level Architecture

```text
                        User
                         │
                         ▼
                ┌─────────────────┐
                │     Next.js     │
                │    Frontend     │
                └────────┬────────┘
                         │
                         │ HTTPS / REST
                         ▼
                ┌─────────────────┐
                │     FastAPI     │
                │ Web/System API  │
                └────────┬────────┘
                         │
          ┌──────────────┼────────────────┐
          │              │                │
          ▼              ▼                ▼
  Authentication     PostgreSQL     Integration Layer
                                          │
                                          ▼
                               ┌──────────────────────┐
                               │   Research Engine    │
                               ├──────────────────────┤
                               │ Data Analysis        │
                               │ ML Pipelines         │
                               │ Experiments          │
                               │ Evolution            │
                               │ LLM Guidance         │
                               │ Evaluation           │
                               │ Agent Logic          │
                               └──────────────────────┘
                                          │
                                          ▼
                                   Artifact Storage
```

---

# 5. Repository Responsibility Model

## AI / Research Engineering

Primary research-engine areas:

```text
backend/agents/
backend/ai/
backend/data/
backend/ml/
backend/experiments/
backend/memory/
backend/evolution/
backend/evaluation/
research/
contracts/
```

Responsibilities include:

- LLM provider abstractions
- dataset profiling
- ML validation
- pipeline construction
- experiment execution
- evolutionary search
- search checkpoints
- reasoning and assessment
- experiment provenance
- final evaluation
- research baselines
- ablations

---

## Web / Systems Engineering

Primary product/system areas:

```text
frontend/
backend/api/
backend/database/
backend/models/
backend/schemas/
backend/services/
backend/integrations/
alembic/
docker/
```

Responsibilities include:

- frontend
- REST API
- authentication
- authorization
- PostgreSQL
- migrations
- project management
- file uploads
- dataset versioning
- integration adapters
- job infrastructure
- dashboards
- deployment
- security
- integration tests

---

## Shared Areas

```text
contracts/
backend/core/
docs/
tests/
.github/
```

Changes to shared areas require awareness of both sides of the system.

---

# 6. Web/System Architecture

Current implemented request path:

```text
Browser
   ↓
Next.js
   ↓
FastAPI
   ↓
Authentication / Authorization
   ↓
Service Layer
   ↓
SQLAlchemy
   ↓
PostgreSQL
```

Research operations add another boundary:

```text
FastAPI
   ↓
Integration Adapter
   ↓
Research Engine
```

---

# 7. Frontend Architecture

Frontend technology:

```text
Next.js
React
TypeScript
Tailwind CSS
```

Current application areas include:

```text
/
├── account
├── login
├── register
└── projects
    ├── new
    └── [id]
        ├── datasets
        │   └── [datasetId]
        │       ├── analysis
        │       └── configure
        ├── experiments
        │   └── [experimentId]
        ├── models
        └── evolution
            └── [evolutionRunId]
```

The frontend communicates with FastAPI rather than connecting directly to PostgreSQL or research modules.

Authentication requests use browser credentials:

```ts
credentials: "include";
```

The frontend must display actual backend state.

---

# 8. FastAPI Architecture

Primary API structure:

```text
backend/api/
├── dependencies.py
├── router.py
└── routes/
    ├── auth.py
    ├── datasets.py
    ├── health.py
    ├── projects.py
    ├── research_configurations.py
    ├── experiments.py
    ├── evolution.py
    ├── model_registry.py
    └── reporting.py
```

The API layer should remain thin.

Its responsibilities are:

```text
HTTP Request
   ↓
Authentication
   ↓
Authorization
   ↓
Request Validation
   ↓
Service / Integration Call
   ↓
Response Validation
   ↓
HTTP Response
```

Complex research logic does not belong directly inside route functions.

---

# 9. Database Architecture

Technology:

```text
FastAPI
   ↓
SQLAlchemy
   ↓
Psycopg
   ↓
PostgreSQL
```

Schema changes are managed through:

```text
Alembic
```

Database structure must never be changed manually as part of normal development.

Every persistent schema change should have a migration.

---

# 10. Current Core Data Model

## User

Represents an authenticated EvoMind account.

Key concepts:

```text
id
email
password_hash
created_at
```

Passwords are never persisted in plaintext.

---

## Project

Represents a user-owned EvoMind workspace.

Relationship:

```text
User
  │
  └── Projects
```

A project contains datasets, research configurations, experiments, evolution runs, and registered model metadata. Project reporting now summarizes this persisted state through the dashboard and JSON export.

---

## Dataset

Represents the logical identity of an uploaded dataset.

Example:

```text
Customer Churn Dataset
```

A logical dataset may contain several immutable versions.

---

## DatasetVersion

Represents one exact uploaded artifact.

Conceptually:

```text
Dataset
├── Version 1
├── Version 2
└── Version 3
```

Stored metadata includes:

```text
id
dataset_id
version_number
original_filename
stored_path
sha256
size_bytes
row_count
column_count
status
created_at
```

The combination:

```text
dataset_id + version_number
```

is unique.

---

# 11. Dataset Storage Architecture

Uploaded datasets are stored outside PostgreSQL.

PostgreSQL stores metadata and references.

Conceptually:

```text
PostgreSQL
   │
   │ metadata
   ▼
DatasetVersion
   │
   │ stored_path
   ▼
datasets/uploads/
```

Physical storage structure:

```text
datasets/uploads/
└── {project_id}/
    └── {dataset_id}/
        └── {version_id}.csv
```

The server controls these paths.

User-provided filenames are not trusted as filesystem destinations.

---

# 12. Dataset Upload Flow

```text
Authenticated User
        ↓
Owned Project
        ↓
Multipart Upload
        ↓
Stream File
        ↓
Size Enforcement
        ↓
SHA-256
        ↓
CSV Validation
        ↓
Persist Artifact
        ↓
Create Dataset + Version
        ↓
PostgreSQL Metadata
```

Validation currently protects against issues such as:

- invalid extension
- oversized files
- empty datasets
- invalid headers
- duplicate headers
- inconsistent row lengths
- malformed CSV
- unsafe path usage

---

# 13. Dataset Versioning Architecture

Dataset versions are append-only artifacts.

Uploading a new version does not overwrite the previous one.

Example:

```text
Customer Churn
│
├── v1  SHA-A
├── v2  SHA-B
└── v3  SHA-C
```

This is important for research reproducibility.

An experiment executed against:

```text
DatasetVersion v2
```

must remain tied to v2 even if v3 is later uploaded.

Duplicate uploaded content is detected using SHA-256 within the logical dataset.

---

# 14. Authentication Architecture

Authentication flow:

```text
Browser
   ↓
POST /api/v1/auth/login
   ↓
FastAPI
   ↓
Auth Service
   ↓
PostgreSQL User Lookup
   ↓
Argon2 Password Verification
   ↓
JWT Access Token
   ↓
HttpOnly Cookie
```

Subsequent protected request:

```text
Browser Request
   ↓
HttpOnly Authentication Cookie
   ↓
get_current_user()
   ↓
JWT Validation
   ↓
Database User Resolution
   ↓
Authorized Route
```

Authentication mechanism:

```text
JWT
```

Password hashing:

```text
Argon2
```

Development token lifetime:

```text
60 minutes
```

Production HTTPS deployments must use secure cookie configuration.

---

# 15. Authorization Architecture

Resources are resolved through ownership boundaries.

Correct pattern:

```text
Authenticated User
        ↓
get_project_for_owner()
        ↓
get_dataset_for_project()
        ↓
get_dataset_version_by_number()
```

This prevents insecure direct object reference behavior.

A user must not gain access to another user's dataset merely by knowing its UUID.

Foreign-owned resources normally return the same `404` behavior as nonexistent resources.

---

# 16. Research Engine Integration Boundary

The first implemented research integration is deterministic dataset profiling.

Runtime flow:

```text
Authenticated User
        ↓
Owned Project
        ↓
Dataset
        ↓
Exact DatasetVersion
        ↓
stored_path
        ↓
backend/integrations/research_engine.py
        ↓
pandas.read_csv()
        ↓
profile_dataset()
        ↓
Existing Research Engine
        ↓
Pydantic Response Validation
        ↓
API Response
```

The adapter currently lives at:

```text
backend/integrations/research_engine.py
```

The underlying research profiler lives at:

```text
backend/data/profiling/profile.py
```

---

# 17. Why the Integration Adapter Exists

Without an integration boundary, a Web route could become tightly coupled to internal modules:

```text
API Route
   ↓
Profiler
   ↓
Schema Detector
   ↓
Quality Checks
   ↓
ML Validation
   ↓
Other Internals
```

That creates fragile coupling.

Instead EvoMind uses:

```text
API
 ↓
Integration Adapter
 ↓
Research Engine
```

The adapter is responsible for translating between system-level representations and research-engine input/output formats.

It should not duplicate research logic.

---

# 18. Current Dataset Analysis Capability

The generic profiler currently returns:

```text
schema_version
row_count
column_count
schema
quality
columns
```

Schema analysis identifies:

```text
numeric_columns
categorical_columns
boolean_columns
datetime_columns
unsupported_columns
```

Quality analysis reports:

```text
missing_values
duplicate_rows
constant_columns
all_missing_columns
```

Per-column profiling includes:

```text
name
dtype
observed_count
unique_observed_count
```

This operation is deterministic and does not modify the input DataFrame.

---

# 19. Classification Assessment Boundary

The research engine also contains richer classification-specific assessment functionality.

That functionality requires:

```text
X = feature columns
y = target column
```

It may perform:

- richer feature profiling
- classification-target profiling
- risk analysis
- feature recommendations
- train/validation feasibility checks
- leakage-related checks

This capability must not be triggered by the generic dataset-analysis endpoint, which does not select a target. The implemented research-configuration workflow requires explicit target selection and validates classification split feasibility; it does not expose the richer assessment as part of generic analysis.

The system must first know:

```text
task type
target column
evaluation configuration
```

before classification-specific assessment is invoked.

---

# 20. Dependency Architecture

EvoMind currently separates dependencies by concern.

## Web/System

```text
requirements-web.txt
```

Includes Web/System dependencies and shared runtime packages required for the current research integration.

Examples:

```text
FastAPI
SQLAlchemy
Alembic
Psycopg
Pydantic settings
authentication libraries
NumPy
pandas
```

---

## Research / AI

```text
requirements-ai.txt
```

Contains research-oriented dependencies including:

```text
NumPy
pandas
scikit-learn
SciPy
jsonschema
joblib
```

The Web runtime should not automatically inherit every heavy research dependency unless an integration genuinely requires it.

---

## CI

```text
requirements-ci.txt
```

Contains CI/testing-specific dependencies.

---

# 21. Python Runtime

Current local Web/System development environment:

```text
Python 3.12
```

Current AI GitHub Actions workflow also validates compatibility using Python 3.13.

The project must not assume that code working in one interpreter/environment automatically works in another.

CI provides cross-environment validation.

---

# 22. Contract Architecture

Versioned machine-readable research contracts live in:

```text
contracts/
```

Current contract families include areas such as:

```text
pipeline
experiment request
experiment result
search result
search checkpoint
assessment
reasoning
comparison
final evaluation
model linking
```

Contracts are shared boundaries.

They are not owned exclusively by either the Web engineer or AI engineer.

A contract change should require:

1. technical justification
2. schema update
3. dependent code update
4. tests
5. documentation update

---

# 23. Pipeline Execution Boundary

Pipeline definitions are structured data.

LLMs may propose pipeline configurations, but generated text is never automatically treated as executable Python.

Conceptually:

```text
LLM Proposal
     ↓
Structured Pipeline Contract
     ↓
Schema Validation
     ↓
Policy Validation
     ↓
Search-Space Validation
     ↓
Pipeline Builder
     ↓
Controlled ML Execution
```

Only approved components from the predefined search space may execute.

---

# 24. Experiment Architecture

The Web/System layer persists experiment configuration and submissions, then delegates real classification execution to the existing research runner through a background worker. Long-running experiments do not block normal API requests.

The current Web/System experiment workflow supports supervised tabular classification. The wider EvoMind research scope may later include regression, but regression is not yet exposed through the implemented Day 10 configuration and execution path.

## Persistent Research Configuration

Before an experiment can be executed, EvoMind persists the exact research configuration required to resolve the run reproducibly.

```text
Project
   ↓
Dataset
   ↓
Immutable DatasetVersion
   ↓
DatasetMLConfiguration
   ├── task_type
   ├── target_column
   ├── numeric_columns
   └── categorical_columns
   ↓
PipelineVersion
   └── validated pipeline specification
   ↓
EvaluationProtocol
   └── validation_fraction
   ↓
Experiment
```

`DatasetMLConfiguration` is immutable per dataset version. A dataset version cannot silently change its target or feature-role configuration after it has been configured. Reusing the same configuration is allowed; conflicting configuration returns `409`.

`PipelineVersion` and `EvaluationProtocol` are versioned independently so multiple experiments may reference different pipeline or evaluation settings while preserving exact provenance.

### Classification Preflight Validation

Research configuration creation validates:

- exact dataset-version ownership
- explicit target selection
- numeric and categorical feature consistency
- pipeline contract validity and matching classification task type
- validation-fraction bounds
- feasibility of the stratified classification split
- singleton or insufficient class counts

Invalid configurations are rejected before configuration records are saved or a background job is created. Preflight uses seed `42`; experiment execution uses the submitted experiment seed and validates the actual split again. This is classification validation, not automatic target inference or regression support.

---

# 25. Job and Worker Architecture

Long-running experiment work is handled outside normal HTTP request processing through a persistent PostgreSQL-backed job system.

Current implemented flow:

```text
POST /api/v1/projects/{project_id}/experiments
       ↓
Create Experiment
       ↓
Create Job
       ↓
queued
       ↓
Worker Atomically Claims Job
       ↓
processing
       ↓
Experiment marked running
       ↓
execute_research_job()
       ↓
completed
```

Experiment creation and Job creation occur in the same database transaction.

Each experiment currently has one execution Job. Retry attempts reuse the same Job record and increment `attempt_count`.

Jobs contain execution lifecycle information including:

- experiment ID
- job type
- status
- attempt count
- maximum attempts
- availability time
- worker ID
- lock timestamp
- last error
- created time
- updated time
- finished time

Queued jobs are claimed using PostgreSQL row locking:

```text
SELECT ... FOR UPDATE SKIP LOCKED
```

This prevents multiple workers from claiming the same queued Job concurrently.

The worker lifecycle is:

```text
queued
   ↓
processing
   ↓
completed
```

Temporary execution failures use bounded retries:

```text
processing
   ↓
failure
   ↓
attempts remaining?
   ├── yes → queued
   └── no  → failed
```

Worker crashes are handled through stale-job recovery.

A processing Job whose lock becomes stale is either:

- returned to the queue when retry attempts remain, or
- marked failed when the maximum attempt count has been reached.

Job and Experiment states are synchronized.

For example:

```text
Job queued       → Experiment queued
Job processing   → Experiment running
Job completed    → Experiment completed
Job failed       → Experiment failed
```

The platform worker is intentionally separate from the research-engine process worker.

The platform worker is responsible for:

- persistent scheduling
- atomic claiming
- retries
- stale-worker recovery
- lifecycle persistence

The research worker is responsible for bounded machine-learning execution.

The platform worker accepts an injected execution function. The production entry point, `scripts/run_experiment_worker.py`, supplies `execute_research_job()` to connect persisted configuration to the research runner.

## Experiment Execution Path

```text
Browser
   ↓
POST Research Configuration
   ↓
Persist DatasetMLConfiguration + PipelineVersion + EvaluationProtocol
   ↓
POST Experiment
   ↓
PostgreSQL Experiment + Persistent Job
   ↓
queued
   ↓
Background Worker Claims Job
   ↓
Job processing / Experiment running
   ↓
Canonical Research Experiment Request + SQLExperimentResolver
   ↓
Research Experiment Runner
   ↓
Timed Child Process
   ↓
scikit-learn Pipeline Training
   ↓
Validation Evaluation
   ↓
Immutable Terminal Result
   ↓
Synchronize Job + Experiment State
   ↓
Frontend Result API
```

The queue layer does not fabricate research inputs. `build_research_experiment_request()` reconstructs the canonical request from the Experiment record. `SQLExperimentResolver` resolves persisted Web/System records into the research engine's existing input contract:

```text
DatasetInputs
PipelineConfig
EvaluationConfig
```

The resolver requires exact dataset-version, pipeline-version, evaluation-protocol, and project identifiers. The API enforces authenticated project ownership; the resolver enforces project and dataset-version consistency. This preserves the research engine's resolver contract without duplicating research logic.

## Worker Failure Semantics

The platform distinguishes retryable infrastructure failures from terminal research outcomes.

```text
Executor returns normally
    → Job completed
    → Experiment completed

TerminalJobError
    → Job failed
    → Experiment failed
    → no retry

Unexpected infrastructure exception
    → retry according to bounded job policy
```

Research execution may return a contract-valid failed result. The executor converts this into `TerminalJobError`, so a returned research failure is never interpreted as successful queue execution.

Terminal research results are immutable. Before rerunning research, the executor checks for an existing terminal result and validates its contract and experiment, project, and run identities. This supports recovery from a crash after the result is saved but before database state is synchronized. An existing failed result remains failed; a corrected run requires a new experiment.

## Experiment Result Storage

Research results are immutable JSON terminal records in local artifact storage. The default location, configurable through `experiment_result_storage_path`, is:

```text
experiments/results/{experiment_id}.json
```

These runtime artifacts are excluded from Git. PostgreSQL stores experiment and job lifecycle metadata rather than the terminal JSON record.

A terminal result contains:

```text
schema_version
experiment_id
project_id
run_id
status
finished_at
duration_seconds
validation_metrics
error
```

Successful classification results contain measured `accuracy` and `f1_macro`, with `error: null`. Failed research results contain `validation_metrics: null` and a structured error. These metrics measure the validation partition, not a final held-out test set.

The result API validates the stored terminal result and verifies that its experiment, project, and run identifiers match the persisted Experiment before exposing it to the frontend. A platform failure can have no terminal research result if it occurred before the runner saved one.

---

# 26. Evolution Platform Architecture

EvoMind's Evolution Platform connects the Web/System layer to the existing
research-owned evolutionary search engine without reimplementing search logic.

The implemented flow is:

```text
Project
   ↓
Immutable DatasetVersion
   ↓
DatasetMLConfiguration
   ↓
PipelineVersion
   ↓
EvaluationProtocol
   ↓
EvolutionRun
   ↓
EvolutionJob
   ↓
Background Evolution Worker
   ↓
Web/System Evolution Adapter
   ↓
Research Population Search
   ↓
Generation Checkpoints
   ↓
Terminal Search Record
   ↓
Evolution Progress API
   ↓
Evolution Progress UI
   ↓
Best Validation Pipeline
```

The current Web/System evolution workflow supports supervised tabular
classification using the `mutation_only` search strategy. The product form
sets crossover to zero and disables LLM guidance; the API also accepts a bounded
`crossover_per_pair` control for the existing research engine.

LLM-guided evolutionary execution exists in the research layer but is not yet
exposed through the Web/System evolution workflow. Agent and LLM observability
are handled separately in the next platform stage.

```text
                         EvoMind Evolution Platform

┌──────────────────────── Web / System Layer ─────────────────────────┐
│                                                                    │
│  Next.js Evolution UI                                              │
│           │                                                        │
│           ▼                                                        │
│  FastAPI Evolution API                                             │
│           │                                                        │
│           ▼                                                        │
│  PostgreSQL                                                        │
│   ├─ EvolutionRun                                                  │
│   └─ EvolutionJob                                                  │
│           │                                                        │
│           ▼                                                        │
│  Evolution Worker                                                  │
│           │                                                        │
│           ▼                                                        │
│  Evolution Integration Adapter                                     │
│                                                                    │
└────────────────────────────┬───────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────── Research Layer ─────────────────────────────┐
│                                                                    │
│  Search Space                                                      │
│       ↓                                                            │
│  Population Generation                                            │
│       ↓                                                            │
│  Candidate Evaluation                                              │
│       ↓                                                            │
│  Selection                                                         │
│       ↓                                                            │
│  Mutation / Crossover                                              │
│       ↓                                                            │
│  Lineage                                                           │
│       ↓                                                            │
│  Generation Checkpoint                                             │
│       ↓                                                            │
│  Final Best Validation Pipeline                                    │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
                             │
                             ▼
                  Immutable Artifact Storage
```

## Evolution Responsibility Boundary

The Web/System layer owns:

- authentication
- authorization
- EvolutionRun persistence
- EvolutionJob persistence
- queue claiming
- retries
- stale-job recovery
- worker orchestration
- checkpoint artifact locations
- terminal search artifact locations
- progress synchronization
- REST APIs
- frontend visualization

The Research layer owns:

- population generation
- mutation
- crossover
- candidate deduplication
- candidate evaluation
- survivor selection
- lineage
- search-space validation
- checkpoint validation
- search-result validation
- resume semantics
- evolutionary stopping rules

The Web/System layer must call these research capabilities through adapters.

It must not duplicate or rewrite the algorithms implemented under:

```text
backend/evolution/
backend/agents/
backend/evaluation/
backend/ml/
contracts/
```

## Evolution Persistence Model

EvoMind separates queryable platform state from immutable research artifacts.

```text
PostgreSQL
│
├── EvolutionRun
│   ├── project_id
│   ├── dataset_version_id
│   ├── pipeline_version_id
│   ├── evaluation_protocol_id
│   ├── search_id
│   ├── strategy
│   ├── configuration
│   ├── status
│   ├── completed_generations
│   ├── total_evaluations
│   ├── best_f1_macro
│   ├── best_pipeline_id
│   ├── stop_reason
│   └── timestamps
│
└── EvolutionJob
    ├── evolution_run_id
    ├── status
    ├── attempt_count
    ├── max_attempts
    ├── available_at
    ├── locked_at
    ├── worker_id
    └── last_error
```

Generation-level research state is intentionally not duplicated into relational
tables.

Instead:

```text
PostgreSQL
    = queryable run-level state

Generation checkpoint JSON
    = immutable generation-level research state

Terminal search JSON
    = immutable completed-search research state
```

This prevents PostgreSQL and research artifacts from becoming competing sources
of truth.

## Evolution Artifact Storage

Generation checkpoints and terminal search results are stored outside the
relational database.

Default paths:

```text
artifacts/evolution/checkpoints/
artifacts/evolution/searches/
```

These are runtime artifacts and are not source-controlled.

Generation checkpoints use deterministic identities derived from:

```text
search_id + generation
```

Example:

```text
artifacts/evolution/checkpoints/
└── <search-id>/
    ├── generation-000001.json
    ├── generation-000002.json
    └── generation-000003.json
```

Terminal results are stored as:

```text
artifacts/evolution/searches/
└── <search-id>.json
```

Both artifact types are validated through the existing research contracts before
being consumed by the Web/System layer. The paths are configurable through
`evolution_checkpoint_storage_path` and `evolution_search_storage_path`.
Publication refuses overwrites, and terminal records are verified by readback.

## Evolution Execution Path

Creating an evolution run does not execute search synchronously.

```text
POST Evolution Run
       ↓
EvolutionRun = queued
       +
EvolutionJob = queued
       ↓
Evolution Worker
       ↓
Atomic Job Claim
       ↓
EvolutionRun = running
       ↓
Resolve Exact Persisted Inputs
       ↓
Build Research Search Space
       ↓
run_population_search(...)
       ↓
Generation Callback
       ↓
Validate + Save Checkpoint
       ↓
Update PostgreSQL Progress
       ↓
Next Generation
       ↓
Build + Validate Terminal Search Record
       ↓
Persist Immutable Search Result
       ↓
EvolutionJob = completed
EvolutionRun = completed
```

The evolution API never runs the search inside the HTTP request. The worker is
started separately with `PYTHONPATH=. python scripts/run_evolution_worker.py`.

Claims use PostgreSQL `FOR UPDATE SKIP LOCKED`. A claim increments the attempt
count and synchronizes Job `processing` with Run `running`. Successful execution
marks both completed. Unexpected exceptions use bounded retries (three attempts
by default); `TerminalJobError` fails immediately. Stale processing jobs are
requeued or failed according to the remaining attempt budget.

The default worker poll interval is two seconds. Its default stale threshold is
3900 seconds, exceeding the schema's maximum search timeout of 3600 seconds.
The worker entrypoint rejects thresholds at or below that maximum.

## Evolution Input Resolution

The evolution adapter resolves research inputs from persisted Day 10 records.

The exact input chain is:

```text
EvolutionRun
   ↓
DatasetVersion
   ↓
DatasetMLConfiguration
   ↓
X / y
numeric_columns
categorical_columns

EvolutionRun
   ↓
PipelineVersion
   ↓
reference pipeline specification

EvolutionRun
   ↓
EvaluationProtocol
   ↓
validation_fraction
```

The baseline pipeline is converted into the research engine's bounded
classification search space.

`SQLExperimentResolver` supplies the exact Day 10 feature roles, target,
reference pipeline, and validation fraction. This adapter does not invoke
`prepare_classification_csv()` or create another development/test partition.

All resolved resources must belong to the same project and exact immutable
dataset version. Configuration records the resolved development-data fingerprint
required by the research resume contract.

## Generation Checkpoint Synchronization

The research engine emits a checkpoint only after a generation has completed.

A checkpoint contains real research state including:

```text
completed_generations
history
measured
failed
survivors
next_parents
total_evaluations
duration_seconds
```

The Web/System adapter projects selected queryable fields into EvolutionRun:

```text
completed_generations
total_evaluations
best_f1_macro
best_pipeline_id
```

The UI therefore displays actual completed work rather than estimated or
fabricated progress.

## Evolution Retry and Resume Semantics

Evolution retries preserve completed research work.

If a worker fails after one or more generation checkpoints:

```text
latest valid checkpoint
        ↓
worker retry
        ↓
resume_checkpoint
        ↓
continue from completed generation
```

The platform does not reset:

```text
completed_generations
total_evaluations
best_f1_macro
best_pipeline_id
```

because those values represent real persisted research progress.

If an immutable terminal search result already exists, the adapter loads and
reuses it instead of executing the search again.

This provides two levels of idempotency:

```text
checkpoint exists
→ resume from checkpoint

terminal result exists
→ return terminal result without rerunning search
```

Before resume, the adapter validates checkpoint dataset/protocol identity and
configuration. The research engine verifies the development-data fingerprint,
environment, initial parents, and bounded controls. Existing checkpoint state
must match exactly; a differing generation is rejected rather than overwritten.

LLM checkpoint resume is not exposed through the current Web/System evolution
workflow.

## Evolution Stopping Semantics

Evolution can terminate for multiple valid reasons:

```text
max_generations
max_evaluations
search_timeout
```

A run can therefore finish successfully even when:

```text
completed_generations < configured max_generations
```

For example, a search may reach its evaluation budget during generation 3 of a
configured 5-generation run.

The frontend must not interpret generation count as a percentage of guaranteed
remaining work.

## Evolution Frontend

Implemented routes:

```text
/projects/{project_id}/evolution

/projects/{project_id}/evolution/{evolution_run_id}
```

The overview page displays persisted EvolutionRun records.

The detail page displays:

- current run status
- background job state
- completed generation count
- evaluation count
- maximum configured budgets
- current best validation macro F1
- stop reason
- generation trajectory
- candidate counts
- successful evaluations
- failed evaluations
- survivor counts
- best validation pipeline
- validation metrics
- search provenance

The existing dataset configuration form offers single-experiment or evolution
execution, requiring explicit target selection. Evolution controls expose
maximum generations, maximum evaluations, candidate timeout, and search timeout.
The project page links to the overview; no separate best-pipeline route exists.

Queued and running runs are polled every two seconds. Detail requests for run,
progress, and result are fetched in parallel.

Polling stops after a terminal state. While searching, the UI shows checkpoint
counters from PostgreSQL. Generation summaries and the full winning pipeline
appear when the terminal record is available. A trajectory is drawn only with
at least two measured generation points. Failed runs retain their real counters,
best F1, and backend error. Counters are never turned into a completion percentage.

Refreshing the page reconstructs the same state from PostgreSQL and immutable
research artifacts.

## Best Validation Pipeline

The pipeline selected by evolution is described as the:

> Best validation pipeline discovered by this search.

It must not automatically be described as:

- final model
- production model
- deployed model
- registered model
- test-set winner

Model promotion, final evaluation, registry persistence, and deployment are
separate platform stages.

---

# 27. Research Evaluation Boundary

Search-time validation data and final held-out test data have separate roles.

Conceptually:

```text
Dataset
   ↓
Development Partition
   ├── Training
   └── Validation
         ↓
      Search

Held-Out Test
      ↓
Final Evaluation Only
```

The search process must not repeatedly inspect the final test set.

This protects against test leakage.

---

# 28. Experiment Reproducibility

Research records should preserve enough information to reproduce a run, including where applicable:

```text
dataset version
pipeline configuration
evaluation configuration
random seed
code provenance
LLM provider/model
prompt/configuration
runtime metadata
metrics
failure state
generation
lineage
resource budget
```

Reproducibility is a research requirement, not optional logging.

---

# 29. LLM Integration

LLM providers are abstracted behind interfaces rather than embedded directly into high-level logic.

Current architecture includes provider adapters under:

```text
backend/ai/
```

Examples include provider/client abstractions and proposal/search support.

The system must tolerate:

- provider errors
- malformed output
- invalid suggestions
- rate limits
- budget exhaustion
- non-novel proposals

LLM output must be validated before it affects executable ML search.

---

# 30. Artifact Storage

Not all EvoMind data belongs in PostgreSQL.

Structured metadata belongs in PostgreSQL.

Larger artifacts belong in controlled filesystem or artifact storage.

Examples:

```text
uploaded datasets
trained models
search checkpoints
experiment artifacts
reports
```

Database records should reference artifacts rather than embedding large binary content directly.

---

# 31. Security Architecture

The system must defend against:

- unauthorized project access
- insecure direct object references
- path traversal
- unsafe file uploads
- oversized uploads
- malformed input
- SQL injection
- leaked credentials
- exposed filesystem paths
- arbitrary execution
- unsafe LLM-generated configurations

Security rules include:

```text
Never trust external input.
Never trust user filenames as storage paths.
Never expose secrets to frontend code.
Never return raw stack traces.
Never commit .env credentials.
Never allow arbitrary AI-generated Python execution.
```

---

# 32. Environment Configuration

Secrets and machine-specific settings belong in environment variables.

Example configuration areas:

```text
DATABASE_URL
JWT_SECRET_KEY
JWT_ALGORITHM
ACCESS_TOKEN_EXPIRE_MINUTES
AUTH_COOKIE_NAME
COOKIE_SECURE
FRONTEND_ORIGIN
DATASET_STORAGE_PATH
MAX_DATASET_UPLOAD_MB
```

`.env` must not be committed.

`.env.example` documents expected variables without real secrets.

---

# 33. CI Architecture

GitHub Actions currently separates concerns.

```text
.github/workflows/
├── ai-tests.yml
└── web-tests.yml
```

The AI workflow validates research/backend functionality.

The Web workflow validates:

- API
- PostgreSQL
- migrations
- authentication
- security
- datasets
- Web/System integration

A feature is not considered reliable merely because it passes locally.

CI must also remain green.

---

# 34. Testing Strategy

EvoMind uses multiple testing levels.

## Unit Tests

Validate isolated components such as:

- schema detection
- quality analysis
- feature validation
- service functions
- security functions

## Integration Tests

Validate boundaries such as:

```text
API
→ Database
```

and:

```text
API
→ DatasetVersion
→ Research Adapter
→ Research Profiler
```

## System Tests

Validate complete product workflows.

## Research Tests

Validate:

- experimental protocols
- baselines
- search behavior
- provenance
- reproducibility
- evaluation separation

---

# 35. Current Implemented Product Flow

```text
Project
   ↓
Dataset Upload → Immutable Dataset Version → Dataset Analysis
   ↓
Explicit Target Selection → Persist Research Configuration
   ├── Single Experiment → Experiment Job → Worker → Experiment Results
   └── Evolution Run → Evolution Job → Evolution Worker
                              ↓
                         Population Search
                              ↓
                       Generation Checkpoints
                              ↓
                        Evolution Results
                              ↓
                     Best Validation Pipeline
```

Both execution modes use the exact persisted classification configuration.
A single experiment is available as a baseline evaluation; the evolution API
does not require an already-completed single experiment.

The UI displays persisted status, measured F1 Macro and Accuracy, factual
completed-work counters, execution duration, and provenance. It does not invent
progress percentages or infer the prediction target.

Day 11A–11E are complete: persistence, research adapter, worker/resume, REST API,
and Evolution UI with best validation pipeline visualization. Browser verification
covered run creation, queued/running state, live checkpoint counters, terminal
metrics, stopped polling, refresh persistence, and desktop/mobile layouts.
The verified run completed three generations and six evaluations, with validation
F1 Macro `0.7333` and Accuracy `0.7500`. These are workflow evidence, not fixed
outputs or evidence of improved research performance.

---

# 36. Current Implemented Modules

Implemented Web/System capabilities currently include:

```text
Backend foundation
FastAPI routing
PostgreSQL
SQLAlchemy
Alembic migrations
Authentication
JWT cookies
Argon2 password hashing
Project ownership
Project CRUD
Dataset upload
CSV validation
Dataset storage
Dataset metadata
Dataset versioning
SHA-256 duplicate detection
Exact-version retrieval
Research-engine integration adapter
Dataset profiling endpoint
Persistent research configuration
Experiment persistence
Persistent job queue and background worker
SQL-backed research resolver
Real classification execution
Immutable terminal-result storage
Experiment result API
Experiment progress and results UI
EvolutionRun and EvolutionJob persistence
Independent evolution queue and worker
SQL-backed evolution adapter
Checkpoint synchronization and validated resume
Immutable terminal search records
Evolution REST APIs
Evolution overview and progress UI
Best validation pipeline visualization
Web/System tests
GitHub Actions CI
```

---

# 37. Planned Integration Sequence

## Implemented

- Experiment persistence
- persistent research configuration
- job queue
- background experiment worker
- SQL-backed research resolver
- real classification experiment execution
- terminal-result storage
- experiment result API
- experiment progress UI
- experiment results UI
- EvolutionRun and EvolutionJob persistence
- evolution worker with bounded retries and stale recovery
- validated checkpoint resume and terminal idempotency
- evolutionary run APIs and real progress synchronization
- immutable generation checkpoints and terminal search records
- evolution overview and progress UI
- best validation pipeline visualization
- read-only search and research-study observability projections
- authenticated observability APIs
- Agent Activity and Research Study interfaces
- verified model registry persistence, service, authenticated API, and UI (Day 13)
- read-only project reporting, authenticated report/export APIs, and project dashboard (Day 14)

## Next

- final evaluation through the product workflow
- deployment hardening

These are future Web/System integrations; research-engine capabilities may already
exist independently. Implemented Agent Observability does not imply that
LLM-guided search has been enabled in the current product workflow.

## Agent and Research Observability

EvoMind exposes recorded AI/search activity through read-only projections over
validated research artifacts.

```text
Evolution Search Artifacts
        ↓
Search Record Validation
        ↓
LLM Attribution
        ↓
Agent Observability Projection
        ↓
Authenticated REST API
        ↓
Agent Activity UI
```

Research-study evidence is handled separately:

```text
Study Ledger
        ↓
Study Report Validation
        ↓
Study Observability Projection
        ↓
Authenticated Research API
        ↓
Research Study UI
```

The two evidence domains are intentionally separate. Ordinary evolution runs
expose LLM-enabled state, guidance scheduling, feedback format, proposal attempts
and admission, evaluation outcomes, convergence, evaluated descendants, winner
origin and ancestry, and recorded limitations. The projection uses the existing
search-record validator and LLM attribution builder; it does not recreate lineage
matching or execute research inline.

Bounded study observability additionally exposes recorded provider-call counts
and durations, provider statuses and rejection reasons, proposal accounting,
fit and model-call accounting, and paired strategy comparisons. The research
report retains provider response metadata where recorded; the smaller Web
projection omits metadata blobs, raw call content, and arbitrary outcome evidence.
Only allowlisted runtime fields from the initialization manifest are exposed.
The runtime projection is bound to the manifest hash validated by the report.

The Web/System layer does not reconstruct hidden model reasoning or create a
parallel event log. Recorded research artifacts remain the source of truth.
Day 12 adds no database schema or migration and does not enable LLM-guided launch
controls, initialize a study, or register models.

### Observability Integrity Rules

- No hidden chain-of-thought or private reasoning is exposed.
- No unrecorded agent motivations are inferred.
- Missing evidence remains unavailable rather than being replaced with zeros.
- LLM lineage represents provenance, not causal improvement.
- Provider telemetry is shown only when it exists in research-study evidence.
- Study reservations are not interpreted as currently running work.
- Reserved resource budgets are not treated as refundable or remaining budgets.
- Invalid or inconsistent stored artifacts stop projection instead of being
  silently repaired.

### Observability Interfaces

Evolution-run observability:

```text
/projects/{project_id}/evolution/{evolution_run_id}
```

The evolution detail page includes Agent Activity containing recorded guidance,
proposal outcomes, winner ancestry, and interpretation limitations. Mutation-only
records explicitly state that LLM guidance was not used. Observability is fetched
when the run becomes terminal; unavailable evidence does not start another polling
loop. Refresh reloads persisted evidence.

Research-study observability:

```text
/research/llm-guidance-study
```

The Research Study page displays validated study-level runtime provenance,
resource accounting, provider activity, proposal evidence, dataset-batch state,
and comparative development evidence. It reads once on load and refreshes only
on navigation or explicit user refresh. Runtime provenance describes the snapshot
recorded at initialization, not the provider's current model.

`LLM_GUIDANCE_STUDY_ROOT` configures the study root, defaulting to
`artifacts/evaluations/llm_guidance_development_v1`. The API accepts no root selector
and exposes no filesystem paths. There is no database study registry. The normal
development-study root may legitimately contain no initialized manifest; in that
state, study evidence is reported as unavailable. Browser verification uses
isolated validated fixtures and does not modify the development study ledger.

---

# 38. Architectural Definition of Done

A major architectural component is complete only when:

```text
Implementation works
Tests pass
Authorization is correct
Error handling exists
Documentation is updated
Integration is proven
Security implications are considered
CI remains green
No blocking issue is known
```

Code existence alone does not make a subsystem complete.

---

# 39. Source of Truth

The Git repository is the technical source of truth.

A feature is considered implemented only when:

```text
Code exists
+
Tests confirm it
+
Integration works
```

Chat discussions, plans, prompts, and architectural ideas are not evidence that a feature exists.

Documentation should describe the actual repository state and explicitly label future architecture as planned.

## Model Registry Architecture

EvoMind distinguishes between a development-search winner, final evaluation,
registered model, deployment, and retirement.

```text
Best Validation Pipeline
        ↓
Independent Final Evaluation
        ↓
Fitted Model Artifact
        ↓
Verified Model Link
        ↓
RegisteredModel
```

A registered model is not created directly from an evolution winner.
Registration requires already-existing, verifiable research evidence:

- immutable evolution search record
- final-evaluation record linked to that search
- fitted model artifact
- verified model-link record
- matching dataset, search, and evolution-run identities

The Web/System layer performs verification and indexing only. Registration does
not train a model, run final evaluation, create an artifact, or deserialize a model.
Existing research validators verify the evidence before metadata is indexed;
missing evidence yields `409`, and invalid or inconsistent evidence yields `500`.
Retries verify the evidence again and return the same resource, preserving retirement.
Conflicting evidence is rejected rather than silently replacing a registry entry.

### Registry Persistence

Research artifacts remain the source of truth. PostgreSQL stores queryable
registry metadata: project, dataset version, source evolution run, search ID,
model ID, pipeline ID, separate validation and final-test metrics, test protocol,
provenance hashes, lifecycle status, and timestamps. The database does not store
serialized model binaries or filesystem paths.

`pipeline_id` identifies the logical pipeline configuration; `pipeline_sha256`
identifies its fitted payload. Manifest and source search/final-evaluation hashes
retain their separate provenance domains. Unique evolution-run, search, and model
identities prevent duplicate registrations.

Migration `106de7888c18` adds `registered_models` above `faa646ec7315`.
Day 13B–13E introduce no further migration.

Configured artifact roots are `EVOLUTION_SEARCH_STORAGE_PATH`,
`FINAL_EVALUATION_STORAGE_PATH`, `MODEL_ARTIFACT_STORAGE_PATH`, and
`MODEL_LINK_STORAGE_PATH`. These server-side paths are not returned by the API.

### Registry Lifecycle

Current Web/System registry states are `registered` and `retired`.
Retirement is idempotent and non-destructive. It does not delete fitted artifacts,
final-evaluation evidence, model-link evidence, or provenance hashes. The UI
requires confirmation and offers no delete action.

Registration does not imply deployment, production approval, causal LLM benefit,
or proven generalization. Product evolution still performs classification
validation search; final evidence must already exist through the research workflow.

The project registry at `/projects/{project_id}/models` displays registered and
retired records, with separate validation and final-test evidence and expandable
provenance. The evolution detail panel matches the project registry list by
`evolution_run_id` and reports Not registered, Registered, or Retired. Missing
registry entries do not assert readiness; a registration request may legitimately
return `409` for a validation-only run.

# Project Reporting Architecture

EvoMind now includes a project-level operational reporting layer for the Web/System platform.

The reporting flow is:

```text
Project State
    ↓
Read-only ProjectReport Projection
    ↓
Authenticated Reporting API
    ↓
Project Dashboard
    ↓
JSON Export
```

The reporting projection aggregates existing persisted Web/System data from:

- datasets and dataset versions
- experiments
- evolution runs
- registered models

It does not create a separate reports table and does not duplicate operational state.

## Reporting Boundary

Project reporting is separate from the LLM-guidance research-study reporting system.

```text
Project Operational Reporting
        ≠
Research Study Reporting
```

The project report summarizes the current product state for one authenticated project.

Research-study reporting remains a separate provenance domain and is not merged into ordinary project reports.

## Metric Semantics

The reporting layer preserves the distinction between search evidence and final-evaluation evidence.

```text
Best Validation F1
        ≠
Final-Test F1
```

Evolution summaries expose development/validation evidence using explicit naming such as:

```text
best_validation_f1_macro
```

Registered-model records expose validation metrics and final-test metrics separately.

The dashboard and export must not combine these values into a single generic model score.

## Recent Activity

The project report exposes bounded recent activity for:

- experiments
- evolution runs
- registered models

Recent collections are limited to five records and ordered from newest to oldest.

The bounded lists are intended for dashboard visibility, not full historical replacement.

## Report Generation

Project reports are generated from current persisted state and are read-only.

The reporting service:

- performs no training
- runs no experiments
- starts no evolution jobs
- creates no model artifacts
- modifies no project state
- performs no model deserialization

The report includes limitations explaining the interpretation boundaries of displayed metrics.

## Project Dashboard

The project page now acts as the main project dashboard.

It displays:

- dataset and dataset-version counts
- experiment status totals
- evolution status totals
- best recorded validation result
- model-registry totals
- latest registry evidence
- recent experiments
- recent evolution runs
- recent models
- reporting limitations

Existing project-management controls remain available below the dashboard.

All dashboard values originate from the project report API.

The frontend must not invent additional metrics or research conclusions.

## Report Export

Project reports can be exported as JSON.

The JSON export reuses the same ProjectReport projection used by the dashboard.

The export therefore preserves:

- project identity
- dataset summaries
- experiment summaries
- evolution summaries
- validation evidence
- registered-model final-test evidence
- recent activity
- reporting limitations

The export does not expose:

- filesystem paths
- model binaries
- credentials
- access tokens
- hidden model reasoning
- research-study reports
- worker internals

JSON was selected as the initial export format because it preserves exact structured values and provenance without introducing a second reporting representation.

# Security and Deployment Hardening

EvoMind includes a reproducible Docker-based runtime for the Web/System platform.

The deployment topology is:

```text
Browser
  ↓
Next.js Frontend
  ↓
FastAPI API
  ↓
PostgreSQL
  ↓
Experiment Worker
  ↓
Evolution Worker
```


Database migrations are executed before the API starts.

Persistent Docker volumes are used for:

- PostgreSQL data
- uploaded datasets
- experiment results
- evolution and model artifacts

The API and background workers share the same persisted research artifacts where required.
The two workers independently claim jobs from PostgreSQL; they do not call each other.

## Security Hardening

The Web/System layer includes:

- Argon2 password hashing
- JWT authentication through HttpOnly cookies
- dummy password verification for unknown-email login attempts
- no-cache authentication responses
- security response headers
- restricted CORS configuration
- project ownership authorization
- environment-based secret configuration
- production validation for secure cookies, HTTPS frontend origins, and strong JWT secrets

Production environments must not use development secrets or HTTP-only deployment settings.

## Runtime Isolation

The API and workers run as independent services.

Restarting the API does not require restarting experiment or evolution workers.

Restarting workers does not interrupt API availability.

Job claiming uses transactional locking so the same queued job cannot be processed concurrently by multiple workers.

Stale processing jobs can be recovered and retried under bounded retry limits.

## Verified Runtime Behavior

Docker integration testing verified:

- PostgreSQL startup and health
- complete Alembic migration replay
- API health and database readiness
- frontend production runtime
- experiment-worker startup
- evolution-worker startup
- real experiment execution
- real evolutionary search execution
- persistent database state across Compose restarts
- persistent experiment and evolution artifacts
- shared artifact visibility between services
- stale-job recovery
- duplicate-claim protection
- bounded retry behavior

The Docker configuration is intended as a reproducible development and demonstration deployment baseline. Public production deployment still requires TLS termination, production-grade secrets, database backup strategy, and appropriate network controls.

## Public/private authentication boundary

Public pages are Home, Sign In, and Register. The Next.js 16 proxy verifies private
page sessions against FastAPI `/auth/me` without sharing JWT signing secrets.
Project subpages also receive an owner-scoped API lookup before page streaming,
so foreign projects return HTTP 404. A small client boundary verifies once on
private navigation, including prefetched routes, before mounting application UI;
Account and private navigation consume its user context. Every private API still
independently authenticates and resolves ownership. Centralized browser fetching
handles expired sessions with full navigation to a safe return-to Sign In URL.

HTTP boundary hardening adds mutation-origin checks, explicit trusted hosts,
non-cacheable private responses, safe error serialization, and a persistent
SQLite authentication limiter for a single host/local volume. Production Compose
removes the database port and requires explicit production security settings.
See [SECURITY.md](SECURITY.md) and [DEPLOYMENT.md](DEPLOYMENT.md) for limitations
and operational requirements. Research algorithms, contracts, and worker execution
logic are unchanged.
