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
        └── datasets
            └── [datasetId]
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
    └── projects.py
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

A project contains datasets and will later own experiments, search processes, models, and reports.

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

This capability must not be triggered by the generic dataset-analysis endpoint because the Web layer does not yet have an explicit target-selection contract.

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

The research engine already contains experiment-oriented components.

The product-facing persistent experiment platform will be integrated incrementally.

Target architecture:

```text
User
 ↓
Experiment Request
 ↓
Persistent Experiment Record
 ↓
Job Queue
 ↓
Worker
 ↓
Research Experiment Runner
 ↓
Experiment Result
 ↓
Persistent Metrics / Provenance
 ↓
Dashboard
```

Long-running experiments must not block normal API requests.

---

# 25. Job and Worker Architecture

Long-running experiment work is handled outside normal HTTP request processing through a persistent PostgreSQL-backed job system.

Current implemented flow:

```text
POST /experiments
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
Injected Execution Boundary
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

The platform worker currently accepts an injected execution function. Full execution through the research experiment runner is not yet enabled because the Web/System layer does not yet persistently resolve all execution inputs required by the research contract, including:

- pipeline version configuration
- evaluation protocol configuration
- dataset target-column configuration
- numeric and categorical feature selections

The worker must not fabricate these unresolved inputs.

Once those versioned configurations are persistently available, a platform experiment resolver can connect the worker to the existing research experiment runner.

---

# 26. Evolution Architecture

Evolutionary search operates on validated machine-readable pipelines.

Conceptually:

```text
Initial Population
       ↓
Evaluation
       ↓
Selection
       ↓
Mutation / Crossover
       ↓
LLM-Guided Proposals
       ↓
Validation
       ↓
Next Generation
````

The LLM does not replace the evolutionary algorithm.

It provides structured guidance inside a controlled search process.

The system should preserve:

- generation
- parent relationship
- mutation/crossover source
- pipeline identity
- fitness
- experiment result
- failures
- LLM attribution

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

At the current development state, the working product flow is:

```text
Register / Login
       ↓
Create Project
       ↓
Upload CSV Dataset
       ↓
Create Dataset Version 1
       ↓
Upload Additional Versions
       ↓
Inspect Version History
       ↓
Select Exact Dataset Version
       ↓
Run Deterministic Dataset Analysis
       ↓
Receive Real Research-Engine Profile
```

This is the first complete connection between the product layer and the research engine.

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
Web/System tests
GitHub Actions CI
```

---

# 37. Planned Integration Sequence

The next major layers are designed to build on the existing foundation:

```text
Dataset
   ↓
Research Integration
   ↓
Experiment Platform
   ↓
Worker / Job System
   ↓
Experiment Dashboard
   ↓
Evolution Platform
   ↓
Agent Observability
   ↓
Model Registry
   ↓
Reporting
   ↓
Deployment Hardening
```

Each layer should be integrated only after its dependencies are verified.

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

## Experiment System

EvoMind persists experiment submissions separately from experiment execution.

The Web/System flow is:

Authenticated User
→ Owned Project
→ Exact DatasetVersion
→ Experiment Submission
→ PostgreSQL Experiment Record
→ Queued State

An experiment record stores the identifiers and metadata required by the research contract, including:

- dataset version
- pipeline version
- evaluation protocol
- random seed
- resource limits
- generation
- parent experiment IDs
- retry lineage
- run ID

The Web API does not execute machine-learning experiments directly.

Instead, persisted experiment state is reconstructed into the canonical research contract:

PostgreSQL Experiment
→ build_research_experiment_request()
→ experiment-request.v1
→ Research Engine

This reconstruction is validated against the shared contract before execution.

Experiment creation also creates one persistent execution Job in the same database transaction.

Current platform flow:

```text
Experiment Submission
→ PostgreSQL Experiment
→ PostgreSQL Job
→ queued
→ atomic worker claim
→ Job processing
→ Experiment running
→ executor boundary
→ completed / retry / failed
```

Jobs are claimed using PostgreSQL `FOR UPDATE SKIP LOCKED`, preventing concurrent workers from claiming the same queued Job.

The Job system currently supports:

- bounded retries
- maximum-attempt enforcement
- stale-worker recovery
- worker ownership
- lock timestamps
- retry scheduling
- error persistence
- synchronized Job and Experiment states

The platform worker does not yet invoke the research experiment runner directly.

That integration remains intentionally blocked until the Web/System layer can persistently resolve the complete execution configuration required by the research contract, including pipeline configuration, evaluation protocol configuration, and dataset ML configuration.

No fake pipeline, evaluation, target-column, or feature-selection values are generated to bypass this boundary.
