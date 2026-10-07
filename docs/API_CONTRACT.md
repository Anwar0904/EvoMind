# EvoMind API Contract

## 1. Purpose

This document defines the HTTP contract between the EvoMind frontend and the FastAPI Web/System backend.

The API is responsible for product-facing operations such as:

- authentication
- project management
- dataset management
- dataset versioning
- secure access control
- integration with the EvoMind research engine
- asynchronous experiment and evolution workflows
- read-only agent and research-study observability
- verified model registration and retirement
- read-only project reporting and JSON export

The API must not expose undocumented research-engine internals.

Where the Web/System layer interacts with the research engine, communication must occur through explicit integration boundaries and structured data contracts.

---

# 2. API Base Path

All application API routes are exposed under:

```text
/api/v1
```

Example:

```text
http://127.0.0.1:8000/api/v1/health
```

---

# 3. General API Rules

## 3.1 Authentication

Protected endpoints require an authenticated EvoMind user.

Authentication currently uses:

- JWT access tokens
- HttpOnly cookies
- Argon2 password hashing
- server-side user lookup

The browser must send requests with credentials enabled.

Frontend example:

```ts
fetch(url, {
  credentials: "include",
});
```

---

## 3.2 Authorization

Authentication answers:

```text
Who is the user?
```

Authorization answers:

```text
Is this user allowed to access this resource?
```

Project-scoped resources must be resolved through the authenticated project owner.

The expected access chain is:

```text
Authenticated User
        ↓
Owned Project
        ↓
Project Dataset
        ↓
Exact Dataset Version
        ↓
Requested Operation
```

Resources belonging to another user should normally return:

```text
404 Not Found
```

instead of revealing that the resource exists.

---

## 3.3 Response Format

API responses use JSON unless the endpoint explicitly accepts file uploads.

Example:

```json
{
  "id": "uuid",
  "name": "Example"
}
```

---

## 3.4 Error Format

Application errors use the FastAPI detail format:

```json
{
  "detail": "Human-readable error message"
}
```

Typical status codes:

| Status | Meaning                            |
| ------ | ---------------------------------- |
| 200    | Successful request                 |
| 201    | Resource created                   |
| 401    | Authentication required or invalid |
| 404    | Resource not found or inaccessible |
| 409    | Resource conflict                  |
| 422    | Input or domain validation failure |
| 500    | Unexpected internal failure        |

Internal stack traces, filesystem paths, credentials, tokens, and database details must never be returned to clients.

---

# 4. Health API

## GET `/api/v1/health`

Checks whether the FastAPI service is reachable.

### Authentication

Not required.

### Success

```text
200 OK
```

The endpoint is intended for:

- local development checks
- CI verification
- infrastructure health checks

---

# 5. Authentication API

## POST `/api/v1/auth/register`

Creates a user account.

### Authentication

Not required.

### Content-Type

```text
application/json
```

### Request

```json
{
  "email": "user@example.com",
  "password": "StrongPassword123!"
}
```

### Success

```text
201 Created
```

### Security

Passwords must never be stored in plaintext.

Passwords are hashed using Argon2 before persistence.

---

## POST `/api/v1/auth/login`

Authenticates an existing user.

### Authentication

Not required.

### Content-Type

```text
application/json
```

### Request

```json
{
  "email": "user@example.com",
  "password": "StrongPassword123!"
}
```

### Success

```text
200 OK
```

A successful login issues a JWT access token through an HttpOnly cookie.

The frontend does not need to store the token manually.

---

## POST `/api/v1/auth/logout`

Ends the current authenticated session.

### Authentication

Current authentication cookie may be present.

### Success

Clears the authentication cookie.

---

## GET `/api/v1/auth/me`

Returns the currently authenticated user.

### Authentication

Required.

### Success

```text
200 OK
```

Example:

```json
{
  "id": "e0d2ba51-5e8d-4bdb-b74c-78556aa3094e",
  "email": "user@example.com",
  "created_at": "2026-10-03T12:34:40.551858+05:00"
}
```

### Errors

```text
401 Authentication required
```

---

# 6. Project API

Projects are the main user-owned workspace in EvoMind.

A project will eventually connect:

```text
Project
  ↓
Datasets
  ↓
Dataset Versions
  ↓
Experiments
  ↓
Evolution
  ↓
Models
  ↓
Reports
```

---

## POST `/api/v1/projects`

Creates a project for the authenticated user.

### Authentication

Required.

### Content-Type

```text
application/json
```

### Request

```json
{
  "name": "Customer Churn Discovery",
  "description": "Discover an optimized classification pipeline."
}
```

### Success

```text
201 Created
```

---

## GET `/api/v1/projects`

Returns projects owned by the authenticated user.

### Authentication

Required.

### Success

```text
200 OK
```

---

## GET `/api/v1/projects/{project_id}`

Returns one owned project.

### Authentication

Required.

### Success

```text
200 OK
```

### Errors

```text
404 Project not found
```

---

## PATCH `/api/v1/projects/{project_id}`

Updates an owned project.

### Authentication

Required.

### Content-Type

```text
application/json
```

Only supported mutable project fields should be accepted.

### Errors

```text
404 Project not found
422 Invalid request
```

---

## DELETE `/api/v1/projects/{project_id}`

Deletes an owned project where supported by the current implementation.

### Authentication

Required.

### Errors

```text
404 Project not found
```

---

# 7. Dataset API

A `Dataset` represents the logical identity of a dataset.

A `DatasetVersion` represents one immutable uploaded artifact.

Example:

```text
Customer Churn Dataset
├── Version 1
├── Version 2
└── Version 3
```

Experiments must eventually reference an exact dataset version rather than an ambiguous logical dataset.

---

# 8. Upload Dataset

## POST `/api/v1/projects/{project_id}/datasets`

Creates a logical dataset and its first immutable version.

### Authentication

Required.

### Authorization

The authenticated user must own the project.

### Content-Type

```text
multipart/form-data
```

### Fields

```text
name
file
```

### Initial Supported Format

```text
CSV
```

### Upload Validation

The server performs checks including:

- safe filename handling
- `.csv` extension
- bounded upload size
- valid CSV structure
- non-empty header names
- unique column names
- consistent row width
- at least one data row
- UTF-compatible content

User-controlled filenames are not used directly as trusted storage paths.

### Storage

Uploaded files are stored under server-controlled paths using generated identifiers.

Conceptually:

```text
datasets/uploads/
└── {project_id}/
    └── {dataset_id}/
        └── {version_id}.csv
```

The internal storage path is not exposed through public API responses.

### Success

```text
201 Created
```

### Validation Errors

```text
422 Unprocessable Entity
```

### Authorization Error

```text
404 Project not found
```

---

# 9. List Project Datasets

## GET `/api/v1/projects/{project_id}/datasets`

Returns datasets belonging to an owned project.

### Authentication

Required.

### Success

```text
200 OK
```

Each dataset includes its latest known version and version count.

Conceptual response:

```json
[
  {
    "id": "dataset-uuid",
    "project_id": "project-uuid",
    "name": "Customer Churn",
    "created_at": "...",
    "latest_version": {
      "id": "version-uuid",
      "dataset_id": "dataset-uuid",
      "version_number": 3,
      "original_filename": "churn-v3.csv",
      "sha256": "...",
      "size_bytes": 125,
      "row_count": 5,
      "column_count": 5,
      "status": "ready",
      "created_at": "..."
    },
    "version_count": 3
  }
]
```

### Errors

```text
404 Project not found
```

---

# 10. Dataset Detail

## GET `/api/v1/projects/{project_id}/datasets/{dataset_id}`

Returns one dataset and its complete version history.

### Authentication

Required.

### Success

```text
200 OK
```

### Errors

```text
404 Project not found
404 Dataset not found
```

---

# 11. Dataset Version History

## GET `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions`

Returns all versions of one dataset.

Versions are returned newest first.

### Authentication

Required.

### Success

```text
200 OK
```

### Errors

```text
404 Project not found
404 Dataset not found
```

---

# 12. Exact Dataset Version

## GET `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions/{version_number}`

Returns one exact immutable version.

### Authentication

Required.

### Version Requirement

```text
version_number >= 1
```

### Success

```text
200 OK
```

### Errors

```text
404 Project not found
404 Dataset not found
404 Dataset version not found
422 Version number must be at least 1
```

---

# 13. Upload New Dataset Version

## POST `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions`

Creates a new immutable version of an existing logical dataset.

### Authentication

Required.

### Content-Type

```text
multipart/form-data
```

### Field

```text
file
```

### Versioning Rules

Existing versions are never overwritten.

If the dataset currently has:

```text
v1
v2
v3
```

the next successful upload becomes:

```text
v4
```

### Duplicate Protection

Uploaded content is hashed using SHA-256.

If the same content already exists as a previous version of the same logical dataset, the request is rejected.

This protection is based on file content rather than filename.

### Success

```text
201 Created
```

### Errors

```text
404 Project not found
404 Dataset not found
409 Dataset content already exists as a previous version
409 Conflicting dataset version
422 Invalid uploaded dataset
```

---

# 14. Dataset Version Analysis

## POST `/api/v1/projects/{project_id}/datasets/{dataset_id}/versions/{version_number}/analyze`

Runs deterministic dataset profiling on one exact stored dataset version.

This is the first implemented Web/System → Research Engine integration boundary.

### Authentication

Required.

### Authorization

The request is resolved through:

```text
Authenticated User
        ↓
Owned Project
        ↓
Dataset belonging to Project
        ↓
Exact DatasetVersion
        ↓
Research Engine Adapter
```

### Request Body

None.

### Processing

The Web/System layer:

1. authenticates the user
2. verifies project ownership
3. verifies dataset membership
4. resolves the exact dataset version
5. loads the stored CSV artifact through the integration adapter
6. converts it to a pandas DataFrame
7. delegates analysis to the existing EvoMind research profiler
8. validates the returned structure with the API response schema
9. returns the structured analysis

The API does not reimplement profiling logic.

### Success

```text
200 OK
```

### Response

```json
{
  "schema_version": "1.0",
  "row_count": 3,
  "column_count": 3,
  "schema": {
    "numeric_columns": ["age", "income"],
    "categorical_columns": ["city"],
    "boolean_columns": [],
    "datetime_columns": [],
    "unsupported_columns": []
  },
  "quality": {
    "missing_values": {
      "age": {
        "count": 0,
        "percentage": 0.0
      },
      "city": {
        "count": 0,
        "percentage": 0.0
      },
      "income": {
        "count": 0,
        "percentage": 0.0
      }
    },
    "duplicate_rows": 0,
    "constant_columns": [],
    "all_missing_columns": []
  },
  "columns": [
    {
      "name": "age",
      "dtype": "int64",
      "observed_count": 3,
      "unique_observed_count": 3
    }
  ]
}
```

### Analysis Fields

#### `schema_version`

Version of the profiling response structure.

#### `row_count`

Number of rows observed in the exact analyzed dataset version.

#### `column_count`

Number of columns.

#### `schema`

Detected data-type groups:

```text
numeric_columns
categorical_columns
boolean_columns
datetime_columns
unsupported_columns
```

#### `quality`

Deterministic quality observations:

```text
missing_values
duplicate_rows
constant_columns
all_missing_columns
```

#### `columns`

Per-column information:

```text
name
dtype
observed_count
unique_observed_count
```

### Errors

```text
401 Authentication required
404 Project not found
404 Dataset not found
404 Dataset version not found
422 Version number must be at least 1
422 Dataset artifact cannot be analyzed
```

### Security

The API response must not expose:

- `stored_path`
- server filesystem locations
- credentials
- stack traces
- database internals

### Research Boundary

This endpoint performs deterministic dataset profiling only.

It does not:

- select the ML target
- train a model
- execute an experiment
- start evolutionary search
- call an LLM
- claim that a dataset is suitable for search

Classification execution uses the separate research-configuration workflow, where the target and evaluation configuration are explicit. Generic analysis remains profiling only and does not expose the richer classification assessment.

---

# 15. Current Research Integration Boundary

The deterministic profiling integration is:

```text
FastAPI
   ↓
DatasetVersion
   ↓
backend/integrations/research_engine.py
   ↓
pandas DataFrame
   ↓
backend/data/profiling/profile.py
   ↓
Structured profile
```

The integration adapter exists to prevent the Web/API layer from becoming tightly coupled to internal research-engine implementation details.

---

# 16. Planned API Groups

Research configuration, experiment, and evolution APIs are implemented under owned projects:

```text
/api/v1/projects/{project_id}/research-configurations
/api/v1/projects/{project_id}/experiments
/api/v1/projects/{project_id}/evolution-runs
/api/v1/projects/{project_id}/model-registry
/api/v1/projects/{project_id}/report
/api/v1/projects/{project_id}/report/export
```

The following API groups remain future Web/System integrations:

```text
/api/v1/jobs
/api/v1/agents
```

The persistent job system is implemented internally; there is no standalone public Job API. Experiment result envelopes and evolution progress expose associated job status and errors. Evolution jobs are internal; there is no standalone public EvolutionJob API.

---

# 17. API Contract Change Rule

Whenever an important API changes:

1. identify why the change is required
2. update request/response validation
3. update this document
4. update automated tests
5. update dependent frontend code
6. preserve backward compatibility where practical
7. update shared contracts when the cross-system schema changes

GitHub repository code and tests are the source of truth.

An API must not be documented as complete merely because it was discussed or planned.

# Research Configuration API

Research configurations connect an immutable dataset version to validated research-engine inputs. All endpoints require authentication and project ownership. Foreign-owned resources return `404`.

The current Web/System experiment workflow supports supervised tabular classification. The wider EvoMind research scope may later include regression, but regression is not yet exposed through the implemented Day 10 configuration and execution path.

## Create Research Configuration

```http
POST /api/v1/projects/{project_id}/research-configurations
Content-Type: application/json
```

### Request

```json
{
  "dataset_version_id": "uuid",
  "task_type": "classification",
  "target_column": "churn",
  "numeric_columns": ["age", "income"],
  "categorical_columns": ["city"],
  "pipeline_specification": {
    "schema_version": "1.0",
    "task_type": "classification",
    "preprocessing": {
      "numeric": {
        "imputer": "median",
        "scaler": "standard"
      },
      "categorical": {
        "imputer": "most_frequent",
        "encoder": "one_hot",
        "handle_unknown": "ignore"
      }
    },
    "model": {
      "name": "logistic_regression",
      "hyperparameters": {
        "C": 1.0,
        "max_iter": 300,
        "class_weight": null
      }
    }
  },
  "validation_fraction": 0.2
}
```

`uuid` and `timestamp` in examples are placeholders; metric and duration values are illustrative.

The target must be explicitly provided and excluded from feature selections. Numeric and categorical selections must be unique and disjoint; categorical columns must contain exactly the remaining non-target features. Numeric conversion rejects invalid values. The pipeline must satisfy the shared pipeline contract and match the classification task type.

`validation_fraction` must be strictly between `0` and `1`. Preflight checks a stratified split using seed `42`, including at least two classes, at least two rows per class, and every class in both partitions. Execution validates its actual split again using the experiment's submitted seed. Invalid configuration is rejected before records are persisted; this request does not create a Job.

### Success

`201 Created`:

```json
{
  "ml_configuration": {
    "id": "uuid",
    "project_id": "uuid",
    "dataset_version_id": "uuid",
    "schema_version": "1.0",
    "task_type": "classification",
    "target_column": "churn",
    "numeric_columns": ["age", "income"],
    "categorical_columns": ["city"],
    "created_at": "timestamp"
  },
  "pipeline_version": {
    "id": "uuid",
    "project_id": "uuid",
    "dataset_version_id": "uuid",
    "schema_version": "1.0",
    "specification": {},
    "created_at": "timestamp"
  },
  "evaluation_protocol": {
    "id": "uuid",
    "project_id": "uuid",
    "dataset_version_id": "uuid",
    "schema_version": "1.0",
    "validation_fraction": 0.2,
    "created_at": "timestamp"
  }
}
```

`specification` above is abbreviated; the actual response contains the validated pipeline specification. The dataset ML configuration is immutable per dataset version. Matching configuration can be reused, while each successful POST creates a new PipelineVersion and EvaluationProtocol.

### Errors

```text
401 Unauthorized
404 Project or dataset version not found
409 Dataset version already has a different immutable ML configuration,
    or concurrent configuration conflict
422 Invalid target, feature roles, pipeline, or validation split
```

## Get Research Configuration

```http
GET /api/v1/projects/{project_id}/research-configurations/{dataset_version_id}
```

Returns the persisted dataset ML configuration and all pipeline versions and evaluation protocols for that exact dataset version, newest first within each list.

Response shape (nested objects use the fields documented above):

```text
ml_configuration: DatasetMLConfiguration
pipeline_versions: PipelineVersion[]
evaluation_protocols: EvaluationProtocol[]
```

Possible responses:

```text
200 OK
401 Unauthorized
404 Project, dataset version, or configuration not found
```

---

# Experiment API

All experiment endpoints require authentication and project ownership.

## Create Experiment

```http
POST /api/v1/projects/{project_id}/experiments
Content-Type: application/json
```

### Request

```json
{
  "dataset_version_id": "uuid",
  "pipeline_version_id": "uuid",
  "evaluation_protocol_id": "uuid",
  "random_seed": 42,
  "resource_limits": {
    "timeout_seconds": 120,
    "memory_limit_mb": 512,
    "cpu_threads": 1
  },
  "parent_experiment_ids": [],
  "generation": 0,
  "retry_of_experiment_id": null
}
```

The referenced dataset version, pipeline version, and evaluation protocol must exist, belong to the owned project, and refer to the same exact dataset version. Parent and retry experiment references must also exist within that project.

The API validates the experiment request contract and resource policy. Creating an experiment creates its persistent execution Job in the same database transaction. It does not train a model synchronously.

### Success

`201 Created` returns the persisted Experiment:

```json
{
  "id": "uuid",
  "project_id": "uuid",
  "dataset_version_id": "uuid",
  "run_id": "uuid",
  "pipeline_version_id": "uuid",
  "evaluation_protocol_id": "uuid",
  "schema_version": "1.0",
  "random_seed": 42,
  "resource_limits": {
    "timeout_seconds": 120,
    "memory_limit_mb": 512,
    "cpu_threads": 1
  },
  "parent_experiment_ids": [],
  "generation": 0,
  "retry_of_experiment_id": null,
  "status": "queued",
  "created_at": "timestamp",
  "started_at": null,
  "finished_at": null
}
```

The associated Job starts with `status: queued`, `job_type: run_experiment`, `attempt_count: 0`, and `max_attempts: 3`.

### Errors

```text
401 Unauthorized
404 Project, dataset version, pipeline version, evaluation protocol,
    parent experiment, or retry experiment not found
422 Experiment contract, request validation, or resource-policy violation
```

## List Experiments

```http
GET /api/v1/projects/{project_id}/experiments
```

Returns `200 OK` with an array of Experiment records, newest first. Errors: `401` for missing authentication, `404` for an unavailable project.

## Get Experiment

```http
GET /api/v1/projects/{project_id}/experiments/{experiment_id}
```

Returns `200 OK` with the persisted Experiment record shown above. Errors: `401` for missing authentication, `404` for an unavailable project or experiment.

## Get Experiment Result

```http
GET /api/v1/projects/{project_id}/experiments/{experiment_id}/result
```

This endpoint can be polled while the experiment is queued or running. `200 OK` does not imply that execution completed.

### Pending Envelope

```json
{
  "experiment_id": "uuid",
  "experiment_status": "queued",
  "job_status": "queued",
  "result_available": false,
  "result": null,
  "job_error": null
}
```

### Completed Envelope

```json
{
  "experiment_id": "uuid",
  "experiment_status": "completed",
  "job_status": "completed",
  "result_available": true,
  "result": {
    "schema_version": "1.0",
    "experiment_id": "uuid",
    "project_id": "uuid",
    "run_id": "uuid",
    "status": "completed",
    "finished_at": "timestamp",
    "duration_seconds": 1.42,
    "validation_metrics": {
      "accuracy": 0.83,
      "f1_macro": 0.82
    },
    "error": null
  },
  "job_error": null
}
```

### Failed Envelope

```json
{
  "experiment_id": "uuid",
  "experiment_status": "failed",
  "job_status": "failed",
  "result_available": true,
  "result": {
    "schema_version": "1.0",
    "experiment_id": "uuid",
    "project_id": "uuid",
    "run_id": "uuid",
    "status": "failed",
    "finished_at": "timestamp",
    "duration_seconds": 1.42,
    "validation_metrics": null,
    "error": {
      "code": "EXECUTION_FAILED",
      "message": "The local experiment could not complete."
    }
  },
  "job_error": "EXECUTION_FAILED: The local experiment could not complete."
}
```

A failed platform job may have no research terminal result if failure occurred before one was saved. `job_status` may be `null` if no associated Job exists. A terminal result may become visible before database lifecycle state is synchronized; the envelope reports each persisted value independently.

The API validates the stored result against the shared experiment-result contract and checks its experiment, project, and run identities before returning it. Results are immutable; correcting a failed run requires a new experiment. Successful metrics are measured Accuracy and F1 Macro on the validation partition.

Possible responses:

```text
200 OK (result envelope, including pending or failed execution)
401 Unauthorized
404 Project or experiment not found
500 Stored result violates the contract or persisted identity
```

## Experiment and Job State Model

```text
Experiment: queued → running → completed
                         └──→ failed

Job:        queued → processing → completed
                           └──→ failed
```

Unexpected infrastructure exceptions use bounded retries. If attempts remain, Job and Experiment return to `queued`; otherwise both become `failed`. Stale processing jobs follow the bounded recovery policy.

The production worker resolves persisted configuration through `SQLExperimentResolver` and executes the canonical research request through the existing classification runner and timed child process. A returned research failure raises `TerminalJobError` and marks both records failed without retry. An existing terminal result is checked before research is rerun, allowing state synchronization after a worker crash without overwriting the result.

The frontend must display persisted state only. It must not fabricate progress percentages, metrics, experiment activity, success, or failures.

---

# Evolution API

The Evolution API exposes asynchronous population-based search through
project-owned resources.

Current base path:

```text
/api/v1/projects/{project_id}/evolution-runs
```

All evolution endpoints require authentication and project ownership.

The current Web/System evolution API supports:

```text
dataset ML task_type: classification
strategy: mutation_only
```

## Create Evolution Run

```http
POST /api/v1/projects/{project_id}/evolution-runs
```

Content-Type: `application/json`. The referenced Day 10 dataset ML configuration
must be classification; `task_type` is not a field in this request.

Example request:

```json
{
  "dataset_version_id": "uuid",
  "pipeline_version_id": "uuid",
  "evaluation_protocol_id": "uuid",
  "strategy": "mutation_only",
  "offspring_per_parent": 1,
  "survivor_count": 1,
  "max_generations": 5,
  "crossover_per_pair": 0,
  "max_evaluations": 10,
  "timeout_seconds": 30,
  "search_timeout_seconds": 180,
  "random_seed": 42
}
```

Successful creation:

```text
201 Created
```

Creation atomically persists:

```text
EvolutionRun
+
EvolutionJob
```

Initial state (excerpt from the full EvolutionRun response):

```json
{
  "status": "queued",
  "completed_generations": 0,
  "total_evaluations": 0,
  "best_f1_macro": null,
  "best_pipeline_id": null,
  "stop_reason": null
}
```

The request does not execute evolution synchronously.

Possible errors:

```text
401 Unauthorized
404 Project or referenced resource not found
422 Invalid evolution configuration
```

Dataset version, pipeline version, and evaluation protocol must belong to the
same project and exact dataset version.

### Bounded Controls

| Field | API default | Allowed values |
| --- | --- | --- |
| `offspring_per_parent` | 2 | integer 1–20 |
| `survivor_count` | 2 | integer 1–20 |
| `max_generations` | 5 | integer 1–100 |
| `crossover_per_pair` | 0 | integer 0–10 |
| `max_evaluations` | 20 | integer 1–1000 |
| `timeout_seconds` | 30 | number greater than 0, at most 300 |
| `search_timeout_seconds` | 180 | number greater than 0, at most 3600 |
| `random_seed` | 42 | integer 0–4294967295 |

`strategy` defaults to `mutation_only`; other strategy names return `422`.
The frontend explicitly submits one offspring per parent, one survivor, and zero
crossover. LLM guidance is disabled. Candidate timeout and total search timeout
are separate bounds. Requested generations are a ceiling, not promised work.

## List Evolution Runs

```http
GET /api/v1/projects/{project_id}/evolution-runs
```

Returns `200 OK` with a JSON array of project-owned EvolutionRun records,
ordered by descending creation time (newest first). An empty project returns `[]`.
Errors: `401` for missing authentication; `404` for an unavailable project.

---

## Get Evolution Run

```http
GET /api/v1/projects/{project_id}/evolution-runs/{evolution_run_id}
```

Returns `200 OK` with persisted run metadata and current platform-level state.
The response includes `id`, `project_id`, exact dataset/pipeline/protocol IDs,
`search_id`, `strategy`, `schema_version`, `configuration`, `random_seed`,
`status`, `completed_generations`, `total_evaluations`, `best_f1_macro`,
`best_pipeline_id`, `stop_reason`, `last_error`, and
`created_at`/`started_at`/`finished_at`/`updated_at` timestamps.
`configuration` stores the eight bounded controls documented above.
Errors: `401` for missing authentication; `404` for an unavailable project or run.

Cross-project and cross-user access is returned as `404`.

## Get Evolution Progress

```http
GET /api/v1/projects/{project_id}/evolution-runs/{evolution_run_id}/progress
```

Example running response:

```json
{
  "evolution_run_id": "uuid",
  "search_id": "uuid",
  "status": "running",
  "job_status": "processing",
  "completed_generations": 2,
  "max_generations": 5,
  "total_evaluations": 4,
  "max_evaluations": 10,
  "best_f1_macro": 0.7917,
  "best_pipeline_id": "sha256-id",
  "stop_reason": null,
  "error": null
}
```

Returns `200 OK`. Errors: `401` for missing authentication; `404` for an
unavailable project or run; `500` if the run has no associated job.
`error` uses the run error, falling back to the job error.

Progress values represent only completed persisted work.

The API does not return a fabricated percentage.

The relationship:

```text
completed_generations / max_generations
```

must not be interpreted as guaranteed percentage completion because search may
terminate early due to evaluation or time budgets.

## Get Evolution Result

```http
GET /api/v1/projects/{project_id}/evolution-runs/{evolution_run_id}/result
```

Before a terminal research result exists:

```json
{
  "search_id": "uuid",
  "status": "running",
  "result_available": false,
  "stop_reason": null,
  "duration_seconds": null,
  "total_evaluations": 4,
  "best_candidate": null,
  "generations": [],
  "error": null
}
```

This is a valid polling response and is not treated as an error.

After completion (Day 11 browser verification example; IDs are placeholders,
metrics and duration are rounded for documentation):

```json
{
  "search_id": "uuid",
  "status": "completed",
  "result_available": true,
  "stop_reason": "max_generations",
  "duration_seconds": 27.65,
  "total_evaluations": 6,
  "best_candidate": {
    "pipeline_id": "sha256-id",
    "pipeline": {
      "model": {
        "hyperparameters": {
          "C": 1,
          "class_weight": null,
          "max_iter": 300
        },
        "name": "logistic_regression"
      },
      "preprocessing": {
        "categorical": {
          "encoder": "one_hot",
          "handle_unknown": "ignore",
          "imputer": "most_frequent"
        },
        "numeric": {
          "imputer": "median",
          "scaler": "standard"
        }
      },
      "schema_version": "1.0",
      "task_type": "classification"
    },
    "metrics": {
      "accuracy": 0.75,
      "f1_macro": 0.7333
    },
    "converged": true
  },
  "generations": [
    {
      "generation": 1,
      "candidate_count": 4,
      "successful_count": 4,
      "failed_count": 0,
      "survivor_count": 1,
      "new_evaluations": 4,
      "total_evaluations": 4,
      "best_f1_macro": 0.7333
    },
    {
      "generation": 2,
      "candidate_count": 2,
      "successful_count": 2,
      "failed_count": 0,
      "survivor_count": 1,
      "new_evaluations": 1,
      "total_evaluations": 5,
      "best_f1_macro": 0.7333
    },
    {
      "generation": 3,
      "candidate_count": 2,
      "successful_count": 2,
      "failed_count": 0,
      "survivor_count": 1,
      "new_evaluations": 1,
      "total_evaluations": 6,
      "best_f1_macro": 0.7333
    }
  ],
  "error": null
}
```

The API validates the immutable stored search record before projecting it into
the HTTP response and checks dataset/protocol identity against the run. The
search identity must also match the artifact path. It returns a stable projection
rather than raw history, caches, lineage, warnings, or other research internals.

`status` is the persisted run state, while `result_available` reports artifact
presence. A terminal artifact can appear before database completion is
synchronized. A failed run may have no terminal artifact and still retain real
checkpoint progress. `generations` is empty until the terminal artifact exists;
use `/progress` for live checkpoint counters. `error` comes from the run record.

Responses: `200 OK` (including pending or failed runs), `401 Unauthorized`,
`404` for an unavailable project or run, and `500` for a corrupt/invalid stored
record or mismatched identity. Reads never execute search.

### Example Verification Run

During Day 11 integration verification, one bounded run completed with:

```text
completed_generations: 3
total_evaluations: 6
f1_macro: 0.7333
accuracy: 0.7500
```

These values are execution evidence only and are not fixed API outputs.

## Evolution State Model

Run and job state are distinct:

```text
EvolutionRun: queued → running    → completed / failed
EvolutionJob: queued → processing → completed / failed
```

```text
EvolutionRun created
       ↓
queued
       ↓
running
       ↓
completed
```

Failure path:

```text
queued
  ↓
running
  ↓
failed
```

Retry path:

```text
running
   ↓
temporary infrastructure failure
   ↓
queued
   ↓
resume from latest valid checkpoint
```

Terminal research artifacts are immutable.

If a valid terminal search artifact already exists, worker retry must reuse it
rather than rerunning the search.

## Evolution Worker Contract

The evolution API and evolution worker are separate processes.

The API creates work.

The worker executes work.

Worker execution:

```text
claim queued EvolutionJob
→ mark run running
→ invoke Web/System evolution adapter
→ execute research population search
→ persist checkpoints
→ synchronize progress
→ persist terminal search result
→ mark run/job completed
```

Queue claiming uses PostgreSQL `FOR UPDATE SKIP LOCKED` to prevent two workers
from claiming the same queued job concurrently. Claims increment attempts
atomically. Unexpected exceptions use bounded retries (three by default);
`TerminalJobError` fails immediately. Retry and stale recovery preserve completed
generations, evaluation count, best F1, and pipeline ID.

The default stale threshold is 3900 seconds, exceeding the maximum permitted
search timeout of 3600 seconds. The entrypoint rejects unsafe thresholds.
Checkpoint resume verifies exact identity, configuration, environment, and
resolved development-data fingerprint. Terminal reuse avoids fresh evaluations.

## Agent Observability

```http
GET /api/v1/projects/{project_id}/evolution-runs/{evolution_run_id}/agent-observability
```

Requires authentication and project ownership. Cross-owner and cross-project
resources are hidden with `404`.

The response includes evolution-run and search identities, run status,
LLM-enabled state, scheduling policy, feedback format, generation/evaluation
counters, per-generation guidance and proposal counts, recorded proposals and
admission/evaluation outcomes, winner attribution, and interpretation limitations.
Proposal fields include sanitized error type, convergence, first evaluation
generation, and evaluated descendant IDs. Winner attribution includes pipeline
identity, recorded origin, measured metrics, and LLM ancestor proposal IDs.

Provider telemetry is not fabricated for ordinary evolution-search records:
`provider_telemetry_available` is `false`. Mutation-only records have no recorded
LLM proposal activity. Missing evaluations remain nullable or explicitly
`not_recorded`; ancestry is provenance, not evidence of causal improvement.

```text
200  Valid terminal observability evidence
401  Authentication required
404  Project, evolution run, or terminal search evidence unavailable
500  Stored observability evidence is invalid or inconsistent
```

The endpoint invokes the read-only projection over a validated terminal search
record. It performs no generation, fitting, retry, resume, or provider calls.
Queued/running searches may return `404` because terminal evidence is not yet saved.

## LLM Guidance Study Observability

```http
GET /api/v1/research/llm-guidance-study/observability
```

Requires authentication. This is repository-level research evidence and is not
scoped to a project database row.

The endpoint reads the configured frozen study ledger through
`build_study_report()`. Its response contains:

- study identity and schema version
- allowlisted provider/model runtime provenance recorded at initialization
- reserved, outcome-reported actual, and recorded-case fit/model-call accounting
- dataset-batch statuses and planned/saved/missing case counts
- saved cases with scores, paired comparisons, provider-call counts and durations
- provider-status and rejection-reason summaries
- proposal accounting and winner pipeline/LLM ancestor identities
- paired comparative summaries and interpretation limitations

Missing cases are omitted from detailed case projections but remain represented
in batch accounting and comparative exclusions. Unknown actual usage and missing
scores/deltas remain `null`. Batch statuses remain literal, including
`not_started`, `reserved_without_outcome`, `completed`, `failed`, and `inconclusive`.
Reservations are never refunded; reserved-minus-actual is not a remaining budget.

```text
200  Valid study evidence
401  Authentication required
404  Configured study ledger is not initialized
500  Stored study evidence is invalid or inconsistent
```

`LLM_GUIDANCE_STUDY_ROOT` defaults to
`artifacts/evaluations/llm_guidance_development_v1`. Clients cannot select arbitrary
ledger roots. The response excludes filesystem paths, prompts, raw provider
responses, credentials, arbitrary outcome evidence, and metadata blobs retained
only in the research report.

The endpoint performs no initialization, generation, fitting, retry, resume, or
provider calls. Invalid stored evidence produces a generic integrity error rather
than leaking artifact contents or paths. Runtime provenance is checked against
the manifest validated by the report builder.


## Model Registry

All model-registry endpoints require cookie authentication and project ownership.
Unauthenticated requests return `401`; foreign-owned or unavailable project/model
resources return `404`. UUID/request validation failures return `422`.

### Register Verified Model

```http
POST /api/v1/projects/{project_id}/model-registry/register
```

Request:

```json
{"evolution_run_id": "uuid"}
```

Verifies existing research evidence and creates or returns its registry entry.
Registration does not train a pipeline, execute final evaluation, create a fitted
artifact, deserialize a model, or deploy it.

| Status | Meaning |
| --- | --- |
| `201` | Registered model returned, including idempotent retries |
| `401` | Authentication required |
| `404` | Project or evolution run unavailable |
| `409` | Required verified final-model evidence unavailable, or source run incomplete |
| `500` | Persisted evidence invalid, inconsistent, or conflicting |

The current implementation returns `201` for both first and repeated registration,
including when the existing entry is retired. Retirement is not reversed.
A completed validation-only run can legitimately return `409`.

### List Registered Models

```http
GET /api/v1/projects/{project_id}/model-registry
```

Returns `200` with an array of project-owned registered and retired entries,
ordered by newest registration time and then ID. An empty registry returns `[]`.

### Get Registered Model

```http
GET /api/v1/projects/{project_id}/model-registry/{registered_model_id}
```

Returns `200` with one project-owned entry. Cross-project access returns `404`.
`registered_model_id` is the registry row ID, distinct from the research `model_id`.

### Retire Registered Model

```http
POST /api/v1/projects/{project_id}/model-registry/{registered_model_id}/retire
```

No request body is required. Returns `200` with the retired entry. Retirement is
idempotent: repeated requests preserve `retired_at`, fitted artifacts, and provenance.

### RegisteredModelResponse

All four operations return this same entry shape (list returns an array):

- UUID fields: `id`, `project_id`, `dataset_version_id`, `evolution_run_id`,
  `search_id`, `model_id`.
- Identity/provenance strings: `schema_version`, `pipeline_id`, `pipeline_sha256`,
  `model_manifest_sha256`, `source_search_sha256`, `source_final_sha256`,
  `test_protocol_id`.
- Separate metric objects: `validation_metrics` and `final_test_metrics`, including
  recorded `f1_macro` and `accuracy`. Validation is development/search-selection
  evidence; final-test metrics describe the reserved held-out evaluation.
- Lifecycle: `status` (`registered` or `retired`).
- ISO datetime fields: `model_link_created_at`, `final_evaluation_created_at`,
  `created_at`, `updated_at`, and nullable `retired_at`.

No artifact paths or model binaries are exposed. Registration does not establish
deployment, production approval, causal LLM benefit, or scientific generalization.

# Project Reporting

Project reporting endpoints are authenticated and project-scoped.

Resources belonging to another user return:

```text
404 Not Found
```

rather than revealing that the project exists.

## Get Project Report

```http
GET /api/v1/projects/{project_id}/report
```

Returns the current read-only project reporting projection.

### Authentication

Required.

### Response

```json
{
  "schema_version": "1.0",
  "project_id": "uuid",
  "project_name": "Example Project",
  "project_status": "active",
  "generated_at": "ISO-8601 timestamp",
  "datasets": {
    "dataset_count": 1,
    "dataset_version_count": 2
  },
  "experiments": {
    "total": 5,
    "queued": 0,
    "running": 1,
    "completed": 3,
    "failed": 1
  },
  "evolution": {
    "total": 2,
    "queued": 0,
    "running": 0,
    "completed": 2,
    "failed": 0,
    "best_validation_f1_macro": 0.91,
    "best_pipeline_id": "pipeline-id",
    "best_evolution_run_id": "uuid"
  },
  "models": {
    "total": 1,
    "registered": 1,
    "retired": 0,
    "latest_model_id": "uuid",
    "latest_registered_model_id": "uuid"
  },
  "recent_experiments": [],
  "recent_evolution_runs": [],
  "recent_models": [],
  "limitations": [
    "Best evolution metrics are development/validation evidence, not final held-out performance."
  ]
}
```

The response preserves validation metrics and final-test metrics as separate evidence.

### Status Codes

```text
200  Report returned
401  Authentication required
404  Project not found or not owned by current user
```

The endpoint performs no project-state mutation.

---

## Export Project Report

```http
GET /api/v1/projects/{project_id}/report/export
```

Downloads the same project reporting projection as JSON.

### Authentication

Required.

### Response Headers

```text
Content-Type: application/json
Content-Disposition: attachment; filename="evomind-project-<project-id>-report.json"
Cache-Control: no-store
```

### Status Codes

```text
200  JSON report returned
401  Authentication required
404  Project not found or not owned by current user
```

The export reuses the same ProjectReport builder as the normal report endpoint.

It does not create a second reporting representation or persisted report record.

The export must not include:

- filesystem paths
- credentials
- access tokens
- serialized model artifacts
- hidden reasoning
- research-study reports

`generated_at` is created when each report projection is built and may therefore differ between separate `/report` and `/report/export` requests.


# Deployment Security Notes

The API is designed to run behind an HTTPS-capable deployment layer in production.

Authentication cookies must use secure transport in production, and `FRONTEND_ORIGIN` must match the deployed HTTPS frontend origin.

Authentication endpoints return non-cacheable responses.

CORS access is limited to configured trusted frontend origins.

Application secrets, database credentials, JWT signing keys, and provider credentials must never be exposed through API responses or frontend environment variables.

## Authentication boundary hardening

Cookie-authenticated mutations validate the configured frontend Origin (Referer
origin fallback). Production rejects absent origins; invalid origins return 403,
including on login/register/logout. Registration and login enforce persistent
single-host per-peer quotas, returning 429 with Retry-After or 503 if the limiter
is unavailable. Defaults are 5 registrations and 10 logins per 60-second window.
Registration conflicts retain 409 with a generic account-creation message.
Validation responses retain error locations/messages/types but omit submitted
`input` and exception context. Private/auth responses are no-store. Worker error
messages are sanitized at response serialization; internal evidence failures
return controlled messages rather than raw exceptions. Production API docs are
disabled by default. See [SECURITY.md](SECURITY.md) for exact deployment boundaries.
