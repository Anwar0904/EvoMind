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
- future experiment, evolution, agent, model, and reporting workflows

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

Classification-specific assessment belongs to a later, explicit research workflow where the target variable and evaluation configuration are known.

---

# 15. Current Research Integration Boundary

The current implemented integration is:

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

The following API groups are part of the EvoMind architecture but must only be documented as implemented after their code and tests exist.

```text
/api/v1/experiments
/api/v1/jobs
/api/v1/evolution
/api/v1/agents
/api/v1/models
/api/v1/reports
```

Planned flow:

```text
Dataset Version
      ↓
Experiment Request
      ↓
Job
      ↓
Experiment Execution
      ↓
Result
      ↓
Evolution
      ↓
LLM Guidance
      ↓
Best Pipeline
      ↓
Model Registry
```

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

# Experiment API

## POST `/api/v1/projects/{project_id}/experiments`

Creates a queued experiment record.

Authentication is required.

The authenticated user must own the project.

The referenced dataset version must belong to that project.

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

### Success

```text
201 Created
```

A successful request persists both:

```text
Experiment
+
Execution Job
```

in the same database transaction.

The Experiment initially has:

```text
status = queued
```

and its associated Job initially has:

```text
status = queued
job_type = run_experiment
attempt_count = 0
max_attempts = 3
```

The API request does not execute machine-learning work synchronously.

Long-running work is delegated to the background Job/Worker system.

### Execution Lifecycle

The persisted lifecycle is:

```text
Experiment queued
      +
Job queued
      ↓
Worker claims Job
      ↓
Experiment running
Job processing
      ↓
completed
```

Failure handling supports bounded retries.

If an execution attempt fails and attempts remain:

```text
Job processing
→ Job queued
→ Experiment queued
```

If the maximum number of attempts is reached:

```text
Job failed
→ Experiment failed
```

Stale processing Jobs may also be recovered when a worker becomes unavailable.

### Current Execution Boundary

The platform Job/Worker infrastructure is implemented.

Direct execution through the research experiment runner is not yet enabled because the Web/System layer does not yet persistently resolve all research execution inputs referenced by:

```text
pipeline_version_id
evaluation_protocol_id
dataset_version_id
```

In particular, the platform still requires persistent configuration for the pipeline, evaluation protocol, target column, and feature typing before those identifiers can be safely resolved into executable ML inputs.

The API and worker must not fabricate unresolved research configuration.
