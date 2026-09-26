# EvoMind Pipeline Representation

Status: pipeline schema, example, and validator are implemented. The pipeline builder is not implemented.

## Purpose
A pipeline specification describes how to transform input features
and train a model. It contains configuration, never executable code.

The first supported combination is tabular classification with
logistic regression. Later versions will extend the allowed components.

## Initial Fields
- schema_version: "1.0"
- task_type: "classification"
- preprocessing:
  - numeric:
    - imputer: "median"
    - scaler: "standard" or "none"
  - categorical:
    - imputer: "most_frequent"
    - encoder: "one_hot"
    - handle_unknown: "ignore"
- model:
  - name: "logistic_regression"
  - hyperparameters:
    - C: finite number greater than zero
    - max_iter: positive integer
    - class_weight: null or "balanced"

The initial builder will use a fixed, documented solver.
Solver configuration is not part of the initial search space.

## Separation of Responsibilities
The pipeline specification describes preprocessing and the estimator.

The evaluation protocol defines:
- Target column and permitted feature columns.
- Training and validation splits.
- Primary metric and any secondary metrics.
- How final evaluation is performed.

The experiment request supplies:
- Pipeline version reference.
- Dataset version reference.
- Evaluation protocol reference.
- Random seed.
- Resource limits.

These references resolve to immutable configurations.
Together, they define a reproducible experiment.

## Builder Behavior
1. Validate the pipeline specification.
2. Receive training features and target separately.
3. Identify numeric and categorical features within permitted columns.
4. Build numeric and categorical preprocessing branches.
5. Combine preprocessing with the estimator in one fitted pipeline.
6. Fit on training data only.
7. Apply the fitted pipeline to validation data without refitting.

For cross-validation, preprocessing is fitted separately inside each fold.

## Initial Data Boundary
- Target and excluded columns never enter preprocessing.
- Missing target values require an explicit handling decision.
- Entirely missing training columns require an explicit policy.
- Unsupported types and non-finite numeric values must be reported.
- One-hot encoding must respect resource and cardinality policies.

## Search Behavior
Initially searchable choices:
- Numeric scaling.
- Logistic regression C.
- Maximum iterations.
- Class weighting.

The LLM and evolution engine propose changes to these fields.
Proposals must pass schema, compatibility, and resource-policy checks.

Feature engineering, feature selection, other estimators, and regression
remain planned extensions. They are not implemented by this document.

## Reproducibility
Persist the complete specification as an immutable pipeline version.
Compute its configuration hash using a documented canonical JSON format.

Record the builder version and dependency versions with each experiment.
The specification alone does not guarantee identical results across
different software or hardware environments.
