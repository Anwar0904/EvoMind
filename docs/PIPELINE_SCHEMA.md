# EvoMind Pipeline Representation

Status: pipeline schema, example, validator, and initial builder are implemented. Fitting and prediction have been tested on synthetic data.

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

## Implemented Builder
File: backend/ml/builder.py

build_pipeline() accepts a validated specification and explicit lists
of numeric and categorical feature columns.

It returns an unfitted scikit-learn Pipeline containing:
- Numeric imputation and optional standard scaling.
- Categorical imputation and sparse one-hot encoding.
- Logistic regression using the lbfgs solver.

The caller supplies feature data and target separately when fitting.
The caller must exclude the target from selected feature columns.

Unselected columns are dropped.
The low-level imputers are configured to drop entirely missing columns.
The validated training entry point rejects entirely missing selected
training columns before building or fitting. This rejection is tested.

The builder does not automatically detect column types.
It does not perform splitting, dataset quality checks, resource
enforcement, or experiment tracking.

The configured ColumnTransformer uses n_jobs=1.
This does not enforce a process-wide CPU-thread limit.

## Training Entry Point
File: backend/ml/training.py

train_classification_pipeline() checks training inputs and selected
features, builds the pipeline, and fits it.

Use this entry point for training rather than calling the builder
and fit() directly when input validation is required.

Initial categorical inputs must contain text or missing values.
Numeric inputs must contain supported real numbers or missing values.
The target must contain at least two valid classification classes.

Feature and target indexes must match in order and be unique.
The target must be excluded from the feature table.

The function copies and normalizes selected training features.
Prediction normalization will be implemented separately.
