from jsonschema import Draft202012Validator
from copy import deepcopy
import json
from math import isfinite
from time import perf_counter

from backend.agents.comparison_execution import memory_record_hash
from backend.evolution.random_search import random_search_candidates
from backend.ml.validation import validate_pipeline



def _request_schema_diagnostics(validator, candidate, canonical):
    """Record bounded constraint details without response values or messages."""
    from itertools import islice

    errors = list(islice(validator.iter_errors(candidate), 6))
    if not errors:
        errors = list(islice(validator.iter_errors(canonical), 6))

    allowed_path_names = {
        "schema_version", "task_type", "preprocessing", "numeric",
        "categorical", "imputer", "scaler", "encoder", "handle_unknown",
        "model", "name", "hyperparameters", "C", "max_iter",
        "class_weight", "n_estimators", "max_depth", "min_samples_leaf",
        "max_features", "random_state",
    }
    allowed_keywords = {
        "not", "enum", "const", "type", "required", "additionalProperties",
        "allOf", "anyOf", "oneOf", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "minProperties", "maxProperties", "minItems", "maxItems",
        "uniqueItems", "pattern", "minLength", "maxLength", "format",
    }

    details = []
    for error in errors[:5]:
        constraint = error.validator_value
        excluded_known = (
            error.validator == "not"
            and isinstance(constraint, dict)
            and isinstance(constraint.get("enum"), list)
            and (
                candidate in constraint["enum"]
                or canonical in constraint["enum"]
            )
        )
        details.append({
            "category": (
                "excluded_known_configuration"
                if excluded_known else "schema_constraint"
            ),
            "keyword": (
                error.validator
                if error.validator in allowed_keywords else "other"
            ),
            "instance_path": [
                part if type(part) is int or (
                    isinstance(part, str) and part in allowed_path_names
                ) else "<other>"
                for part in list(error.absolute_path)[:16]
            ],
        })

    return {
        "errors": details,
        "truncated": len(errors) > 5,
        "detail_policy": "keywords_and_sanitized_paths_only",
    }


class LLMCallBudgetExceeded(RuntimeError):
    pass


class LLMSearchSpaceExhausted(RuntimeError):
    pass


class GridBoundedBenchmarkClient:
    """Constrain benchmark proposals and record actual model-call cost."""

    def __init__(
        self, client, reference: dict, *,
        max_calls: int = 2, max_call_seconds: float = 300,
        search_space: dict | None = None,
    ):
        if not callable(getattr(client, "generate", None)):
            raise ValueError("The client must provide generate.")
        if type(max_calls) is not int or not 1 <= max_calls <= 10:
            raise ValueError("max_calls must be an integer from 1 to 10.")
        if (
            isinstance(max_call_seconds, bool)
            or not isinstance(max_call_seconds, (int, float))
            or not isfinite(max_call_seconds) or max_call_seconds <= 0
        ):
            raise ValueError("max_call_seconds must be positive and finite.")
        if validate_pipeline(reference):
            raise ValueError("Invalid reference pipeline.")
        if search_space is None and reference["model"]["name"] != "logistic_regression":
            raise ValueError("This ablation requires a logistic regression reference.")

        self.client = client
        self.reference = deepcopy(reference)
        self.max_calls = max_calls
        self.max_call_seconds = max_call_seconds
        self.model_calls = 0
        self.calls = []
        self.search_space = None
        if search_space is None:
            candidates = random_search_candidates(self.reference, random_seed=0)
        else:
            from backend.evolution.search_space import validate_classification_search_space

            self.search_space = validate_classification_search_space(search_space)
            if self.search_space["reference_pipelines"][0] != self.reference:
                raise ValueError("Reference differs from the declared search space.")
            candidates = self.search_space["candidates"]
        self.allowed_candidates = deepcopy(candidates)
        self.allowed_hashes = {
            memory_record_hash(candidate) for candidate in candidates
        }
        self.strengths = sorted({
            candidate["model"]["hyperparameters"]["C"]
            for candidate in candidates
            if candidate["model"]["name"] == "logistic_regression"
        })

    @property
    def remaining_calls(self) -> int:
        """Return the number of provider calls still available."""
        return max(0, self.max_calls - self.model_calls)

    def _schema(self, schema):
        if self.search_space is not None:
            from backend.evolution.search_space import constrain_classification_schema

            return constrain_classification_schema(schema, self.search_space)
        bounded = deepcopy(schema)
        model = bounded["properties"]["model"]
        if "oneOf" in model:
            choices = [
                branch for branch in model["oneOf"]
                if branch.get("properties", {}).get("name", {}).get("const")
                == "logistic_regression"
            ]
            if len(choices) != 1:
                raise ValueError("Expected one logistic regression schema branch.")
            model = deepcopy(choices[0])
            bounded["properties"]["model"] = model
        parameters = model["properties"]["hyperparameters"]["properties"]
        parameters["C"]["enum"] = list(self.strengths)
        parameters["max_iter"]["const"] = (
            self.reference["model"]["hyperparameters"]["max_iter"]
        )
        return bounded

    def generate(self, prompt, *, schema=None, timeout_seconds=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A nonempty prompt is required.")
        if not isinstance(schema, dict):
            raise ValueError("A pipeline response schema is required.")
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not isfinite(timeout_seconds) or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite.")

        prompt_hash = memory_record_hash(prompt)
        if self.model_calls >= self.max_calls:
            self.calls.append({
                "provider_response_metadata": None,
                "model_called": False,
                "status": "call_budget_exhausted",
                "prompt_sha256": prompt_hash,
                "response_sha256": None,
                "duration_seconds": 0.0,
            })
            raise LLMCallBudgetExceeded("Benchmark model-call budget exhausted.")

        bounded_schema = self._schema(schema)
        Draft202012Validator.check_schema(bounded_schema)
        validator = Draft202012Validator(bounded_schema)
        if not any(
            validator.is_valid(candidate)
            for candidate in self.allowed_candidates
        ):
            self.calls.append({
                "provider_response_metadata": None,
                "model_called": False,
                "status": "search_space_exhausted",
                "prompt_sha256": prompt_hash,
                "response_sha256": None,
                "duration_seconds": 0.0,
            })
            raise LLMSearchSpaceExhausted(
                "No allowed unseen benchmark configuration remains."
            )
        timeout = min(
            self.max_call_seconds,
            timeout_seconds if timeout_seconds is not None
            else self.max_call_seconds,
        )
        if self.search_space is None:
            constrained_prompt = (
                prompt
                + "\nBenchmark controls: keep logistic regression, all imputation "
                + "and categorical settings, and max_iter="
                + str(self.reference["model"]["hyperparameters"]["max_iter"])
                + ". Change only numeric scaling, C, or class_weight. "
                + "Allowed C values: " + json.dumps(self.strengths)
                + ". Return only a complete JSON pipeline."
            )
        if self.search_space is not None:
            constrained_prompt = (
                prompt
                + "\nBenchmark controls: choose " + " or ".join(self.search_space["family_counts"]) + ". "
                + "Keep imputation, categorical settings, logistic max_iter, "
                + "and forest random_state fixed. Allowed grid constraints: "
                + json.dumps(bounded_schema["allOf"][-1], sort_keys=True)
                + ". Return only a complete JSON pipeline."
            )
        started = perf_counter()
        self.model_calls += 1
        response_hash = None
        rejection_reason = "provider_error"
        equal_grid_candidate_different_hash = None
        response_normalized = False
        request_schema_diagnostics = None
        submitted_prompt_hash = memory_record_hash(constrained_prompt)
        try:
            response = self.client.generate(
                constrained_prompt, schema=bounded_schema,
                timeout_seconds=timeout,
            )
            rejection_reason = "non_string_response"
            if not isinstance(response, str):
                raise ValueError("The model response must be a JSON string.")
            response_hash = memory_record_hash(response)
            rejection_reason = "invalid_json"
            candidate = json.loads(response)

            rejection_reason = "invalid_pipeline"
            if validate_pipeline(candidate):
                raise ValueError("The proposal is outside the benchmark grid.")

            rejection_reason = "grid_identity_error"
            candidate_hash = memory_record_hash(candidate)
            canonical = candidate
            if candidate_hash not in self.allowed_hashes:
                from backend.evolution.search_space import canonical_grid_candidate

                rejection_reason = "outside_grid"
                equal_grid_candidate_different_hash = any(
                    candidate == allowed
                    for allowed in self.allowed_candidates
                )
                canonical = canonical_grid_candidate(
                    candidate, self.allowed_candidates
                )
                response_normalized = True

            rejection_reason = "request_schema_violation"
            if (
                not validator.is_valid(candidate)
                or not validator.is_valid(canonical)
            ):
                request_schema_diagnostics = _request_schema_diagnostics(
                    validator, candidate, canonical
                )
                raise ValueError("The proposal is outside the benchmark grid.")

            accepted_pipeline_hash = memory_record_hash(canonical)
            returned_response = (
                json.dumps(canonical, sort_keys=True, allow_nan=False)
                if response_normalized else response
            )
        except Exception as exc:
            self.calls.append({
                "provider_response_metadata": self._provider_response_metadata(),
                "model_called": True,
                "status": "failed_or_rejected",
                "error_type": type(exc).__name__,
                "rejection_reason": rejection_reason,
                **(
                    {} if request_schema_diagnostics is None else {
                        "request_schema_diagnostics": request_schema_diagnostics
                    }
                ),
                "equal_grid_candidate_different_hash": (
                    equal_grid_candidate_different_hash
                ),
                "submitted_prompt_sha256": submitted_prompt_hash,
                "prompt_sha256": prompt_hash,
                "response_sha256": response_hash,
                "duration_seconds": perf_counter() - started,
                "timeout_seconds": timeout,
            })
            raise

        self.calls.append({
            "provider_response_metadata": self._provider_response_metadata(),
            "model_called": True,
            "status": "valid_grid_proposal",
            "response_normalized": response_normalized,
            "accepted_pipeline_sha256": accepted_pipeline_hash,
            "returned_response_sha256": memory_record_hash(returned_response),
            "submitted_prompt_sha256": submitted_prompt_hash,
            "prompt_sha256": prompt_hash,
            "response_sha256": response_hash,
            "duration_seconds": perf_counter() - started,
            "timeout_seconds": timeout,
        })
        return returned_response


    def _provider_response_metadata(self):
        metadata = getattr(self.client, "last_response_metadata", None)
        if not isinstance(metadata, dict):
            return None
        copied = deepcopy(metadata)
        json.dumps(copied, allow_nan=False)
        return copied
