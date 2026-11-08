"""Prepare local pilot metadata; never contact a provider or execute a search."""
from copy import deepcopy
import json
from pathlib import Path

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split

from backend.evaluation.candidate_pairs import build_candidate_pair_plan
from backend.memory.assessment_records import memory_record_hash
from backend.ml.fingerprints import fingerprint_classification_data
from scripts.benchmark_search_baselines import prepare_dataset

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/evaluations/candidate_selection_pilot_v1"
SEEDS = (211, 223, 227, 229, 233)
LOADERS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}
CONTROLS = dict(
    max_evaluations=16, max_generations=10,
    search_timeout_seconds=1800, timeout_seconds=30, max_calls=2,
    call_timeout_seconds=300, pool_limit=10, offspring_per_parent=2,
    crossover_per_pair=0, survivor_count=2, validation_fraction=0.2,
)
PROVIDER = {
    "name": "ollama",
    "model": "qwen2.5:3b",
    "settings": {
        "temperature": 0, "seed": 17,
        "num_predict": 512, "num_ctx": 8192,
    },
}


def build_pilot_manifest():
    reference = json.loads(
        (ROOT / "contracts/examples/pipeline.v1.json").read_text()
    )
    reference["model"]["hyperparameters"]["max_iter"] = 5000
    from backend.evolution.search_space import classification_search_space
    space = classification_search_space(reference, forest_random_state=42)

    datasets, cases = {}, []
    for name, loader in LOADERS.items():
        source = loader(as_frame=True)
        X, y, preparation = prepare_dataset(
            source.data, source.target, "unique_features"
        )
        development_X, reserved_X, development_y, reserved_y = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        if not development_X.index.intersection(reserved_X.index).empty:
            raise ValueError("Development and reserved rows overlap.")

        datasets[name] = {
            "source": fingerprint_classification_data(
                source.data, source.target
            ),
            "prepared": fingerprint_classification_data(X, y),
            "preparation": preparation,
            "development": fingerprint_classification_data(
                development_X, development_y
            ),
            "reserved": fingerprint_classification_data(
                reserved_X, reserved_y
            ),
        }

        for seed in SEEDS:
            order = (
                ("random_selector", "llm_guided")
                if len(cases) % 2 == 0
                else ("llm_guided", "random_selector")
            )
            plan = build_candidate_pair_plan(
                development_X, development_y, space,
                dataset_version_id=name + "-unique_features-pilot-v1",
                provider=deepcopy(PROVIDER),
                numeric_columns=list(X.columns),
                categorical_columns=[],
                selection_seed=seed,
                arm_order=order,
                random_seed=seed,
                **CONTROLS,
            )
            code = plan["context"]["code_provenance"]
            if (
                code.get("git_metadata_status") != "available"
                or code.get("working_tree_dirty") is not False
            ):
                raise ValueError(
                    "Metadata preparation requires a clean committed implementation."
                )
            cases.append({
                "case_id": f"{name}-seed-{seed}",
                "dataset": name,
                "seed": seed,
                "plan": plan,
            })

    manifest = {
        "schema_version": "candidate-selection-pilot/1.0",
        "status": "prepared_not_ready",
        "datasets": datasets,
        "cases": cases,
        "case_count": 15,
        "strategy_runs": 30,
        "maximum_fits": 480,
        "maximum_matrix_provider_calls": 30,
        "maximum_readiness_provider_calls": 1,
        "actual_fits": 0,
        "actual_provider_calls": 0,
        "provider_readiness": "not_checked",
        "reserved_test_evaluations": 0,
    }
    manifest["manifest_sha256"] = memory_record_hash(manifest)
    validate_pilot_manifest(manifest)
    return manifest


def validate_pilot_manifest(manifest):
    source = deepcopy(manifest)
    digest = source.pop("manifest_sha256")
    if (
        digest != memory_record_hash(source)
        or source["schema_version"] != "candidate-selection-pilot/1.0"
    ):
        raise ValueError("Pilot manifest version/hash mismatch.")
    if (
        source["status"] != "prepared_not_ready"
        or source["provider_readiness"] != "not_checked"
    ):
        raise ValueError("Preparation cannot claim provider readiness or execution.")
    if any(
        source[key] != 0
        for key in (
            "actual_fits", "actual_provider_calls",
            "reserved_test_evaluations",
        )
    ):
        raise ValueError("Preparation cannot claim executed fits, calls, or tests.")

    expected = [(name, seed) for name in LOADERS for seed in SEEDS]
    if len(source["cases"]) != 15 or set(source["datasets"]) != set(LOADERS):
        raise ValueError("Pilot matrix differs from the protocol.")
    if source["maximum_readiness_provider_calls"] != 1:
        raise ValueError("Readiness generation cap differs from the protocol.")

    fits, calls, identities = 0, 0, set()
    for index, (case, (name, seed)) in enumerate(zip(source["cases"], expected)):
        if (
            case["dataset"], case["seed"], case["case_id"]
        ) != (name, seed, f"{name}-seed-{seed}"):
            raise ValueError("Case order or identity differs from the protocol.")

        plan = deepcopy(case["plan"])
        if plan.pop("plan_sha256") != memory_record_hash(plan):
            raise ValueError("Case plan hash mismatch.")
        if plan["schema_version"] != "candidate-pair-plan/1.0":
            raise ValueError("Unsupported case plan format.")

        expected_options = {
            **CONTROLS,
            "random_seed": seed,
            "numeric_columns": plan["search_options"]["numeric_columns"],
            "categorical_columns": [],
        }
        if plan["search_options"] != expected_options:
            raise ValueError("Case controls differ from the pilot protocol.")

        context = plan["context"]
        order = (
            ["random_selector", "llm_guided"]
            if index % 2 == 0 else ["llm_guided", "random_selector"]
        )
        expected_protocol = {
            "id": "candidate-selection-paired-pilot/1.0",
            "metric": "validation_macro_f1",
            "data_role": "caller_supplied_development_only",
            "arm_order": order,
            "selection_seed": seed,
        }
        if (
            context["protocol"] != expected_protocol
            or context["provider"] != PROVIDER
        ):
            raise ValueError("Case selection/provider controls differ.")

        evidence = source["datasets"][name]
        expected_dataset = {
            "version_id": name + "-unique_features-pilot-v1",
            "content_sha256": evidence["development"]["sha256"],
            "partitions_sha256": memory_record_hash(plan["fingerprints"]),
        }
        if (
            plan["fingerprints"]["development"] != evidence["development"]
            or context["dataset"] != expected_dataset
        ):
            raise ValueError("Case dataset evidence differs.")

        code = context["code_provenance"]
        if (
            code.get("git_metadata_status") != "available"
            or code.get("working_tree_dirty") is not False
        ):
            raise ValueError("Manifest requires clean committed code provenance.")

        identities.add(memory_record_hash({
            "code": code,
            "environment": context["environment"],
            "space": plan["search_space"],
        }))
        if plan["maximum_fits"] != 32 or plan["maximum_provider_calls"] != 2:
            raise ValueError("Case caps differ from the protocol.")
        fits += plan["maximum_fits"]
        calls += plan["maximum_provider_calls"]

    if len(identities) != 1:
        raise ValueError("Cases must share code, runtime, and search space.")
    if (
        source["case_count"], source["strategy_runs"],
        source["maximum_fits"], source["maximum_matrix_provider_calls"],
    ) != (15, 30, fits, calls):
        raise ValueError("Matrix cap totals differ.")


def save_pilot_manifest(manifest, root=OUTPUT):
    source = deepcopy(manifest)
    validate_pilot_manifest(source)
    path = Path(root)
    path.mkdir(parents=True)
    with (path / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(source, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return path / "manifest.json"


def main():
    if OUTPUT.exists():
        raise SystemExit("STOP: Pilot directory already exists; nothing replaced.")
    manifest = build_pilot_manifest()
    path = save_pilot_manifest(manifest)
    print("Saved:", path)
    print("Prepared only: 15 paired cases, 30 strategy runs.")
    print("Planned ceilings: 480 fits, 30 matrix calls, 1 separate readiness call.")
    print("Actual fits: 0 | provider calls: 0 | reserved-test evaluations: 0")
    print("Provider readiness NOT checked; no live study started.")


if __name__ == "__main__":
    main()
