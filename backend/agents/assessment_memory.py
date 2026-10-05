from copy import deepcopy

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset
from backend.memory.assessment_records import (
    build_assessment_record,
    load_assessment_record,
    save_assessment_record,
)
from backend.memory.retrieval import find_verified_assessments
from backend.memory.storage import LocalMemoryStore


def assess_with_memory(
    X: pd.DataFrame,
    y: pd.Series,
    store: LocalMemoryStore,
    *,
    dataset_version_id: str,
    evaluation_protocol_id: str,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    max_records: int = 1000,
) -> dict:
    """Reuse a verified assessment or persist a newly computed one."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError("Features and target must be a DataFrame and Series.")

    features = X.copy(deep=True)
    target = y.copy(deep=True)
    retrieval = find_verified_assessments(
        features,
        target,
        store,
        dataset_version_id=dataset_version_id,
        evaluation_protocol_id=evaluation_protocol_id,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
        limit=1,
        max_records=max_records,
    )

    if retrieval["records"]:
        record = retrieval["records"][0]
        memory_source = "reused"
    else:
        assessment = assess_classification_dataset(
            features,
            target,
            validation_fraction=validation_fraction,
            random_seed=random_seed,
        )
        record = build_assessment_record(
            assessment,
            features,
            target,
            dataset_version_id=dataset_version_id,
            evaluation_protocol_id=evaluation_protocol_id,
        )
        save_assessment_record(record, store)
        loaded = load_assessment_record(record["record_id"], store)
        if loaded != record:
            raise RuntimeError("Saved assessment did not read back correctly.")
        record = loaded
        memory_source = "created"

    retrieval_summary = {
        name: deepcopy(value)
        for name, value in retrieval.items()
        if name != "records"
    }
    return {
        "memory_source": memory_source,
        "assessment_record": deepcopy(record),
        "assessment": deepcopy(record["assessment"]),
        "retrieval": retrieval_summary,
    }
