import pandas as pd

from backend.evolution.storage import LocalSearchStore
from backend.ml.prediction import predict_classification_pipeline
from backend.models.records import validate_model_link
from backend.models.storage import LocalModelStore


def predict_verified_classification(
    search_id: str,
    X_new: pd.DataFrame,
    *,
    link_store: LocalSearchStore,
    model_store: LocalModelStore,
    search_store: LocalSearchStore,
    final_store: LocalSearchStore,
) -> dict:
    """Predict using a linked artifact from trusted model storage."""
    link = link_store.load(search_id)
    validate_model_link(
        link,
        model_store=model_store,
        search_store=search_store,
        final_store=final_store,
    )
    model = model_store.load_trusted(
        link["model_id"],
        expected_manifest_sha256=link["model_manifest_sha256"],
    )
    result = predict_classification_pipeline(model, X_new)
    return {
        "search_id": link["search_id"],
        "model_id": link["model_id"],
        "pipeline_sha256": link["pipeline_sha256"],
        "result": result,
    }
