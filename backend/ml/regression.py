"""Versioned, bounded regression pipelines; no classification schema changes."""
from copy import deepcopy
from itertools import product

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

GRID_NAME = "seven_family_regression_grid_v1"
GRIDS = {
    "ridge": {"alpha": (1.0, 0.1, 10.0)},
    "random_forest_regressor": {"n_estimators": (100, 50), "max_depth": (None, 8)},
    "extra_trees_regressor": {"n_estimators": (100, 50), "max_depth": (None, 8)},
    "gradient_boosting_regressor": {"n_estimators": (100, 50), "learning_rate": (0.1, 0.03)},
    "svr": {"C": (1.0, 10.0), "epsilon": (0.1, 0.01)},
    "knn_regressor": {"n_neighbors": (3, 7), "weights": ("uniform", "distance")},
    "decision_tree_regressor": {"max_depth": (None, 4, 8), "min_samples_leaf": (1, 4)},
}


def candidates():
    references, rest = [], []
    for family, axes in GRIDS.items():
        members = [
            {"schema_version": "1.0", "task_type": "regression",
             "preprocessing": {"numeric_imputer": "median", "numeric_scaler": scaler,
                               "categorical_imputer": "most_frequent", "encoder": "one_hot"},
             "model": {"name": family, "hyperparameters": dict(zip(axes, values))}}
            for scaler, *values in product(("standard", "none"), *axes.values())
        ]
        references.append(members[0])
        rest.extend(members[1:])
    return deepcopy(references + rest)


def validate_regression_pipeline(spec):
    # Exact canonical JSON prevents extra keys, boolean/numeric coercion and out-of-grid values.
    import json
    try:
        encoded = json.dumps(spec, sort_keys=True, allow_nan=False)
        return any(encoded == json.dumps(c, sort_keys=True) for c in candidates())
    except (ValueError, TypeError):
        return False


def build_regression_pipeline(spec, numeric_columns, categorical_columns):
    if not validate_regression_pipeline(spec):
        raise ValueError("Invalid regression grid pipeline.")
    names = numeric_columns + categorical_columns
    if not names or len(names) != len(set(names)):
        raise ValueError("Select distinct feature columns.")
    transforms = []
    if numeric_columns:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if spec["preprocessing"]["numeric_scaler"] == "standard":
            steps.append(("scaler", StandardScaler()))
        transforms.append(("numeric", Pipeline(steps), numeric_columns))
    if categorical_columns:
        transforms.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]), categorical_columns))
    name, params = spec["model"]["name"], spec["model"]["hyperparameters"]
    if name == "ridge":
        model = Ridge(solver="lsqr", **params)
    elif name == "random_forest_regressor":
        model = RandomForestRegressor(random_state=42, n_jobs=1, **params)
    elif name == "extra_trees_regressor":
        model = ExtraTreesRegressor(random_state=42, n_jobs=1, **params)
    elif name == "gradient_boosting_regressor":
        model = GradientBoostingRegressor(random_state=42, **params)
    elif name == "svr":
        model = SVR(kernel="rbf", gamma="scale", **params)
    elif name == "knn_regressor":
        model = KNeighborsRegressor(n_jobs=1, **params)
    else:
        model = DecisionTreeRegressor(random_state=42, **params)
    return Pipeline([
        ("preprocessor", ColumnTransformer(transforms, sparse_threshold=1.0)),
        ("regressor", model),
    ])
