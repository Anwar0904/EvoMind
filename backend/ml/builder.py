from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.ml.validation import validate_pipeline


def build_pipeline(
    specification: dict,
    *,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    """Build an unfitted pipeline using explicitly selected feature columns."""
    errors = validate_pipeline(specification)
    if errors:
        raise ValueError(f"Invalid pipeline specification: {errors}")

    for columns in (numeric_columns, categorical_columns):
        if not isinstance(columns, list):
            raise ValueError("Feature columns must be provided as lists.")
        if any(not isinstance(name, str) or not name for name in columns):
            raise ValueError("Column names must be nonempty strings.")

    all_columns = numeric_columns + categorical_columns

    if not all_columns:
        raise ValueError("Select at least one feature column.")

    if len(all_columns) != len(set(all_columns)):
        raise ValueError("Feature columns must be unique across both groups.")

    preprocessing = specification["preprocessing"]
    transformers = []

    if numeric_columns:
        numeric_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy=preprocessing["numeric"]["imputer"],
                    keep_empty_features=False,
                ),
            )
        ]

        if preprocessing["numeric"]["scaler"] == "standard":
            numeric_steps.append(("scaler", StandardScaler()))

        transformers.append(
            ("numeric", Pipeline(numeric_steps), list(numeric_columns))
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy=preprocessing["categorical"]["imputer"],
                    keep_empty_features=False,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown=preprocessing["categorical"]["handle_unknown"],
                    sparse_output=True,
                ),
            ),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, list(categorical_columns))
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
        n_jobs=1,
    )

    parameters = specification["model"]["hyperparameters"]

    if specification["model"]["name"] == "logistic_regression":
        classifier = LogisticRegression(
            C=float(parameters["C"]),
            max_iter=int(parameters["max_iter"]),
            class_weight=parameters["class_weight"],
            solver="lbfgs",
        )
    elif specification["model"]["name"] == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=int(parameters["n_estimators"]),
            max_depth=(
                None if parameters["max_depth"] is None
                else int(parameters["max_depth"])
            ),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_features=parameters["max_features"],
            class_weight=parameters["class_weight"],
            random_state=int(parameters["random_state"]),
            n_jobs=1,
        )
    elif specification["model"]["name"] == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            random_state=42, learning_rate=parameters["learning_rate"],
            max_depth=int(parameters["max_depth"]), n_estimators=int(parameters["n_estimators"]),
        )
    elif specification["model"]["name"] == "svm":
        classifier = SVC(kernel="rbf", probability=True, random_state=42, **parameters)
    elif specification["model"]["name"] == "knn":
        classifier = KNeighborsClassifier(
            n_jobs=1, n_neighbors=int(parameters["n_neighbors"]),
            weights=parameters["weights"], p=int(parameters["p"]),
        )
    elif specification["model"]["name"] in ("decision_tree", "extra_trees"):
        controls = dict(
            max_depth=None if parameters["max_depth"] is None else int(parameters["max_depth"]),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            random_state=42,
        )
        if specification["model"]["name"] == "decision_tree":
            classifier = DecisionTreeClassifier(criterion=parameters["criterion"], **controls)
        else:
            classifier = ExtraTreesClassifier(n_estimators=int(parameters["n_estimators"]),
                                              n_jobs=1, **controls)
    elif specification["model"]["name"] == "bernoulli_nb":
        classifier = BernoulliNB(binarize=0.0, **parameters)
    else:
        raise ValueError("Unsupported model.")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])