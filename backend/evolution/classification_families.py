"""New CSV search families; the first value on each axis is its default."""

EXTRA_GRIDS = {
    "gradient_boosting": {
        "learning_rate": (0.1, 0.03, 0.3), "max_depth": (3, 1),
        "n_estimators": (100, 50),
    },
    "svm": {
        "C": (1.0, 0.1, 10.0), "gamma": ("scale", "auto"),
        "class_weight": (None, "balanced"),
    },
    "knn": {
        "n_neighbors": (3, 7, 15), "weights": ("uniform", "distance"),
        "p": (2, 1),
    },
}
