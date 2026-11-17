# CSV classification models

The default five_family_classification_grid_v2 starts with logistic regression,
random forest, gradient boosting, RBF SVM, and k-nearest neighbors. Random,
mutation-only and LLM-guided CSV searches all use the same grid. References
come first. Allow at least five fit attempts to cover all five references;
allow a larger budget to score offspring. A failed fit is still an attempt.
Budgets count fits, not model families. A timeout or rejected dataset may stop
the search early. The default eight-fit cap remains unchanged.

For the standard reference there are 740 configurations: 20 logistic regression,
648 random forest, and 24 each for gradient boosting, SVM and k-NN. The grid is
not enumerated as 740 fits unless the budget and search strategy allow it.
The fit and validation scoring controls and reserved test boundary are unchanged.

The historical two-family grid remains available by passing
grid_name="logistic_regression_random_forest_grid_v1" to
run_csv_classification_search or --grid logistic_regression_random_forest_grid_v1
to scripts/demo_csv_search.py. The study code continues using the historical
grid; saved descriptions are verified against the grid name they record.
