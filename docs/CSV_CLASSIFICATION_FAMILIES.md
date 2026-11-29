# CSV classification models

The default eight_family_classification_grid_v3 includes logistic regression,
random forest, gradient boosting, RBF SVM, k-nearest neighbors, decision tree,
extra trees, and Bernoulli naive Bayes. The latter binarizes preprocessed values
at zero and supports sparse one-hot inputs. Trees use a fixed seed of 42.

Random, mutation-only and LLM-guided CSV searches share the same grid. With the
default eight-fit cap all eight reference pipelines can be measured. Set a
larger cap (for example 12) for additional candidates. Timeouts, failed fits
and data review can limit coverage. A fit budget does not guarantee improvement.

For the standard reference the grid contains 792 configurations: 20 logistic
regression, 648 random forest, 24 each for boosting, SVM, k-NN and decision
tree, 16 extra trees, and 12 Bernoulli naive Bayes.

To replay previous searches pass --grid five_family_classification_grid_v2 or
--grid logistic_regression_random_forest_grid_v1 to scripts/demo_csv_search.py,
or pass the same name as grid_name to run_csv_classification_search. Historical
study code keeps the original two-family grid.

## Select a validation metric

See [CSV metric selection](CSV_METRIC_SELECTION.md) for the `--metric` option,
recommended defaults, interactive setup, and saved-report compatibility.

## Guided workflow and saved models

[Guided CSV classification workflow](CSV_CLASSIFICATION_WORKFLOW.md) connects
setup, search, final evaluation and development-only model export. Predictions
include class labels and probability columns in the recorded class order.
