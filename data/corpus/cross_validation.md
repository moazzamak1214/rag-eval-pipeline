# Cross-Validation and Data Splits

A model must be evaluated on data it did not see during training. The usual approach splits the data into a training set, a validation set and a test set. The training set fits the model parameters, the validation set is used to tune hyperparameters and choose between models, and the test set is used once at the end to estimate real-world performance.
K-fold cross-validation splits the data into k folds, trains on k minus 1 folds and validates on the remaining fold, repeating until every fold has been the validation fold. The k scores are averaged, which gives a more stable estimate than a single split, especially on small datasets.
Stratified k-fold keeps the class proportions the same in every fold, which matters for imbalanced classification. Group k-fold keeps all records from the same patient or user in one fold, so the model is never tested on a person it has already seen.
