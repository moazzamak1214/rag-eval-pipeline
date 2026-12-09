# ROC Curves and AUC

A receiver operating characteristic (ROC) curve plots the true positive rate against the false positive rate as the decision threshold of a classifier varies from high to low.
The area under the ROC curve (ROC-AUC) summarises the curve in one number. It equals the probability that the classifier ranks a randomly chosen positive example above a randomly chosen negative example. An AUC of 0.5 means random ranking and an AUC of 1.0 means perfect separation.
Because AUC does not depend on a single threshold, it is useful for comparing models before a threshold is chosen. On heavily imbalanced data, the precision-recall curve is often more informative than the ROC curve.
