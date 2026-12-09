# Precision, Recall and F1

Accuracy is the share of predictions that are correct, but it can be misleading when classes are imbalanced. A model that always predicts the majority class can reach high accuracy while being useless.
Precision is the share of positive predictions that are actually positive: true positives divided by true positives plus false positives. Recall, also called sensitivity, is the share of actual positives the model finds: true positives divided by true positives plus false negatives.
The F1 score is the harmonic mean of precision and recall. It is high only when both are high. In medical screening, recall is often prioritised because missing a sick patient (a false negative) is usually more costly than a false alarm.
A confusion matrix tabulates true positives, false positives, true negatives and false negatives, and is the starting point for all of these metrics.
