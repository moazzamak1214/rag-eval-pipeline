# Data Leakage

Data leakage occurs when information that would not be available at prediction time reaches the model during training. Leakage makes evaluation scores look far better than the model will perform in practice.
A frequent cause is duplicate records: if the same row appears in both the training and test sets, the model can memorise it and the test score is inflated. For example, a heart disease dataset with 1,025 rows but only 302 unique rows can produce perfect test accuracy from memorisation alone. Removing duplicates before splitting fixes this.
Other causes include fitting a scaler or imputer on the full dataset before splitting, using features that are recorded after the outcome, and splitting longitudinal data by visit rather than by patient. Patient-level splits keep every visit of one person on the same side of the split.
A useful rule of thumb is to be suspicious of any result that looks too good, such as 100 percent accuracy on a real-world medical task.
