## Performance of ML Models on Adult Income Census Data

The following baseline metrics were measured on the evaluation set.

| Model               | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: | -----: |
| Logistic Regression |     0.85 |      0.73 |   0.60 |     0.66 |  0.9055 | 0.7630 |
| Linear SVM          |     0.85 |      0.74 |   0.58 |     0.65 |  0.9012 | 0.7580 |
| RBF SVM             |     0.85 |      0.74 |   0.58 |     0.65 |  0.8937 | 0.7550 |
| Decision Tree       |     0.86 |      0.79 |   0.54 |     0.64 |  0.9008 | 0.7596 |
| Random Forest       |     0.84 |      0.78 |   0.45 |     0.57 |  0.9013 | 0.7568 |
| XGBoost             |     0.88 |      0.78 |   0.66 |     0.71 |  0.9281 | 0.8272 |
| XGBoost Optimized   |     0.87 |      0.78 |   0.66 |     0.71 |  0.9284 | 0.8279 |
