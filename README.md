# Escalation Risk Cup

## Approach

I built a classification model to predict whether a customer support case will be escalated (`1`) or remain normal (`0`).

I tested Logistic Regression, KNN, SVM, Random Forest, and Gradient Boosting using 5-fold Stratified Cross-Validation.

## Final Model

The final model is **Gradient Boosting Classifier** because it achieved the best baseline performance.

After hyperparameter tuning with GridSearchCV, the best cross-validation Accuracy was **0.8730**.

The best hyperparameters were:

* `n_estimators=200`
* `learning_rate=0.1`
* `max_depth=2`
* `min_samples_leaf=5`

## Preprocessing and Features

`case_id` was excluded because it is only an identifier.

No additional feature engineering was applied.

StandardScaler was tested for Logistic Regression, KNN, and SVM. The final Gradient Boosting model does not require feature scaling.

## Final Training

After selecting the best hyperparameters, the final model was trained on all 2,000 training samples and saved as `model.joblib`.
