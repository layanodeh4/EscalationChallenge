import joblib
import pandas as pd

from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


# Load the provided training data

df = pd.read_csv(r"C:\Users\TAGITOP\Downloads\AI_Challenge_Student_Pack\train.csv")


# case_id is intentionally excluded because it is an identifier.
FEATURES = [
    "customer_age",
    "account_age_months",
    "tickets_last_30_days",
    "avg_response_time_hours",
    "previous_escalations",
    "customer_value_jod",
    "complaint_length_words",
    "priority_level",
    "satisfaction_score",
    "days_since_last_contact",
    "products_owned",
    "resolution_attempts",
]


X = df[FEATURES]
y = df["escalated"]


# 1. Validation strategy

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 2. Try different models and preprocessing

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC())
    ]),

    "Random Forest": RandomForestClassifier(
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}


print("\nMODEL COMPARISON\n")


for name, model in models.items():

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1": "f1"
        }
    )

    print(f"\n{name}")
    print(f"Mean Accuracy: {scores['test_accuracy'].mean():.4f}")
    print(f"Mean F1:       {scores['test_f1'].mean():.4f}")


# 3. Hyperparameter tuning for the best baseline model

gb_model = GradientBoostingClassifier(
    random_state=42
)


gb_param_grid = {
    "n_estimators": [100, 200],
    "learning_rate": [0.03, 0.1],
    "max_depth": [1, 2],
    "min_samples_leaf": [1, 5]
}


gb_search = GridSearchCV(
    estimator=gb_model,
    param_grid=gb_param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1
)


gb_search.fit(X, y)


print("\nGRADIENT BOOSTING TUNING\n")

print("Best Accuracy:", gb_search.best_score_)
print("Best Parameters:", gb_search.best_params_)


# Evaluate the selected model using cross-validation

final_model = gb_search.best_estimator_


final_scores = cross_validate(
    final_model,
    X,
    y,
    cv=cv,
    scoring={
        "accuracy": "accuracy",
        "f1": "f1"
    }
)


print("\nSELECTED MODEL VALIDATION\n")

print(
    "Accuracy for each fold:",
    final_scores["test_accuracy"]
)

print(
    "Mean Accuracy:",
    final_scores["test_accuracy"].mean()
)

print(
    "F1 for each fold:",
    final_scores["test_f1"]
)

print(
    "Mean F1:",
    final_scores["test_f1"].mean()
)


# 4. Retrain the final model on ALL X and y

final_model.fit(X, y)


# Save the COMPLETE trained model

joblib.dump(final_model, "model.joblib")


print("\nFINAL MODEL\n")

print("Model trained successfully on all 2,000 rows.")
print("Model saved as model.joblib")