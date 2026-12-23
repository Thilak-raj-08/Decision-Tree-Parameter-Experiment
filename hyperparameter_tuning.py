import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


data = pd.read_csv("model_comparison_students.csv")

print("Loaded dataset shape:", data.shape)

print("\nFirst five students:")
print(data.head())

print("\nMissing values:")
print(data.isna().sum())

print("\nDuplicate rows:", data.duplicated().sum())

features = [
    "Study_Hours",
    "Attendance_Percentage",
    "Assignment_Score",
    "Previous_Exam_Score"
]

X = data[features]
y = data["Result"].map({
    "Fail": 0,
    "Pass": 1
})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

tree_pipeline = Pipeline([
    ("model", DecisionTreeClassifier(random_state=42))
])

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier())
])

logistic_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

tree_parameters = {
    "model__max_depth": [2, 3, 5, 8, 10, None],
    "model__min_samples_leaf": [1, 3, 5, 10]
}

knn_parameters = {
    "model__n_neighbors": [1, 3, 5, 7, 9, 11, 15]
}

logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_parameters,
    cv=5,
    scoring="accuracy"
)

tree_search = GridSearchCV(
    tree_pipeline,
    tree_parameters,
    cv=5,
    scoring="accuracy"
)

knn_search = GridSearchCV(
    knn_pipeline,
    knn_parameters,
    cv=5,
    scoring="accuracy"
)

logistic_search.fit(X_train, y_train)
tree_search.fit(X_train, y_train)
knn_search.fit(X_train, y_train)

print("\nBest hyperparameters:")

print(
    "Logistic Regression:",
    logistic_search.best_params_
)

print(
    "Decision Tree:",
    tree_search.best_params_
)

print(
    "KNN:",
    knn_search.best_params_
)

print("\nBest cross-validation accuracy:")

print(
    "Logistic Regression:",
    round(logistic_search.best_score_ * 100, 2),
    "%"
)

print(
    "Decision Tree:",
    round(tree_search.best_score_ * 100, 2),
    "%"
)

print(
    "KNN:",
    round(knn_search.best_score_ * 100, 2),
    "%"
)

models = {
    "Logistic Regression": logistic_search,
    "Decision Tree": tree_search,
    "KNN": knn_search
}

results = []

for model_name, model in models.items():

    predictions = model.predict(X_test)

    results.append({
        "Model": model_name,
        "Accuracy (%)": round(
            accuracy_score(y_test, predictions) * 100,
            2
        ),
        "Precision": round(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        ),
        "Recall": round(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        ),
        "F1-score": round(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            3
        )
    })

    print(f"\n{model_name} confusion matrix:")
    print(confusion_matrix(y_test, predictions))

comparison_table = pd.DataFrame(results)

print("\nTuned model comparison:")
print(comparison_table.to_string(index=False))

comparison_table.to_csv(
    "hyperparameter_tuning_results.csv",
    index=False
)

print(
    "\nSaved to: hyperparameter_tuning_results.csv"
)