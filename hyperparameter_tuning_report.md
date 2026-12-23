# Hyperparameter Tuning Report

## Introduction

In this task, I tuned three machine learning models to predict whether a student will Pass or Fail. The models used were Logistic Regression, Decision Tree and K-Nearest Neighbours (KNN).

## Dataset

The dataset contains 500 student records. The features used for prediction were:

- Study Hours
- Attendance Percentage
- Assignment Score
- Previous Exam Score

The target column was `Result`, with two classes: Pass and Fail. There were no missing values or duplicate rows. The data was divided into 80% training data and 20% testing data.

## Hyperparameter Tuning

GridSearchCV with 5-fold cross-validation was used to test different settings for each model.

The best settings were:

| Model | Best Parameters | Cross-Validation Accuracy |
|---|---|---:|
| Logistic Regression | C = 0.01 | 53.75% |
| Decision Tree | max_depth = 2, min_samples_leaf = 1 | 58.50% |
| KNN | n_neighbors = 1 | 55.75% |

## Test Results

After selecting the best settings, the models were evaluated using the test data.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 65.0% | 0.642 | 0.680 | 0.660 |
| Decision Tree | 60.0% | 0.566 | 0.860 | 0.683 |
| KNN | 60.0% | 0.586 | 0.680 | 0.630 |

## Confusion Matrix Results

Logistic Regression:

```text
[[31 19]
 [16 34]]
```

Decision Tree:

```text
[[17 33]
 [ 7 43]]
```

KNN:

```text
[[26 24]
 [16 34]]
```

## Conclusion

The Decision Tree gave the highest cross-validation accuracy at 58.5%. However, Logistic Regression achieved the highest test accuracy at 65%. It also gave a more balanced result between Pass and Fail predictions. Therefore, Logistic Regression is selected as the final model for this task.

The results are moderate, so the model could be improved later by using more student records, better feature design or additional student-related features.
