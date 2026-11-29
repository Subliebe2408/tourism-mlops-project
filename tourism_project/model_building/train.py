# ==========================================
# Import Required Libraries
# ==========================================

import os
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from xgboost import XGBClassifier

import mlflow
import mlflow.sklearn


# ==========================================
# Load Train-Test Artifacts
# ==========================================

print("Loading train-test datasets...")

X_train = pd.read_csv("Xtrain.csv")
X_test = pd.read_csv("Xtest.csv")

y_train = pd.read_csv("ytrain.csv").values.ravel()
y_test = pd.read_csv("ytest.csv").values.ravel()

print("Datasets loaded successfully")
print(f"X_train Shape : {X_train.shape}")
print(f"X_test Shape  : {X_test.shape}")


# ==========================================
# Separate Numerical and Categorical Columns
# ==========================================

categorical_columns = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X_train.select_dtypes(
    exclude=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumerical Columns:")
print(numerical_columns)


# ==========================================
# Preprocessing Pipeline
# ==========================================

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

numerical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            categorical_transformer,
            categorical_columns
        ),
        (
            "numerical",
            numerical_transformer,
            numerical_columns
        )
    ]
)


# ==========================================
# XGBoost Model
# ==========================================

xgb_model = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", xgb_model)
    ]
)


# ==========================================
# Hyperparameter Tuning
# ==========================================

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.01, 0.1],
    "model__subsample": [0.8, 1.0]
}


# ==========================================
# MLflow Experiment Setup
# ==========================================

mlflow.set_experiment(
    "Tourism_Package_Prediction"
)


# ==========================================
# Training & Experiment Tracking
# ==========================================

with mlflow.start_run():

    print("\nStarting Grid Search...")

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1
    )

    grid_search.fit(
        X_train,
        y_train
    )

    best_model = grid_search.best_estimator_

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    predictions = best_model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions
    )

    recall = recall_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    mlflow.log_params(
        grid_search.best_params_
    )

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.log_metric(
        "precision",
        precision
    )

    mlflow.log_metric(
        "recall",
        recall
    )

    mlflow.log_metric(
        "f1_score",
        f1
    )

    """mlflow.sklearn.log_model(
        best_model,
        "tourism_model"
    )"""

    # ======================================
    # Save Best Model Artifact
    # ======================================

    os.makedirs(
        "tourism_project/deployment",
        exist_ok=True
    )

    print("\nSaving best model artifact...")

    joblib.dump(
        best_model,
        "tourism_project/deployment/tourism_model.pkl"
    )

    print("✅ Model saved successfully")

    # ======================================
    # Evaluation
    # ======================================

    print("\nModel Performance")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions
        )
    )
