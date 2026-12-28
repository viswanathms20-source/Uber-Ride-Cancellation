
import pandas as pd
import joblib

from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.model_selection import RandomizedSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# Import prepared data
from src.feature_engineering import (
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor
)


# 1. Create models folder
Path("models").mkdir(exist_ok=True)


# 2. Define models
models = {

    "Logistic Regression": {

        "model": LogisticRegression(
            max_iter=500,
            random_state=42,
            class_weight="balanced"
        ),

        "params": {

            "classifier__C": [0.01, 0.1, 1, 10],

            "classifier__solver": ["liblinear"]

        }

    },


    "Random Forest": {

        "model": RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),

        "params": {

            "classifier__n_estimators": [100, 200],

            "classifier__max_depth": [8, 12, 16, 20],

            "classifier__min_samples_split": [5, 10, 15],

            "classifier__min_samples_leaf": [2, 5, 10],

            "classifier__max_features": ["sqrt"]

        }

    },

    "Extra Trees": {

        "model": ExtraTreesClassifier(
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        ),

        "params": {

            "classifier__n_estimators": [100, 200],

            "classifier__max_depth": [12, 20],

            "classifier__min_samples_split": [2, 5, 10],

            "classifier__min_samples_leaf": [1, 3, 5],

            "classifier__max_features": ["sqrt"]

        }

    },

    "XGBoost": {

        "model": XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        ),

        "params": {

            "classifier__n_estimators": [200, 300, 500],

            "classifier__max_depth": [3, 4, 5, 6],

            "classifier__learning_rate": [
                0.01, 0.03, 0.05, 0.1
            ],

            "classifier__subsample": [0.7, 0.8, 1.0],

            "classifier__colsample_bytree": [
                0.7, 0.8, 1.0
            ],

            "classifier__min_child_weight": [1, 3, 5],

            "classifier__reg_lambda": [1, 3, 5, 10]

        }

    }

}


# 3. Store results
results = []

trained_models = {}


# 4. Train and tune models
for name, config in models.items():

    print("\n====================================")

    print("TRAINING:", name)

    print("====================================")


    # Create pipeline
    pipeline = Pipeline([

        ("preprocessor", clone(preprocessor)),

        ("classifier", config["model"])

    ])


    # Hyperparameter tuning
    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=config["params"],

        n_iter=3,

        scoring="roc_auc",

        cv=2,

        random_state=42,

        n_jobs=1,

        verbose=1

    )


    # Fit using training data only
    search.fit(X_train, y_train)


    # Best model
    best_model = search.best_estimator_


    # Predictions
    train_pred = best_model.predict(X_train)

    test_pred = best_model.predict(X_test)


    # Prediction probabilities
    test_prob = best_model.predict_proba(X_test)[:, 1]


    # Training metrics
    train_accuracy = accuracy_score(
        y_train, train_pred
    )

    train_f1 = f1_score(
        y_train, train_pred, zero_division=0
    )


    # Testing metrics
    test_accuracy = accuracy_score(
        y_test, test_pred
    )

    precision = precision_score(
        y_test, test_pred, zero_division=0
    )

    recall = recall_score(
        y_test, test_pred, zero_division=0
    )

    test_f1 = f1_score(
        y_test, test_pred, zero_division=0
    )

    test_auc = roc_auc_score(
        y_test, test_prob
    )


    # Save results
    results.append({

        "Model": name,

        "CV ROC-AUC": search.best_score_,

        "Train Accuracy": train_accuracy,

        "Test Accuracy": test_accuracy,

        "Train F1": train_f1,

        "Test F1": test_f1,

        "Precision": precision,

        "Recall": recall,

        "Test ROC-AUC": test_auc,

        "F1 Gap": train_f1 - test_f1

    })


    trained_models[name] = best_model


    # Display results
    print("\nBest Parameters:")

    print(search.best_params_)


    print("\nCross Validation ROC-AUC:")

    print(search.best_score_)


    print("\nTraining Accuracy:", train_accuracy)

    print("Testing Accuracy:", test_accuracy)

    print("Precision:", precision)

    print("Recall:", recall)

    print("F1 Score:", test_f1)

    print("ROC-AUC:", test_auc)


    print("\nClassification Report:")

    print(classification_report(
        y_test,
        test_pred,
        zero_division=0
    ))


    print("\nConfusion Matrix:")

    print(confusion_matrix(
        y_test,
        test_pred
    ))


# 5. Majority-class baseline
dummy = DummyClassifier(
    strategy="most_frequent"
)

dummy.fit(X_train, y_train)

dummy_pred = dummy.predict(X_test)

baseline_accuracy = accuracy_score(
    y_test, dummy_pred
)

print("\n====================================")

print("MAJORITY CLASS BASELINE")

print("====================================")

print("Baseline Accuracy:", baseline_accuracy)


# 6. Compare models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV ROC-AUC",
    ascending=False
).reset_index(drop=True)


print("\n====================================")

print("MODEL COMPARISON")

print("====================================")

print(results_df.to_string(index=False))


# 7. Select model using cross-validation score
best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]


print("\nBEST MODEL:", best_model_name)


# 8. Save best model
joblib.dump({

    "pipeline": best_model,

    "model_name": best_model_name,

    "feature_columns": list(X_train.columns),

    "results": results_df.to_dict(
        orient="records"
    )

}, "models/best_model.pkl")


# 9. Save comparison results
results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)


print("\n====================================")

print("MODEL SAVED SUCCESSFULLY")

print("====================================")

print("Best model:", best_model_name)

print("Saved: models/best_model.pkl")

print("Saved: models/model_comparison.csv")
