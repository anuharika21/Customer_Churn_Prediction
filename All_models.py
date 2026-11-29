
import os
import sys
import pickle
import warnings
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

from log_code import setup_logging

warnings.filterwarnings("ignore")
logger = setup_logging("All_models")


def common(X_train, X_test, y_train, y_test):

    try:
        logger.info("All Models Training Started")

        models = {
            "KNN": KNeighborsClassifier(n_neighbors=5),

            "Naive Bayes": GaussianNB(),

            "Logistic Regression": LogisticRegression(
                max_iter=2000,
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                criterion="entropy",
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

            "AdaBoost": AdaBoostClassifier(
                n_estimators=100,
                random_state=42
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                random_state=42
            ),

            "SVM": SVC(
                probability=True,
                random_state=42
            )
        }

        # Add XGBoost when it is installed
        try:
            from xgboost import XGBClassifier

            models["XGBoost"] = XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42,
                eval_metric="logloss"
            )

        except ImportError:
            logger.warning(
                "XGBoost is not installed. Skipping XGBoost."
            )

        results = []
        trained_models = {}

        best_model = None
        best_model_name = None
        best_auc = -1

        for name, model in models.items():

            try:
                logger.info(f"Training {name}")

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)
                probabilities = model.predict_proba(X_test)[:, 1]

                accuracy = accuracy_score(y_test, predictions)
                precision = precision_score(
                    y_test, predictions, zero_division=0
                )
                recall = recall_score(
                    y_test, predictions, zero_division=0
                )
                f1 = f1_score(
                    y_test, predictions, zero_division=0
                )
                auc = roc_auc_score(y_test, probabilities)

                results.append({
                    "Model": name,
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1 Score": f1,
                    "ROC AUC": auc
                })

                trained_models[name] = model

                logger.info(
                    f"{name} | Accuracy: {accuracy:.4f} | "
                    f"Precision: {precision:.4f} | "
                    f"Recall: {recall:.4f} | "
                    f"F1: {f1:.4f} | AUC: {auc:.4f}"
                )

                if auc > best_auc:
                    best_auc = auc
                    best_model = model
                    best_model_name = name

            except Exception as e:
                logger.exception(
                    f"Error training {name}: {e}"
                )

        if best_model is None:
            raise RuntimeError(
                "None of the models trained successfully."
            )

        # Display model comparison
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values(
            by="ROC AUC",
            ascending=False
        )

        logger.info("Model Comparison:\n%s", results_df.to_string(
            index=False
        ))

        print("\nMODEL COMPARISON")
        print(results_df.to_string(index=False))

        # Save the best model
        with open(
            "Churn_Prediction_Best_Model.pkl", "wb"
        ) as file:
            pickle.dump(best_model, file)

        logger.info(
            f"Best Model: {best_model_name}, AUC: {best_auc:.4f}"
        )

        print("\nBest Model:", best_model_name)
        print("Best ROC-AUC:", round(best_auc, 4))

        # Plot ROC curve for all successfully trained models
        plt.figure(figsize=(9, 6))

        for name, model in trained_models.items():

            probabilities = model.predict_proba(X_test)[:, 1]

            fpr, tpr, thresholds = roc_curve(
                y_test, probabilities
            )

            auc = roc_auc_score(y_test, probabilities)

            plt.plot(
                fpr,
                tpr,
                label=f"{name} (AUC = {auc:.3f})"
            )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random Guess"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - Customer Churn Prediction")
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig("ROC_Curve.png")
        plt.show()
        plt.close()

        # Best model evaluation
        best_predictions = best_model.predict(X_test)

        print("\nBEST MODEL EVALUATION")
        print(
            classification_report(
                y_test,
                best_predictions,
                zero_division=0
            )
        )

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, best_predictions))

        logger.info("All Models Training Completed")

        return best_model

    except Exception as e:
        logger.exception(f"Model training failed: {e}")
        raise
