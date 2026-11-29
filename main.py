
import os
import sys
import pickle
import warnings
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from log_code import setup_logging
from All_models import common

warnings.filterwarnings("ignore")
logger = setup_logging("main")


class CHURN_PREDICTION:

    def __init__(self):
        try:
            logger.info("Customer Churn Prediction Started")

            self.df = pd.read_csv("Churn.csv")

            # Remove customer ID because it is not a prediction feature
            self.df.drop(columns=["customerID"], inplace=True)

            # Convert TotalCharges into numeric values
            self.df["TotalCharges"] = pd.to_numeric(
                self.df["TotalCharges"], errors="coerce"
            )

            # Convert target into numeric values
            self.df["Churn"] = self.df["Churn"].map({
                "No": 0,
                "Yes": 1
            })

            self.X = self.df.drop(columns=["Churn"])
            self.y = self.df["Churn"]

            self.X_train, self.X_test, self.y_train, self.y_test = (
                train_test_split(
                    self.X,
                    self.y,
                    test_size=0.20,
                    random_state=42,
                    stratify=self.y
                )
            )

            logger.info(f"Training data size: {self.X_train.shape}")
            logger.info(f"Testing data size: {self.X_test.shape}")

        except Exception as e:
            logger.exception(f"Initialization error: {e}")
            raise

    def preprocessing(self):
        try:
            logger.info("Preprocessing Started")

            numeric_columns = self.X_train.select_dtypes(
                include=["int64", "float64"]
            ).columns.tolist()

            categorical_columns = self.X_train.select_dtypes(
                include=["object"]
            ).columns.tolist()

            numeric_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])

            categorical_pipeline = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first"
                ))
            ])

            self.preprocessor = ColumnTransformer(
                transformers=[
                    ("numeric", numeric_pipeline, numeric_columns),
                    ("categorical", categorical_pipeline, categorical_columns)
                ]
            )

            self.X_train_processed = self.preprocessor.fit_transform(
                self.X_train
            )

            self.X_test_processed = self.preprocessor.transform(
                self.X_test
            )

            logger.info(
                f"Processed training shape: {self.X_train_processed.shape}"
            )
            logger.info(
                f"Processed testing shape: {self.X_test_processed.shape}"
            )

            logger.info("Preprocessing Completed")

        except Exception as e:
            logger.exception(f"Preprocessing error: {e}")
            raise

    def data_balancing(self):
        try:
            logger.info("SMOTE Data Balancing Started")

            smote = SMOTE(random_state=42)

            self.X_train_balanced, self.y_train_balanced = (
                smote.fit_resample(
                    self.X_train_processed,
                    self.y_train
                )
            )

            logger.info(
                f"Balanced training shape: {self.X_train_balanced.shape}"
            )
            logger.info("SMOTE Data Balancing Completed")

        except Exception as e:
            logger.exception(f"Balancing error: {e}")
            raise

    def train_all_models(self):
        try:
            logger.info("Model Training Started")

            # Train and compare the models
            common(
                self.X_train_balanced,
                self.X_test_processed,
                self.y_train_balanced,
                self.y_test
            )

            # Load the best model saved by All_models.py
            model_path = "Churn_Prediction_Best_Model.pkl"

            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    "Best model file was not created. "
                    "Check the All_models.py training logs."
                )

            with open(model_path, "rb") as file:
                self.best_model = pickle.load(file)

            # Save the preprocessing object and model together
            artifact = {
                "preprocessor": self.preprocessor,
                "model": self.best_model,
                "input_columns": self.X.columns.tolist()
            }

            with open("churn_prediction_artifacts.pkl", "wb") as file:
                pickle.dump(artifact, file)

            logger.info("Best model and preprocessing saved successfully")
            logger.info("Model Training Completed")

        except Exception as e:
            logger.exception(f"Model training error: {e}")
            raise


if __name__ == "__main__":
    try:
        obj = CHURN_PREDICTION()
        obj.preprocessing()
        obj.data_balancing()
        obj.train_all_models()

        print("Customer Churn Model Training Completed Successfully")

    except Exception as e:
        print(f"Project Error: {e}")
