
import os
import pickle
import warnings
import pandas as pd

from flask import Flask, render_template, request

warnings.filterwarnings("ignore")

app = Flask(__name__)

ARTIFACT_PATH = "churn_prediction_artifacts.pkl"

# Load the trained model and preprocessing pipeline
if not os.path.exists(ARTIFACT_PATH):
    raise FileNotFoundError(
        "Model artifacts not found. Run python main.py first."
    )

with open(ARTIFACT_PATH, "rb") as file:
    artifacts = pickle.load(file)

preprocessor = artifacts["preprocessor"]
model = artifacts["model"]
input_columns = artifacts["input_columns"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Collect customer details from HTML form
        customer_data = {
            "gender": request.form.get("gender"),
            "SeniorCitizen": int(request.form.get("SeniorCitizen")),
            "Partner": request.form.get("Partner"),
            "Dependents": request.form.get("Dependents"),
            "tenure": float(request.form.get("tenure")),
            "PhoneService": request.form.get("PhoneService"),
            "MultipleLines": request.form.get("MultipleLines"),
            "InternetService": request.form.get("InternetService"),
            "OnlineSecurity": request.form.get("OnlineSecurity"),
            "OnlineBackup": request.form.get("OnlineBackup"),
            "DeviceProtection": request.form.get("DeviceProtection"),
            "TechSupport": request.form.get("TechSupport"),
            "StreamingTV": request.form.get("StreamingTV"),
            "StreamingMovies": request.form.get("StreamingMovies"),
            "Contract": request.form.get("Contract"),
            "PaperlessBilling": request.form.get("PaperlessBilling"),
            "PaymentMethod": request.form.get("PaymentMethod"),
            "MonthlyCharges": float(request.form.get("MonthlyCharges")),
            "TotalCharges": float(request.form.get("TotalCharges"))
        }

        # Arrange input columns in training order
        input_df = pd.DataFrame(
            [customer_data],
            columns=input_columns
        )

        # Apply the same preprocessing used during training
        processed_data = preprocessor.transform(input_df)

        # Make prediction
        prediction = model.predict(processed_data)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(processed_data)[0][1]
            churn_probability = round(probability * 100, 2)
        else:
            churn_probability = None

        if prediction == 1:
            result = "Customer is likely to leave (Churn)"
        else:
            result = "Customer is likely to stay (No Churn)"

        return render_template(
            "index.html",
            prediction_text=result,
            churn_probability=churn_probability
        )

    except (ValueError, TypeError) as e:
        return render_template(
            "index.html",
            prediction_text=f"Please enter valid customer details: {e}"
        )

    except Exception as e:
        app.logger.exception("Prediction error")
        return render_template(
            "index.html",
            prediction_text=f"Prediction error: {e}"
        )


if __name__ == "__main__":
    app.run(debug=True)
