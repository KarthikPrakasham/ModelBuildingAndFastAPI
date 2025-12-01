from typing import Union
from fastapi import FastAPI
import joblib
from custom_method import ThresholdClassifier

from pydantic import BaseModel

app = FastAPI()

class ModelInfo(BaseModel):
    model_name: str
    model_type: str
    model_version: str
    model_features: list(str)
    model_author: str
    model_description: str
    modeL_accuracy: float
    model_precision: float
    model_recall: float
    model_f1_score: float
    

def load_model():
    global model
    model = joblib.load("model.joblib")
    return model

@app.on_event("startup")
def startup_event():
    load_model()
    print("Model loaded successfully.")


@app.get("/")
def read_root():
    """ A simple root endpoint that returns a greeting message
    """
    return {
        "message": "Welcome to the FastAPI application!",
        "version": "1.0.0",
        "author": "Your Name",
        "status": "Running",
        "endpoints": {
            "docs": "/docs",
            "redoc": "/redoc",
            "model_info": "/model_info",
            "predict": "/predict"
        }
    }

@app.get("/model_info")
def get_model_info() -> ModelInfo:
    """ Endpoint to get information about the loaded model
    """
    if model is None:
        return {"error": "Model not loaded."}
    else:
        return ModelInfo(
            model_name="Sepsis Prediction Model",
            model_type="Logistic Regression with Thresholding Classifier",
            model_version="1.0.0",
            model_features=['ID', 'PRG', 'PL', 'PR', 'SK', 'TS', 'M11', 'BD2', 'Age', 'Insurance',
       'Sepssis'],
            model_author="Your Name",
            model_description="Logistic Regression model wrapped in a Thresholding Classifier to predict sepsis.",
            modeL_accuracy="0.71",
            model_precision="0.58",
            model_recall="0.72",
            model_f1_score="0.65"
        )
    
class PredictRequest(BaseModel):
    """ Input data model for prediction endpoint"""
    ID: str
    PRG: int
    PL: int
    PR: int
    SK: int
    TS: int
    M11: float
    BD2: float
    Age: int
    Insurance: int
    

class PredictionInput(BaseModel):
    """" Input data model for prediction endpoint"""
    patient_id: str
    prediction_class: str
    prediction: int

    

@app.post("/predict")
def predict_sepsis(data: dict) -> Union[dict, str]:
    """ Endpoint to make predictions using the loaded model
    """
    if model is None:
        return {"error": "Model not loaded."}
    try:
        input_data = [data[feature] for feature in model.model_features]
        prediction = model.predict([input_data])
        probability = model.predict_proba([input_data])[0][1]
        return {
            "prediction": int(prediction[0]),
            "probability": float(probability)
        }
    except KeyError as e:
        return {"error": f"Missing feature in input data: {e}"}
    except Exception as e:
        return {"error": str(e)}
