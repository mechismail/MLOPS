# Block-1 : Library Imports
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Block-2 : Initializing FastAPI App
app = FastAPI(title="Iris Model API")

# Block-3 : Loading Model (Production Safe)
model = mlflow.sklearn.load_model("model")

# Block-4 : Defining Input Schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionOutput(BaseModel):
    prediction: int
    class_name: str

# Block-5 : Health Endpoint
@app.get("/")
def health_check():
    return {"status": "API is running"}

# Block-6 : Prediction Endpoint
@app.post("/v1/predict", response_model=PredictionOutput)
def predict(data: IrisInput):
    try:
        input_df = pd.DataFrame([
            {
            "sepal length (cm)": data.sepal_length,
            "sepal width (cm)": data.sepal_width,
            "petal length (cm)": data.petal_length,
            "petal width (cm)": data.petal_width }
            ])

        prediction = model.predict(input_df)
        class_names = ["Setosa", "Versicolor", "Virginica"]
        return {"prediction": int(prediction[0]),"class_name": class_names[int(prediction[0])]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))