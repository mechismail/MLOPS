# 1️⃣ Problem Definition

The goal of this project is to:

- Train a machine learning model using the Iris dataset
- Track experiments using MLflow
- Export a production-ready model
- Serve predictions via a REST API
- Containerize the application using Docker
- Publish the image to Docker Hub

---

# 2️⃣ Training Pipeline

File: `train_pipeline.py`

### Steps:

1. Load Iris dataset using Scikit-learn
2. Split dataset into:
   - Train
   - Validation
   - Test
3. Train multiple RandomForest models with different hyperparameters
4. Track:
   - Parameters
   - Metrics
   - Confusion matrix artifacts
   - Model versions
     using MLflow
5. Select best model based on validation accuracy
6. Evaluate on test dataset
7. Export final production model to `model/` directory

---

# 3️⃣ Experiment Tracking (MLflow)

MLflow is used for:

- Logging model parameters
- Tracking validation/test accuracy
- Saving confusion matrices
- Comparing multiple training runs

This ensures reproducibility and experiment transparency.

---

# 4️⃣ Production Model Export

Instead of directly loading MLflow runs during serving:

- Best model is exported locally using:
  `mlflow.sklearn.save_model()`

This makes the serving layer independent from MLflow tracking.

Production folder structure:
model/
├── MLmodel
├── conda.yaml
├── model.pkl

# 5️⃣ API Serving Layer

File: `main.py`

FastAPI is used to:

- Load the exported model
- Validate request data using Pydantic
- Provide REST endpoint `/predict`
- Return:
  - Predicted class ID
  - Human-readable class name

## Swagger documentation available at:

# 5️⃣ API Serving Layer

File: `main.py`

FastAPI is used to:

- Load the exported model
- Validate request data using Pydantic
- Provide REST endpoint `/predict`
- Return:
  - Predicted class ID
  - Human-readable class name

Swagger documentation available at: http://localhost:8000/docs

---

# 6️⃣ Docker Containerization

Dockerfile:

- Uses lightweight Python base image
- Installs serving dependencies
- Copies:
  - main.py
  - model directory
- Exposes port 8000
- Runs uvicorn server

## Build command:

# 6️⃣ Docker Containerization

Dockerfile:

- Uses lightweight Python base image
- Installs serving dependencies
- Copies:
  - main.py
  - model directory
- Exposes port 8000
- Runs uvicorn server

Build command: docker build -t iris-api .

# 7️⃣ Docker Hub Deployment

Image is tagged and pushed:
https://hub.docker.com/u/mechismail

# 8️⃣ Reproducibility & Versioning

The project ensures:

- Version-pinned dependencies
- Separate training and serving requirements
- Clean `.gitignore`
- Clean `.dockerignore`
- Tagged Docker releases (1.0, latest)

# 9️⃣ Project Architecture Flow

Training Phase:
Scikit-learn → MLflow Tracking → Best Model Selection → Model Export

Serving Phase:
Saved Model → FastAPI → Docker Container → Public API
