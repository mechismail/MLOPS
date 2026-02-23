# Block-1 : Library Imports

# 1.1 Standard Library
import os

# 1.2 Third-Party Libraries
import mlflow
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import shutil #Python library used for high-level file and folder operations#

# # Suppress warnings for cleaner output
import warnings
import logging

# # Suppress sklearn & deprecation warnings
# warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Reduce MLflow logging noise
logging.getLogger("mlflow").setLevel(logging.ERROR)

# 1.3 sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# Block-2 : Data Preparation, Model Training, and MLflow Logging
# 2.1 Loading Dataset
def load_data():
    print("Loading dataset...")
    dataset = load_iris()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = dataset.target
    return X, y

# 2.2 Data splitting
def split_data(X,y,test_size: float = 0.2, val_size: float = 0.2, random_state: int = 42):
   
 # split-1: Train + Temp (Validation + Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,test_size = test_size + val_size, random_state = random_state, stratify=y)

    # Compute relative test size inside temp split
    relative_test_size = test_size / (test_size + val_size)

    # Split-2: Validation + Test
    X_val, X_test, y_val, y_test = train_test_split( X_temp, y_temp, test_size = relative_test_size, random_state = random_state, stratify = y_temp )

    print("Data successfully split into train, validation, and test sets.")
    return X_train, X_val, X_test, y_train, y_val, y_test

# 2.3 Training Function
def train_model(X_train, y_train, n_trees):
    model = RandomForestClassifier( n_estimators = n_trees, random_state=42 )
    model.fit(X_train, y_train)
    return model

# 2.4 Evaluation Function
def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    return acc, y_pred

#2.5  Mipeline Execution with MLflow Logging
def pipeline():
    mlflow.set_experiment("Iris_Production_Project")  # Set MLflow experiment
    mlflow.sklearn.autolog()  # Enable autolog

    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    best_model = None
    best_val_acc = 0
    best_n_trees = None

    tree_candidates = [10, 50, 100]

    for n_trees in tree_candidates:

        with mlflow.start_run(run_name=f"Run_Trees_{n_trees}"):

            model = train_model(X_train, y_train, n_trees)

            val_acc, val_pred = evaluate_model(model, X_val, y_val)
            mlflow.log_metric("validation_accuracy", val_acc)

            cm = confusion_matrix(y_val, val_pred)
            plt.figure()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
            plt.title(f"Validation Confusion Matrix (Trees={n_trees})")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            cm_path = f"val_confusion_matrix_{n_trees}.png"
            plt.savefig(cm_path)
            mlflow.log_artifact(cm_path)
            plt.close()

            print(f"Trees: {n_trees}, Validation Accuracy: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model = model
                best_n_trees = n_trees

    print(f"\nBest model based on validation: Trees={best_n_trees}, Accuracy={best_val_acc:.4f}")

    # Final Test Evaluation
    with mlflow.start_run(run_name="Final_Test_Evaluation"):

        test_acc, test_pred = evaluate_model(best_model, X_test, y_test)
        mlflow.log_metric("test_accuracy", test_acc)

        cm_test = confusion_matrix(y_test, test_pred)

        plt.figure()
        sns.heatmap(cm_test, annot=True, fmt="d", cmap="Greens")
        plt.title("Final Test Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.savefig("test_confusion_matrix.png")
        mlflow.log_artifact("test_confusion_matrix.png")
        plt.close()

        # os.makedirs("model", exist_ok=True)
        # mlflow.sklearn.log_model(best_model, "model")
        MODEL_DIR = "model"

        if os.path.exists(MODEL_DIR):
            shutil.rmtree(MODEL_DIR)
        mlflow.sklearn.log_model(best_model, "model")   # Visible in MLflow UI
        mlflow.sklearn.save_model(best_model, MODEL_DIR)  # For Docker serving
        print("Production model exported successfully.")

    print(f"Final Test Accuracy: {test_acc:.4f}")
    print("Best model saved for production.")


if __name__ == "__main__":
    pipeline()