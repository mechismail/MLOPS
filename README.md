# 🚀 Iris MLOps Project

End-to-end Machine Learning deployment project demonstrating experiment tracking, production model export, API serving, and Docker containerization.

## Project Overview

This project builds and deploys a production-ready Machine Learning API using:

- **Scikit-learn** – Model training
- **MLflow** – Experiment tracking
- **FastAPI** – Inference REST API
- **Docker** – Containerized deployment

The pipeline separates **training** and **serving** environments to ensure reproducibility and production readiness.

## Workflow Architecture

### Training Phase

Scikit-learn → MLflow Tracking → Model Selection → Production Model Export

### Serving Phase

Saved Model → FastAPI → Docker → Public API

## Project Structure

MLOPS/
│
├── train_pipeline.py
├── main.py
├── Dockerfile
├── training-requirements.txt
├── serving-requirements.txt
├── model/
├── PROJECT_OVERVIEW.md
└── README.md
