# =========================
# MLOps Makefile - Titanic Pipeline
# =========================

PYTHON := python
VENV := venv
REQ := requirements.txt

.PHONY: help setup download-data preprocess features train predict evaluate all clean

help:
	@echo "Available commands:"
	@echo "  make setup           -> Install dependencies"
	@echo "  make download-data   -> Download dataset"
	@echo "  make preprocess      -> Clean and prepare dataset"
	@echo "  make features        -> Feature engineering"
	@echo "  make train           -> Train model"
	@echo "  make predict         -> Generate predictions"
	@echo "  make evaluate        -> Compute evaluation metrics"
	@echo "  make all             -> Run full pipeline"
	@echo "  make clean           -> Remove generated files"

# -------------------------
# Environment setup
# -------------------------
setup:
	$(PYTHON) -m venv $(VENV)
	python -m pip install --upgrade pip
	python -m pip install -r $(REQ)

# -------------------------
# Download raw dataset
# -------------------------
download-data:
	python src/download_data.py

# -------------------------
# Data preprocessing
# -------------------------
preprocess:
	python src/preprocess.py

# -------------------------
# Feature engineering
# -------------------------
features:
	python src/features.py

# -------------------------
# Train ML model
# -------------------------
train:
	python src/train.py

# -------------------------
# Prediction
# -------------------------
predict:
	python src/predict.py

# -------------------------
# Evaluation
# -------------------------
evaluate:
	python src/evaluate.py

# -------------------------
# Run entire pipeline
# -------------------------
all: download-data preprocess features train predict evaluate

# -------------------------
# Cleanup
# -------------------------
clean:
	@echo Cleaning generated artifacts...
	@if exist venv rmdir /S /Q venv
	@if exist data\processed rmdir /S /Q data\processed
	@if exist data\raw\*.csv del /Q data\raw\*.csv
	@if exist features\*.csv del /Q features\*.csv
	@if exist models\*.pkl del /Q models\*.pkl
	@if exist results\*.csv del /Q results\*.csv
	@if exist results\*.txt del /Q results\*.txt
	@if exist logs rmdir /S /Q logs
	@echo Cleanup complete