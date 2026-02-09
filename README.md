# Warehouse Demand Prediction

Predict **requirement (demand)** for goods in a supermarket warehouse using an AI model. The dataset includes **fast-moving** and **slow-moving** products with date-based demand.

## Overview

- **Dataset**: Synthetic warehouse data with two product types (fast-moving and slow-moving), daily dates, and quantity demanded. Generated with seasonality, day-of-week effects, and promotion noise.
- **Data manipulation**: Missing value handling, deduplication, outlier clipping, lag/rolling features, categorical encoding, and time-based train/test split.
- **Model**: XGBoost regressor to predict `quantity_demanded` (requirement) per product per day.

## Setup

```bash
cd warehouse_demand_prediction
uv sync   # or: pip install -e .
```

## Run full pipeline

Generate data, preprocess, train, and evaluate:

```bash
uv run python main.py
```

Or step by step:

```bash
# 1. Generate dataset -> data/warehouse_demand_raw.csv
uv run python -m src.generate_dataset

# 2. Preprocess and split (used inside main.py)
# 3. Train and save model -> models/demand_model.pkl
```

## Project structure

```
warehouse_demand_prediction/
├── data/
│   └── warehouse_demand_raw.csv   # Generated dataset
├── models/
│   └── demand_model.pkl           # Trained model (after run)
├── src/
│   ├── generate_dataset.py        # Synthetic data generation
│   ├── data_manipulation.py       # Cleaning, features, split
│   └── model.py                   # Train, evaluate, save/load
├── main.py                        # End-to-end pipeline
├── pyproject.toml
└── README.md
```

## Dataset columns

| Column              | Description                          |
|---------------------|--------------------------------------|
| `date`              | Day (YYYY-MM-DD)                     |
| `product_id`        | Product code (F001–F010, S001–S010)  |
| `product_name`      | Product name                         |
| `movement_type`     | `fast_moving` or `slow_moving`       |
| `quantity_demanded` | Target: units required (demand)      |
| `day_of_week`, `month`, `year`, `is_weekend` | Time features        |

After preprocessing, lag and rolling features are added (`demand_lag_1`, `demand_lag_7`, `demand_rolling_mean_7`, `demand_rolling_std_7`, `movement_type_encoded`) for the model.

## Using the trained model

```python
from pathlib import Path
from src.model import load_model, predict_requirement
from src.data_manipulation import run_full_pipeline, get_feature_matrix

# Load model and data pipeline
model = load_model(Path("models/demand_model.pkl"))
result = run_full_pipeline(test_ratio=0.2)
X_test, _ = result["X_test"], result["y_test"]

# Predict requirement for test samples
predictions = predict_requirement(model, X_test)
```

## Dependencies

- pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn (see `pyproject.toml`).
