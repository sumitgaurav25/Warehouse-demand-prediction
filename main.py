"""
Warehouse demand prediction: generate data, run preprocessing, train model, and predict requirements.
"""
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.generate_dataset import main as generate_main
from src.data_manipulation import run_full_pipeline, get_feature_matrix, NUMERIC_FEATURES
from src.model import train_model, evaluate_model, save_model, load_model, predict_requirement


def run_pipeline(generate_data: bool = True, test_ratio: float = 0.2):
    """Generate dataset (if requested), preprocess, train, and evaluate."""
    data_path = PROJECT_ROOT / "data" / "warehouse_demand_raw.csv"

    if generate_data or not data_path.exists():
        print("Generating warehouse dataset...")
        generate_main()
    else:
        print(f"Using existing dataset: {data_path}")

    print("\nRunning data manipulation and train/test split...")
    result = run_full_pipeline(csv_path=data_path, test_ratio=test_ratio)
    X_train, y_train = result["X_train"], result["y_train"]
    X_test, y_test = result["X_test"], result["y_test"]
    feature_names = result["feature_names"]

    print(f"Train samples: {len(y_train):,}  Test samples: {len(y_test):,}")
    print(f"Features: {feature_names}")

    print("\nTraining demand prediction model...")
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    print("\nTest set metrics:")
    print(f"  MAE:  {metrics['mae']:.2f}")
    print(f"  RMSE: {metrics['rmse']:.2f}")
    print(f"  Score (R²): {model.score(X_test, y_test):.4f}")

    save_model(model)
    print("\nModel saved to models/demand_model.pkl")

    # Example: predict requirement for first 5 test samples
    preds = predict_requirement(model, X_test[:5])
    print("\nSample predictions (first 5 test rows):")
    for i, (actual, pred) in enumerate(zip(y_test[:5], preds)):
        print(f"  Actual: {actual:.0f}  Predicted: {pred:.0f}")

    return model, result, metrics


if __name__ == "__main__":
    run_pipeline(generate_data=True)
