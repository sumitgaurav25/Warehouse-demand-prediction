"""
Demand prediction using an AI model (neural network).
Uses a Multi-Layer Perceptron (MLP) with scaling; exposes same train/evaluate/predict API.
"""
import numpy as np
import pickle
from pathlib import Path
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "demand_model.pkl"


class DemandPredictor:
    """Wrapper: scales input then runs neural network; clips predictions to non-negative."""

    def __init__(self, scaler: StandardScaler, model: MLPRegressor):
        self.scaler = scaler
        self.model = model

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(np.asarray(X))
        pred = self.model.predict(X_scaled)
        return np.maximum(pred, 0)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return r2_score(y, self.predict(X))


def build_model(**kwargs) -> MLPRegressor:
    """Create neural network (MLP) for demand prediction."""
    defaults = {
        "hidden_layer_sizes": (128, 64, 32),
        "activation": "relu",
        "solver": "adam",
        "alpha": 1e-4,
        "batch_size": 256,
        "learning_rate": "adaptive",
        "max_iter": 500,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "random_state": 42,
    }
    defaults.update(kwargs)
    return MLPRegressor(**defaults)


def train_model(X_train: np.ndarray, y_train: np.ndarray, **model_kwargs) -> DemandPredictor:
    """Train the AI (neural network) model with feature scaling."""
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = build_model(**model_kwargs)
    model.fit(X_scaled, y_train)
    return DemandPredictor(scaler=scaler, model=model)


def evaluate_model(model: DemandPredictor, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute MAE, RMSE, R² on test set."""
    y_pred = model.predict(X_test)
    return {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
    }


def save_model(model: DemandPredictor, path: Path = MODEL_PATH) -> None:
    """Persist model (scaler + neural net) to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: Path = MODEL_PATH) -> DemandPredictor:
    """Load model from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_requirement(model: DemandPredictor, X: np.ndarray) -> np.ndarray:
    """Predict quantity required (demand) for given feature matrix."""
    return model.predict(X)
