import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_PATH = DATA_DIR / "warehouse_demand_raw.csv"

# Date range: 2 years of daily data
START_DATE = datetime(2022, 1, 1)
END_DATE = datetime(2023, 12, 31)
N_DAYS = (END_DATE - START_DATE).days + 1
DATES = [START_DATE + timedelta(days=i) for i in range(N_DAYS)]

# Product definitions: (product_id, name, movement_type, base_demand_mean, base_demand_std)
FAST_MOVING = [
    ("F001", "Milk 1L", "fast_moving", 420, 80),
    ("F002", "Bread White", "fast_moving", 380, 70),
    ("F003", "Eggs Dozen", "fast_moving", 290, 55),
    ("F004", "Rice 5kg", "fast_moving", 180, 40),
    ("F005", "Cooking Oil 1L", "fast_moving", 220, 45),
    ("F006", "Sugar 1kg", "fast_moving", 195, 38),
    ("F007", "Toilet Paper 12pk", "fast_moving", 165, 35),
    ("F008", "Water Bottles 24pk", "fast_moving", 310, 60),
    ("F009", "Yogurt 6pk", "fast_moving", 245, 50),
    ("F010", "Cheese 200g", "fast_moving", 200, 42),
]

SLOW_MOVING = [
    ("S001", "Specialty Olive Oil", "slow_moving", 12, 8),
    ("S002", "Organic Honey 500g", "slow_moving", 18, 12),
    ("S003", "Gourmet Coffee 1kg", "slow_moving", 22, 15),
    ("S004", "Premium Tea Box", "slow_moving", 15, 10),
    ("S005", "Dietary Supplements", "slow_moving", 8, 6),
    ("S006", "Baby Formula Specialty", "slow_moving", 14, 9),
    ("S007", "Gluten-Free Flour", "slow_moving", 11, 7),
    ("S008", "Imported Pasta", "slow_moving", 20, 14),
    ("S009", "Organic Cereal", "slow_moving", 16, 11),
    ("S010", "Luxury Chocolate Box", "slow_moving", 9, 6),
]


def _seasonality(day: datetime) -> float:
    """Multiplier for seasonal demand (higher in Q4, summer peaks)."""
    month = day.month
    # Holiday / winter bump
    if month in (11, 12):
        return 1.25
    if month in (6, 7):
        return 1.15
    if month in (1, 2):
        return 1.05
    return 1.0


def _day_of_week_effect(day: datetime) -> float:
    """Weekend and Friday typically higher demand."""
    dow = day.weekday()  # 0=Mon, 6=Sun
    if dow == 6:  # Sunday
        return 1.2
    if dow == 5:  # Saturday
        return 1.25
    if dow == 4:  # Friday
        return 1.1
    return 1.0


def _promotion_noise(day: datetime, product_id: str) -> float:
    """Random promotion effect (some days products are on sale)."""
    # Deterministic from date + product for reproducibility
    key = hash((day.toordinal(), product_id)) % 100
    if key < 8:  # ~8% of days get a promotion
        return 1.0 + np.random.uniform(0.1, 0.35)
    return 1.0


def generate_demand_row(date: datetime, product_id: str, name: str, movement: str, mean: float, std: float) -> dict:
    """Generate a single row of demand for one product on one date."""
    base = max(0, np.random.normal(mean, std))
    season = _seasonality(date)
    dow = _day_of_week_effect(date)
    promo = _promotion_noise(date, product_id)
    demand = max(0, int(round(base * season * dow * promo)))
    return {
        "date": date.strftime("%Y-%m-%d"),
        "product_id": product_id,
        "product_name": name,
        "movement_type": movement,
        "quantity_demanded": demand,
        "day_of_week": date.weekday(),
        "month": date.month,
        "year": date.year,
        "is_weekend": 1 if date.weekday() >= 5 else 0,
    }


def generate_warehouse_dataset() -> pd.DataFrame:
    """Build full warehouse demand dataset."""
    rows = []
    products = FAST_MOVING + SLOW_MOVING
    for date in DATES:
        for (pid, name, mov, mean, std) in products:
            rows.append(generate_demand_row(date, pid, name, mov, mean, std))
    df = pd.DataFrame(rows)
    return df


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_warehouse_dataset()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df):,} rows -> {OUTPUT_PATH}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Products: {df['product_id'].nunique()} ({df['movement_type'].value_counts().to_dict()})")
    return df


if __name__ == "__main__":
    main()
