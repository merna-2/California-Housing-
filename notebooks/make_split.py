"""Create the team's fixed train/test split once from data/housing.csv."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TARGET = "median_house_value"
FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "ocean_proximity",
]

def main():
    raw_path = DATA_DIR / "housing.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            "data/housing.csv is not present. Download the exact California Housing Prices "
            "Kaggle dataset (Cam Nugent) and place housing.csv in data/ before running."
        )
    df = pd.read_csv(raw_path)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"housing.csv missing columns: {missing}")
    train, test = train_test_split(
        df[required], test_size=0.20, random_state=42
    )
    train.to_csv(DATA_DIR / "train.csv", index=False)
    test.to_csv(DATA_DIR / "test.csv", index=False)
    print(f"Created train.csv: {train.shape}; test.csv: {test.shape}")
    print("Keep these files fixed and share them with the whole team.")

if __name__ == "__main__":
    main()
