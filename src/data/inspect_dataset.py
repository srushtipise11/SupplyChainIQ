import pandas as pd
from pathlib import Path

# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset location
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "DataCoSupplyChainDataset.csv"

# Load the dataset
print("Loading SupplyChainIQ dataset...")

df = pd.read_csv(
    DATA_PATH,
    encoding="latin1"
)

# Basic dataset information
print("\n========== DATASET OVERVIEW ==========")

print("\nNumber of rows and columns:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False).head(15))

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\n========== INSPECTION COMPLETE ==========")