
import pandas as pd
import numpy as np
import re

# Load dataset
df = pd.read_csv("data/ncr_ride_bookings.csv")

# Convert column names into lowercase with underscores
df.columns = [
    re.sub(r"_+", "_",
           re.sub(r"[^a-zA-Z0-9]+", "_", col.strip().lower())
    ).strip("_")
    for col in df.columns
]

# Understand the dataset
print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Values:", df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Convert date and time columns
df["date"] = pd.to_datetime(
    df["date"], errors="coerce", dayfirst=True
)

df["time"] = pd.to_datetime(
    df["time"].astype(str), errors="coerce"
)

# Extract date features
df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.dayofweek

# Extract time features
df["hour"] = df["time"].dt.hour

# Weekend identification
df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)

# Handle missing numeric values
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Handle missing categorical values
categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    df[col] = df[col].fillna("Unknown")

# Create weekend labels if needed for dashboard
df["day_type"] = np.where(
    df["is_weekend"] == 1, "Weekend", "Weekday"
)

# Save cleaned dataset
df.to_csv("data/cleaned_data.csv", index=False)

print("\nPreprocessing Completed!")
print("Final Dataset Shape:", df.shape)
