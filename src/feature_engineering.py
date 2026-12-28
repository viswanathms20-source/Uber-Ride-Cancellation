
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# 1. Load dataset
df = pd.read_csv("data/cleaned_data.csv")


# 2. Clean column names
df.columns = df.columns.str.strip()


# 3. Clean booking status
df["booking_status"] = (
    df["booking_status"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# 4. Create target variable
# 0 = Completed
# 1 = Cancelled

status_mapping = {
    "completed": 0,
    "cancelled by driver": 1,
    "cancelled by customer": 1,
    "no driver found": 1
}

df["target"] = df["booking_status"].map(status_mapping)


# Remove unknown booking statuses
df = df.dropna(subset=["target"])

df["target"] = df["target"].astype(int)


# 5. Extract date and time features
if "date" in df.columns:

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.weekday

    df["is_weekend"] = (
        df["weekday"].isin([5, 6]).astype(int)
    )


if "time" in df.columns:

    parsed_time = pd.to_datetime(
        df["time"].astype(str),
        errors="coerce"
    )

    extracted_hour = parsed_time.dt.hour

    if "hour" in df.columns:
        df["hour"] = df["hour"].fillna(extracted_hour)
    else:
        df["hour"] = extracted_hour


# Cyclical time features preserve the wraparound at 23:00, 31st day,
# and 12/1.
df["hour_sin"] = np.sin(2 * np.pi * df["hour"].fillna(0) / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"].fillna(0) / 24)
df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"].fillna(0) / 7)
df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"].fillna(0) / 7)
df["month_sin"] = np.sin(2 * np.pi * df["month"].fillna(1).clip(1, 12) / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"].fillna(1).clip(1, 12) / 12)


# Route-level interaction captures location combinations that are not
# represented by pickup or drop location alone.
df["route"] = (
    df["pickup_location"].astype(str)
    + " -> "
    + df["drop_location"].astype(str)
)


# 6. Select features available at booking time
features = [

    "vehicle_type",

    "pickup_location",

    "drop_location",

    "route",

    "avg_vtat",

    "hour_sin",

    "hour_cos",

    "weekday_sin",

    "weekday_cos",

    "month_sin",

    "month_cos",

    "is_weekend"

]


# Check required columns
missing_columns = [
    col for col in features
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# 7. Create X and y
X = df[features].copy()

y = df["target"].copy()


# Convert numeric features into numeric data
numeric_features = [

    "avg_vtat",

    "hour_sin",

    "hour_cos",

    "weekday_sin",

    "weekday_cos",

    "month_sin",

    "month_cos",

    "is_weekend"

]


for col in numeric_features:

    X[col] = pd.to_numeric(
        X[col],
        errors="coerce"
    )


# 8. Identify categorical features
categorical_features = [

    "vehicle_type",

    "pickup_location",

    "drop_location",

    "route"

]


# 9. Numerical preprocessing
numeric_transformer = Pipeline([

    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler())

])


# 10. Categorical preprocessing
categorical_transformer = Pipeline([

    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=10
    ))

])


# 11. Combine preprocessing
preprocessor = ColumnTransformer([

    ("numeric", numeric_transformer, numeric_features),

    ("categorical", categorical_transformer, categorical_features)

])


# 12. Split dataset
X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y

)


# 13. Display dataset information
print("\nTARGET DISTRIBUTION")

print(y.value_counts())


print("\nTRAINING DATA:", X_train.shape)

print("TESTING DATA:", X_test.shape)


print("\nFEATURE COLUMNS")

print(X.columns.tolist())


print("\nTARGET MAPPING")

print("0 = Completed")

print("1 = Cancelled")
