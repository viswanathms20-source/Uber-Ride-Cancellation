
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/cleaned_data.csv")

sns.set_style("whitegrid")

# 1. Booking Status Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="booking_status")
plt.title("Booking Status Distribution")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# 2. Cancellation by Vehicle Type
plt.figure(figsize=(10, 5))
sns.countplot(
    data=df,
    x="vehicle_type",
    hue="booking_status"
)
plt.title("Booking Status by Vehicle Type")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# 3. Cancellation by Hour
cancelled = df[
    df["booking_status"].str.lower().str.contains(
        "cancel|no driver found", na=False, regex=True
    )
]

plt.figure(figsize=(10, 5))
sns.countplot(data=cancelled, x="hour")
plt.title("Cancellation Distribution by Hour")
plt.tight_layout()
plt.show()

# 4. Cancellation by Weekday
plt.figure(figsize=(9, 5))
sns.countplot(data=cancelled, x="weekday")
plt.title("Cancellation Distribution by Weekday")
plt.tight_layout()
plt.show()

# 5. Driver Rating Analysis
if "driver_ratings" in df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(df["driver_ratings"], bins=10, kde=True)
    plt.title("Driver Rating Distribution")
    plt.tight_layout()
    plt.show()

# 6. Top Pickup Locations
plt.figure(figsize=(12, 6))
top_pickup = df["pickup_location"].value_counts().head(10)

sns.barplot(
    x=top_pickup.values,
    y=top_pickup.index
)
plt.title("Top 10 Pickup Locations")
plt.xlabel("Number of Bookings")
plt.tight_layout()
plt.show()

# 7. Daily Booking Trend
daily = df.groupby("date").size()

plt.figure(figsize=(12, 5))
daily.plot()
plt.title("Daily Uber Booking Trend")
plt.xlabel("Date")
plt.ylabel("Number of Bookings")
plt.tight_layout()
plt.show()

# 8. Correlation Heatmap
numeric = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()
