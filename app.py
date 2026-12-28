
import streamlit as st
import pandas as pd
import joblib
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Uber Data Analytics Dashboard",
    page_icon="🚕",
    layout="wide"
)


# -------------------------------------------------
# TITLE
# -------------------------------------------------

st.title("🚕 Uber Data Analytics Dashboard")

st.write(
    "Analyze Uber bookings and predict ride cancellations."
)


# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------

@st.cache_data
def load_data():

    return pd.read_csv("data/cleaned_data.csv")


df = load_data()


# Convert date column if available
if "date" in df.columns:

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )


# -------------------------------------------------
# SIDEBAR FILTERS
# -------------------------------------------------

st.sidebar.title("Dashboard Filters")

filtered_df = df.copy()


if "vehicle_type" in df.columns:

    vehicle_options = sorted(
        df["vehicle_type"].dropna().astype(str).unique()
    )

    selected_vehicle = st.sidebar.multiselect(
        "Select Vehicle Type",
        vehicle_options,
        default=vehicle_options
    )

    filtered_df = filtered_df[
        filtered_df["vehicle_type"].astype(str).isin(
            selected_vehicle
        )
    ]


if "booking_status" in df.columns:

    status_options = sorted(
        df["booking_status"].dropna().astype(str).unique()
    )

    selected_status = st.sidebar.multiselect(
        "Select Booking Status",
        status_options,
        default=status_options
    )

    filtered_df = filtered_df[
        filtered_df["booking_status"].astype(str).isin(
            selected_status
        )
    ]


# -------------------------------------------------
# KPI CALCULATIONS
# -------------------------------------------------

total_bookings = len(filtered_df)

status = filtered_df["booking_status"].astype(str).str.lower()

completed = (status == "completed").sum()

cancelled = (
    status.str.contains("cancel", na=False)
    | (status == "no driver found")
).sum()


cancellation_rate = (

    cancelled / total_bookings * 100

    if total_bookings > 0 else 0

)


# -------------------------------------------------
# KPI DISPLAY
# -------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Bookings",
    total_bookings
)

c2.metric(
    "Completed Bookings",
    int(completed)
)

c3.metric(
    "Cancelled Bookings",
    int(cancelled)
)

c4.metric(
    "Cancellation Rate",
    f"{cancellation_rate:.2f}%"
)


st.divider()


# -------------------------------------------------
# DASHBOARD TABS
# -------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "Overview",

    "Cancellation Analysis",

    "Vehicle & Revenue",

    "Location Analysis",

    "Prediction"

])


# -------------------------------------------------
# TAB 1 - OVERVIEW
# -------------------------------------------------

with tab1:

    st.subheader("Booking Status Distribution")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.countplot(
        data=filtered_df,
        x="booking_status",
        ax=ax
    )

    plt.xticks(rotation=30)

    st.pyplot(fig)

    plt.close(fig)


    st.subheader("Daily Booking Trend")

    if "date" in filtered_df.columns:

        daily = (
            filtered_df
            .dropna(subset=["date"])
            .groupby("date")
            .size()
        )

        st.line_chart(daily)

    else:

        st.warning("Date column not found.")


# -------------------------------------------------
# TAB 2 - CANCELLATION ANALYSIS
# -------------------------------------------------

with tab2:

    st.subheader("Cancellation by Vehicle Type")

    if "vehicle_type" in filtered_df.columns:

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.countplot(
            data=filtered_df,
            x="vehicle_type",
            hue="booking_status",
            ax=ax
        )

        plt.xticks(rotation=30)

        st.pyplot(fig)

        plt.close(fig)


    st.subheader("Cancellation Rate by Hour")

    if "hour" in filtered_df.columns:

        temp = filtered_df.copy()

        temp["cancelled"] = (

            temp["booking_status"]
            .astype(str)
            .str.lower()
            .str.contains(
                "cancel|no driver found",
                regex=True
            )
            .astype(int)

        )

        hourly_rate = (

            temp.groupby("hour")["cancelled"].mean() * 100

        )

        st.bar_chart(hourly_rate)


    st.subheader("Cancellation Reasons")

    reason_cols = [

        "reason_customer",
        "reason_driver",

        "reason_for_cancelling_by_customer",
        "driver_cancellation_reason"

    ]

    for col in reason_cols:

        if col in filtered_df.columns:

            st.write(
                col.replace("_", " ").title()
            )

            st.bar_chart(
                filtered_df[col]
                .dropna()
                .value_counts()
            )


# -------------------------------------------------
# TAB 3 - VEHICLE AND REVENUE
# -------------------------------------------------

with tab3:

    st.subheader("Vehicle Type Distribution")

    if "vehicle_type" in filtered_df.columns:

        st.bar_chart(
            filtered_df["vehicle_type"].value_counts()
        )


    st.subheader("Payment Method Distribution")

    if "payment_method" in filtered_df.columns:

        st.bar_chart(
            filtered_df["payment_method"].value_counts()
        )


    if "booking_value" in filtered_df.columns:

        value = pd.to_numeric(
            filtered_df["booking_value"],
            errors="coerce"
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Booking Value",
            f"₹{value.sum():,.2f}"
        )

        c2.metric(
            "Average Booking Value",
            f"₹{value.mean():,.2f}"
        )


# -------------------------------------------------
# TAB 4 - LOCATION ANALYSIS
# -------------------------------------------------

with tab4:

    st.subheader("Top 10 Pickup Locations")

    if "pickup_location" in filtered_df.columns:

        st.bar_chart(
            filtered_df["pickup_location"]
            .value_counts()
            .head(10)
        )


    st.subheader("Top 10 Drop Locations")

    if "drop_location" in filtered_df.columns:

        st.bar_chart(
            filtered_df["drop_location"]
            .value_counts()
            .head(10)
        )


# -------------------------------------------------
# TAB 5 - PREDICTION
# -------------------------------------------------

with tab5:

    st.subheader("Uber Booking Cancellation Prediction")

    model_path = Path("models/best_model.pkl")


    if not model_path.exists():

        st.warning(
            "Please train the ML models first using "
            "python -m src.train_model"
        )


    else:

        saved = joblib.load(model_path)

        model = saved["pipeline"]

        features = saved["feature_columns"]


        st.info(
            f"Selected Best Model: {saved['model_name']}"
        )


        # INPUT FORM

        with st.form("prediction_form"):

            vehicle = st.selectbox(

                "Vehicle Type",

                sorted(
                    df["vehicle_type"]
                    .dropna()
                    .astype(str)
                    .unique()
                )

            )


            pickup = st.selectbox(

                "Pickup Location",

                sorted(
                    df["pickup_location"]
                    .dropna()
                    .astype(str)
                    .unique()
                )

            )


            drop = st.selectbox(

                "Drop Location",

                sorted(
                    df["drop_location"]
                    .dropna()
                    .astype(str)
                    .unique()
                )

            )


            avg_vtat = st.number_input(

                "Average Vehicle Arrival Time (minutes)",

                min_value=0.0,

                value=8.0

            )


            date = st.date_input(
                "Booking Date"
            )


            time = st.time_input(
                "Booking Time"
            )


            submit = st.form_submit_button(
                "Predict Cancellation"
            )


        # PREDICTION

        if submit:

            input_data = {

                "vehicle_type": vehicle,

                "pickup_location": pickup,

                "drop_location": drop,

                "route": pickup + " -> " + drop,

                "avg_vtat": avg_vtat,

                "hour_sin": np.sin(2 * np.pi * time.hour / 24),

                "hour_cos": np.cos(2 * np.pi * time.hour / 24),

                "weekday_sin": np.sin(
                    2 * np.pi * date.weekday() / 7
                ),

                "weekday_cos": np.cos(
                    2 * np.pi * date.weekday() / 7
                ),

                "month_sin": np.sin(
                    2 * np.pi * date.month / 12
                ),

                "month_cos": np.cos(
                    2 * np.pi * date.month / 12
                ),

                "is_weekend": int(
                    date.weekday() >= 5
                )

            }


            input_df = pd.DataFrame([

                {
                    col: input_data.get(col, None)

                    for col in features
                }

            ])


            # MODEL PREDICTION

            prediction = model.predict(input_df)[0]


            # PREDICTION PROBABILITY

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_df
                )[0]

                classes = list(model.classes_)

                cancelled_index = classes.index(1)

                not_cancelled_index = classes.index(0)

                cancellation_probability = probabilities[
                    cancelled_index
                ]

                not_cancelled_probability = probabilities[
                    not_cancelled_index
                ]


                st.divider()

                st.subheader("Prediction Result")


                c1, c2 = st.columns(2)

                c1.metric(

                    "Cancellation Probability",

                    f"{cancellation_probability * 100:.2f}%"

                )

                c2.metric(

                    "Not Cancelled Probability",

                    f"{not_cancelled_probability * 100:.2f}%"

                )


            # DISPLAY FINAL RESULT

            if prediction == 1:

                st.error(
                    "🚨 Prediction: Booking may be CANCELLED"
                )

            elif prediction == 0:

                st.success(
                    "✅ Prediction: Booking may NOT BE CANCELLED"
                )

            else:

                st.warning(
                    f"Unexpected prediction value: {prediction}"
                )


            st.write(
                "Predicted Class:",
                prediction
            )


# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.divider()

st.caption(
    "Uber Data Analytics Dashboard | Machine Learning Project"
)
