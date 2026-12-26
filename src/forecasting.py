import pandas as pd
import numpy as np
import joblib

model = joblib.load("demand_forecasting_model.joblib")

sales_df = pd.read_csv("data/raw/train.csv")

stores_df = pd.read_csv("data/raw/stores.csv")

holidays_df = pd.read_csv(
    "data/raw/holidays_events.csv"
)

sales_df["date"] = pd.to_datetime(sales_df["date"])

holidays_df["date"] = pd.to_datetime(
    holidays_df["date"]
)

def create_calendar_features(date):

    return {
        "year": date.year,
        "month": date.month,
        "day": date.day,
        "day_of_week": date.dayofweek,
        "day_of_year": date.dayofyear,
        "week_of_year": date.isocalendar().week,
        "quarter": date.quarter,
        "is_weekend": int(date.dayofweek >= 5)
    }

def create_holiday_features(date, store_nbr):

    store = stores_df[
        stores_df["store_nbr"] == store_nbr
    ].iloc[0]

    city = store["city"]
    state = store["state"]

    events = holidays_df[
        holidays_df["date"] == date
    ]

    national = events[
        events["locale"] == "National"
    ]

    regional = events[
        (events["locale"] == "Regional") &
        (events["locale_name"] == state)
    ]

    local = events[
        (events["locale"] == "Local") &
        (events["locale_name"] == city)
    ]

    is_national = int(not national.empty)
    is_regional = int(not regional.empty)
    is_local = int(not local.empty)

    return {
        "is_holiday": int(
            is_national or is_regional or is_local
        ),
        "is_national_holiday": is_national,
        "is_regional_holiday": is_regional,
        "is_local_holiday": is_local
    }

def create_historical_features(history):

    sales = history["sales"].tolist()

    features = {}

    features["lag_1"] = sales[-1]
    features["lag_7"] = (
        sales[-7] if len(sales) >= 7 else np.nan
    )
    features["lag_14"] = (
        sales[-14] if len(sales) >= 14 else np.nan
    )
    features["lag_28"] = (
        sales[-28] if len(sales) >= 28 else np.nan
    )

    features["rolling_mean_7"] = np.mean(
        sales[-7:]
    )

    features["rolling_mean_28"] = np.mean(
        sales[-28:]
    )

    features["rolling_std_7"] = (
        np.std(sales[-7:], ddof=1)
    )

    features["rolling_std_28"] = (
        np.std(sales[-28:], ddof=1)
    )

    features["expanding_mean"] = np.mean(sales)

    return features

#Create the recursive forecasting function

def generate_forecast(store_nbr, family, horizon):

    history = sales_df[
        (sales_df["store_nbr"] == store_nbr) &
        (sales_df["family"] == family)
    ].copy()

    history = history.sort_values("date").reset_index(
        drop=True
    )

    last_date = sales_df["date"].max()

    history = history[
        history["date"] <= last_date
    ].copy()

    if len(history) < 28:
        raise ValueError(
            "Insufficient historical data for forecasting."
        )

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    forecast_results = []

    for future_date in future_dates:

        features = {}

        features.update(
            create_calendar_features(future_date)
        )

        features.update(
            create_holiday_features(
                future_date,
                store_nbr
            )
        )

        features.update(
            create_historical_features(history)
        )

        features["store_nbr"] = store_nbr
        features["family"] = family

        # Future promotion information is unavailable
        # through our agreed user inputs.
        features["onpromotion"] = 0

        X_future = pd.DataFrame([features])

        X_future = X_future[
            model.feature_names_in_
        ]

        prediction = model.predict(X_future)[0]

        prediction = max(0, prediction)

        forecast_results.append({
            "date": future_date,
            "predicted_sales": prediction
        })

        # Append predicted sales to history.
        history = pd.concat([
            history,
            pd.DataFrame([{
                "date": future_date,
                "sales": prediction
            }])
        ], ignore_index=True)

    return pd.DataFrame(forecast_results)

