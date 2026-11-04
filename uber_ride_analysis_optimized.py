"""
Uber Ride Analysis
Data science project covering preprocessing, exploratory analysis,
visualizations, fare prediction and ride demand forecasting.

Expected input: uber.csv (Uber Fares Dataset) placed beside this script.
Columns: fare_amount, pickup_datetime, pickup_longitude, pickup_latitude,
dropoff_longitude, dropoff_latitude, passenger_count.
"""

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "uber.csv")
OUT_DIR = os.path.join(BASE_DIR, "output")
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NYC_LAT = (40.50, 41.00)
NYC_LON = (-74.30, -73.60)


def load_data(path):
    """Read the raw CSV and drop index-like columns."""
    df = pd.read_csv(path)
    drop_cols = [c for c in df.columns if c.lower().startswith("unnamed") or c == "key"]
    df = df.drop(columns=drop_cols)
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres between two coordinate pairs."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def preprocess(df):
    """
    Clean the data and engineer features.
    Returns the cleaned frame and a dictionary of row counts per step.
    """
    log = {"raw_rows": len(df)}

    df = df.dropna().drop_duplicates()
    log["after_missing_and_duplicates"] = len(df)

    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce", utc=True)
    df = df.dropna(subset=["pickup_datetime"])
    df["pickup_datetime"] = df["pickup_datetime"].dt.tz_localize(None)

    df = df[(df["fare_amount"] > 0) & (df["fare_amount"] <= 200)]
    df = df[df["passenger_count"].between(1, 6)]
    in_box = (
        df["pickup_latitude"].between(*NYC_LAT)
        & df["dropoff_latitude"].between(*NYC_LAT)
        & df["pickup_longitude"].between(*NYC_LON)
        & df["dropoff_longitude"].between(*NYC_LON)
    )
    df = df[in_box]
    log["after_range_filters"] = len(df)

    df["distance_km"] = haversine_km(
        df["pickup_latitude"],
        df["pickup_longitude"],
        df["dropoff_latitude"],
        df["dropoff_longitude"],
    )
    df = df[(df["distance_km"] >= 0.1) & (df["distance_km"] <= 100)]
    log["after_distance_filter"] = len(df)

    dt = df["pickup_datetime"]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["day_name"] = df["day_of_week"].map(lambda i: DAY_NAMES[i])
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["fare_per_km"] = df["fare_amount"] / df["distance_km"]
    df = df[df["fare_per_km"] < 50]
    log["final_rows"] = len(df)

    return df.reset_index(drop=True), log


def save_fig(name):
    """Save the active figure into the output directory."""
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150)
    plt.close()


def plot_hourly_demand(df):
    """Bar chart of ride counts by hour of day."""
    counts = df.groupby("hour").size()
    plt.figure(figsize=(10, 5))
    sns.barplot(x=counts.index, y=counts.values, color="#1f77b4")
    plt.title("Ride Demand by Hour of Day")
    plt.xlabel("Hour of Day")
    plt.ylabel("Number of Rides")
    save_fig("01_hourly_demand.png")
    return counts


def plot_daily_demand(df):
    """Bar chart of ride counts by day of week."""
    counts = df.groupby("day_of_week").size()
    plt.figure(figsize=(8, 5))
    sns.barplot(x=[DAY_NAMES[i] for i in counts.index], y=counts.values, color="#2ca02c")
    plt.title("Ride Demand by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Number of Rides")
    save_fig("02_daily_demand.png")
    return counts


def plot_heatmap(df):
    """Heatmap of ride counts across day of week and hour."""
    pivot = df.pivot_table(
        index="day_of_week", columns="hour", values="fare_amount", aggfunc="count"
    ).fillna(0)
    pivot.index = [DAY_NAMES[i] for i in pivot.index]
    plt.figure(figsize=(12, 5))
    sns.heatmap(pivot, cmap="YlOrRd", linewidths=0.2)
    plt.title("Ride Demand Heatmap (Day vs Hour)")
    plt.xlabel("Hour of Day")
    plt.ylabel("Day of Week")
    save_fig("03_demand_heatmap.png")
    return pivot


def plot_monthly_trend(df):
    """Time-series of monthly ride volume and average fare."""
    monthly = (
        df.set_index("pickup_datetime")
        .resample("MS")
        .agg(rides=("fare_amount", "size"), avg_fare=("fare_amount", "mean"))
    )
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(monthly.index, monthly["rides"], color="#1f77b4", label="Rides")
    ax1.set_ylabel("Rides per Month", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(monthly.index, monthly["avg_fare"], color="#d62728", label="Average Fare")
    ax2.set_ylabel("Average Fare (USD)", color="#d62728")
    ax2.grid(False)
    plt.title("Monthly Ride Volume and Average Fare")
    save_fig("04_monthly_trend.png")
    return monthly


def plot_fare_distribution(df):
    """Histogram of fare amounts and trip distances."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(df["fare_amount"], bins=60, ax=axes[0], color="#ff7f0e")
    axes[0].set_title("Fare Amount Distribution")
    axes[0].set_xlabel("Fare (USD)")
    sns.histplot(df["distance_km"].clip(upper=30), bins=60, ax=axes[1], color="#9467bd")
    axes[1].set_title("Trip Distance Distribution")
    axes[1].set_xlabel("Distance (km, clipped at 30)")
    save_fig("05_fare_distance_distribution.png")


def plot_fare_vs_distance(df):
    """Scatter plot of fare against trip distance on a sample."""
    sample = df.sample(min(5000, len(df)), random_state=42)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=sample, x="distance_km", y="fare_amount", alpha=0.3, s=12, color="#17becf"
    )
    plt.title("Fare vs Trip Distance")
    plt.xlabel("Distance (km)")
    plt.ylabel("Fare (USD)")
    save_fig("06_fare_vs_distance.png")


def plot_fare_by_hour(df):
    """Line chart of average fare and average fare per km by hour."""
    grp = df.groupby("hour").agg(avg_fare=("fare_amount", "mean"), per_km=("fare_per_km", "median"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(grp.index, grp["avg_fare"], marker="o", color="#d62728")
    axes[0].set_title("Average Fare by Hour")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Average Fare (USD)")
    axes[1].plot(grp.index, grp["per_km"], marker="o", color="#8c564b")
    axes[1].set_title("Median Fare per km by Hour")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("USD per km")
    save_fig("07_fare_by_hour.png")
    return grp


def plot_fare_by_year(df):
    """Bar chart of average fare by year."""
    yearly = df.groupby("year").agg(avg_fare=("fare_amount", "mean"), rides=("fare_amount", "size"))
    plt.figure(figsize=(9, 5))
    sns.barplot(x=yearly.index, y=yearly["avg_fare"], color="#e377c2")
    plt.title("Average Fare by Year")
    plt.xlabel("Year")
    plt.ylabel("Average Fare (USD)")
    save_fig("08_fare_by_year.png")
    return yearly


def plot_pickup_density(df):
    """Hexbin map of pickup locations."""
    plt.figure(figsize=(8, 8))
    plt.hexbin(
        df["pickup_longitude"], df["pickup_latitude"], gridsize=120, bins="log", cmap="inferno"
    )
    plt.colorbar(label="log10(count)")
    plt.title("Pickup Location Density")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    save_fig("09_pickup_density.png")


def plot_correlation(df):
    """Correlation heatmap for numeric features."""
    cols = ["fare_amount", "distance_km", "passenger_count", "hour", "day_of_week", "month", "year"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation")
    save_fig("10_correlation.png")


def regression_metrics(y_true, y_pred):
    """Return MAE, RMSE and R2 for a set of predictions."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def train_fare_models(df):
    """
    Predict fare amount from trip and time features.
    Uses a chronological split so the test set is strictly later than training.
    """
    features = [
        "distance_km", "passenger_count", "hour", "day_of_week", "month", "year",
        "pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude",
    ]
    ordered = df.sort_values("pickup_datetime")
    cut = int(len(ordered) * 0.8)
    train, test = ordered.iloc[:cut], ordered.iloc[cut:]
    fit_rows = train.sample(n=min(20000, len(train)), random_state=42)
    x_train, y_train = fit_rows[features], fit_rows["fare_amount"]
    x_test, y_test = test[features], test["fare_amount"]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=45, max_depth=14, min_samples_leaf=4, n_jobs=-1, random_state=42
        ),
        "Histogram Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=25, learning_rate=0.08, random_state=42
        ),
    }
    results, preds = {}, {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        preds[name] = model.predict(x_test)
        results[name] = regression_metrics(y_test, preds[name])

    best = min(results, key=lambda k: results[k]["RMSE"])
    importance = None
    if hasattr(models[best], "feature_importances_"):
        importance = pd.Series(models[best].feature_importances_, index=features).sort_values()
        plt.figure(figsize=(8, 6))
        importance.plot(kind="barh", color="#1f77b4")
        plt.title(f"Fare Model Feature Importance ({best})")
        save_fig("11_fare_feature_importance.png")

    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, preds[best], alpha=0.2, s=8)
    lim = [0, float(max(y_test.max(), preds[best].max()))]
    plt.plot(lim, lim, color="red")
    plt.title(f"Actual vs Predicted Fare ({best})")
    plt.xlabel("Actual Fare (USD)")
    plt.ylabel("Predicted Fare (USD)")
    save_fig("12_fare_actual_vs_predicted.png")

    return pd.DataFrame(results).T, best, importance


def build_demand_table(df):
    """Aggregate rides into hourly counts with calendar features."""
    hourly = (
        df.set_index("pickup_datetime")
        .resample("h")
        .size()
        .rename("rides")
        .reset_index()
    )
    t = hourly["pickup_datetime"]
    hourly["hour"] = t.dt.hour
    hourly["day_of_week"] = t.dt.dayofweek
    hourly["month"] = t.dt.month
    hourly["year"] = t.dt.year
    hourly["day_of_year"] = t.dt.dayofyear
    hourly["is_weekend"] = (hourly["day_of_week"] >= 5).astype(int)
    hourly["hour_sin"] = np.sin(2 * np.pi * hourly["hour"] / 24)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly["hour"] / 24)
    return hourly


def train_demand_models(df):
    """
    Forecast hourly ride demand with a chronological split.
    Compares a historical-average baseline with ML regressors.
    """
    hourly = build_demand_table(df)
    features = [
        "hour", "day_of_week", "month", "year", "day_of_year",
        "is_weekend", "hour_sin", "hour_cos",
    ]
    cut = int(len(hourly) * 0.8)
    train, test = hourly.iloc[:cut], hourly.iloc[cut:]

    baseline_table = train.groupby(["day_of_week", "hour"])["rides"].mean()
    baseline = test.apply(
        lambda r: baseline_table.get((r["day_of_week"], r["hour"]), train["rides"].mean()),
        axis=1,
    )

    results = {"Baseline (mean by day-hour)": regression_metrics(test["rides"], baseline)}
    preds = {}
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=45, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "Histogram Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=20, learning_rate=0.06, random_state=42
        ),
    }
    for name, model in models.items():
        fit_rows = train.sample(n=min(20000, len(train)), random_state=42)
        model.fit(fit_rows[features], fit_rows["rides"])
        preds[name] = model.predict(test[features])
        results[name] = regression_metrics(test["rides"], preds[name])

    ml_only = {k: v for k, v in results.items() if k in models}
    best = min(ml_only, key=lambda k: ml_only[k]["RMSE"])

    window = test.iloc[: 24 * 14]
    plt.figure(figsize=(13, 5))
    plt.plot(window["pickup_datetime"], window["rides"], label="Actual", color="#1f77b4")
    plt.plot(window["pickup_datetime"], preds[best][: len(window)], label=f"Predicted ({best})", color="#ff7f0e")
    plt.title("Hourly Ride Demand Forecast (first 14 days of test period)")
    plt.xlabel("Time")
    plt.ylabel("Rides per Hour")
    plt.legend()
    save_fig("13_demand_forecast.png")

    return pd.DataFrame(results).T, best


def peak_summary(hourly_counts, daily_counts, heat, monthly, by_hour, yearly):
    """Collect the headline numbers used in the report."""
    top_hours = hourly_counts.sort_values(ascending=False).head(3)
    low_hours = hourly_counts.sort_values().head(3)
    stacked = heat.stack().sort_values(ascending=False)
    busiest_slot = stacked.index[0]
    first_year, last_year = yearly.index.min(), yearly.index.max()
    fare_change = (
        (yearly.loc[last_year, "avg_fare"] - yearly.loc[first_year, "avg_fare"])
        / yearly.loc[first_year, "avg_fare"]
        * 100
    )
    return {
        "top_hours": [int(h) for h in top_hours.index],
        "top_hours_share": float(top_hours.sum() / hourly_counts.sum() * 100),
        "low_hours": [int(h) for h in low_hours.index],
        "busiest_day": DAY_NAMES[int(daily_counts.idxmax())],
        "quietest_day": DAY_NAMES[int(daily_counts.idxmin())],
        "busiest_slot": f"{busiest_slot[0]} at {int(busiest_slot[1]):02d}:00",
        "priciest_hour": int(by_hour["avg_fare"].idxmax()),
        "cheapest_hour": int(by_hour["avg_fare"].idxmin()),
        "busiest_month": monthly["rides"].idxmax().strftime("%B %Y"),
        "first_year": int(first_year),
        "last_year": int(last_year),
        "fare_change_pct": float(fare_change),
    }


def write_summary(df, log, fare_results, fare_best, importance, demand_results, demand_best, peaks):
    """Write results_summary.md containing figures computed from the data."""
    corr_dist = df["fare_amount"].corr(df["distance_km"])
    lines = []
    lines.append("# Results Summary (generated from the dataset)\n")
    lines.append("## Dataset after preprocessing\n")
    lines.append(f"- Raw rows: {log['raw_rows']:,}")
    lines.append(f"- After removing missing values and duplicates: {log['after_missing_and_duplicates']:,}")
    lines.append(f"- After fare, passenger and coordinate filters: {log['after_range_filters']:,}")
    lines.append(f"- After distance filter: {log['after_distance_filter']:,}")
    lines.append(f"- Final rows used: {log['final_rows']:,}")
    lines.append(f"- Date range: {df['pickup_datetime'].min().date()} to {df['pickup_datetime'].max().date()}\n")
    lines.append("## Summary statistics\n")
    stats = df[["fare_amount", "distance_km", "passenger_count", "fare_per_km"]].describe().round(2)
    lines.append(stats.to_markdown())
    lines.append("")
    lines.append("## Key insights\n")
    lines.append(f"- Peak demand hours: {', '.join(f'{h:02d}:00' for h in peaks['top_hours'])}, together {peaks['top_hours_share']:.1f}% of all rides.")
    lines.append(f"- Quietest hours: {', '.join(f'{h:02d}:00' for h in peaks['low_hours'])}.")
    lines.append(f"- Busiest day of week: {peaks['busiest_day']}; quietest: {peaks['quietest_day']}.")
    lines.append(f"- Single busiest day-hour slot: {peaks['busiest_slot']}.")
    lines.append(f"- Highest average fare occurs at {peaks['priciest_hour']:02d}:00; lowest at {peaks['cheapest_hour']:02d}:00.")
    lines.append(f"- Busiest month overall: {peaks['busiest_month']}.")
    lines.append(f"- Average fare changed by {peaks['fare_change_pct']:+.1f}% between {peaks['first_year']} and {peaks['last_year']}.")
    lines.append(f"- Correlation between fare and distance: {corr_dist:.2f}.")
    lines.append(f"- Weekend rides are {df['is_weekend'].mean() * 100:.1f}% of all rides.\n")
    lines.append("## Fare prediction models (chronological 80/20 split)\n")
    lines.append(fare_results.round(3).to_markdown())
    lines.append(f"\nBest model: **{fare_best}**.")
    if importance is not None:
        top = importance.sort_values(ascending=False).head(3)
        lines.append("Most influential features: " + ", ".join(f"{k} ({v:.2f})" for k, v in top.items()) + ".")
    lines.append("")
    lines.append("## Demand forecasting models (hourly rides, chronological 80/20 split)\n")
    lines.append(demand_results.round(3).to_markdown())
    lines.append(f"\nBest ML model: **{demand_best}**.\n")
    with open(os.path.join(OUT_DIR, "results_summary.md"), "w") as f:
        f.write("\n".join(lines))


def main():
    """Run the full pipeline."""
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("uber.csv was not found next to this script.")

    raw = load_data(DATA_PATH)
    df, log = preprocess(raw)
    df.to_csv(os.path.join(OUT_DIR, "cleaned_uber_data.csv"), index=False)

    hourly_counts = plot_hourly_demand(df)
    daily_counts = plot_daily_demand(df)
    heat = plot_heatmap(df)
    monthly = plot_monthly_trend(df)
    plot_fare_distribution(df)
    plot_fare_vs_distance(df)
    by_hour = plot_fare_by_hour(df)
    yearly = plot_fare_by_year(df)
    plot_pickup_density(df)
    plot_correlation(df)

    fare_results, fare_best, importance = train_fare_models(df)
    demand_results, demand_best = train_demand_models(df)
    peaks = peak_summary(hourly_counts, daily_counts, heat, monthly, by_hour, yearly)

    write_summary(df, log, fare_results, fare_best, importance, demand_results, demand_best, peaks)
    print("Analysis complete. Outputs saved in:", OUT_DIR)


if __name__ == "__main__":
    main()
