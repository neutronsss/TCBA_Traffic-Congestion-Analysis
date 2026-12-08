import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

FEATURES = [
    "avg_traffic_index",
    "avg_traffic_index_week_ago",
    "avg_jams_count",
    "avg_jams_delay",
    "avg_mins_delay",
    "avg_travel_time_live",
    "avg_travel_time_historic",
    "avg_traffic_index_change",
    "total_observations",
    "lag_1",
    "lag_2",
    "lag_3",
    "hour",
    "day_of_week",
]
TARGET = "traffic_index_next_observation"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared_data", required=True)
    parser.add_argument("--model_output", required=True)
    parser.add_argument("--retrain_round", type=int, default=1)
    args = parser.parse_args()

    df = pd.read_parquet(os.path.join(args.prepared_data, "prepared.parquet"))
    model_df = df[["observation_hour"] + FEATURES + [TARGET]].dropna().copy()

    cutoff = model_df["observation_hour"].quantile(0.8)
    train_df = model_df[model_df["observation_hour"] <= cutoff]
    test_df = model_df[model_df["observation_hour"] > cutoff]

    train_sample = train_df.sample(n=min(300000, len(train_df)), random_state=42)
    test_sample = test_df.sample(n=min(60000, len(test_df)), random_state=42)

    X_train = train_sample[FEATURES]
    y_train = train_sample[TARGET]
    X_test = test_sample[FEATURES]
    y_test = test_sample[TARGET]

    model = XGBRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    os.makedirs(args.model_output, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_output, "xgboost_regressor.pkl"))

    metrics = {
        "model": "XGBoost Regressor",
        "retrain_round": args.retrain_round,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cutoff": str(cutoff),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }
    with open(os.path.join(args.model_output, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
