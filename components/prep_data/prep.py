import argparse
import os

import pandas as pd
from deltalake import DeltaTable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_data", required=True)
    parser.add_argument("--prepared_data", required=True)
    args = parser.parse_args()

    dt = DeltaTable(args.raw_data)
    df = dt.to_pandas()

    df["observation_hour"] = pd.to_datetime(df["observation_hour"])
    df = df.sort_values(["Country", "City", "observation_hour"]).reset_index(drop=True)

    grouped = df.groupby(["Country", "City"])["avg_traffic_index"]
    df["lag_1"] = grouped.shift(1)
    df["lag_2"] = grouped.shift(2)
    df["lag_3"] = grouped.shift(3)
    df["hour"] = df["observation_hour"].dt.hour
    df["day_of_week"] = df["observation_hour"].dt.dayofweek

    df = df.dropna(subset=["lag_1", "lag_2", "lag_3"]).reset_index(drop=True)

    columns = [
        "Country",
        "City",
        "observation_hour",
        "avg_traffic_index",
        "avg_traffic_index_week_ago",
        "avg_jams_count",
        "avg_jams_delay",
        "avg_mins_delay",
        "avg_travel_time_live",
        "avg_travel_time_historic",
        "avg_traffic_index_change",
        "total_observations",
        "traffic_index_next_observation",
        "lag_1",
        "lag_2",
        "lag_3",
        "hour",
        "day_of_week",
    ]
    df = df[columns]

    os.makedirs(args.prepared_data, exist_ok=True)
    output_path = os.path.join(args.prepared_data, "prepared.parquet")
    df.to_parquet(output_path, index=False)

    print(f"Prepared rows: {len(df)}")
    print(f"Prepared columns: {len(df.columns)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
