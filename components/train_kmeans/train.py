import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "avg_traffic_index",
    "avg_jams_count",
    "avg_jams_delay",
    "avg_mins_delay",
    "avg_travel_time_live",
    "avg_travel_time_historic",
    "avg_traffic_index_change",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared_data", required=True)
    parser.add_argument("--model_output", required=True)
    parser.add_argument("--retrain_round", type=int, default=1)
    args = parser.parse_args()

    df = pd.read_parquet(os.path.join(args.prepared_data, "prepared.parquet"))
    city_df = (
        df.groupby(["Country", "City"])[FEATURES]
        .mean()
        .reset_index()
        .dropna()
        .reset_index(drop=True)
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(city_df[FEATURES].values)

    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    city_df["cluster"] = model.fit_predict(X_scaled)

    silhouette = float(silhouette_score(X_scaled, city_df["cluster"]))
    cluster_counts = {str(k): int(v) for k, v in city_df["cluster"].value_counts().sort_index().items()}

    os.makedirs(args.model_output, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_output, "kmeans_model.pkl"))
    joblib.dump(scaler, os.path.join(args.model_output, "kmeans_scaler.pkl"))
    city_df.to_csv(os.path.join(args.model_output, "city_clusters.csv"), index=False)

    metrics = {
        "model": "K-Means",
        "retrain_round": args.retrain_round,
        "n_cities": int(len(city_df)),
        "n_clusters": 3,
        "silhouette_score": silhouette,
        "cluster_counts": cluster_counts,
    }
    with open(os.path.join(args.model_output, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
