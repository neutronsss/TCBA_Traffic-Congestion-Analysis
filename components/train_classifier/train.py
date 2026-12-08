import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

FEATURES = [
    "avg_traffic_index_week_ago",
    "avg_jams_count",
    "avg_jams_delay",
    "avg_mins_delay",
    "avg_travel_time_live",
    "avg_travel_time_historic",
    "total_observations",
    "lag_1",
    "lag_2",
    "lag_3",
    "hour",
    "day_of_week",
]
TARGET = "traffic_status"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared_data", required=True)
    parser.add_argument("--model_output", required=True)
    parser.add_argument("--retrain_round", type=int, default=1)
    args = parser.parse_args()

    df = pd.read_parquet(os.path.join(args.prepared_data, "prepared.parquet"))
    classifier_df = df.dropna(subset=["avg_traffic_index"]).copy()
    classifier_df[TARGET] = pd.qcut(
        classifier_df["avg_traffic_index"],
        q=3,
        labels=["Lancar", "Sedang", "Padat"],
        duplicates="drop",
    )

    model_df = classifier_df[["observation_hour"] + FEATURES + [TARGET]].dropna().copy()

    label_encoder = LabelEncoder()
    model_df["target_encoded"] = label_encoder.fit_transform(model_df[TARGET])

    cutoff = model_df["observation_hour"].quantile(0.8)
    train_df = model_df[model_df["observation_hour"] <= cutoff]
    test_df = model_df[model_df["observation_hour"] > cutoff]

    train_sample = train_df.sample(n=min(300000, len(train_df)), random_state=42)
    test_sample = test_df.sample(n=min(60000, len(test_df)), random_state=42)

    X_train = train_sample[FEATURES]
    y_train = train_sample["target_encoded"]
    X_test = test_sample[FEATURES]
    y_test = test_sample["target_encoded"]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    os.makedirs(args.model_output, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_output, "xgboost_classifier.pkl"))
    joblib.dump(label_encoder, os.path.join(args.model_output, "label_encoder.pkl"))

    metrics = {
        "model": "XGBoost Classifier",
        "retrain_round": args.retrain_round,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cutoff": str(cutoff),
        "classes": [str(c) for c in label_encoder.classes_],
        "accuracy": accuracy,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
    }
    with open(os.path.join(args.model_output, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
