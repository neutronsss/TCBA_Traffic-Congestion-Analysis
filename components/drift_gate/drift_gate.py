"""Chi-square drift gate for the traffic retraining pipeline.

The gate compares the latest complete UTC week with the previous N complete
weeks. Numeric features are binned using quantiles from the reference window,
then a 2 x k chi-square test is run for each feature. Because a weekly window
has ~80k rows, p-values are almost always tiny; a feature therefore only
counts as drifted when *both* the p-value is below ``alpha`` and Cramer's V
is at least ``min_effect_size``.

If drift is detected (or ``force_retrain`` is set), the gate submits the
registered retraining pipeline through the Azure ML Python SDK. The gate step
runs with ``identity: user_identity``, so inside Azure ML it authenticates with
``AzureMLOnBehalfOfCredential`` (on-behalf-of the user who submitted the job or
created the schedule). No extra role assignment on the compute identity is
needed.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# Features that participate in the retrain/skip decision.
DECISION_FEATURES = [
    "avg_traffic_index",
    "avg_traffic_index_week_ago",
    "avg_jams_count",
    "avg_jams_delay",
    "avg_mins_delay",
    "avg_travel_time_live",
    "avg_travel_time_historic",
    "avg_traffic_index_change",
]

# Reported for visibility, but not counted in the decision:
# - hour_of_day/day_of_week are uniform inside a complete weekly window
# - lag_1..3 duplicate avg_traffic_index (and only exist after prep)
# - total_observations is constant in the current gold table
REPORT_ONLY_FEATURES = [
    "hour_of_day",
    "day_of_week",
    "hour",
    "lag_1",
    "lag_2",
    "lag_3",
    "total_observations",
]

DEFAULT_RETRAIN_RAW_DATA = (
    "azureml://datastores/gold_traffic_ds/paths/gold/tomtom/traffic_features/"
)


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chi-square drift gate")

    parser.add_argument("--raw_data", required=True, help="Delta table or parquet path")
    parser.add_argument("--drift_report", required=True, help="Output folder")

    parser.add_argument("--reference_weeks", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--min_effect_size", type=float, default=0.03)
    parser.add_argument("--feature_share_threshold", type=float, default=0.375)
    parser.add_argument("--target_effect_size", type=float, default=0.03)
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--min_expected", type=float, default=5.0)
    parser.add_argument("--min_city_rows", type=int, default=200)
    parser.add_argument("--min_rows_per_week", type=int, default=50000)
    parser.add_argument("--current_week", default="latest")
    parser.add_argument("--dry_run", type=str2bool, nargs="?", const=True, default=True)
    parser.add_argument("--force_retrain", type=str2bool, nargs="?", const=False, default=False)

    # Fixed class boundaries for the classifier target. Recomputed qcut
    # boundaries every week make the classes incomparable over time.
    parser.add_argument("--target_q33", type=float, default=8.0)
    parser.add_argument("--target_q67", type=float, default=28.0)

    # Retraining pipeline submission settings.
    parser.add_argument("--retrain_raw_data", default=DEFAULT_RETRAIN_RAW_DATA)
    parser.add_argument("--compute_name", default="cpu-cluster")
    parser.add_argument("--retrain_experiment", default="traffic-ml-retraining")
    parser.add_argument("--retrain_round", type=int, default=1)
    parser.add_argument(
        "--subscription_id",
        default=os.environ.get(
            "AZURE_SUBSCRIPTION_ID", "3510581a-663b-4789-9da5-5f6371bd3d51"
        ),
    )
    parser.add_argument(
        "--resource_group",
        default=os.environ.get("AZURE_RESOURCE_GROUP", "Project_TCBA"),
    )
    parser.add_argument(
        "--workspace_name",
        default=os.environ.get("AZURE_ML_WORKSPACE", "ml_kelompok4tcba"),
    )
    parser.add_argument("--prep_component", default="prep_data")
    parser.add_argument("--regressor_component", default="train_regressor")
    parser.add_argument("--classifier_component", default="train_classifier")
    parser.add_argument("--kmeans_component", default="train_kmeans")
    parser.add_argument("--component_version", default="1")

    return parser.parse_args()


def read_data(path: str) -> pd.DataFrame:
    """Read a Delta table (Azure ML mount) or a local parquet file."""
    p = Path(path)
    if p.is_file():
        suffix = p.suffix.lower()
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(p)
        if suffix == ".csv":
            return pd.read_csv(p)
        raise ValueError(f"Unsupported data file: {p}")

    try:
        from deltalake import DeltaTable

        return DeltaTable(str(p)).to_pandas()
    except Exception as delta_error:
        parquet_files = sorted(p.rglob("*.parquet"))
        if not parquet_files:
            raise RuntimeError(
                f"Could not read Delta table at {p}: {delta_error}"
            ) from delta_error
        frames = [pd.read_parquet(file) for file in parquet_files]
        return pd.concat(frames, ignore_index=True)


def prepare_windows(
    df: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[pd.Timestamp], pd.Timestamp, list[pd.Timestamp]]:
    required = {
        "observation_hour",
        "Country",
        "City",
        "traffic_index_next_observation",
        *DECISION_FEATURES,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["observation_hour"] = pd.to_datetime(
        df["observation_hour"], utc=True, errors="coerce"
    )
    df = df.dropna(subset=["observation_hour", "Country", "City"]).copy()

    # Drop cities with too little history. The gold table is a rolling window
    # (about five weeks), so a normal city has ~800 hourly rows. Sparse or
    # newly added cities fall below this and would otherwise dominate chi-square.
    city_rows = df.groupby(["Country", "City"])["observation_hour"].transform("size")
    df = df[city_rows >= args.min_city_rows].copy()

    # Monday 00:00 UTC of each row's week.
    df["week_start"] = (
        df["observation_hour"].dt.normalize()
        - pd.to_timedelta(df["observation_hour"].dt.day_of_week, unit="D")
    )

    min_ts = df["observation_hour"].min()
    max_ts = df["observation_hour"].max()
    week_counts = df.groupby("week_start").size()

    complete_weeks: list[pd.Timestamp] = []
    for week, count in week_counts.items():
        if int(count) < args.min_rows_per_week:
            continue
        # Exclude a partial first week and a week that has not finished yet.
        # The data is hourly, so a week that ends at Sunday 23:00 UTC is
        # complete even though Monday 00:00 is after the last timestamp.
        if week < min_ts:
            continue
        if week + pd.Timedelta(days=7) > max_ts + pd.Timedelta(hours=1):
            continue
        complete_weeks.append(week)
    complete_weeks = sorted(complete_weeks)

    if len(complete_weeks) <= args.reference_weeks:
        recent = ", ".join(
            f"{week.date()}={int(count)}"
            for week, count in week_counts.sort_index().tail(6).items()
        )
        raise ValueError(
            f"Not enough complete weeks: {len(complete_weeks)} available, "
            f"{args.reference_weeks} reference weeks requested. "
            f"rows={len(df)}, span={min_ts}..{max_ts}, "
            f"min_rows_per_week={args.min_rows_per_week}, recent={recent}"
        )

    requested = str(args.current_week).strip().lower()
    if requested not in {"", "latest", "none"}:
        ts = pd.Timestamp(args.current_week)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        current_week = ts.normalize() - pd.Timedelta(days=ts.day_of_week)
        if current_week not in complete_weeks:
            recent = ", ".join(str(w.date()) for w in complete_weeks[-8:])
            raise ValueError(
                f"{current_week.date()} is not a complete week in this data. "
                f"Recent complete weeks: {recent}"
            )
    else:
        current_week = complete_weeks[-1]

    index = complete_weeks.index(current_week)
    if index < args.reference_weeks:
        raise ValueError(
            f"Not enough reference weeks before {current_week.date()}"
        )

    reference_weeks = complete_weeks[index - args.reference_weeks : index]
    reference_df = df[df["week_start"].isin(reference_weeks)].copy()
    current_df = df[df["week_start"] == current_week].copy()
    return df, reference_df, current_df, reference_weeks, current_week, complete_weeks


def build_edges(values: pd.Series, n_bins: int) -> np.ndarray | None:
    """Build quantile bin edges, with open outer bins."""
    vals = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    if vals.size < 2 or float(np.nanmin(vals)) == float(np.nanmax(vals)):
        return None

    quantiles = np.nanquantile(vals, np.linspace(0.0, 1.0, n_bins + 1))
    inner = np.unique(quantiles)
    if inner.size < 3:
        return None

    # -inf / inf make sure values outside the reference range still land in
    # the first/last bin instead of becoming NaN.
    return np.concatenate(([-np.inf], inner[1:-1], [np.inf])).astype(float)


def merge_sparse_bins(table: np.ndarray, min_expected: float) -> np.ndarray:
    """Merge adjacent bins until every expected cell count is >= min_expected."""
    table = table.astype(float)
    while table.shape[1] > 2:
        total = table.sum()
        if total <= 0:
            break
        expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
        column_min = expected.min(axis=0)
        if float(column_min.min()) >= min_expected:
            break

        index = int(np.argmin(column_min))
        if index < table.shape[1] - 1:
            table[:, index] += table[:, index + 1]
            table = np.delete(table, index + 1, axis=1)
        else:
            table[:, index - 1] += table[:, index]
            table = np.delete(table, index, axis=1)
    return table


def test_bins(
    reference_values: pd.Series,
    current_values: pd.Series,
    edges: np.ndarray,
    min_expected: float,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    reference = pd.to_numeric(reference_values, errors="coerce").dropna()
    current = pd.to_numeric(current_values, errors="coerce").dropna()
    if reference.empty or current.empty:
        return None

    reference_bins = pd.cut(reference, bins=edges, include_lowest=True)
    current_bins = pd.cut(current, bins=edges, include_lowest=True)
    reference_counts = reference_bins.value_counts(sort=False)
    current_counts = current_bins.value_counts(sort=False)
    reference_counts, current_counts = reference_counts.align(
        current_counts, fill_value=0
    )

    table = np.vstack(
        [reference_counts.to_numpy(), current_counts.to_numpy()]
    ).astype(float)
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or table.shape[0] < 2:
        return None

    table = merge_sparse_bins(table, min_expected)
    if table.shape[1] < 2:
        return None

    chi2, p_value, _, expected = chi2_contingency(table)
    total = float(table.sum())
    denominator = total * min(table.shape[0] - 1, table.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / denominator)) if denominator > 0 else 0.0

    distribution = {
        "edges": [float(edge) for edge in edges],
        "reference_counts": [int(value) for value in reference_counts.to_numpy()],
        "reference_proportions": [
            float(value) for value in (reference_counts / max(reference_counts.sum(), 1)).to_numpy()
        ],
        "current_counts": [int(value) for value in current_counts.to_numpy()],
        "current_proportions": [
            float(value) for value in (current_counts / max(current_counts.sum(), 1)).to_numpy()
        ],
    }
    result = {
        "chi2": float(chi2),
        "p_value": float(p_value),
        "cramers_v": cramers_v,
        "n_bins_used": int(table.shape[1]),
        "min_expected": float(expected.min()),
        "reference_rows": int(reference.size),
        "current_rows": int(current.size),
    }
    return result, distribution


def analyze_feature(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature: str,
    role: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    row: dict[str, Any] = {
        "feature": feature,
        "role": role,
        "status": "ok",
        "chi2": None,
        "p_value": None,
        "cramers_v": 0.0,
        "drifted": False,
        "used_in_decision": role == "decision",
        "n_bins_used": 0,
        "min_expected": None,
        "reference_rows": int(reference_df[feature].notna().sum()),
        "current_rows": int(current_df[feature].notna().sum()),
    }

    reference_values = reference_df[feature]
    if reference_values.nunique(dropna=True) <= 1:
        row["status"] = "constant_reference"
        return row, None

    edges = build_edges(reference_values, args.n_bins)
    if edges is None:
        row["status"] = "too_few_bins"
        return row, None

    tested = test_bins(
        reference_values, current_df[feature], edges, args.min_expected
    )
    if tested is None:
        row["status"] = "insufficient_bins"
        return row, None

    result, distribution = tested
    row.update(result)
    row["drifted"] = bool(
        result["p_value"] < args.alpha
        and result["cramers_v"] >= args.min_effect_size
    )
    return row, distribution


def analyze_target(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    target_name: str,
    column: str,
    edges: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    row: dict[str, Any] = {
        "feature": target_name,
        "role": "target",
        "status": "ok",
        "chi2": None,
        "p_value": None,
        "cramers_v": 0.0,
        "drifted": False,
        "used_in_decision": True,
        "n_bins_used": 0,
        "min_expected": None,
        "reference_rows": int(reference_df[column].notna().sum()),
        "current_rows": int(current_df[column].notna().sum()),
    }

    tested = test_bins(
        reference_df[column], current_df[column], edges, args.min_expected
    )
    if tested is None:
        row["status"] = "insufficient_bins"
        return row, None

    result, distribution = tested
    row.update(result)
    row["drifted"] = bool(
        result["p_value"] < args.alpha
        and result["cramers_v"] >= args.target_effect_size
    )
    return row, distribution


def json_edges(edges: np.ndarray) -> list[float | str]:
    return [
        "-inf"
        if np.isneginf(edge)
        else "inf"
        if np.isposinf(edge)
        else float(edge)
        for edge in edges
    ]


def build_credential() -> Any:
    """Inside AML use the submitter's identity, locally use the az login.

    The gate step is submitted with ``identity: user_identity``. In that case
    Azure ML exposes an on-behalf-of endpoint (``OBO_ENDPOINT``) and
    ``AzureMLOnBehalfOfCredential`` can submit jobs as the user who submitted
    the gate job (or who authored the schedule). This avoids granting the
    compute managed identity a workspace role.
    """
    from azure.identity import ChainedTokenCredential, DefaultAzureCredential

    credentials: list[Any] = []
    if os.environ.get("OBO_ENDPOINT"):
        from azure.ai.ml.identity import AzureMLOnBehalfOfCredential

        credentials.append(AzureMLOnBehalfOfCredential())
    credentials.append(DefaultAzureCredential())
    if len(credentials) == 1:
        return credentials[0]
    return ChainedTokenCredential(*credentials)


def submit_retrain(
    args: argparse.Namespace,
    current_week: pd.Timestamp,
    report: dict[str, Any],
) -> str:
    """Submit the registered retraining components as a fresh pipeline job."""
    try:
        from azure.ai.ml import Input, MLClient
        from azure.ai.ml.dsl import pipeline
        from azure.ai.ml.entities import ManagedIdentityConfiguration
    except ImportError as exc:  # pragma: no cover - only hit in misconfigured envs
        raise RuntimeError(
            "azure-ai-ml and azure-identity are required to submit retraining. "
            "Use the traffic-drift-env environment."
        ) from exc

    ml_client = MLClient(
        credential=build_credential(),
        subscription_id=args.subscription_id,
        resource_group_name=args.resource_group,
        workspace_name=args.workspace_name,
    )

    try:
        components = {
            "prep": ml_client.components.get(
                name=args.prep_component, version=args.component_version
            ),
            "regressor": ml_client.components.get(
                name=args.regressor_component, version=args.component_version
            ),
            "classifier": ml_client.components.get(
                name=args.classifier_component, version=args.component_version
            ),
            "kmeans": ml_client.components.get(
                name=args.kmeans_component, version=args.component_version
            ),
        }
    except Exception as exc:
        raise RuntimeError(
            "Could not load registered components. Run "
            "scripts/setup_drift_gate.ps1 first."
        ) from exc

    # A job-level target must be a bare compute name. Passing "azureml:..."
    # makes Execution Service reject the step with a 400 BadRequest.
    compute_name = args.compute_name.strip()
    if compute_name.startswith("azureml:"):
        compute_name = compute_name.split(":", 1)[1]

    @pipeline(default_compute=compute_name)
    def retrain_pipeline(raw_data: Input):
        prep_node = components["prep"](raw_data=raw_data)
        prep_node.outputs.prepared_data.mode = "rw_mount"
        regressor_node = components["regressor"](
            prepared_data=prep_node.outputs.prepared_data,
            retrain_round=args.retrain_round,
        )
        classifier_node = components["classifier"](
            prepared_data=prep_node.outputs.prepared_data,
            retrain_round=args.retrain_round,
        )
        kmeans_node = components["kmeans"](
            prepared_data=prep_node.outputs.prepared_data,
            retrain_round=args.retrain_round,
        )
        return {
            "regressor_model": regressor_node.outputs.model_output,
            "classifier_model": classifier_node.outputs.model_output,
            "kmeans_model": kmeans_node.outputs.model_output,
        }

    pipeline_job = retrain_pipeline(
        raw_data=Input(
            type="uri_folder",
            path=args.retrain_raw_data,
            mode="ro_mount",
        )
    )
    pipeline_job.identity = ManagedIdentityConfiguration()
    pipeline_job.display_name = (
        f"traffic-retrain-drift-{current_week.strftime('%Y-%m-%d')}"
    )
    pipeline_job.tags = {
        "drift_gate": "true",
        "drift_current_week": current_week.strftime("%Y-%m-%d"),
        "drift_retrain_recommended": "true",
        "drift_report_job": os.environ.get("AZUREML_RUN_ID", "unknown"),
        "drift_target_v": str((report.get("targets") or [{}])[0].get("cramers_v", 0.0)),
        "drift_features_drifted": (
            f"{report.get('decision', {}).get('n_features_drifted', 0)}"
            f"/{report.get('decision', {}).get('n_decision_features', 0)}"
        ),
    }

    submitted = ml_client.jobs.create_or_update(
        pipeline_job, experiment_name=args.retrain_experiment
    )
    return str(submitted.name)


def main() -> None:
    args = parse_args()
    df = read_data(args.raw_data)
    print(
        f"Read {len(df):,} rows and {len(df.columns)} columns from {args.raw_data}",
        flush=True,
    )
    (
        data,
        reference_df,
        current_df,
        reference_weeks,
        current_week,
        complete_weeks,
    ) = prepare_windows(df, args)

    feature_rows: list[dict[str, Any]] = []
    distributions: dict[str, Any] = {}

    for feature in DECISION_FEATURES:
        row, distribution = analyze_feature(
            reference_df, current_df, feature, "decision", args
        )
        feature_rows.append(row)
        if distribution is not None:
            distributions[feature] = distribution

    for feature in REPORT_ONLY_FEATURES:
        if feature not in data.columns:
            feature_rows.append(
                {
                    "feature": feature,
                    "role": "report_only",
                    "status": "missing_column",
                    "chi2": None,
                    "p_value": None,
                    "cramers_v": 0.0,
                    "drifted": False,
                    "used_in_decision": False,
                    "n_bins_used": 0,
                    "min_expected": None,
                    "reference_rows": 0,
                    "current_rows": 0,
                }
            )
            continue
        row, distribution = analyze_feature(
            reference_df, current_df, feature, "report_only", args
        )
        feature_rows.append(row)
        if distribution is not None:
            distributions[feature] = distribution

    if not (args.target_q33 < args.target_q67):
        raise ValueError("target_q33 must be smaller than target_q67")
    target_edges = np.array(
        [-np.inf, args.target_q33, args.target_q67, np.inf], dtype=float
    )

    target_rows: list[dict[str, Any]] = []
    target_distributions: dict[str, Any] = {}
    for target_name, column in [
        ("traffic_status", "avg_traffic_index"),
        ("next_observation", "traffic_index_next_observation"),
    ]:
        row, distribution = analyze_target(
            reference_df, current_df, target_name, column, target_edges, args
        )
        target_rows.append(row)
        if distribution is not None:
            target_distributions[target_name] = distribution

    decision_rows = [
        row for row in feature_rows if row["role"] == "decision"
    ]
    drifted_count = sum(1 for row in decision_rows if row["drifted"])
    drifted_share = (
        drifted_count / len(decision_rows) if decision_rows else 0.0
    )
    target_drift = any(row["drifted"] for row in target_rows)

    reasons: list[str] = []
    if args.force_retrain:
        reasons.append("force_retrain")
    if target_drift:
        reasons.append("target drift")
    if drifted_share >= args.feature_share_threshold:
        reasons.append(
            f"{drifted_count}/{len(decision_rows)} decision features drifted"
        )

    retrain_recommended = bool(
        args.force_retrain
        or target_drift
        or drifted_share >= args.feature_share_threshold
    )

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gate_version": "1.0",
        "identity_mode": "user_identity_obo" if os.environ.get("OBO_ENDPOINT") else "local",
        "dry_run": bool(args.dry_run),
        "force_retrain": bool(args.force_retrain),
        "data": {
            "raw_data": args.raw_data,
            "complete_weeks": len(complete_weeks),
            "first_complete_week": str(complete_weeks[0].date()),
            "last_complete_week": str(complete_weeks[-1].date()),
            "rows_total": int(len(data)),
            "first_observation": str(data["observation_hour"].min()),
            "last_observation": str(data["observation_hour"].max()),
        },
        "windows": {
            "reference_weeks": [str(week.date()) for week in reference_weeks],
            "reference_start": str(reference_weeks[0].date()),
            "reference_end": str(reference_weeks[-1].date()),
            "current_week": str(current_week.date()),
            "rows_reference": int(len(reference_df)),
            "rows_current": int(len(current_df)),
        },
        "thresholds": {
            "alpha": args.alpha,
            "min_effect_size": args.min_effect_size,
            "feature_share_threshold": args.feature_share_threshold,
            "target_effect_size": args.target_effect_size,
            "n_bins": args.n_bins,
            "min_expected": args.min_expected,
            "target_edges": json_edges(target_edges),
        },
        "features": feature_rows,
        "targets": target_rows,
        "decision": {
            "n_decision_features": len(decision_rows),
            "n_features_drifted": int(drifted_count),
            "share_features_drifted": float(drifted_share),
            "target_drift": bool(target_drift),
            "retrain_recommended": retrain_recommended,
            "reasons": reasons,
        },
        "submitted_retrain_job": None,
    }

    os.makedirs(args.drift_report, exist_ok=True)
    report_path = os.path.join(args.drift_report, "drift_report.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)

    pd.DataFrame(feature_rows + target_rows).to_csv(
        os.path.join(args.drift_report, "drift_scores.csv"), index=False
    )

    reference_payload = {
        "generated_at": report["generated_at"],
        "reference_weeks": report["windows"]["reference_weeks"],
        "current_week": report["windows"]["current_week"],
        "features": {
            name: {
                "edges": json_edges(np.array(distribution["edges"])),
                "reference_counts": distribution["reference_counts"],
                "reference_proportions": distribution["reference_proportions"],
                "current_counts": distribution["current_counts"],
                "current_proportions": distribution["current_proportions"],
            }
            for name, distribution in distributions.items()
        },
        "targets": {
            name: {
                "edges": json_edges(np.array(distribution["edges"])),
                "reference_counts": distribution["reference_counts"],
                "reference_proportions": distribution["reference_proportions"],
                "current_counts": distribution["current_counts"],
                "current_proportions": distribution["current_proportions"],
            }
            for name, distribution in target_distributions.items()
        },
    }
    with open(
        os.path.join(args.drift_report, "reference_distribution.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(reference_payload, handle, indent=2, default=str)

    if retrain_recommended and not args.dry_run:
        try:
            submitted_job = submit_retrain(args, current_week, report)
            report["submitted_retrain_job"] = submitted_job
        except Exception as exc:
            report["submission_error"] = str(exc)
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2, default=str)
            raise

        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=str)

    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
