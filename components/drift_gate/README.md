# Drift gate

Chi-square drift gate that decides whether the traffic models should be
retrained. It runs weekly on Monday 08:00 WIB. When drift is detected it
submits `traffic-ml-retraining`; otherwise it only stores a report.

## What is compared

- **Reference window:** the last 4 complete Monday-Sunday UTC weeks.
- **Current window:** the latest complete week (never a partial week).
- Cities with fewer than 200 hourly rows are ignored, so sparse or brand-new
  cities cannot dominate the test. The gold table is a rolling window of about
  five to six weeks, where a normal city has ~800 hourly rows.
- The table must contain at least five complete weeks (4 reference + current).
- Numeric features are binned with 10 quantiles taken from the reference
  window. Sparse bins are merged until every expected count is >= 5.
- A 2 x k chi-square test (`scipy.stats.chi2_contingency`) is run per feature
  and Cramer's V is used as the effect size.

Because a week has ~80k rows, p-values are nearly always tiny. A feature only
counts as drifted when the p-value is below `alpha` **and** the effect size is
large enough.

## Decision

Retrain when any of these holds:

- `force_retrain` is true.
- Either target distribution drifted (`avg_traffic_index` class target or
  `traffic_index_next_observation`): `p < 0.01` and `V >= 0.03`.
- At least 3 of the 8 decision features drifted: `p < 0.01` and `V >= 0.03`.

Decision features: `avg_traffic_index`, `avg_traffic_index_week_ago`,
`avg_jams_count`, `avg_jams_delay`, `avg_mins_delay`,
`avg_travel_time_live`, `avg_travel_time_historic`,
`avg_traffic_index_change`.

`hour_of_day`, `day_of_week`, `lag_1..3` and `total_observations` are reported
but excluded from the decision. A complete week always contains every hour and
weekday, the lags duplicate `avg_traffic_index`, and `total_observations` is
constant in the current gold table.

Target bins use fixed edges `q33 = 8` and `q67 = 28`, so the class definition
does not move every week.

## Outputs

- `drift_report.json`: threshold settings, per-feature scores, windows,
  decision reasons, and the submitted retrain job name.
- `drift_scores.csv`: the same per-feature scores in tabular form.
- `reference_distribution.json`: bin edges and counts for reproducibility.

## Permissions

The gate step is configured with `identity: user_identity`. Inside the job,
`drift_gate.py` authenticates with `AzureMLOnBehalfOfCredential`, so the
retrain pipeline is submitted as the person who submitted the gate job (or who
created the schedule). No role assignment on the compute managed identity is
needed.

Requirements:

- The submitter (and the schedule author) needs permission to submit jobs and
  read the `gold_traffic_ds` datastore (`Storage Blob Data Reader` on the
  storage account), because the gate input is mounted with the user identity.
- Keep that permission. A schedule always submits jobs as its author, even when
  the jobs themselves use a managed identity. If the author loses access, the
  schedule stops triggering jobs.
- The retrain pipeline still runs under the compute managed identity, so it
  needs its usual storage access (`Storage Blob Data Reader` on the storage
  account).

`scripts/setup_drift_gate.ps1` does not create role assignments.

## Run

```powershell
# Register environment/components (does not touch schedules)
.\scripts\setup_drift_gate.ps1

# Dry-run the latest complete week without submitting anything
.\scripts\run_drift_gate.ps1 -DryRun -Wait

# Force a real submission to verify the whole path
.\scripts\run_drift_gate.ps1 -Force -Wait

# Real run for the latest complete week
.\scripts\run_drift_gate.ps1 -Wait

# Activate the weekly schedule (disables traffic-retrain-weekly)
.\scripts\setup_drift_gate.ps1 -CreateSchedule
```

The gold table is a rolling window of roughly five to six weeks, so an older
week such as `2025-12-22` only exists in a local historical snapshot. For a
local test use:

```powershell
python components\drift_gate\drift_gate.py `
  --raw_data traffic-ml\data\model_df.parquet `
  --drift_report .\drift-reports\local `
  --current_week 2025-12-22 --dry_run true
```

Manual/forced retraining still exists in `scripts/run_retrain.ps1`, but it
bypasses the gate.
