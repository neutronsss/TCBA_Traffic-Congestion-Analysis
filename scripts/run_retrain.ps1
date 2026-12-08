# Manual/forced retraining. This bypasses the chi-square drift gate.
# Normal operation goes through scripts/run_drift_gate.ps1 (or the weekly
# traffic-drift-gate-weekly schedule), which submits this pipeline only when
# drift is detected.
param(
    [int]$StartRound = 1,
    [int]$EndRound = 3
)

$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
$resourceGroup = "Project_TCBA"
$workspace = "ml_kelompok4tcba"

for ($round = $StartRound; $round -le $EndRound; $round++) {
    Write-Host "=== Retrain round $round ==="

    $job = az ml job create `
        --file "$Root\pipelines\retrain_pipeline.yml" `
        --resource-group $resourceGroup `
        --workspace-name $workspace `
        --only-show-errors `
        --query name -o tsv 2>$null

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create job for round $round"
    }

    $job = $job.Trim()
    Write-Host "Job: $job"

    $status = "NotStarted"
    $elapsed = 0
    $maxWait = 3600

    while ($status -notin @("Completed", "Failed", "Canceled")) {
        Start-Sleep -Seconds 30
        $elapsed += 30
        $status = az ml job show `
            --name $job `
            --resource-group $resourceGroup `
            --workspace-name $workspace `
            --only-show-errors `
            --query status -o tsv 2>$null
        $status = $status.Trim()
        Write-Host "  status=$status ($elapsed s)"

        if ($elapsed -ge $maxWait) {
            throw "Timed out waiting for job $job"
        }
    }

    if ($status -ne "Completed") {
        throw "Job $job finished with status $status"
    }

    & "$Root\model-registration\register_from_job.ps1" -JobName $job -RetrainRound $round
}

Write-Host "Retrain rounds $StartRound through $EndRound completed."
