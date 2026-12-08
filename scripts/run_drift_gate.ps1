param(
    [string]$CurrentWeek = "latest",
    [switch]$DryRun,
    [switch]$Force,
    [switch]$Wait,
    [string]$ReportDir = "",
    [string]$SubscriptionId = "3510581a-663b-4789-9da5-5f6371bd3d51",
    [string]$ResourceGroup = "Project_TCBA",
    [string]$Workspace = "ml_kelompok4tcba"
)

$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
$pipelineFile = Join-Path $Root "pipelines\drift_gate.yml"

$setArguments = @()
if ($CurrentWeek -ne "latest") {
    $setArguments += "inputs.current_week=$CurrentWeek"
}
if ($DryRun) {
    $setArguments += "inputs.dry_run=true"
}
if ($Force) {
    $setArguments += "inputs.force_retrain=true"
}

$jobArguments = @(
    "ml", "job", "create",
    "--file", $pipelineFile,
    "--resource-group", $ResourceGroup,
    "--workspace-name", $Workspace,
    "--only-show-errors",
    "--query", "name", "-o", "tsv"
)
if ($setArguments.Count -gt 0) {
    $jobArguments += @("--set") + $setArguments
}

Write-Host "=== Submitting drift gate (week=$CurrentWeek dry_run=$($DryRun.IsPresent) force=$($Force.IsPresent)) ==="
$job = & az @jobArguments
if ($LASTEXITCODE -ne 0) {
    throw "Failed to submit the drift gate job"
}
$job = "$job".Trim()
Write-Host "Job: $job"

if (-not $Wait) {
    Write-Host "The job runs in the background. Use -Wait to block until it finishes."
    exit 0
}

$elapsed = 0
$status = "NotStarted"
while ($status -notin @("Completed", "Failed", "Canceled")) {
    Start-Sleep -Seconds 30
    $elapsed += 30
    $status = & az ml job show `
        --name $job `
        --resource-group $ResourceGroup `
        --workspace-name $Workspace `
        --only-show-errors `
        --query status -o tsv 2>$null
    $status = "$status".Trim()
    Write-Host "  status=$status ($elapsed s)"
}

if ($status -ne "Completed") {
    throw "Drift gate job $job finished with status $status"
}

if ([string]::IsNullOrWhiteSpace($ReportDir)) {
    $ReportDir = Join-Path $Root "drift-reports\$job"
}
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null

# The report is a named output of the child step job, not of the pipeline job.
$childJob = & az ml job list `
    --parent-job-name $job `
    --resource-group $ResourceGroup `
    --workspace-name $Workspace `
    --query "[0].name" -o tsv 2>$null
$childJob = "$childJob".Trim()
if ([string]::IsNullOrWhiteSpace($childJob)) {
    throw "Could not find the drift_gate step job for pipeline $job"
}
Write-Host "Step job : $childJob"

& az ml job download `
    --name $childJob `
    --output-name drift_report `
    --download-path $ReportDir `
    --resource-group $ResourceGroup `
    --workspace-name $Workspace `
    --only-show-errors 2>$null

$reportFile = Get-ChildItem -Path $ReportDir -Recurse -Filter drift_report.json -ErrorAction SilentlyContinue |
    Select-Object -First 1
if ($reportFile) {
    $reportPath = $reportFile.FullName
    $report = Get-Content $reportPath -Raw | ConvertFrom-Json
    Write-Host ""
    Write-Host "Current week : $($report.windows.current_week)"
    Write-Host "Reference    : $($report.windows.reference_weeks -join ', ')"
    Write-Host "Rows         : $($report.data.rows_total)"
    Write-Host "Identity     : $($report.identity_mode)"
    Write-Host "Retrain      : $($report.decision.retrain_recommended)"
    Write-Host "Reasons      : $($report.decision.reasons -join ', ')"
    Write-Host "Submitted    : $($report.submitted_retrain_job)"
    Write-Host "Report       : $reportPath"
}
else {
    Write-Warning "drift_report.json was not downloaded to $ReportDir"
}
