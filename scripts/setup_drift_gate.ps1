param(
    [string]$SubscriptionId = "3510581a-663b-4789-9da5-5f6371bd3d51",
    [string]$ResourceGroup = "Project_TCBA",
    [string]$Workspace = "ml_kelompok4tcba",
    [switch]$CreateSchedule
)

$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $Root "environments\drift_env.yml"
$scheduleFile = Join-Path $Root "schedules\drift_gate_schedule.yml"

$components = @(
    @{ Name = "prep_data"; File = "components\prep_data\component.yml" },
    @{ Name = "train_regressor"; File = "components\train_regressor\component.yml" },
    @{ Name = "train_classifier"; File = "components\train_classifier\component.yml" },
    @{ Name = "train_kmeans"; File = "components\train_kmeans\component.yml" },
    @{ Name = "drift_gate"; File = "components\drift_gate\component.yml" }
)

function Invoke-Az {
    param([string[]]$Arguments)
    & az @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "az $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

function Test-AmlAsset {
    param([string[]]$Arguments)
    & az @Arguments --only-show-errors 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

Write-Host "=== Using subscription $SubscriptionId ==="
Invoke-Az @("account", "set", "--subscription", $SubscriptionId)

Write-Host "=== Registering environment traffic-drift-env:1 ==="
$envExists = Test-AmlAsset @(
    "ml", "environment", "show",
    "--name", "traffic-drift-env", "--version", "1",
    "--resource-group", $ResourceGroup,
    "--workspace-name", $Workspace
)
if ($envExists) {
    Write-Host "  already registered"
}
else {
    Invoke-Az @(
        "ml", "environment", "create",
        "--file", $envFile,
        "--resource-group", $ResourceGroup,
        "--workspace-name", $Workspace,
        "--only-show-errors"
    )
}

Write-Host "=== Registering components ==="
foreach ($component in $components) {
    $componentFile = Join-Path $Root $component.File
    $version = (
        Select-String -Path $componentFile -Pattern '^version:\s*(.+)$' |
            Select-Object -First 1
    ).Matches[0].Groups[1].Value.Trim()

    $componentExists = Test-AmlAsset @(
        "ml", "component", "show",
        "--name", $component.Name, "--version", $version,
        "--resource-group", $ResourceGroup,
        "--workspace-name", $Workspace
    )
    if ($componentExists) {
        Write-Host "  $($component.Name):$version already registered"
        continue
    }

    Write-Host "  $($component.Name):$version"
    Invoke-Az @(
        "ml", "component", "create",
        "--file", $componentFile,
        "--resource-group", $ResourceGroup,
        "--workspace-name", $Workspace,
        "--only-show-errors"
    )
}

Write-Host "=== Identity ==="
Write-Host "  The gate step uses identity: user_identity (on-behalf-of the submitter)."
Write-Host "  The compute managed identity therefore needs no workspace role."

if (-not $CreateSchedule) {
    Write-Host "=== Schedules left unchanged (pass -CreateSchedule to activate) ==="
}
else {
    Write-Host "=== Disabling the old direct retrain schedule ==="
    & az ml schedule disable --name traffic-retrain-weekly `
        --resource-group $ResourceGroup `
        --workspace-name $Workspace `
        --only-show-errors 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  traffic-retrain-weekly was not found or is already disabled."
    }

    Write-Host "=== Creating/updating the weekly drift gate schedule ==="
    Invoke-Az @(
        "ml", "schedule", "create",
        "--file", $scheduleFile,
        "--resource-group", $ResourceGroup,
        "--workspace-name", $Workspace,
        "--only-show-errors",
        "--no-wait"
    )
    Write-Host "  Schedule traffic-drift-gate-weekly: Monday 08:00 WIB"
}

Write-Host ""
Write-Host "Drift gate setup finished."
Write-Host "Test it with:"
Write-Host "  .\scripts\run_drift_gate.ps1 -DryRun -Wait"
Write-Host "  .\scripts\run_drift_gate.ps1 -Force -Wait"
Write-Host "Then enable real submissions by dropping -DryRun."
Write-Host "Activate the weekly schedule with: .\scripts\setup_drift_gate.ps1 -CreateSchedule"
