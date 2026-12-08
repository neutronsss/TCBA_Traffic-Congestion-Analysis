param(
    [Parameter(Mandatory = $true)][string]$JobName,
    [Parameter(Mandatory = $true)][int]$RetrainRound
)

$ErrorActionPreference = "Continue"

$resourceGroup = "Project_TCBA"
$workspace = "ml_kelompok4tcba"

$models = @(
    @{ Name = "traffic-xgboost-regressor"; Output = "regressor_model"; File = "xgboost_regressor.pkl" },
    @{ Name = "traffic-xgboost-classifier"; Output = "classifier_model"; File = "xgboost_classifier.pkl" },
    @{ Name = "traffic-label-encoder"; Output = "classifier_model"; File = "label_encoder.pkl" },
    @{ Name = "traffic-kmeans"; Output = "kmeans_model"; File = "kmeans_model.pkl" },
    @{ Name = "traffic-kmeans-scaler"; Output = "kmeans_model"; File = "kmeans_scaler.pkl" }
)

# The drift gate tags the retrain job with the evidence that triggered it, so
# the registered model can be traced back to a specific drift decision.
$tagArguments = @("retrain_round=$RetrainRound", "pipeline_job=$JobName")
$tagsJson = & az ml job show `
    --name $JobName `
    --resource-group $resourceGroup `
    --workspace-name $workspace `
    --only-show-errors `
    --query tags -o json 2>$null
if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($tagsJson)) {
    $tags = $tagsJson | ConvertFrom-Json
    foreach ($key in @("drift_gate", "drift_current_week", "drift_target_v", "drift_features_drifted", "drift_report_job")) {
        if ($tags.PSObject.Properties.Name -contains $key) {
            $tagArguments += "$key=$($tags.$key)"
        }
    }
}

foreach ($model in $models) {
    $path = "azureml://jobs/$JobName/outputs/$($model.Output)/$($model.File)"
    Write-Host "Registering $($model.Name) from $path"

    $stderrFile = [System.IO.Path]::GetTempFileName()

    az ml model create `
        --name $model.Name `
        --path $path `
        --type custom_model `
        --tags $tagArguments `
        --resource-group $resourceGroup `
        --workspace-name $workspace `
        --only-show-errors `
        --output none 2>$stderrFile

    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Get-Content -LiteralPath $stderrFile | Write-Host
        Remove-Item -LiteralPath $stderrFile -Force
        throw "Failed to register $($model.Name)"
    }
    Remove-Item -LiteralPath $stderrFile -Force
}

Write-Host "All models registered for job $JobName (round $RetrainRound)."
