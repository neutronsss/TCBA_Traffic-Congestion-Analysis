
$ErrorActionPreference = "Stop"

$models = @(
    @{
        Name = "traffic-xgboost-regressor"
        Path = "models/xgboost_regressor.pkl"
        Description = "XGBoost model for predicting next traffic index"
    },
    @{
        Name = "traffic-xgboost-classifier"
        Path = "models/xgboost_classifier.pkl"
        Description = "XGBoost model for traffic condition classification"
    },
    @{
        Name = "traffic-kmeans"
        Path = "models/kmeans_model.pkl"
        Description = "K-Means model for city traffic segmentation"
    },
    @{
        Name = "traffic-kmeans-scaler"
        Path = "models/kmeans_scaler.pkl"
        Description = "Scaler for K-Means input features"
    },
    @{
        Name = "traffic-label-encoder"
        Path = "models/label_encoder.pkl"
        Description = "Label encoder for traffic classes"
    }
)

foreach ($model in $models) {
    Write-Host "Registering $($model.Name)..."

    az ml model create `
        --name $model.Name `
        --path $model.Path `
        --type custom_model `
        --description $model.Description `
        --output table

    if ($LASTEXITCODE -ne 0) {
        throw "Failed to register $($model.Name)"
    }
}

Write-Host "All model registrations completed."
