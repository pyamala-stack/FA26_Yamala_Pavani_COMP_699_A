
param(
    [string[]]$Models = @("resnet50", "densenet121"),
    [int]$Epochs = 2,
    [int]$BatchSize = 8,
    [double]$LearningRate = 0.0001,
    [int]$Seed = 42,
    [int]$NumWorkers = 0,
    [switch]$NoPretrained,
    [switch]$UnfreezeBackbone
)

$ErrorActionPreference = "Stop"

Write-Host "========================================="
Write-Host "CHEST X-RAY MODEL TRAINING EXPERIMENTS"
Write-Host "========================================="

Write-Host "Models: $($Models -join ', ')"
Write-Host "Epochs: $Epochs"
Write-Host "Batch size: $BatchSize"
Write-Host "Learning rate: $LearningRate"
Write-Host "Random seed: $Seed"
Write-Host "Workers: $NumWorkers"

$PythonArgs = @(
    "-m",
    "src.training.trainer",
    "--models"
)

$PythonArgs += $Models

$PythonArgs += @(
    "--epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--learning-rate", "$LearningRate",
    "--seed", "$Seed",
    "--num-workers", "$NumWorkers"
)

if ($NoPretrained) {
    $PythonArgs += "--no-pretrained"
}

if ($UnfreezeBackbone) {
    $PythonArgs += "--unfreeze-backbone"
}

Write-Host "`nStarting training..." -ForegroundColor Cyan

python @PythonArgs

if ($LASTEXITCODE -ne 0) {
    throw "Training experiments failed. Python exit code: $LASTEXITCODE"
}

Write-Host "`nAll requested experiments completed." -ForegroundColor Green
