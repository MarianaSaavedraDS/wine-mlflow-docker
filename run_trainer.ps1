# run_trainer.ps1

param(
  [string]$Mode = "default"
)

if ($Mode -eq "default") {
  Write-Output "Running trainer with default env vars: N_TRIALS=20, CV_FOLDS=5, CV_N_JOBS=1"
  $env:N_TRIALS = "20"
  $env:CV_FOLDS = "5"
  $env:CV_N_JOBS = "1"
} elseif ($Mode -eq "high_trials") {
  Write-Output "Running trainer with high trials: N_TRIALS=50, CV_FOLDS=10, CV_N_JOBS=4"
  $env:N_TRIALS = "50"
  $env:CV_FOLDS = "10"
  $env:CV_N_JOBS = "4"
} else {
  Write-Error "Unknown mode: $Mode"
  exit 1
}

docker-compose up --build trainer
