# Runs the four comparison models one after another on the cached features
# (no re-extraction). Start it only after the full_model run has finished.
#   powershell -ExecutionPolicy Bypass -File .\run_remaining_modes.ps1

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
$py = "C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe"
$modes = @("concat_fusion", "late_fusion", "text_only", "audio_only")

# 1. Refuse to start while another training run is still going (not enough RAM for two)
if (Get-ChildItem -Path . -Filter ".temp_fold_*.pth" -ErrorAction SilentlyContinue) {
    Write-Host "A training run is still in progress (.temp_fold_*.pth exists). Wait for it to finish, then run this again." -ForegroundColor Yellow
    exit 1
}

# 2. The full_model run started before the per-mode file names existed, so it wrote
#    generic names. Give them the _full_model suffix so later runs never overwrite them.
if ((Test-Path "multimodal_metadata.json") -and -not (Test-Path "multimodal_metadata_full_model.json")) {
    $meta = Get-Content "multimodal_metadata.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($meta.ablation_mode -eq "full_model") {
        $pairs = @{
            "multimodal_metadata.json" = "multimodal_metadata_full_model.json"
            "training_curves.png"      = "training_curves_full_model.png"
            "confusion_matrix.png"     = "confusion_matrix_full_model.png"
            "tsne_clusters.png"        = "tsne_clusters_full_model.png"
            "attention_heatmap.png"    = "attention_heatmap_full_model.png"
        }
        foreach ($src in $pairs.Keys) {
            if (Test-Path $src) {
                Rename-Item -Path $src -NewName $pairs[$src]
                Write-Host "Renamed $src -> $($pairs[$src])"
            }
        }
    }
}

New-Item -ItemType Directory -Force -Path "logs" | Out-Null
$env:PYTHONUNBUFFERED = "1"

foreach ($m in $modes) {
    $log = "logs\train_$m.log"
    $start = Get-Date
    Write-Host ""
    Write-Host "==== $m started at $($start.ToString('HH:mm')) (log: $log) ====" -ForegroundColor Cyan
    & $py -u train.py --ablation_mode $m 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
    $mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "==== $m FAILED after $mins min (exit $LASTEXITCODE). See $log ====" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "==== $m finished in $mins min ====" -ForegroundColor Green
}

Write-Host ""
Write-Host "All four comparison runs finished. Building results tables + McNemar tests..." -ForegroundColor Green
& $py -u make_results.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "logs\make_results.log"
Write-Host ""
Write-Host "Done. Paper tables are in the results\ folder (results_table.md/.tex, per_class_f1.md, mcnemar.md)." -ForegroundColor Green
