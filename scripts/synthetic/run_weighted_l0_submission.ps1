param(
    [ValidateSet("sensitivity", "controls3", "primary", "all")]
    [string]$Stage = "all",
    [double]$PrimaryAlpha = 0.05,
    [string]$Alphas = "0,0.02,0.05,0.1,0.2,0.3,0.5,0.75,1.0",
    [string]$SensitivityGraphs = "large_0,large_1,large_2,large_3,large_4,large_5,large_6,large_7,large_8,large_9",
    [string]$ControlGraphIds = "large_0,large_1,large_2,large_3,large_4,large_5,large_6,large_7,large_8,large_9",
    [string]$ResultsRoot = "synthetic_results",
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"

$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root

$PenaltyMode = "weighted_l0"

$otherPython = Get-Process python -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -eq $PythonExe }
if ($otherPython) {
    $ids = ($otherPython.Id -join ", ")
    throw "Another spot-reproduction Python process is running (PID: $ids). Wait for it to finish before starting this script."
}

$env:PYTHONPATH = "$root;scripts\synthetic"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:SURVIVAL_SPOT_MODEL_ROOT = "$root\frozen_spot_baseline\model"
Remove-Item Env:\SURVIVAL_SPOT_LIGHTWEIGHT_SMOKE -ErrorAction SilentlyContinue

New-Item -ItemType Directory -Force -Path "$ResultsRoot\logs", "$ResultsRoot\summary", "$ResultsRoot\reports", "$ResultsRoot\submission_checkpoints" | Out-Null

function Invoke-PythonLogged {
    param(
        [string[]]$Arguments,
        [string]$LogPath
    )

    $stdoutPath = "$LogPath.stdout"
    $stderrPath = "$LogPath.stderr"
    Remove-Item -LiteralPath $LogPath, $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue

    $process = Start-Process `
        -FilePath $PythonExe `
        -ArgumentList $Arguments `
        -WorkingDirectory $root `
        -RedirectStandardOutput $stdoutPath `
        -RedirectStandardError $stderrPath `
        -Wait `
        -PassThru `
        -NoNewWindow

    Set-Content -LiteralPath $LogPath -Value ("COMMAND: " + $PythonExe + " " + ($Arguments -join " "))
    Add-Content -LiteralPath $LogPath -Value ("EXIT_CODE: " + $process.ExitCode)
    Add-Content -LiteralPath $LogPath -Value ""
    Add-Content -LiteralPath $LogPath -Value "===== STDOUT ====="
    if (Test-Path $stdoutPath) {
        Get-Content -LiteralPath $stdoutPath | Add-Content -LiteralPath $LogPath
    }
    Add-Content -LiteralPath $LogPath -Value ""
    Add-Content -LiteralPath $LogPath -Value "===== STDERR ====="
    if (Test-Path $stderrPath) {
        Get-Content -LiteralPath $stderrPath | Add-Content -LiteralPath $LogPath
    }

    return [int]$process.ExitCode
}

function Invoke-Grid {
    param(
        [string]$Mode,
        [string]$LogName,
        [string[]]$ExtraArgs = @()
    )

    $logPath = Join-Path "$ResultsRoot\logs" $LogName
    $argsList = @(
        "scripts\synthetic\run_survival_spot_grid.py",
        "--mode", $Mode,
        "--frozen-root", "frozen_spot_baseline",
        "--results-root", $ResultsRoot,
        "--fusion", "linear",
        "--calibration", "quantile",
        "--penalty-mode", $PenaltyMode,
        "--penalty-gamma", "1.0",
        "--max-iter", "100",
        "--num-restarts", "1",
        "--primary-alpha", "$PrimaryAlpha",
        "--control-alpha", "$PrimaryAlpha"
    ) + $ExtraArgs

    $started = Get-Date
    Write-Host ("starting_mode={0} log={1}" -f $Mode, $logPath)
    $exit = Invoke-PythonLogged -Arguments $argsList -LogPath $logPath
    $elapsed = ((Get-Date) - $started).TotalMinutes
    Write-Host ("finished_mode={0} exit_code={1} elapsed_min={2:N2}" -f $Mode, $exit, $elapsed)
    if ($exit -ne 0) {
        throw "Grid mode failed or incomplete: $Mode. Completed rows are saved; inspect $logPath."
    }
}

function Collect-Results {
    $logPath = Join-Path "$ResultsRoot\logs" "weighted_l0_collect.log"
    $argsList = @(
        "scripts\synthetic\collect_synthetic_results.py",
        "--mode", "formal_10graph",
        "--raw-dir", "$ResultsRoot\raw",
        "--out-dir", "$ResultsRoot\summary",
        "--report-dir", "$ResultsRoot\reports",
        "--fixed-alpha", "$PrimaryAlpha",
        "--penalty-mode", $PenaltyMode
    )
    $exit = Invoke-PythonLogged -Arguments $argsList -LogPath $logPath
    if ($exit -ne 0) {
        throw "Result collection failed; inspect $logPath."
    }
}

function Save-Checkpoint {
    param([string]$Name)
    $destination = "$ResultsRoot\submission_checkpoints\$Name"
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    foreach ($file in @(
        "$ResultsRoot\raw\survival_spot_alpha_raw.csv",
        "$ResultsRoot\raw\survival_spot_failures.csv",
        "$ResultsRoot\summary\paired_spot_comparison.csv",
        "$ResultsRoot\summary\global_structure_summary.csv",
        "$ResultsRoot\summary\module_structure_summary.csv",
        "$ResultsRoot\summary\alpha_sensitivity_summary.csv",
        "$ResultsRoot\summary\ablation_summary.csv",
        "$ResultsRoot\reports\synthetic_experiment_report.md"
    )) {
        if (Test-Path $file) {
            Copy-Item -LiteralPath $file -Destination $destination -Force
        }
    }
    Get-ChildItem -LiteralPath $destination -File |
        Get-FileHash -Algorithm SHA256 |
        Select-Object Path, Hash |
        Export-Csv "$destination\sha256_manifest.csv" -NoTypeInformation
    Write-Host "saved_checkpoint=$destination"
}

Write-Host ("weighted_l0_submission_start=" + (Get-Date).ToString("o"))
Write-Host ("stage={0} primary_alpha={1} alphas={2} sensitivity_graphs={3} control_graphs={4}" -f $Stage, $PrimaryAlpha, $Alphas, $SensitivityGraphs, $ControlGraphIds)

Write-Host "running_preflight=large_0"
$preflightExit = Invoke-PythonLogged -Arguments @(
    "scripts\synthetic\preflight_submission.py",
    "--frozen-root", "frozen_spot_baseline",
    "--results-root", $ResultsRoot,
    "--graph-id", "large_0"
) -LogPath (Join-Path "$ResultsRoot\logs" "weighted_l0_preflight.log")
if ($preflightExit -ne 0) {
    throw "Preflight failed; inspect $ResultsRoot\logs\weighted_l0_preflight.log."
}

if ($Stage -in @("sensitivity", "all")) {
    Invoke-Grid "sensitivity_3graph" "weighted_l0_01_sensitivity.log" @(
        "--sensitivity-graphs", $SensitivityGraphs,
        "--alphas", $Alphas
    )
    Collect-Results
    Save-Checkpoint ("weighted_l0_01_sensitivity_alpha_{0}" -f $PrimaryAlpha)
}

if ($Stage -in @("controls3", "all")) {
    Invoke-Grid "controls_10graph" "weighted_l0_02_controls3.log" @(
        "--graph-ids", $ControlGraphIds
    )
    Collect-Results
    Save-Checkpoint ("weighted_l0_02_controls3_alpha_{0}" -f $PrimaryAlpha)
}

if ($Stage -in @("primary", "all")) {
    Invoke-Grid "primary_10graph" "weighted_l0_03_primary.log"
    Collect-Results
    Save-Checkpoint ("weighted_l0_03_primary_alpha_{0}" -f $PrimaryAlpha)
}

Write-Host ("weighted_l0_submission_end=" + (Get-Date).ToString("o"))
