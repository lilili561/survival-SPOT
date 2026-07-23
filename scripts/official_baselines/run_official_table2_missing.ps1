[CmdletBinding()]
param(
    [string]$RepoRoot = (Get-Location).Path,
    [string]$PythonExe = "python",
    [string]$Methods = "ICD,M3HC,GPS",
    [int]$GraphCount = 10,
    [int]$IcdTimeout = 7200,
    [int]$M3hcTimeout = 14400,
    [int]$GpsTimeout = 14400,
    [switch]$Preflight,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$RepoRoot;$RepoRoot\scripts\synthetic"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

$runner = Join-Path $PSScriptRoot "run_official_table2_missing.py"
$arguments = @(
    $runner,
    "--repo-root", $RepoRoot,
    "--methods", $Methods,
    "--graph-count", $GraphCount,
    "--icd-timeout", $IcdTimeout,
    "--m3hc-timeout", $M3hcTimeout,
    "--gps-timeout", $GpsTimeout
)
if ($Preflight) { $arguments += "--preflight" }
if ($Force) { $arguments += "--force" }

Write-Host "official_table2_rerun_start=$(Get-Date -Format o)"
Write-Host "methods=$Methods graph_count=$GraphCount"
& $PythonExe @arguments
$exitCode = $LASTEXITCODE
Write-Host "official_table2_rerun_end=$(Get-Date -Format o) exit_code=$exitCode"
exit $exitCode
