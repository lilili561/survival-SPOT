param(
    [string]$RepoRoot = (Get-Location).Path,
    [string]$TcgaRoot = (Join-Path (Get-Location).Path "TCGA data"),
    [string]$OutRoot = (Join-Path (Get-Location).Path "TCGA_real_results"),
    [string]$GeneSymbolMap = (Join-Path (Get-Location).Path "results\tcga\gene_resources\hgnc_ensembl_symbol_map.csv"),
    [string]$Cohorts = "",
    [int]$GeneCount = 300,
    [int]$CandidatePool = 1500,
    [int]$TopEdges = 200,
    [int]$TopGenes = 100,
    [string]$Alphas = "0,0.02,0.05,0.1,0.2",
    [ValidateSet("auto", "ml4s", "corr")]
    [string]$SpotEngine = "auto",
    [ValidateSet(1, 2)]
    [int]$SpotOrder = 1,
    [ValidateSet("auto", "lifelines", "fallback")]
    [string]$CoxMethod = "lifelines",
    [ValidateSet("auto", "lifelines", "fallback")]
    [string]$RiskCoxMethod = "lifelines",
    [int]$RandomPriorRepeats = 5,
    [switch]$RequireLifelinesCox,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$PythonExe = Join-Path $env:USERPROFILE ".conda\envs\spot-reproduction\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) {
    $PythonExe = "python"
}

$ScriptPath = Join-Path $PSScriptRoot "run_tcga_real_validation.py"
if (-not (Test-Path -LiteralPath $ScriptPath)) {
    throw "Missing Python script: $ScriptPath"
}

$env:PYTHONPATH = "$RepoRoot;$RepoRoot\scripts\synthetic"
$env:MPLBACKEND = "Agg"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:SURVIVAL_SPOT_MODEL_ROOT = "$RepoRoot\frozen_spot_baseline\model"

$argsList = @(
    $ScriptPath,
    "--repo-root", $RepoRoot,
    "--tcga-root", $TcgaRoot,
    "--out-root", $OutRoot,
    "--gene-symbol-map", $GeneSymbolMap,
    "--gene-count", "$GeneCount",
    "--candidate-pool", "$CandidatePool",
    "--top-edges", "$TopEdges",
    "--top-genes", "$TopGenes",
    "--alphas", $Alphas,
    "--spot-engine", $SpotEngine,
    "--spot-order", "$SpotOrder",
    "--cox-method", $CoxMethod,
    "--risk-cox-method", $RiskCoxMethod,
    "--random-prior-repeats", "$RandomPriorRepeats"
)

if ($Cohorts.Trim().Length -gt 0) {
    $argsList += @("--cohorts", $Cohorts)
}
if ($DryRun) {
    $argsList += "--dry-run"
}
if ($RequireLifelinesCox) {
    $argsList += "--require-lifelines-cox"
}

Write-Host "tcga_real_validation_start=$(Get-Date -Format o)"
Write-Host "repo_root=$RepoRoot"
Write-Host "tcga_root=$TcgaRoot"
Write-Host "out_root=$OutRoot"
Write-Host "gene_symbol_map=$GeneSymbolMap"
Write-Host "cohorts=$Cohorts"
Write-Host "gene_count=$GeneCount candidate_pool=$CandidatePool top_edges=$TopEdges top_genes=$TopGenes"
Write-Host "alphas=$Alphas spot_engine=$SpotEngine spot_order=$SpotOrder"
Write-Host "cox_method=$CoxMethod risk_cox_method=$RiskCoxMethod random_prior_repeats=$RandomPriorRepeats require_lifelines_cox=$RequireLifelinesCox"
Write-Host "dry_run=$DryRun"

& $PythonExe @argsList
$exitCode = $LASTEXITCODE
Write-Host "tcga_real_validation_end=$(Get-Date -Format o) exit_code=$exitCode"
exit $exitCode
