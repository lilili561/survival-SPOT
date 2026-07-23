[CmdletBinding()]
param(
    [string]$RepoRoot = (Get-Location).Path,
    [string]$PythonExe = "python",
    [string]$MatlabExe = "C:\Program Files\MATLAB\R2025a\bin\matlab.exe",
    [string]$VendorRoot = "",
    [switch]$Refresh
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if ([string]::IsNullOrWhiteSpace($VendorRoot)) {
    $VendorRoot = Join-Path $RepoRoot "third_party\table2_official"
}

function Write-Stage([string]$Message) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$stamp] $Message"
}

function Assert-File([string]$Path, [string]$Label) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Label was not found: $Path"
    }
}

function Get-GitExe {
    $git = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($null -eq $git) {
        throw "git.exe was not found on PATH. Install Git for Windows first."
    }
    return $git.Source
}

function Install-Repository {
    param(
        [string]$Name,
        [string]$Url,
        [string]$Branch
    )

    $destination = Join-Path $VendorRoot $Name
    if (Test-Path -LiteralPath $destination) {
        if (-not (Test-Path -LiteralPath (Join-Path $destination ".git"))) {
            throw "Existing path is not a Git repository: $destination"
        }
        if ($Refresh) {
            Write-Stage "Refreshing $Name"
            & $script:GitExe -C $destination fetch --depth 1 origin $Branch
            if ($LASTEXITCODE -ne 0) { throw "git fetch failed for $Name" }
            & $script:GitExe -C $destination checkout --detach FETCH_HEAD
            if ($LASTEXITCODE -ne 0) { throw "git checkout failed for $Name" }
        }
        else {
            Write-Stage "Reusing existing $Name"
        }
    }
    else {
        Write-Stage "Cloning $Name"
        & $script:GitExe clone --depth 1 --branch $Branch $Url $destination
        if ($LASTEXITCODE -ne 0) { throw "git clone failed for $Name" }
    }

    $commit = (& $script:GitExe -C $destination rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($commit)) {
        throw "Could not determine the commit for $Name"
    }
    return [pscustomobject]@{
        method = $Name
        repository = $Url
        branch = $Branch
        commit = $commit
        local_path = $destination
    }
}

Assert-File -Path $PythonExe -Label "Python executable"
Assert-File -Path $MatlabExe -Label "MATLAB executable"
Assert-File -Path (Join-Path $RepoRoot "frozen_spot_baseline\table2_spot_baseline.csv") -Label "Frozen SPOT baseline"
Assert-File -Path (Join-Path $RepoRoot "frozen_spot_baseline\data\test\large_0\X.npy") -Label "Synthetic benchmark data"

$script:GitExe = Get-GitExe
New-Item -ItemType Directory -Path $VendorRoot -Force | Out-Null

$sources = @()
$sources += Install-Repository -Name "causality-lab" -Url "https://github.com/IntelLabs/causality-lab.git" -Branch "main"
$sources += Install-Repository -Name "M3HC" -Url "https://github.com/mensxmachina/M3HC.git" -Branch "master"
$sources += Install-Repository -Name "gps_uai2022" -Url "https://github.com/tomc-ghub/gps_uai2022.git" -Branch "main"

Assert-File -Path (Join-Path $VendorRoot "causality-lab\causal_discovery_algs\icd.py") -Label "Official ICD implementation"
Assert-File -Path (Join-Path $VendorRoot "M3HC\m3hc_example.m") -Label "Official M3HC example"
Assert-File -Path (Join-Path $VendorRoot "M3HC\mmmhcSearchMag.m") -Label "Official M3HC implementation"
Assert-File -Path (Join-Path $VendorRoot "gps_uai2022\Test_runGPS.m") -Label "Official GPS example"
Assert-File -Path (Join-Path $VendorRoot "gps_uai2022\Run_GPS.m") -Label "Official GPS implementation"

Write-Stage "Installing ICD package into spot-reproduction"
& $PythonExe -m pip install --disable-pip-version-check --no-input -e (Join-Path $VendorRoot "causality-lab")
if ($LASTEXITCODE -ne 0) { throw "ICD package installation failed" }

Write-Stage "Checking ICD imports"
& $PythonExe -c "from causal_discovery_algs.icd import LearnStructICD; from causal_discovery_utils.cond_indep_tests import CondIndepParCorr; print('ICD_IMPORT_OK')"
if ($LASTEXITCODE -ne 0) { throw "ICD import check failed" }

$manifestCsv = Join-Path $VendorRoot "official_baseline_sources_manifest.csv"
$sources | Export-Csv -LiteralPath $manifestCsv -NoTypeInformation -Encoding UTF8

$preflight = [ordered]@{
    created_at = (Get-Date).ToString("o")
    repo_root = (Resolve-Path -LiteralPath $RepoRoot).Path
    vendor_root = (Resolve-Path -LiteralPath $VendorRoot).Path
    python_exe = (Resolve-Path -LiteralPath $PythonExe).Path
    matlab_exe = (Resolve-Path -LiteralPath $MatlabExe).Path
    source_manifest = $manifestCsv
    status = "ready_for_adapter_validation"
}
$preflightPath = Join-Path $VendorRoot "official_baseline_preflight.json"
$preflight | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $preflightPath -Encoding UTF8

Write-Stage "OFFICIAL_BASELINES_SETUP_OK"
Write-Host "vendor_root=$VendorRoot"
Write-Host "manifest=$manifestCsv"
Write-Host "preflight=$preflightPath"
