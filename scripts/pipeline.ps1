<#
.SYNOPSIS
    GraphGuard AI - PowerShell equivalent of the project Makefile.

.DESCRIPTION
    The development machine may not have GNU make installed. This script
    exposes the exact same targets:

        .\scripts\pipeline.ps1 setup
        .\scripts\pipeline.ps1 download-data
        .\scripts\pipeline.ps1 preprocess
        .\scripts\pipeline.ps1 explore
        .\scripts\pipeline.ps1 train-baseline
        .\scripts\pipeline.ps1 train-gnn
        .\scripts\pipeline.ps1 evaluate
        .\scripts\pipeline.ps1 run
        .\scripts\pipeline.ps1 test
        .\scripts\pipeline.ps1 lint
        .\scripts\pipeline.ps1 clean
        .\scripts\pipeline.ps1 all

    Runs from any working directory (the script anchors itself to the repo
    root of this project).
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet(
        "help", "setup", "download-data", "preprocess", "explore",
        "train-baseline", "train-gnn", "evaluate", "run", "test",
        "lint", "format", "clean", "all"
    )]
    [string]$Target = "help",

    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

function Invoke-Step([string]$Label, [string[]]$CmdArgs) {
    Write-Host ">>> $Label" -ForegroundColor Cyan
    & $Python @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Label' failed with exit code $LASTEXITCODE"
    }
}

switch ($Target) {
    "help" {
        Write-Host "GraphGuard AI - targets:"
        @(
            "setup            install Python dependencies (CPU torch)",
            "download-data    fetch the Elliptic dataset into data/raw/",
            "preprocess       build processed artefacts + statistics",
            "explore          generate EDA figures into outputs/figures/",
            "train-baseline   train Logistic Regression + XGBoost",
            "train-gnn        train GCN + GraphSAGE",
            "evaluate         metrics, plots and experiment report",
            "run              launch Streamlit on http://localhost:8501",
            "test             run the pytest suite",
            "lint             ruff check",
            "format           ruff check --fix + format",
            "clean            remove generated figures/reports/caches",
            "all              preprocess -> explore -> train -> evaluate"
        ) | ForEach-Object { Write-Host "  $_" }
    }
    "setup" {
        Invoke-Step "upgrade pip" @("-m", "pip", "install", "--upgrade", "pip")
        Invoke-Step "install requirements" @("-m", "pip", "install", "-r", "requirements.txt")
    }
    "download-data" { Invoke-Step "download" @("-m", "src.data.download") }
    "preprocess"    { Invoke-Step "preprocess" @("-m", "src.data.preprocessing") }
    "explore"       { Invoke-Step "explore" @("-m", "src.graph.visualization") }
    "train-baseline" { Invoke-Step "train-baseline" @("-m", "src.training.train_baseline") }
    "train-gnn"     { Invoke-Step "train-gnn" @("-m", "src.training.train_gnn") }
    "evaluate"      { Invoke-Step "evaluate" @("-m", "src.training.evaluation") }
    "run"           { Invoke-Step "streamlit" @("-m", "streamlit", "run", "app/app.py") }
    "test"          { Invoke-Step "pytest" @("-m", "pytest", "tests", "-q") }
    "lint"          { Invoke-Step "ruff" @("-m", "ruff", "check", "src", "app", "tests", "scripts") }
    "format" {
        Invoke-Step "ruff check --fix" @("-m", "ruff", "check", "--fix", "src", "app", "tests", "scripts")
        Invoke-Step "ruff format" @("-m", "ruff", "format", "src", "app", "tests", "scripts")
    }
    "clean" {
        Get-ChildItem -Path "outputs/figures" -Filter *.png -ErrorAction SilentlyContinue | Remove-Item -Force
        Get-ChildItem -Path "outputs/reports" -Filter *.md -ErrorAction SilentlyContinue | Remove-Item -Force
        Get-ChildItem -Path . -Directory -Recurse -Filter "__pycache__" -ErrorAction SilentlyContinue |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Item -Recurse -Force ".pytest_cache", ".ruff_cache" -ErrorAction SilentlyContinue
        Write-Host "cleaned generated outputs (models and metrics preserved)" -ForegroundColor Green
    }
    "all" {
        foreach ($step in @("preprocess", "explore", "train-baseline", "train-gnn", "evaluate")) {
            & $PSCommandPath $step -Python $Python
            if ($LASTEXITCODE -ne 0) { throw "pipeline failed at '$step'" }
        }
    }
}
