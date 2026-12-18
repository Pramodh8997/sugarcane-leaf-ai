# Sugarcane Leaf AI: One-Click Execution Pipeline
# Runs corpus builder, RAG indexer, tests, and launches FastAPI & Streamlit

Write-Host "==========================================================" -ForegroundColor Green
Write-Host "  Sugarcane Leaf AI Diagnostic & Explainability Pipeline" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

Set-Location $ProjectDir

# 1. Environment check
Write-Host "[1/5] Checking Python environment..." -ForegroundColor Cyan
if (Get-Command "py" -ErrorAction SilentlyContinue) {
    $PythonCmd = "py -3.10"
} else {
    $PythonCmd = "python"
}

# 2. Build RAG Corpus & Sample Images
Write-Host "[2/5] Building Sugarcane RAG Corpus & Sample Datasets..." -ForegroundColor Cyan
Invoke-Expression "$PythonCmd scripts/build_rag_corpus.py"
Invoke-Expression "$PythonCmd scripts/download_data.py --generate-samples"
Invoke-Expression "$PythonCmd ml/prepare_dataset.py"
Invoke-Expression "$PythonCmd rag/build_index.py"

# 3. Initialize Model Weights if not present
Write-Host "[3/5] Verifying Model Checkpoint..." -ForegroundColor Cyan
Invoke-Expression "$PythonCmd ml/train.py --dry-run"

# 4. Run Test Suite
Write-Host "[4/5] Executing Automated Unit & Integration Tests..." -ForegroundColor Cyan
Invoke-Expression "$PythonCmd -m pytest tests/ -v"

# 5. Launch Instructions
Write-Host "[5/5] Pipeline ready!" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "To start the FastAPI backend:" -ForegroundColor Yellow
Write-Host "  $PythonCmd -m uvicorn backend.main:app --host 127.0.0.1 --port 8000" -ForegroundColor White
Write-Host ""
Write-Host "To start the Streamlit dashboard:" -ForegroundColor Yellow
Write-Host "  $PythonCmd -m streamlit run app/streamlit_app.py --server.port 8501" -ForegroundColor White
Write-Host "==========================================================" -ForegroundColor Green
