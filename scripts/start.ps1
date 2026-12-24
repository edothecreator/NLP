param([switch]$CheckOnly)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$Python = ".\.venv\Scripts\python.exe"

function Invoke-ProjectPython {
    & $Python -X utf8 @args
    if ($LASTEXITCODE -ne 0) { throw "Echec de Python. Consultez le message ci-dessus." }
}

if (-not (Test-Path -LiteralPath $Python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv .venv
    } elseif (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv venv --seed --python 3.12 .venv
    } else {
        throw "Installez Python 3.12 avec le lanceur py puis relancez Lancer.cmd."
    }
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 requis. Consultez README.md." }
}
& $Python -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(n) is None for n in ['streamlit','gensim','sklearn','tashaphyne','matplotlib']))"
if ($LASTEXITCODE -ne 0) {
    Invoke-ProjectPython -m pip install -r requirements.txt
}
if (-not (Test-Path -LiteralPath "data\external\MYC_DATA_RAW.csv")) {
    Invoke-ProjectPython -m src.datasets --download-myc
}
if (-not (Test-Path -LiteralPath "results\group8\sentiment.joblib")) {
    Write-Output "Premier lancement. Entrainement du classifieur en cours..."
    Invoke-ProjectPython -m src.experiment
}
if (-not (Test-Path -LiteralPath "results\group8\cluster_comparison.csv")) {
    Invoke-ProjectPython -m src.themes
}
$Port = if ($env:DARIJA_OLLAMA_PORT) { [int]$env:DARIJA_OLLAMA_PORT } else { 11434 }
$Model = if ($env:DARIJA_OLLAMA_MODEL) { $env:DARIJA_OLLAMA_MODEL } else { (Get-Content -LiteralPath "src\ollama_model.txt" -First 1).Trim() }
if ((Test-Path -LiteralPath ".ollama\runtime\ollama.exe") -or (Get-Command ollama -ErrorAction SilentlyContinue)) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\ollama-local.ps1" -Port $Port -Model $Model
    if ($LASTEXITCODE -ne 0) { Write-Warning "Ollama indisponible. Mode local sans generation." }
} else {
    Write-Warning "Installez Ollama pour les rapports generatifs. L'analyse locale reste disponible."
}

$Url = "http://127.0.0.1:8501"
$Running = $false
try { $Running = (Invoke-RestMethod -Uri "$Url/_stcore/health" -TimeoutSec 2) -eq "ok" } catch {}
Write-Output "Darija Sentiment Intelligence - $Url"
if ($CheckOnly) { return }
if ($Running) {
    Start-Process -FilePath $Url
} else {
    Invoke-ProjectPython -m streamlit run app.py --server.port 8501 --server.headless false
}
