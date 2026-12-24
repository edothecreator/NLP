param([string]$Model = "", [int]$Port = 11434)
if (-not $Model) {
    $Model = (Get-Content -LiteralPath (Join-Path $PSScriptRoot "..\src\ollama_model.txt") -First 1).Trim()
}

$ErrorActionPreference = "Stop"
$ProjectPath = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Runtime = Join-Path $ProjectPath ".ollama\runtime\ollama.exe"
if (-not (Test-Path -LiteralPath $Runtime)) {
    $Runtime = (Get-Command ollama -ErrorAction Stop).Source
}
$env:OLLAMA_MODELS = Join-Path $ProjectPath ".ollama\models"
$env:OLLAMA_HOST = "127.0.0.1:$Port"
$env:OLLAMA_NO_CLOUD = "1"
$env:OLLAMA_CONTEXT_LENGTH = "8192"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:GGML_VK_VISIBLE_DEVICES = "-1"
$LocalOllamaPath = Join-Path $ProjectPath ".ollama"
New-Item -ItemType Directory -Path $LocalOllamaPath -Force | Out-Null
$Endpoint = "http://$env:OLLAMA_HOST/api/version"

function Test-OllamaRunning {
    try {
        $null = Invoke-RestMethod -Uri $Endpoint -TimeoutSec 2
        return $true
    } catch {
        return $false
    }
}

if (-not (Test-OllamaRunning)) {
    $Server = Start-Process -FilePath $Runtime -ArgumentList "serve" -WorkingDirectory $ProjectPath `
        -RedirectStandardOutput (Join-Path $LocalOllamaPath "server.out.log") `
        -RedirectStandardError (Join-Path $LocalOllamaPath "server.err.log") -WindowStyle Hidden -PassThru
    for ($Attempt = 0; $Attempt -lt 25 -and -not (Test-OllamaRunning); $Attempt++) {
        if ($Server.HasExited) { break }
        Start-Sleep -Milliseconds 350
    }
    if (-not (Test-OllamaRunning)) {
        throw "Ollama did not start. See .ollama/server.err.log."
    }
}

$ModelList = Invoke-RestMethod -Uri "http://$env:OLLAMA_HOST/api/tags" -TimeoutSec 5
if ($Model -notin $ModelList.models.name) {
    & $Runtime pull $Model
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Output "Ollama is ready at $env:OLLAMA_HOST with $Model."
}
exit 0
