# 启动本地 Ollama 服务，并强制把模型和临时文件保存在 D 盘（避免占用 C 盘空间）
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$OllamaExe = Join-Path $RootDir "ollama\ollama.exe"
$ModelsDir = Join-Path $RootDir "models\ollama"
$TmpDir = Join-Path $RootDir "models\tmp"

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

$env:OLLAMA_MODELS = $ModelsDir
$env:OLLAMA_TMPDIR = $TmpDir
$env:OLLAMA_HOST = "127.0.0.1:11434"

Write-Host "[INFO] OLLAMA_MODELS = $env:OLLAMA_MODELS"
Write-Host "[INFO] Starting Ollama on http://$env:OLLAMA_HOST ..."
& $OllamaExe serve
