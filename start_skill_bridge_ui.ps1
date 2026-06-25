# SKILL-Bridge web UI launcher (FastAPI + native frontend)
# Double-click start_skill_bridge_ui.bat or run: .\start_skill_bridge_ui.ps1

param(
    [int]$Port = 0,
    [switch]$SkipDeps
)

$ErrorActionPreference = "Stop"

# --- Edit these paths if your setup differs ---
$ProjectDir  = $PSScriptRoot
$VenvPython  = "D:\esco-venv\Scripts\python.exe"
$ModelPath   = "D:\models\SKILL-Bridge"
$HFHome      = "D:\hf_cache"
$DefaultPort = 7863
$HostBind    = "127.0.0.1"
# ----------------------------------------------

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host ">> $Message" -ForegroundColor Cyan
}

function Stop-ListenerOnPort {
    param([int]$TargetPort)
    $connections = Get-NetTCPConnection -LocalPort $TargetPort -State Listen -ErrorAction SilentlyContinue
    foreach ($conn in $connections) {
        $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
        if ($null -eq $proc) { continue }
        Write-Host "   Stopping $($proc.ProcessName) (PID $($proc.Id)) on port $TargetPort"
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($connections) {
        Start-Sleep -Seconds 2
    }
}

function Test-PortFree {
    param([int]$TargetPort)
    $busy = Get-NetTCPConnection -LocalPort $TargetPort -State Listen -ErrorAction SilentlyContinue
    return -not $busy
}

function Get-AvailablePort {
    param([int]$PreferredPort)
    if (Test-PortFree -TargetPort $PreferredPort) {
        return $PreferredPort
    }
    Stop-ListenerOnPort -TargetPort $PreferredPort
    if (Test-PortFree -TargetPort $PreferredPort) {
        return $PreferredPort
    }
    $maxPort = $PreferredPort + 20
    for ($candidate = $PreferredPort + 1; $candidate -le $maxPort; $candidate++) {
        if (Test-PortFree -TargetPort $candidate) {
            Write-Host "   Port $PreferredPort busy - using $candidate instead" -ForegroundColor Yellow
            return $candidate
        }
    }
    throw "No free port found between $PreferredPort and $maxPort"
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  SKILL-Bridge Web UI" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

if (-not (Test-Path $VenvPython)) {
    throw "Python not found at: $VenvPython. Edit VenvPython in start_skill_bridge_ui.ps1"
}

$configPath = Join-Path $ModelPath "config.json"
if (-not (Test-Path $configPath)) {
    throw "Model not found at: $ModelPath. Download it first or edit ModelPath in start_skill_bridge_ui.ps1"
}

$appPath = Join-Path $ProjectDir "skill_bridge_server.py"
if (-not (Test-Path $appPath)) {
    throw "skill_bridge_server.py not found in: $ProjectDir"
}

$env:HF_HOME = $HFHome
$env:HF_HUB_DISABLE_XET = "1"
$env:NO_PROXY = "localhost,127.0.0.1,0.0.0.0"
$env:no_proxy = "localhost,127.0.0.1,0.0.0.0"
New-Item -ItemType Directory -Force -Path $HFHome | Out-Null

Set-Location $ProjectDir

if (-not $SkipDeps) {
    Write-Step "Checking Python dependencies"
    $reqFile = Join-Path $ProjectDir "requirements_infer.txt"
    & $VenvPython -m pip install -q -r $reqFile
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed. Run: $VenvPython -m pip install -r requirements_infer.txt"
    }
}

if ($Port -gt 0) {
    $usePort = $Port
} else {
    $usePort = $DefaultPort
}

Write-Step "Preparing port $usePort"
$usePort = Get-AvailablePort -PreferredPort $usePort

$appArgs = @(
    $appPath,
    "--4bit",
    "--model", $ModelPath,
    "--host", $HostBind,
    "--port", "$usePort"
)

Write-Step "Starting server (first load ~3-4 min on 6 GB GPU)"
Write-Host "   Model : $ModelPath"
Write-Host "   URL   : http://127.0.0.1:$usePort"
Write-Host ""
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor DarkGray
Write-Host ""

& $VenvPython @appArgs
exit $LASTEXITCODE
