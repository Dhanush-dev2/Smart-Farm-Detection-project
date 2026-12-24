<#
.SYNOPSIS
    Starts the free SFIDS backend API and exposes it over a free Cloudflare Quick Tunnel.

.DESCRIPTION
    No account, router port forwarding, or credit card is required.
    Cloudflare prints a temporary public HTTPS URL (https://*.trycloudflare.com)
    that forwards straight to your local SFIDS backend.

    Set -ApiKey (recommended!) to protect your public endpoint with X-API-Key auth.

.EXAMPLE
    .\start_backend_and_tunnel.ps1 -ApiKey "my-secret-farm-key"
#>
param(
    [int]$Port = 8000,
    [string]$ApiKey = "",
    [switch]$LocalSound
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot "venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "ERROR: Virtual environment Python not found at $PythonExe" -ForegroundColor Red
    Write-Host "Create it first with: python -m venv venv && .\venv\Scripts\pip install -r requirements.txt"
    exit 1
}

$CloudflaredCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
$CloudflaredPath = if ($CloudflaredCmd) {
    $CloudflaredCmd.Source
} else {
    @(
        "C:\Program Files (x86)\cloudflared\cloudflared.exe",
        "C:\Program Files\cloudflared\cloudflared.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}

if (-not $CloudflaredPath) {
    Write-Host "cloudflared is not installed yet." -ForegroundColor Yellow
    Write-Host "Install it for free with one of these commands:" -ForegroundColor Cyan
    Write-Host "  winget install --id Cloudflare.cloudflared"
    Write-Host "  choco install cloudflared"
    Write-Host "Or download from: https://github.com/cloudflare/cloudflared/releases/latest"
    exit 1
}

# Require or auto-generate an API key so the public tunnel isn't left wide open.
if (-not $ApiKey) {
    if ($env:SFIDS_API_KEY) {
        $ApiKey = $env:SFIDS_API_KEY
    } else {
        $bytes = New-Object byte[] 24
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        $rawKey = [Convert]::ToBase64String($bytes) -replace '[+/=]', ''
        $ApiKey = $rawKey.Substring(0, [Math]::Min(24, $rawKey.Length))
        Write-Host ""
        Write-Host "Generated temporary API key for security:" -ForegroundColor Yellow
        Write-Host "  SFIDS_API_KEY = $ApiKey" -ForegroundColor Green
        Write-Host "Paste this key into Streamlit Settings -> Backend API Service (and your ESP32-CAM)."
        Write-Host ""
    }
}

$env:SFIDS_API_KEY = $ApiKey
$env:SFIDS_PORT = "$Port"
$env:SFIDS_TRIGGER_LOCAL_SOUND = if ($LocalSound) { "true" } else { "false" }

$BackendProc = $null
$AlreadyRunning = $false
try {
    $existing = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
    if ($existing.status -eq "ok") {
        $AlreadyRunning = $true
        Write-Host "Reusing already-running SFIDS Backend API on http://127.0.0.1:$Port ..." -ForegroundColor Green
    }
} catch {
    # Not running yet
}

if (-not $AlreadyRunning) {
    Write-Host "Starting SFIDS Backend API on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    $BackendProc = Start-Process -FilePath $PythonExe `
        -ArgumentList @("run_backend.py", "--host", "127.0.0.1", "--port", "$Port") `
        -WorkingDirectory $ProjectRoot `
        -PassThru `
        -NoNewWindow
}

try {
    $Ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
            if ($resp.status -eq "ok") {
                $Ready = $true
                break
            }
        } catch {
            # Still starting up
        }
    }

    if (-not $Ready) {
        Write-Host "ERROR: Backend did not respond on /api/health in time." -ForegroundColor Red
        exit 1
    }

    Write-Host "Backend is ready! Opening free Cloudflare Quick Tunnel..." -ForegroundColor Green
    Write-Host "Press Ctrl+C to stop both the tunnel and the backend." -ForegroundColor Gray
    Write-Host ""
    & $CloudflaredPath tunnel --edge-ip-version 4 --url "http://127.0.0.1:$Port"
}
finally {
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Write-Host "Stopping SFIDS Backend API (PID $($BackendProc.Id))..." -ForegroundColor Gray
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
