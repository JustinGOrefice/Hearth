# Windows Testing Environment Setup Script
# Run this from Windows Command Prompt or PowerShell to set up a Windows-native
# virtual environment for Windsurf/VS Code testing

param(
    [string]$PythonVersion = "3.13.12",
    [string]$VenvName = ".venv_windows",
    [string]$ProjectName = "hearth",
    [switch]$SkipIfExists
)

$ErrorActionPreference = "Stop"

# Configuration
$ProjectPath = "C:\Users\$env:USERNAME\$ProjectName"
$UvPythonPath = "C:\Users\$env:USERNAME\AppData\Roaming\uv\python"
$PythonExe = "$UvPythonPath\cpython-$PythonVersion-windows-x86_64-none\python.exe"
$VenvPath = "$ProjectPath\$VenvName"
$WslProjectPath = "\\wsl.localhost\Ubuntu\home\$env:USERNAME\$ProjectName"

Write-Host "Setting up Windows testing environment..." -ForegroundColor Cyan
Write-Host "Project: $ProjectPath" -ForegroundColor Gray
Write-Host "Venv: $VenvPath" -ForegroundColor Gray
Write-Host "Python: $PythonExe" -ForegroundColor Gray
Write-Host ""

# Check if Python exists
if (-not (Test-Path $PythonExe)) {
    Write-Error "Python $PythonVersion not found at $PythonExe"
    Write-Host "Install it with: uv python install $PythonVersion" -ForegroundColor Yellow
    exit 1
}

# Remove existing venv if requested
if (Test-Path $VenvPath) {
    if ($SkipIfExists) {
        Write-Host "Venv already exists at $VenvPath, skipping creation..." -ForegroundColor Yellow
    } else {
        Write-Host "Removing existing venv at $VenvPath..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force $VenvPath
    }
}

# Create venv
if (-not (Test-Path $VenvPath)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Green
    & $PythonExe -m venv $VenvPath
}

# Get pip path
$PipExe = "$VenvPath\Scripts\python.exe"

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Green
& $PipExe -m pip install --upgrade pip

# Install dependencies
Write-Host "Installing test dependencies..." -ForegroundColor Green
& $PipExe -m pip install pytest pytest-cov

Write-Host "Installing TensorFlow..." -ForegroundColor Green
& $PipExe -m pip install tensorflow

# Install project in editable mode
Write-Host "Installing mnist_classifier in editable mode..." -ForegroundColor Green
& $PipExe -m pip install -e $WslProjectPath

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor White
Write-Host "1. Reload Windsurf window (Ctrl+Shift+P → Developer: Reload Window)"
Write-Host "2. Select interpreter: Ctrl+Shift+P → Python: Select Interpreter"
Write-Host "3. Choose: $VenvPath\Scripts\python.exe"
Write-Host "4. Refresh tests: Ctrl+Shift+P → Python: Refresh Tests"
Write-Host ""
Write-Host "To run tests manually:" -ForegroundColor White
Write-Host "  $VenvPath\Scripts\python.exe -m pytest tests -v"
