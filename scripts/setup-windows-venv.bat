@echo off
REM Windows Testing Environment Setup Script
REM Run this from Windows Command Prompt to set up a Windows-native
REM virtual environment for Windsurf/VS Code testing

echo Setting up Windows testing environment...

set PYTHON_VERSION=3.13.12
set VENV_NAME=.venv_windows
REM The project folder name, in WSL and on Windows.
set PROJECT_NAME=hearth
set PROJECT_PATH=C:\Users\%USERNAME%\%PROJECT_NAME%
set UV_PYTHON_PATH=C:\Users\%USERNAME%\AppData\Roaming\uv\python
set PYTHON_EXE=%UV_PYTHON_PATH%\cpython-%PYTHON_VERSION%-windows-x86_64-none\python.exe
set VENV_PATH=%PROJECT_PATH%\%VENV_NAME%
set WSL_PROJECT_PATH=\\wsl.localhost\Ubuntu\home\%USERNAME%\%PROJECT_NAME%

echo Project: %PROJECT_PATH%
echo Venv: %VENV_PATH%
echo Python: %PYTHON_EXE%

REM Check if Python exists
if not exist "%PYTHON_EXE%" (
    echo ERROR: Python %PYTHON_VERSION% not found at %PYTHON_EXE%
    echo Install it with: uv python install %PYTHON_VERSION%
    exit /b 1
)

REM Remove existing venv if exists
if exist "%VENV_PATH%" (
    echo Removing existing venv...
    rmdir /s /q "%VENV_PATH%"
)

REM Create venv
echo Creating virtual environment...
"%PYTHON_EXE%" -m venv "%VENV_PATH%"

REM Get paths
set PIP_EXE=%VENV_PATH%\Scripts\python.exe

REM Upgrade pip
echo Upgrading pip...
"%PIP_EXE%" -m pip install --upgrade pip

REM Install dependencies
echo Installing test dependencies...
"%PIP_EXE%" -m pip install pytest pytest-cov

echo Installing TensorFlow...
"%PIP_EXE%" -m pip install tensorflow

REM Install project in editable mode
echo Installing mnist_classifier in editable mode...
"%PIP_EXE%" -m pip install -e "%WSL_PROJECT_PATH%"

echo.
echo Setup complete!
echo.
echo Next steps:
echo 1. Reload Windsurf window (Ctrl+Shift+P -^> Developer: Reload Window)
echo 2. Select interpreter: Ctrl+Shift+P -^> Python: Select Interpreter
echo 3. Choose: %VENV_PATH%\Scripts\python.exe
echo 4. Refresh tests: Ctrl+Shift+P -^> Python: Refresh Tests
echo.
echo To run tests manually:
echo   %VENV_PATH%\Scripts\python.exe -m pytest tests -v
echo.
pause
