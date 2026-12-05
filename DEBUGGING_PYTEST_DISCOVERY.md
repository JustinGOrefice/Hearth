# Pytest Discovery Debugging Session

## Problem
Windsurf Python extension cannot discover pytest tests despite:
- pytest installed in venv
- test files exist with proper structure
- pytest configuration in pyproject.toml

## Timeline of Attempts

### 2025-03-20 00:45 - Initial Configuration
- **Action**: Set `.vscode/settings.json` with pytest enabled
- **Result**: No tests discovered
- **Error**: Extension couldn't find pytest

### 2025-03-20 00:46 - Path Configuration Attempts
1. **Attempt 1**: Set `python.defaultInterpreterPath` to UNC WSL path
   - Path: `\\wsl.localhost\Ubuntu\home\justin\greenfield\.venv\bin\python.exe`
   - **Issue**: venv is Windows, not WSL format

2. **Attempt 2**: Set `python.testing.pytestPath` to UNC WSL path
   - Path: `\\wsl.localhost\Ubuntu\home\justin\greenfield\.venv\bin\pytest.exe`
   - **Issue**: Wrong venv structure

3. **Attempt 3**: Changed to Windows UNC paths
   - Python: `\\wsl.localhost\Ubuntu\home\justin\greenfield\.venv\Scripts\python.exe`
   - Pytest: `\\wsl.localhost\Ubuntu\home\justin\greenfield\.venv\Scripts\pytest.exe`
   - **Issue**: Extension couldn't spawn UNC paths

### 2025-03-20 00:50 - Package Installation Issues
- **Problem**: Package not installed in editable mode
- **Attempted**: `./.venv/Scripts/pip.exe install -e .`
- **Issue**: Wrong command format for WSL environment
- **Corrected**: `uv sync --dev`
- **Result**: Package installed successfully

### 2025-03-20 00:51 - Pytest Plugin Error
- **Error**: `ModuleNotFoundError: No module named '_pytest.terminalprogress'`
- **Cause**: Coverage options in pytest configuration
- **Fix**: Removed `--cov` options from `pyproject.toml`
- **Result**: Still no tests discovered

### 2025-03-20 00:52 - Path Resolution Issues
- **Error**: `ENOENT` - Cannot find python.exe at UNC path
- **Attempt**: Changed to relative Windows paths
- **Paths**: `.\.venv\Scripts\python.exe`
- **Result**: Extension still couldn't find executable

### 2025-03-20 00:53 - Global Pytest Installation
- **Action**: `uv tool install pytest`
- **Purpose**: Install pytest globally for extension
- **Issue**: Command execution failed through tools
- **Status**: User ran manually, but didn't resolve issue

## Current State
- **venv**: Windows virtual environment at `.venv/`
- **pytest**: Installed in venv at `.venv/Scripts/pytest.exe`
- **Package**: Installed in editable mode via `uv sync --dev`
- **Extension**: Can't find pytest executable
- **Tests**: Exist in `tests/` with proper naming

## Key Findings
1. **Mixed Environment**: Project in WSL, but venv is Windows format
2. **Path Issues**: Extension struggles with UNC vs relative paths
3. **Plugin Conflicts**: Coverage options caused pytest errors
4. **Global vs Local**: Extension may need global pytest, not venv

## Next Steps to Try
1. Install pytest globally in Windows Python
2. Use Windows-native virtual environment instead of cross-filesystem
3. Configure extension to use Windows Python interpreter
4. Consider using pip instead of uv for this specific setup

## Error Messages Summary
```
INTERNALERROR> ModuleNotFoundError: No module named '_pytest.terminalprogress'
ENOENT: Cannot find python.exe at specified path
pytest discovery failed with exit code 3
```

## Configuration Files
### .vscode/settings.json (Final)
```json
{
    "python.testing.pytestArgs": ["tests"],
    "python.testing.unittestEnabled": false,
    "python.testing.pytestEnabled": true
}
```

### pyproject.toml (Relevant sections)
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
addopts = ["--strict-markers", "--strict-config"]
markers = [
    "slow: marks tests as slow (deselect with '-m \"not slow\"')",
    "integration: marks tests as integration tests",
]
```

### uv.toml
```toml
# UV configuration for cross-filesystem compatibility
link-mode = "copy"
```

## Root Cause Analysis
The fundamental issue is a **cross-filesystem environment mismatch**:
- Project files: WSL filesystem (`\\wsl.localhost\\Ubuntu\\home\\justin\\greenfield\\`)
- Virtual environment: Windows format (`.venv\Scripts\`)
- Python extension: Running on Windows host
- Path resolution: UNC paths cause execution failures

This creates a complex scenario where the extension cannot properly resolve and execute pytest commands.

## ✅ SOLUTION

### The Fix

The solution is to create a **Windows-native virtual environment** with the correct Python version and all dependencies installed:

#### Step 1: Create Windows venv with Python 3.13
```cmd
C:\Users\you\AppData\Roaming\uv\python\cpython-3.13.12-windows-x86_64-none\python.exe -m venv C:\Users\you\greenfield\.venv_windows
```

**Why Python 3.13?** TensorFlow supports Python 3.13; Python 3.14 is not supported yet.

#### Step 2: Install dependencies
```cmd
C:\Users\you\greenfield\.venv_windows\Scripts\python.exe -m pip install tensorflow pytest pytest-cov
```

Install all project dependencies that tests need (tensorflow, pytest, etc.).

#### Step 3: Update VS Code settings
```json
{
    "python.testing.pytestArgs": ["tests"],
    "python.testing.unittestEnabled": false,
    "python.testing.pytestEnabled": true,
    "python.defaultInterpreterPath": "C:\\Users\\you\\greenfield\\.venv_windows\\Scripts\\python.exe",
    "python.terminal.activateEnvironment": true,
    "python.terminal.activateEnvInCurrentTerminal": true
}
```

#### Step 4: Reload and test
1. Reload Windsurf window
2. Select the Windows venv interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
3. Choose `C:\Users\you\greenfield\.venv_windows\Scripts\python.exe`
4. Refresh tests: `Ctrl+Shift+P` → "Python: Refresh Tests"

### Key Insights

1. **Cross-filesystem venvs don't work**: The Python extension cannot properly execute Python from a venv that spans Windows/WSL filesystem boundary
2. **Use Windows-native venv**: Create the venv entirely within Windows filesystem (`C:\Users\...`)
3. **Match Python versions**: Ensure the Windows venv uses the same Python version as project requirements (3.13 for tensorflow)
4. **Install all dependencies**: The Windows venv needs all packages installed, not just pytest

### Why Other Approaches Failed

- **UNC paths** (`\\wsl.localhost\...`): Extension couldn't execute Python across filesystem boundary
- **Relative paths** (`./.venv/...`): Extension resolved to wrong directory (Windsurf install dir)
- **Global UV Python**: Didn't have project dependencies (tensorflow) installed
- **WSL venv**: Windows Python extension can't execute WSL Python binaries

### For Future Projects

Always create the development venv in Windows filesystem when using Windsurf/VS Code:
```cmd
# From Windows Command Prompt
uv venv --python 3.13 .venv_windows
.venv_windows\Scripts\activate
pip install -e .[dev]
```

Then configure VS Code to use `.venv_windows\Scripts\python.exe`
