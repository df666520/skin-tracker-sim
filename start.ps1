param(
    [string]$PythonExe = "",
    [int]$Port = 8080,
    [string]$Config = ""
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    if (-not $PythonExe) {
        $localPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
        if (Test-Path -LiteralPath $localPython) { $PythonExe = $localPython }
        else { throw 'Python not found. Run start.ps1 -PythonExe <path-to-python.exe> (Python 3.10+).' }
    }
    & $PythonExe -m venv (Join-Path $PSScriptRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create project environment.' }
}
& $venvPython -c "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(x) for x in ['viser','yourdfpy','numpy','scipy','trimesh']) else 1)"
if ($LASTEXITCODE -ne 0) {
    & $venvPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
Write-Host "Open the HTTP address printed by Viser below. Ctrl+C stops the server."
if ($Config) { & $venvPython -m skin_tracker --config $Config --port $Port }
else { & $venvPython -m skin_tracker --port $Port }
