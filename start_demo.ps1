param(
    [string]$Weights = ""
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    python -m venv (Join-Path $root ".venv")
    & $python -m pip install --upgrade pip
    & $python -m pip install -r (Join-Path $root "requirements-demo.txt")
}

$arguments = @(Join-Path $root "app.py")
if ($Weights) {
    $arguments += @("--weights", $Weights)
}
& $python @arguments
