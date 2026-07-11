param(
    [string]$Weights = ""
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    $python = (Get-Command python -ErrorAction Stop).Source
}

& $python -m pip install "pyinstaller>=6.0"
$arguments = @(
    "--noconfirm",
    "--clean",
    "--windowed",
    "--name", "RoadInsight",
    "--collect-all", "ultralytics",
    "--collect-all", "torchvision",
    "--add-data", "$root\models;models",
    "--add-data", "$root\losses;losses"
)

if ($Weights) {
    $resolvedWeights = (Resolve-Path -LiteralPath $Weights).Path
    $arguments += @("--add-data", "$resolvedWeights;weights")
}

$arguments += (Join-Path $root "app.py")
& $python -m PyInstaller @arguments
Write-Output "Windows 演示程序已生成: $root\dist\RoadInsight\RoadInsight.exe"
