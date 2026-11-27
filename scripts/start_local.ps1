param(
    [ValidateSet('api', 'frontend')]
    [string]$Service = 'api',
    [switch]$Variants
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

if ($Service -eq 'api') {
    $projectPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
    $primaryModel = Join-Path $projectRoot 'models/export/reviewed_selected_20261127/colorizer.onnx'
    if (-not (Test-Path -LiteralPath $projectPython)) {
        throw 'Environnement .venv absent dans colorisation_coco.'
    }
    if (-not (Test-Path -LiteralPath $primaryModel)) {
        throw 'Export selectionne absent : restaurer models/export/reviewed_selected_20261127.dvc avec DVC.'
    }
    $env:MODEL_PATH = $primaryModel
    Remove-Item Env:LATENT_MODEL_PATH -ErrorAction SilentlyContinue
    if ($Variants) {
        $latentModel = Join-Path $projectRoot 'models/export/latent_resnet18_pilot/colorizer.onnx'
        if (-not (Test-Path -LiteralPath $latentModel)) {
            throw 'Export CVAE absent : restaurer models/export/latent_resnet18_pilot.dvc avec DVC.'
        }
        $env:LATENT_MODEL_PATH = $latentModel
    }
    $env:ONNX_NUM_THREADS = '1'
    & $projectPython -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath 'frontend/dist/index.html')) {
    throw 'Build frontend absent : lancer npm.cmd run build depuis frontend.'
}
Set-Location -LiteralPath (Join-Path $projectRoot 'frontend')
& node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port 3000 --strictPort
exit $LASTEXITCODE
