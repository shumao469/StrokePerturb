$ErrorActionPreference = "Stop"
$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$temporaryBuild = Join-Path $PSScriptRoot "build-temp"
New-Item -ItemType Directory -Force -Path $temporaryBuild | Out-Null
$previousTemp = $env:TEMP
$previousTmp = $env:TMP
$previousPyinstallerConfig = $env:PYINSTALLER_CONFIG_DIR
try {
    $env:TEMP = $temporaryBuild
    $env:TMP = $temporaryBuild
    $env:PYINSTALLER_CONFIG_DIR = $temporaryBuild
    & python -m PyInstaller --noconfirm --onefile --windowed --name StrokePerturb `
        --paths $repositoryRoot --distpath (Join-Path $PSScriptRoot "dist") `
        --workpath (Join-Path $PSScriptRoot "build") --specpath $PSScriptRoot `
        (Join-Path $PSScriptRoot "desktop.py")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }
} finally {
    $env:TEMP = $previousTemp
    $env:TMP = $previousTmp
    $env:PYINSTALLER_CONFIG_DIR = $previousPyinstallerConfig
}

