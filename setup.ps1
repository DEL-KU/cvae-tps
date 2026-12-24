# Windows x64. All changes to process environment variables are scoped to setup.
[CmdletBinding()]
param([switch]$Clean)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ($env:OS -ne 'Windows_NT' -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw 'Use x64 Windows PowerShell, or bash setup.sh in Linux/WSL.'
}
$tools = Join-Path $PSScriptRoot '.tools\windows'
$cache = Join-Path $PSScriptRoot '.cache\windows'
$uv = Join-Path $tools 'uv.exe'
$version = '0.12.0'
$digest = '68200e25de594df92387186bbfb9d9df606ec1d87efaa0ae0c7f690970e53db6'
$archive = "$cache\uv-$version.zip"
$settings = @{
    UV_PYTHON_INSTALL_DIR = "$tools\python"
    UV_PYTHON_BIN_DIR = "$tools\bin"
    UV_PYTHON_CACHE_DIR = "$cache\python"
    UV_CACHE_DIR = "$cache\uv"
    TMP = "$cache\tmp"
    TEMP = "$cache\tmp"
    VIRTUAL_ENV = $null
    PYTHONPATH = $null
    PYTHONHOME = $null
    UV_PROJECT = $null
    UV_WORKING_DIR = $null
    UV_PYTHON = $null
}
$previous = @{}
Push-Location -LiteralPath $PSScriptRoot
try {
    New-Item -ItemType Directory -Force -Path $tools, "$cache\tmp" | Out-Null
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        if ($null -eq $settings[$key]) { Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($key, $settings[$key], "Process") }
    }
    if (!(Test-Path -LiteralPath $uv) -or (& $uv --version) -notlike "uv $version*") {
        if (!(Test-Path -LiteralPath $archive) -or (Get-FileHash -LiteralPath $archive).Hash -ne $digest) {
            Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/astral-sh/uv/releases/download/$version/uv-x86_64-pc-windows-msvc.zip" -OutFile $archive
            if ((Get-FileHash -LiteralPath $archive).Hash -ne $digest) {
                throw 'uv download failed SHA-256 verification.'
            }
        }
        Expand-Archive -LiteralPath $archive -DestinationPath $tools -Force
    }
    $pin = (Get-Content -LiteralPath .python-version -Raw).Trim()
    & $uv python install --no-config --no-bin --no-registry $pin
    if ($LASTEXITCODE) { throw 'Could not install local Python.' }
    $python = & $uv python find --no-config --system --managed-python $pin
    if ($LASTEXITCODE) { throw 'Could not locate local Python.' }
    $options = @()
    if ($Clean) { $options += '--clean' }
    & $python -I scripts/setup_env.py @options
    if ($LASTEXITCODE) { throw 'Environment setup or verification failed.' }
} finally {
    foreach ($key in $previous.Keys) {
        if ($null -eq $previous[$key]) { Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($key, $previous[$key], "Process") }
    }
    Pop-Location
}
