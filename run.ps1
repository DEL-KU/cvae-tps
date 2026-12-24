# Forward all arguments to Python, including -m, -c and --help.
$python = Join-Path $PSScriptRoot '.venv-win\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Run .\setup.ps1 first.' }
& $python -I "$PSScriptRoot\scripts\run_local.py" @args
exit $LASTEXITCODE
