$ErrorActionPreference = 'Stop'
$bcRoot = $PSScriptRoot
$projectRoot = Split-Path -Parent $bcRoot
$pythonPaths = @((Join-Path $projectRoot '.venv\Scripts\python.exe'), (Join-Path $bcRoot '.venv\Scripts\python.exe'))
$pythonPath = $pythonPaths | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $pythonPath) { Write-Host 'Run Setup_Windows.cmd in age_project first. See README.md.'; exit 1 }
Set-Location -LiteralPath $bcRoot
& $pythonPath (Join-Path $bcRoot 'demo\app.py')
exit $LASTEXITCODE
