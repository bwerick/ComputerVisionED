# Run from repo root: powershell -ExecutionPolicy Bypass -File .\scripts\rebuild_venv.ps1

if (Test-Path ".\.venv") { Remove-Item -Recurse -Force ".\.venv" }

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip wheel setuptools
.\.venv\Scripts\pip.exe install -r .\requirements\lock.txt

Write-Host "Done. Activate with: .\.venv\Scripts\Activate.ps1"
