param(
    [int]$Port = 8765
)
$ErrorActionPreference = "Stop"
$env:Path = "C:\Users\tiago\.local\bin;" + $env:Path
Set-Location "e:\IA\python"
uv run python "e:\IA\tools\decision_inspector_ui\server.py" --host 127.0.0.1 --port $Port --artifacts-dir "e:\IA\artifacts" --open
