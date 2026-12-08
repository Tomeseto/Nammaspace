$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:TEMP=$env:TMP=(Resolve-Path tools/tmp).Path
& tools/env/Scripts/python -B src/server.py