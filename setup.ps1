$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force tools/tmp,tools/cache | Out-Null
$env:TEMP=$env:TMP=(Resolve-Path tools/tmp).Path
$env:PIP_CACHE_DIR=(Resolve-Path tools/cache).Path
$env:PYTHONDONTWRITEBYTECODE='1'
python -m venv tools/env
if($LASTEXITCODE){throw 'Virtual environment creation failed'}
& tools/env/Scripts/python -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt
if($LASTEXITCODE){throw 'Dependency installation failed'}
$base='https://github.com/ArthurBrussee/brush/releases/download/v0.3.0'
$name='brush-app-x86_64-pc-windows-msvc.zip'
$hash=((Invoke-RestMethod "$base/$name.sha256") -split '\s+')[0]
if(!(Test-Path "tools/$name") -or (Get-FileHash "tools/$name").Hash -ne $hash){
    curl.exe -fL --retry 2 "$base/$name" -o "tools/$name"
    if($LASTEXITCODE -or (Get-FileHash "tools/$name").Hash -ne $hash){throw 'Brush download failed checksum verification'}
}
Expand-Archive "tools/$name" tools/brush -Force
$env:npm_config_cache=(Resolve-Path tools/cache).Path
npm.cmd install --ignore-scripts --no-audit --no-fund
if($LASTEXITCODE){throw 'Viewer dependency installation failed'}