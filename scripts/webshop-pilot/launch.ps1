param(
    [string] $OutDirectory,
    [string] $ControlFile,
    [switch] $Resume
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
$run = 'concept-subspaces-webshop-pilot-20261208'
if (-not $OutDirectory) { $OutDirectory = "$root/runs/$run" }
if (-not $ControlFile) { $ControlFile = "$root/runs/.concept-lab/$run.json" }
New-Item -ItemType Directory -Force $OutDirectory | Out-Null
$setup = Join-Path $OutDirectory 'setup.json'

function Set-Phase([string] $Message, [string] $Status = 'starting') {
    $temp = "$setup.$PID.tmp"
    [IO.File]::WriteAllText($temp, (@{message = $Message; status = $Status} | ConvertTo-Json -Compress))
    for ($retry = 0; $retry -lt 5; $retry++) {
        try {
            if ([IO.File]::Exists($setup)) {
                [IO.File]::Replace($temp, $setup, [NullString]::Value)
            } else {
                [IO.File]::Move($temp, $setup)
            }
            return
        } catch {
            if ($retry -eq 4) { throw }
            Start-Sleep -Milliseconds 50
        }
    }
}

function Exit-IfStopped {
    if ((Test-Path -LiteralPath $ControlFile) -and
        ((Get-Content -LiteralPath $ControlFile -Raw | ConvertFrom-Json).mode -eq 'stop')) {
        Set-Phase 'Stopped before live execution.' 'stopped'
        exit 0
    }
}

trap {
    Set-Phase $_.Exception.Message 'failed'
    Write-Error -ErrorRecord $_ -ErrorAction Continue
    exit 1
}

$python = Join-Path $root '.venv/Scripts/python.exe'
$jdk = Get-ChildItem (Join-Path $PSScriptRoot 'java') -Directory -Filter 'jdk-11*' | Select-Object -First 1
if (-not $jdk -or -not (Test-Path (Join-Path $jdk.FullName 'bin/server/jvm.dll'))) {
    throw 'The workspace-local Java 11 runtime is incomplete.'
}
$env:JAVA_HOME = $jdk.FullName
$env:Path = "$(Join-Path $env:JAVA_HOME 'bin');$env:Path"
$env:PYTHONPATH = "$root/src;$PSScriptRoot/packages;$PSScriptRoot/model;$root/.venv-mage-author/Lib/site-packages"
$env:UV_CACHE_DIR = "$PSScriptRoot/uv-cache"
$env:PYTHONUTF8 = '1'
$catalog = Join-Path $PSScriptRoot 'data/items_shuffle.json'
$expectedHash = '2ef591d65df3af89e972ab72468eb82cbf124d876552d9f3678667edd620a6c8'
$wheel = Join-Path $PSScriptRoot 'en_core_web_lg-3.8.0-py3-none-any.whl'
$wheelReady = $false
Set-Phase 'Waiting for the official catalog and language-model files.'
while ($true) {
    Exit-IfStopped
    if (Test-Path -LiteralPath $wheel) {
        & $python -c 'from zipfile import is_zipfile; import sys; sys.exit(0 if is_zipfile(sys.argv[1]) else 1)' $wheel
        $wheelReady = $LASTEXITCODE -eq 0
    }
    if ($wheelReady -and (Test-Path "$PSScriptRoot/packages/pyserini") -and
        (Test-Path -LiteralPath $catalog) -and (Get-Item -LiteralPath $catalog).Length -eq 5479720229) {
        break
    }
    Start-Sleep -Seconds 15
}
Set-Phase 'Verifying the catalog checksum.'
$actualHash = & $python -c "from hashlib import file_digest; import sys; f = open(sys.argv[1], 'rb'); print(file_digest(f, 'sha256').hexdigest())" $catalog
if ($LASTEXITCODE -ne 0) { throw 'Reading the WebShop catalog for SHA-256 verification failed.' }
if ($actualHash -ne $expectedHash) {
    throw 'The WebShop catalog failed the upstream SHA-256 check.'
}
if (-not (Test-Path "$PSScriptRoot/model/en_core_web_lg")) {
    Set-Phase 'Installing the local spaCy model.'
    uv -q pip install --no-deps --target "$PSScriptRoot/model" --python $python $wheel
    if ($LASTEXITCODE -ne 0) { throw 'Installing the workspace-local spaCy model failed.' }
}
$resources = "$PSScriptRoot/search_engine/resources"
$indexRoot = (Resolve-Path -LiteralPath "$PSScriptRoot/search_engine").Path
$indexes = Join-Path $indexRoot 'indexes'
# Anserini skips 60 whitespace-only documents in the pinned 1,181,430-row input.
$expectedDocuments = 1181370
if (-not (Get-ChildItem -LiteralPath $indexes -Filter 'segments_*' -ErrorAction SilentlyContinue)) {
    if (-not (Test-Path "$resources/documents.jsonl")) {
        Set-Phase 'Preparing Lucene documents from the full catalog.'
        & $python -u "$PSScriptRoot/prepare_index.py"
        if ($LASTEXITCODE -ne 0) { throw 'Preparing the official WebShop catalog documents failed.' }
    }
    Exit-IfStopped
    Set-Phase 'Building the full-catalog Lucene search index.'
    $staging = Join-Path $indexRoot "indexes.build-$PID"
    $javaOptions = $env:JAVA_TOOL_OPTIONS
    try {
        $env:JAVA_TOOL_OPTIONS = '-Xmx2g'
        & $python -u -m pyserini.index.lucene --collection JsonCollection --input $resources --index $staging --generator DefaultLuceneDocumentGenerator --threads 1 --memorybuffer 128 --storePositions --storeDocvectors --storeRaw
        if ($LASTEXITCODE -ne 0) { throw 'Building the official WebShop Lucene index failed. See the run log.' }
    } finally {
        $env:JAVA_TOOL_OPTIONS = $javaOptions
    }
    Set-Phase 'Verifying the completed search index.'
    & $python -u "$PSScriptRoot/check_index.py" $staging $expectedDocuments
    if ($LASTEXITCODE -ne 0) { throw 'The rebuilt index did not pass the full-catalog check.' }
    if (Test-Path -LiteralPath $indexes) {
        [IO.Directory]::Move($indexes, (Join-Path $indexRoot "indexes.incomplete-$PID"))
    }
    [IO.Directory]::Move($staging, $indexes)
} else {
    Set-Phase 'Verifying the existing search index.'
    & $python -u "$PSScriptRoot/check_index.py" $indexes $expectedDocuments
    if ($LASTEXITCODE -ne 0) { throw 'The existing index did not pass the full-catalog check.' }
}
Exit-IfStopped
Set-Phase 'Checking the released storefront search and purchase score before starting the model.'
$options = @('--storefront', $PSScriptRoot, '--release', "$PSScriptRoot/data/data.jsonl", '--out', $OutDirectory, '--lab-control', $ControlFile)
if ($Resume) { $options += '--resume' }
& $python -u -m experiments.concept_subspaces.run_webshop_pilot @options
if ($LASTEXITCODE -ne 0) { throw 'The storefront check or live pilot failed. See the run log.' }
