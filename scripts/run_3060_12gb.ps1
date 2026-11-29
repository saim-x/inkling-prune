<#
.SYNOPSIS
Portable Windows 11 launcher for Inkling-2-Mini-LA-REAP-64E on RTX 3060 12 GB + 16 GB RAM.
.PARAMETER Quant
Quantization preset: LA-Q4_Mix (default, 8.86 GB) or IQ4_XS (7.74 GB, extra Windows desktop VRAM headroom).
#>
param(
    [string]$LlamaServer = $(if ($env:LLAMA_SERVER) { $env:LLAMA_SERVER } else { "llama-server" }),
    [string]$ModelDir = $(if ($env:INKLING_MODEL_DIR) { $env:INKLING_MODEL_DIR } else { Join-Path (Split-Path $PSScriptRoot -Parent) "models\Inkling-2-Mini-LA-REAP-64E-GGUF" }),
    [ValidateSet("LA-Q4_Mix", "IQ4_XS", "Q4_K_M", "Q8_0")]
    [string]$Quant = "LA-Q4_Mix",
    [string]$ModelFile = "",
    [int]$CtxSize = 16384,
    [int]$DraftMax = 2,
    [int]$Port = 8080,
    [switch]$NoDraft
)

$ErrorActionPreference = "Stop"

if (-not $ModelFile) {
    $ModelFile = "Inkling-2-Mini-LA-REAP-64E-$Quant.gguf"
}

$ModelPath = Join-Path $ModelDir $ModelFile
$MmprojPath = Join-Path $ModelDir "mmproj-F16.gguf"
$DraftPath = Join-Path $ModelDir "dspark-Inkling-2-Mini-Q8_0.gguf"

if (-not (Test-Path $ModelPath)) {
    Write-Error @"
Model GGUF not found at: $ModelPath
Download it first via:
  hf download saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF $ModelFile mmproj-F16.gguf dspark-Inkling-2-Mini-Q8_0.gguf --local-dir "$ModelDir"
Or pass -ModelDir <path> / set `$env:INKLING_MODEL_DIR.
"@
    exit 1
}

if (-not (Get-Command $LlamaServer -ErrorAction SilentlyContinue) -and -not (Test-Path $LlamaServer)) {
    Write-Error "llama-server executable not found ('$LlamaServer'). Add llama.cpp (b12818+) to PATH, set `$env:LLAMA_SERVER, or pass -LlamaServer <path>."
    exit 1
}

$ArgsList = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-c", "$CtxSize",
    "-np", "1",
    "-ngl", "99",
    "-fa", "on",
    "--cache-type-k", "q8_0",
    "--cache-type-v", "q8_0",
    "--cache-ram", "0",
    "-lm", "none",
    "--jinja"
)

if (Test-Path $MmprojPath) {
    $ArgsList += @("--mmproj", $MmprojPath)
}

if (-not $NoDraft -and (Test-Path $DraftPath)) {
    $ArgsList += @("--model-draft", $DraftPath, "--spec-type", "draft-dspark", "--spec-draft-n-max", "$DraftMax", "-ngld", "99")
}

Write-Host "Launching 100%-VRAM Inkling-2-Mini-LA-REAP-64E ($Quant, draft-max=$DraftMax) on http://127.0.0.1:$Port" -ForegroundColor Cyan
& $LlamaServer @ArgsList
