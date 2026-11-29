<#
.SYNOPSIS
One-click Windows 11 launcher for Inkling-2-Mini-LA-REAP-64E on RTX 3060 12 GB + 16 GB RAM.
#>
param(
    [string]$LlamaServer = "D:\projects\inkling-prune\.cache\llama-cpp\llama-server.exe",
    [string]$ModelDir = "D:\projects\inkling-prune\.cache\models\Inkling-2-Mini-LA-REAP-64E-GGUF",
    [string]$ModelFile = "Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf",
    [int]$CtxSize = 16384,
    [int]$DraftMax = 3,
    [int]$Port = 8080,
    [switch]$NoDraft
)

$ModelPath = Join-Path $ModelDir $ModelFile
$MmprojPath = Join-Path $ModelDir "mmproj-F16.gguf"
$DraftPath = Join-Path $ModelDir "dspark-Inkling-2-Mini-Q8_0.gguf"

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

Write-Host "Launching 100%-VRAM Inkling-2-Mini-LA-REAP-64E on http://127.0.0.1:$Port" -ForegroundColor Cyan
& $LlamaServer @ArgsList
