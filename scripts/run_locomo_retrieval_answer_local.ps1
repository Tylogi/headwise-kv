param(
    [int]$Port = 8091,
    [string]$Model = 'qwen36-27b-headwisekv-swa',
    [int]$Limit = 1,
    [int]$TopK = 5,
    [string]$LongMemRoot = 'E:\LongMem\SpeculativeMemory-v3',
    [string]$OutDir = 'E:\HeadWiseKV\results\locomo',
    [switch]$All
)

$ErrorActionPreference = 'Stop'

if ($All) {
    $Limit = 0
}

$dataset = Join-Path $LongMemRoot 'memory_benchmark\data\locomo10.json'
$retrieval = Join-Path $LongMemRoot 'memory_benchmark\results\rerank_locomo_top10_full_mcq_20260422.json'
if (-not (Test-Path -LiteralPath $dataset)) {
    throw "Dataset not found: $dataset"
}
if (-not (Test-Path -LiteralPath $retrieval)) {
    throw "Retrieval artifact not found: $retrieval"
}

try {
    $models = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -Method Get -TimeoutSec 5
    Write-Host "Server reachable on port $Port."
    if ($models.data) {
        $models.data | ForEach-Object { Write-Host ("  model: " + $_.id) }
    }
} catch {
    throw "Local server is not reachable at http://127.0.0.1:$Port/v1. Start it first with scripts\start_qwen36_locomo_server.ps1."
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$limitTag = if ($Limit -gt 0) { "limit$Limit" } else { 'full' }
$out = Join-Path $OutDir "locomo_retrieval_top${TopK}_${Model}_${limitTag}_${stamp}.json"

Set-Location $LongMemRoot
python research\repro_qa_locomo.py `
    --dataset-path $dataset `
    --retrieval-path $retrieval `
    --method gemma_mcq `
    --text-mode summary `
    --top-k $TopK `
    --limit $Limit `
    --concurrency 1 `
    --answer-model $Model `
    --answer-base-url "http://127.0.0.1:$Port/v1" `
    --answer-api-key-env none `
    --prompt-source official_memory_benchmarks `
    --answer-only `
    --out $out

Write-Host $out
