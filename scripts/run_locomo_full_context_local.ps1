param(
    [int]$Port = 8091,
    [string]$Model = 'qwen36-27b-headwisekv-swa',
    [int]$Limit = 1,
    [string]$Categories = '1,2,3,4',
    [string]$DatasetPath = 'E:\LongMem\SpeculativeMemory-v3\memory_benchmark\data\locomo10.json',
    [string]$OutDir = 'E:\HeadWiseKV\results\locomo',
    [switch]$All,
    [switch]$WithJudge,
    [string]$JudgeModel = 'openai/gpt-4o-mini',
    [string]$JudgeBaseUrl = 'https://openrouter.ai/api/v1',
    [string]$JudgeApiKeyEnv = 'OPENROUTER_API_KEY'
)

$ErrorActionPreference = 'Stop'

if ($All) {
    $Limit = 0
}

if (-not (Test-Path -LiteralPath $DatasetPath)) {
    throw "Dataset not found: $DatasetPath"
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
$judgeTag = if ($WithJudge) { 'judge' } else { 'answeronly' }
$out = Join-Path $OutDir "locomo_full_context_${Model}_${limitTag}_${judgeTag}_${stamp}.json"

$argsList = @(
    'scripts\run_locomo_full_context_local.py',
    '--dataset-path', $DatasetPath,
    '--out', $out,
    '--answer-model', $Model,
    '--answer-base-url', "http://127.0.0.1:$Port/v1",
    '--answer-api-key-env', 'none',
    '--categories', $Categories,
    '--limit', "$Limit",
    '--concurrency', '1'
)

if ($WithJudge) {
    $argsList += @(
        '--with-judge',
        '--judge-model', $JudgeModel,
        '--judge-base-url', $JudgeBaseUrl,
        '--judge-api-key-env', $JudgeApiKeyEnv,
        '--use-evidence-judge'
    )
}

Set-Location 'E:\HeadWiseKV'
python @argsList

Write-Host $out
