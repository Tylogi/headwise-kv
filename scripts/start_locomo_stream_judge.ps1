param(
    [string]$AnswersPath,
    [string]$JudgeModel = 'openai/gpt-4o-mini',
    [string]$JudgeBaseUrl = 'https://openrouter.ai/api/v1',
    [string]$JudgeApiKeyEnv = 'OPENROUTER_API_KEY',
    [string]$RepoRoot = 'E:\HeadWiseKV',
    [switch]$Once
)

$ErrorActionPreference = 'Stop'

if (-not $AnswersPath) {
    $latest = Get-ChildItem -LiteralPath (Join-Path $RepoRoot 'results\locomo') -Filter 'locomo_full_context_qwen36-27b-headwisekv-swa_full_answeronly_*.json' |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $latest) {
        throw 'No answer-only LoCoMo output found.'
    }
    $AnswersPath = $latest.FullName
}

if (-not (Test-Path -LiteralPath $AnswersPath)) {
    throw "Answers file not found: $AnswersPath"
}

if ($JudgeApiKeyEnv -and $JudgeApiKeyEnv.ToLowerInvariant() -notin @('none', 'no', 'false')) {
    $key = [Environment]::GetEnvironmentVariable($JudgeApiKeyEnv)
    if (-not $key) {
        throw "Judge API key env is empty: $JudgeApiKeyEnv"
    }
}

$logDir = Join-Path $RepoRoot 'results\locomo\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$runId = 'locomo_stream_judge_' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$stdout = Join-Path $logDir "$runId.stdout.log"
$stderr = Join-Path $logDir "$runId.stderr.log"
$pidFile = Join-Path $logDir "$runId.pid"
$contractPath = Join-Path $logDir "$runId.contract.json"
$out = [System.IO.Path]::Combine(
    [System.IO.Path]::GetDirectoryName($AnswersPath),
    [System.IO.Path]::GetFileNameWithoutExtension($AnswersPath) + '_stream_judged.json'
)

$argsList = @(
    (Join-Path $RepoRoot 'scripts\watch_locomo_full_context_judge.py'),
    '--answers-path', $AnswersPath,
    '--out', $out,
    '--judge-model', $JudgeModel,
    '--judge-base-url', $JudgeBaseUrl,
    '--judge-api-key-env', $JudgeApiKeyEnv,
    '--use-evidence-judge'
)
if ($Once) {
    $argsList += '--once'
}

$contract = [ordered]@{
    run_id = $runId
    host = $env:COMPUTERNAME
    cwd = $RepoRoot
    command = 'python ' + (($argsList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
    stdout = $stdout
    stderr = $stderr
    pid_file = $pidFile
    answers_path = $AnswersPath
    out = $out
    judge_model = $JudgeModel
    judge_base_url = $JudgeBaseUrl
    judge_api_key_env = $JudgeApiKeyEnv
    allow_codex_stop = $true
    question = 'incrementally judge LoCoMo answers as the answer-only JSON grows'
    graph = 'read answer-only rows; official LoCoMo judge prompt with evidence; write separate stream_judged JSON'
}
$contract | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $contractPath -Encoding UTF8

$proc = Start-Process -FilePath 'python' `
    -ArgumentList $argsList `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru

$proc.Id | Set-Content -LiteralPath $pidFile -Encoding ASCII
$contract['pid'] = $proc.Id
$contract | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $contractPath -Encoding UTF8

Write-Host "Started judge watcher PID $($proc.Id)"
Write-Host "Answers: $AnswersPath"
Write-Host "Judged: $out"
Write-Host "Contract: $contractPath"
Write-Host "Stdout: $stdout"
Write-Host "Stderr: $stderr"
