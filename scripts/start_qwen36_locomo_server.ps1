param(
    [int]$Port = 8091,
    [int]$Ctx = 131072,
    [string]$Alias = 'qwen36-27b-headwisekv-swa',
    [string]$ModelPath = 'E:\HeadWiseKV\models\Qwen3.6-27B-Q4_K_M.gguf',
    [string]$EnvPath = 'D:\codex_work\run_configs\qwen36_27b_q4_e2e36_best_e2e_all64.env',
    [string]$ServerExe = 'D:\codex_work\llama-build-kvmemfix\bin\llama-server.exe',
    [string]$RepoRoot = 'E:\HeadWiseKV',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

function Import-EnvFile {
    param([string]$Path)
    Get-Content -LiteralPath $Path | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith('#')) {
            return
        }
        $idx = $line.IndexOf('=')
        if ($idx -lt 1) {
            return
        }
        $name = $line.Substring(0, $idx).Trim()
        $value = $line.Substring($idx + 1).Trim()
        Set-Item -LiteralPath "Env:$name" -Value $value
    }
}

if (-not (Test-Path -LiteralPath $ModelPath)) {
    throw "Model not found: $ModelPath"
}
if (-not (Test-Path -LiteralPath $EnvPath)) {
    throw "Env file not found: $EnvPath"
}
if (-not (Test-Path -LiteralPath $ServerExe)) {
    throw "llama-server not found: $ServerExe"
}

$listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
if ($listener) {
    $pids = ($listener | Select-Object -ExpandProperty OwningProcess -Unique) -join ','
    throw "Port $Port is already listening; owning process id(s): $pids"
}

$logDir = Join-Path $RepoRoot 'results\server_logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$runId = 'qwen36_locomo_ctx{0}_port{1}_{2}' -f $Ctx, $Port, (Get-Date -Format 'yyyyMMdd-HHmmss')
$stdout = Join-Path $logDir "$runId.stdout.log"
$stderr = Join-Path $logDir "$runId.stderr.log"
$pidFile = Join-Path $logDir "$runId.pid"
$contractPath = Join-Path $logDir "$runId.contract.json"

Import-EnvFile -Path $EnvPath

$argsList = @(
    '-m', $ModelPath,
    '-c', "$Ctx",
    '-b', '1536',
    '-ub', '1536',
    '-np', '1',
    '-ngl', '999',
    '-fa', 'on',
    '--reasoning', 'off',
    '--host', '127.0.0.1',
    '--port', "$Port",
    '--alias', $Alias,
    '--no-webui'
)

$envSnapshot = [ordered]@{}
foreach ($name in @('QWEN35_PER_KV_HEADWISE', 'QWEN35_PER_KV_WINDOWS_BY_LAYER')) {
    $envSnapshot[$name] = [Environment]::GetEnvironmentVariable($name)
}

$contract = [ordered]@{
    run_id = $runId
    host = $env:COMPUTERNAME
    cwd = Split-Path -Parent $ServerExe
    command = "$ServerExe " + (($argsList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
    stdout = $stdout
    stderr = $stderr
    pid_file = $pidFile
    model = $ModelPath
    env_file = $EnvPath
    env = $envSnapshot
    ctx = $Ctx
    port = $Port
    alias = $Alias
    expected_gpu = 'default CUDA GPU'
    allow_codex_stop = $true
    question = 'serve Qwen3.6-27B Q4_K_M for LoCoMo local evaluation'
    graph = 'per-head SWA/full allocation from env file; no benchmark is launched by this script unless the server is queried'
}
$contract | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $contractPath -Encoding UTF8

if ($DryRun) {
    Write-Host "Dry run only."
    Write-Host $contractPath
    Write-Host $contract.command
    exit 0
}

$proc = Start-Process -FilePath $ServerExe `
    -ArgumentList $argsList `
    -WorkingDirectory (Split-Path -Parent $ServerExe) `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru

$proc.Id | Set-Content -LiteralPath $pidFile -Encoding ASCII
$contract['pid'] = $proc.Id
$contract | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $contractPath -Encoding UTF8

Write-Host "Started PID $($proc.Id)"
Write-Host "Model alias: $Alias"
Write-Host "Endpoint: http://127.0.0.1:$Port/v1"
Write-Host "Contract: $contractPath"
Write-Host "Stdout: $stdout"
Write-Host "Stderr: $stderr"
