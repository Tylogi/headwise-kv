param(
  [string]$Model = "E:\MoEDenser\gguf\qwen3_5_moe_35b_a3b_Q4_K_M.gguf",
  [string]$Text = "results\data\fineweb_edu_eval_20mb.txt",
  [string]$Bin = "E:\MoEDenser\tools\llama_cpp_b9222\build_hot64_elevated\bin\llama-perplexity.exe",
  [string]$OutDir = "results\calibration_sweep\qwen35moe_first_alloc_ppl",
  [int]$Ctx = 8192,
  [int]$Chunks = 4,
  [int]$Batch = 512,
  [int]$UBatch = 512
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ModelPath = if ([System.IO.Path]::IsPathRooted($Model)) { $Model } else { Join-Path $Root $Model }
$TextPath = if ([System.IO.Path]::IsPathRooted($Text)) { $Text } else { Join-Path $Root $Text }
$BinPath = if ([System.IO.Path]::IsPathRooted($Bin)) { $Bin } else { Join-Path $Root $Bin }
$OutPath = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $Root $OutDir }
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null

$Allocated = "3:4096,2048;7:2048,0;11:1024,0;15:2048,0;19:4096,0;23:1024,4096;27:2048,4096;31:4096,0;35:2048,1024;39:1024,1024"

# Same 20-slot budget as Allocated: 5 full, 5x4096, 5x2048, 5x1024.
$Fixed = "3:0,4096;7:2048,1024;11:0,4096;15:2048,1024;19:0,4096;23:2048,1024;27:0,4096;31:2048,1024;35:0,4096;39:2048,1024"

function Parse-Ppl([string]$LogPath) {
  $text = Get-Content $LogPath -Raw
  $m = [regex]::Match($text, "Final estimate:\s+PPL\s+=\s+([0-9.]+)")
  if (-not $m.Success) {
    $m = [regex]::Match($text, "\[[0-9]+\]([0-9.]+),\s*$", [System.Text.RegularExpressions.RegexOptions]::Multiline)
  }
  if (-not $m.Success) {
    throw "Could not parse PPL from $LogPath"
  }
  [double]$m.Groups[1].Value
}

$Runs = @(
  @{ name = "full"; by = $null },
  @{ name = "fixed_same_budget"; by = $Fixed },
  @{ name = "allocated_first"; by = $Allocated }
)

$Summary = @()
foreach ($Run in $Runs) {
  $env:QWEN35_CALIB_KV_WINDOWS = $null
  $env:QWEN35_PER_KV_WINDOWS = $null
  $env:QWEN35_PER_KV_WINDOWS_BY_LAYER = $Run.by

  $Name = $Run.name
  $Log = Join-Path $OutPath ("ppl_" + $Name + "_ctx" + $Ctx + "_chunks" + $Chunks + ".log")
  $Stdout = Join-Path $OutPath ("ppl_" + $Name + ".stdout.tmp")
  $Stderr = Join-Path $OutPath ("ppl_" + $Name + ".stderr.tmp")
  Remove-Item -LiteralPath $Log,$Stdout,$Stderr -Force -ErrorAction SilentlyContinue

  Add-Content -LiteralPath $Log -Value "RUN_START $(Get-Date -Format o) name=$Name model=$ModelPath text=$TextPath ctx=$Ctx chunks=$Chunks batch=$Batch ubatch=$UBatch fa=on by=$($Run.by)"
  $Proc = Start-Process -FilePath $BinPath `
    -ArgumentList @("-m", $ModelPath, "-f", $TextPath, "-c", "$Ctx", "-b", "$Batch", "-ub", "$UBatch", "-ngl", "all", "-fa", "on", "--chunks", "$Chunks", "--no-warmup") `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $Stdout `
    -RedirectStandardError $Stderr `
    -WindowStyle Hidden `
    -Wait `
    -PassThru
  if (Test-Path $Stdout) { Get-Content $Stdout | Add-Content -LiteralPath $Log }
  if (Test-Path $Stderr) { Get-Content $Stderr | Add-Content -LiteralPath $Log }
  Remove-Item -LiteralPath $Stdout,$Stderr -Force -ErrorAction SilentlyContinue
  Add-Content -LiteralPath $Log -Value "RUN_END $(Get-Date -Format o) exit=$($Proc.ExitCode)"
  if ($Proc.ExitCode -ne 0) {
    throw "Run failed: $Name exit=$($Proc.ExitCode) log=$Log"
  }

  $Ppl = Parse-Ppl $Log
  $Summary += [pscustomobject]@{
    name = $Name
    ppl = $Ppl
    ctx = $Ctx
    chunks = $Chunks
    by_layer = $Run.by
    log = (Resolve-Path $Log).Path
  }
  Write-Host ("{0} ppl={1}" -f $Name, $Ppl)
}

$SummaryPath = Join-Path $OutPath ("summary_ctx" + $Ctx + "_chunks" + $Chunks + ".json")
$Summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $SummaryPath -Encoding UTF8
Write-Host "summary=$SummaryPath"
