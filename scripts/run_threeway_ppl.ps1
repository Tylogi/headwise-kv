param(
  [string]$Model = "models\qwen35_9b_q8_0.gguf",
  [string]$Text = "results\data\fineweb_edu_eval_20mb.txt",
  [string]$OutDir = "results\logs\repro",
  [int]$Ctx = 65536,
  [int]$Chunks = 4,
  [int]$Batch = 512,
  [int]$UBatch = 512,
  [string]$Bin = "runtime\bin\llama-perplexity.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$BinPath = if ([System.IO.Path]::IsPathRooted($Bin)) { $Bin } else { Join-Path $Root $Bin }
$ModelPath = if ([System.IO.Path]::IsPathRooted($Model)) { $Model } else { Join-Path $Root $Model }
$TextPath = if ([System.IO.Path]::IsPathRooted($Text)) { $Text } else { Join-Path $Root $Text }
$OutPath = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $Root $OutDir }
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null

$Greedy = "3:1024,1024,1024,0;7:1024,0,2048,1024;11:2048,2048,0,4096;15:4096,4096,4096,0;19:2048,4096,4096,4096;23:2048,4096,2048,0;27:2048,0,0,0;31:2048,1024,1024,1024"

$Runs = @(
  @{ name = "full"; shared = $null; by = $null },
  @{ name = "fixed_full_1k_2k_4k"; shared = "0,1024,2048,4096"; by = $null },
  @{ name = "greedy_by_layer"; shared = $null; by = $Greedy }
)

foreach ($Run in $Runs) {
  $env:QWEN35_PER_KV_WINDOWS = $Run.shared
  $env:QWEN35_PER_KV_WINDOWS_BY_LAYER = $Run.by
  $Log = Join-Path $OutPath ("ppl_" + $Run.name + "_ctx" + $Ctx + "_chunks" + $Chunks + ".log")
  $Stdout = Join-Path $OutPath ("ppl_" + $Run.name + "_ctx" + $Ctx + "_chunks" + $Chunks + ".stdout.tmp")
  $Stderr = Join-Path $OutPath ("ppl_" + $Run.name + "_ctx" + $Ctx + "_chunks" + $Chunks + ".stderr.tmp")
  Remove-Item -LiteralPath $Log -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $Stdout, $Stderr -ErrorAction SilentlyContinue
  Add-Content -LiteralPath $Log -Value "RUN_START $(Get-Date -Format o) name=$($Run.name) model=$ModelPath text=$TextPath ctx=$Ctx chunks=$Chunks batch=$Batch ubatch=$UBatch fa=on shared=$($Run.shared) by=$($Run.by)"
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
  Remove-Item -LiteralPath $Stdout, $Stderr -ErrorAction SilentlyContinue
  $Code = $Proc.ExitCode
  Add-Content -LiteralPath $Log -Value "RUN_END $(Get-Date -Format o) exit=$Code"
  Get-Content $Log -Tail 8
  if ($Code -ne 0) {
    throw "Run failed: $($Run.name), exit=$Code, log=$Log"
  }
}
