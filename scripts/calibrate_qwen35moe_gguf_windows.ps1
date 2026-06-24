param(
  [string]$Model = "E:\MoEDenser\gguf\qwen3_5_moe_35b_a3b_Q4_K_M.gguf",
  [string]$Text = "results\data\fineweb_edu_eval_20mb.txt",
  [string]$Bin = "E:\MoEDenser\tools\llama_cpp_b9222\build_hot64_elevated\bin\llama-perplexity.exe",
  [string]$OutDir = "results\calibration_sweep\qwen35moe_gguf_q4_calib",
  [int]$Ctx = 8192,
  [int]$Chunks = 1,
  [int]$Batch = 512,
  [int]$UBatch = 512,
  [string]$Windows = "1024,2048,4096",
  [string]$Layers = "3,7,11,15,19,23,27,31,35,39"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ModelPath = if ([System.IO.Path]::IsPathRooted($Model)) { $Model } else { Join-Path $Root $Model }
$TextPath = if ([System.IO.Path]::IsPathRooted($Text)) { $Text } else { Join-Path $Root $Text }
$BinPath = if ([System.IO.Path]::IsPathRooted($Bin)) { $Bin } else { Join-Path $Root $Bin }
$OutPath = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $Root $OutDir }
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null

function Parse-IntList([string]$Text) {
  @($Text.Split(",") | ForEach-Object {
    $p = $_.Trim().ToLowerInvariant()
    if ($p.EndsWith("k")) { [int]([double]$p.Substring(0, $p.Length - 1) * 1024) } else { [int]$p }
  })
}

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

function Invoke-PplRun([string]$Name, [string]$ByLayer) {
  $env:QWEN35_PER_KV_WINDOWS = $null
  $env:QWEN35_PER_KV_WINDOWS_BY_LAYER = $ByLayer
  $log = Join-Path $OutPath ("ppl_" + $Name + "_ctx" + $Ctx + "_chunks" + $Chunks + ".log")
  $stdout = Join-Path $OutPath ("ppl_" + $Name + ".stdout.tmp")
  $stderr = Join-Path $OutPath ("ppl_" + $Name + ".stderr.tmp")
  Remove-Item -LiteralPath $log,$stdout,$stderr -Force -ErrorAction SilentlyContinue
  Add-Content -LiteralPath $log -Value "RUN_START $(Get-Date -Format o) name=$Name model=$ModelPath text=$TextPath ctx=$Ctx chunks=$Chunks batch=$Batch ubatch=$UBatch windows_by_layer=$ByLayer"
  $proc = Start-Process -FilePath $BinPath `
    -ArgumentList @("-m", $ModelPath, "-f", $TextPath, "-c", "$Ctx", "-b", "$Batch", "-ub", "$UBatch", "-ngl", "all", "-fa", "on", "--chunks", "$Chunks", "--no-warmup", "--log-disable") `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -Wait `
    -PassThru
  if (Test-Path $stdout) { Get-Content $stdout | Add-Content -LiteralPath $log }
  if (Test-Path $stderr) { Get-Content $stderr | Add-Content -LiteralPath $log }
  Remove-Item -LiteralPath $stdout,$stderr -Force -ErrorAction SilentlyContinue
  Add-Content -LiteralPath $log -Value "RUN_END $(Get-Date -Format o) exit=$($proc.ExitCode)"
  if ($proc.ExitCode -ne 0) {
    throw "Run failed: $Name exit=$($proc.ExitCode) log=$log"
  }
  Parse-Ppl $log
}

$layerList = Parse-IntList $Layers
$windowList = Parse-IntList $Windows
$records = New-Object System.Collections.Generic.List[object]

$fullPpl = Invoke-PplRun "full" $null
$records.Add([pscustomobject]@{
  kind = "baseline"; layer = $null; kv_head = $null; window = 0; ppl = $fullPpl; delta_ppl = 0.0; by_layer = $null
})
Write-Host ("baseline full ppl={0}" -f $fullPpl)

foreach ($layer in $layerList) {
  foreach ($kv in 0,1) {
    foreach ($w in $windowList) {
      $heads = @("0", "0")
      $heads[$kv] = [string]$w
      $by = ("{0}:{1}" -f $layer, ($heads -join ","))
      $name = ("l{0}_kv{1}_w{2}" -f $layer, $kv, $w)
      $ppl = Invoke-PplRun $name $by
      $delta = $ppl - $fullPpl
      $records.Add([pscustomobject]@{
        kind = "single_slot"; layer = $layer; kv_head = $kv; window = $w; ppl = $ppl; delta_ppl = $delta; by_layer = $by
      })
      Write-Host ("{0} ppl={1} delta={2}" -f $name, $ppl, $delta)
    }
  }
}

$jsonPath = Join-Path $OutPath ("summary_ctx" + $Ctx + "_chunks" + $Chunks + ".json")
$records | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $jsonPath -Encoding UTF8
Write-Host "summary=$jsonPath"
