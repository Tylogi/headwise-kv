param(
  [string]$Model = "models\qwen35_9b_hf",
  [string]$Calibration = "results\data\fineweb_edu_eval_20mb.txt",
  [string]$OutJson = "results\qwen35_9b_per_kv_window_sensitivity_32k_row1_w1k2k4k.repro.json",
  [int]$SeqLen = 32768,
  [int]$Rows = 1,
  [string]$Windows = "1024,2048,4096"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Script = Join-Path $Root "scripts\analyze_qwen35_per_kv_window_sensitivity.py"
$ModelPath = if ([System.IO.Path]::IsPathRooted($Model)) { $Model } else { Join-Path $Root $Model }
$CalibrationPath = if ([System.IO.Path]::IsPathRooted($Calibration)) { $Calibration } else { Join-Path $Root $Calibration }
$OutPath = if ([System.IO.Path]::IsPathRooted($OutJson)) { $OutJson } else { Join-Path $Root $OutJson }
New-Item -ItemType Directory -Force -Path (Split-Path $OutPath) | Out-Null

python $Script `
  --model $ModelPath `
  --calibration $CalibrationPath `
  --seq-len $SeqLen `
  --rows $Rows `
  --layers full `
  --windows $Windows `
  --query-block 256 `
  --dtype bfloat16 `
  --output-json $OutPath
