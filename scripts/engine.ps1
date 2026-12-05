param(
  [Parameter(Mandatory)][string]$Server,
  [Parameter(Mandatory)][string]$Weights,
  [int]$Port = 8080,
  [int]$Slots = 4,
  [int]$ContextPerSlot = 4096,
  [string]$BindAddress = "127.0.0.1"
)
$ErrorActionPreference = 'Stop'
$ctx = $ContextPerSlot * $Slots
& $Server --model $Weights --alias qwen-local --host $BindAddress --port $Port --n-gpu-layers 99 --parallel $Slots --ctx-size $ctx --metrics -lv 4
exit $LASTEXITCODE
