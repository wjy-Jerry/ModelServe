param(
  [Parameter(Mandatory)][string]$EngineLog,
  [Parameter(Mandatory)][string]$Revision,
  [string]$Output = "runtime/benchmarks",
  [string]$EngineUrl = "http://127.0.0.1:8080",
  [string]$GatewayUrl = "http://127.0.0.1:8000"
)
$ErrorActionPreference = 'Stop'
function Run-Case ($Name, $Concurrency, $Requests, $Context, $OutputTokens, $Cache, $Mode, $Url) {
  python -m modelserve.benchmark --url $Url --mode $Mode --backend-log $EngineLog --revision $Revision `
    --concurrency $Concurrency --requests $Requests --input-tokens $Context --output-tokens $OutputTokens `
    --cache $Cache --out (Join-Path $Output "$Name.json")
  if ($LASTEXITCODE) { throw "Benchmark $Name failed" }
}
foreach ($load in 1, 2, 4, 8, 16, 32) {
  Run-Case "concurrency-$load" $load 32 128 64 "off" "native" $EngineUrl
}
foreach ($context in 512, 2048) {
  foreach ($cache in "off", "on") {
    Run-Case "prefix-$context-$cache" 4 24 $context 64 $cache "native" $EngineUrl
  }
}
foreach ($tokens in 32, 128) {
  Run-Case "output-$tokens" 4 24 128 $tokens "off" "native" $EngineUrl
}
Run-Case "gateway-c8" 8 32 128 64 "off" "gateway" $GatewayUrl
Run-Case "gateway-c32" 32 32 128 64 "off" "gateway" $GatewayUrl
