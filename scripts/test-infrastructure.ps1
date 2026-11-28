param([string]$Endpoint = 'http://127.0.0.1:8095', [switch]$LongInput)
$ErrorActionPreference = 'Stop'
$ready = Invoke-RestMethod -Uri "$Endpoint/health/ready" -TimeoutSec 5
$modelManifestPath = Join-Path $PSScriptRoot '..\models\mmbert_joint_full\model-manifest.json'
$expected = Get-Content -LiteralPath $modelManifestPath -Encoding UTF8 -Raw | ConvertFrom-Json
if ($ready.model_id -ne $expected.model_id -or $ready.checkpoint_sha256 -ne $expected.files.'matcher.pt'.sha256) {
    throw 'Joint matcher readiness model identity mismatch.'
}
$groups = @(@{ query_id = 'smoke'; query = @{ name = 'fabricated item' }; candidates = @(
    0..4 | ForEach-Object { @{ id = "fixture-$_"; name = "fabricated item $_"; unit = $null } }
) })
if ($LongInput) {
    $groups[0].query.name = ('fabricated component ' * 80).Trim()
    foreach ($candidate in $groups[0].candidates) { $candidate.name = ('fabricated product variant ' * 64).Trim() }
}
$payload = @{ schema_version = 'joint-match.v1'; groups = $groups } | ConvertTo-Json -Depth 8
$response = Invoke-RestMethod -Uri "$Endpoint/v1/joint-match" -Method Post -ContentType 'application/json' -Body $payload -TimeoutSec 15
$result = $response.results[0]
if ($response.schema_version -ne 'joint-match.v1' -or $response.results.Count -ne 1 -or $result.logits.Count -ne 6 -or $result.probabilities.Count -ne 6) {
    throw 'Invalid joint matcher response shape.'
}
$sum = 0.0
foreach ($probability in $result.probabilities) {
    if ([double]::IsNaN($probability) -or [double]::IsInfinity($probability) -or $probability -lt 0 -or $probability -gt 1) {
        throw 'Invalid joint matcher probability.'
    }
    $sum += $probability
}
if ([Math]::Abs($sum - 1.0) -gt 0.0001) { throw 'Joint matcher probability sum differs from one.' }
Write-Output "Joint matcher READY; model=$($ready.model_id); decision=$($result.raw_decision); scores=6"
