param([switch]$Local, [int]$Port = 8095)
$ErrorActionPreference = 'Stop'
$inferenceRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($Local) {
    $inferenceConnections = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($inferenceProcessId in $inferenceConnections) {
        $inferenceProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$inferenceProcessId"
        if ($null -eq $inferenceProcess -or $inferenceProcess.CommandLine -notmatch 'joint_matcher.app:app' -or
            $inferenceProcess.CommandLine.IndexOf($inferenceRoot, [StringComparison]::OrdinalIgnoreCase) -lt 0) {
            throw 'Port belongs to another application; refusing to stop it.'
        }
        Stop-Process -Id $inferenceProcessId -ErrorAction Stop
    }
    return
}
docker compose -f (Join-Path $inferenceRoot 'docker-compose.yml') down
if ($LASTEXITCODE -ne 0) { throw 'Joint matcher Docker stop failed.' }
