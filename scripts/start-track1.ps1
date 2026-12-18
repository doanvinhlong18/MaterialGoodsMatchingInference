param(
    [string]$Archive = (Join-Path $env:USERPROFILE 'Downloads\materialgoods-mmbert-self-training.zip'),
    [string]$EngineRoot = 'D:\Work\MaterialGoodsMatchingEngine',
    [string]$OutputDirectory,
    [switch]$Resume,
    [string]$RecoverIoFromScriptSha256
)
$ErrorActionPreference = 'Stop'
$inferenceRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$archivePath = (Resolve-Path -LiteralPath $Archive).Path
$enginePath = (Resolve-Path -LiteralPath $EngineRoot).Path
$reportsPath = Join-Path $inferenceRoot 'reports'
$null = New-Item -ItemType Directory -Path $reportsPath -Force
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
if (-not $OutputDirectory) {
    if ($Resume) { throw 'Resume requires the original OutputDirectory.' }
    $OutputDirectory = Join-Path $reportsPath "track1-$runStamp"
}
$outputPath = [IO.Path]::GetFullPath($OutputDirectory)
if ((Test-Path -LiteralPath $outputPath) -and -not $Resume) {
    throw 'Output already exists. Use a fresh directory or explicitly request Resume.'
}
$statusPath = Join-Path $outputPath 'status.json'
if ($Resume -and (Test-Path -LiteralPath $statusPath)) {
    $status = Get-Content -LiteralPath $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($status.complete) { throw 'This benchmark is already complete.' }
    if ($status.pid) {
        $previous = Get-CimInstance Win32_Process -Filter "ProcessId=$($status.pid)" -ErrorAction SilentlyContinue
        if ($previous -and $previous.CommandLine -like '*evaluate_track1.py*') {
            throw 'The original benchmark process is still running.'
        }
    }
}
$runner = Join-Path $PSScriptRoot 'evaluate_track1.py'
$arguments = 'run --locked --with pyarrow==26.0.1 python -u "{0}" --archive "{1}" --output "{2}" --engine-root "{3}"' -f $runner, $archivePath, $outputPath, $enginePath
if ($Resume) { $arguments += ' --resume' }
if ($RecoverIoFromScriptSha256) {
    if (-not $Resume -or $RecoverIoFromScriptSha256 -notmatch '^[0-9a-f]{64}$') {
        throw 'IO recovery requires Resume and the exact original script SHA-256.'
    }
    $arguments += ' --recover-io-from-script-sha256 ' + $RecoverIoFromScriptSha256
}
$stdoutPath = Join-Path $reportsPath "track1-$runStamp.stdout.log"
$stderrPath = Join-Path $reportsPath "track1-$runStamp.stderr.log"
$uvPath = (Get-Command uv -ErrorAction Stop).Source
$benchmarkProcess = Start-Process -FilePath $uvPath -ArgumentList $arguments -WorkingDirectory $inferenceRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
$launch = [ordered]@{
    launcherPid = $benchmarkProcess.Id
    outputDirectory = $outputPath
    stdout = $stdoutPath
    stderr = $stderrPath
    startedAt = [DateTimeOffset]::Now.ToString('o')
    command = $arguments
}
$launchPath = Join-Path $reportsPath "track1-$runStamp.launch.json"
$launch | ConvertTo-Json | Set-Content -LiteralPath $launchPath -Encoding UTF8
$launch | ConvertTo-Json
