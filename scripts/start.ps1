param([switch]$Docker, [int]$Port = 8095)
$ErrorActionPreference = 'Stop'
$inferenceRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location -LiteralPath $inferenceRoot
try {
    if ($Docker) {
        docker compose up -d --build --wait
        if ($LASTEXITCODE -ne 0) { throw 'Joint matcher Docker startup failed.' }
    } else {
        uv sync --locked
        if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
        $uvRunArguments = @('run', '--locked')
        if (Test-Path -LiteralPath '.env') { $uvRunArguments += @('--env-file', '.env') }
        $uvRunArguments += @('uvicorn', 'joint_matcher.app:app', '--host', '127.0.0.1', '--port', "$Port", '--no-access-log')
        & uv @uvRunArguments
        if ($LASTEXITCODE -ne 0) { throw 'Joint matcher startup failed.' }
    }
} finally { Pop-Location }
