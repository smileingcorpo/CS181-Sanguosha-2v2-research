param(
    [Parameter(Mandatory=$true)][string]$Workspace,
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [Parameter(Mandatory=$true)][string]$Python
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $Workspace
$root = [IO.Path]::GetFullPath($RunRoot)
$statusPath = Join-Path $root 'postprocess_status.json'
$logPath = Join-Path $root 'postprocess.log'
function Save-State([string]$state, [string]$stage, [string]$message) {
    $value = @{status=$state; stage=$stage; message=$message; pid=$PID; updated_utc=[DateTime]::UtcNow.ToString('o')}
    $tmp = "$statusPath.tmp"
    $value | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $tmp -Encoding UTF8
    Move-Item -LiteralPath $tmp -Destination $statusPath -Force
}
try {
    Save-State 'waiting' 'training' 'Waiting for all configured training jobs; no training interruption.'
    while ($true) {
        $state = Get-Content -LiteralPath (Join-Path $root 'controller_status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($state.status -eq 'complete') { break }
        if ($state.status -in @('failed','incomplete')) { throw "Training controller status: $($state.status)" }
        if (-not $state.pid -or -not (Get-Process -Id $state.pid -ErrorAction SilentlyContinue)) {
            throw 'Training controller is no longer running. Existing model checkpoints are preserved; manual recovery is required.'
        }
        Start-Sleep -Seconds 30
    }
    $manifest = Get-Content -LiteralPath (Join-Path $root 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $cli = @('-B','-u','-m','experiments.evaluation.v03_multiseed_benchmark',
             '--training-root',$root,'--out',(Join-Path $root 'formal_benchmark'),
             '--pairs','100','--test-seed','97000000','--seeds')
    $cli += @($manifest.seeds | ForEach-Object { [string]$_ })
    Save-State 'running' 'blind_benchmark' 'Running all 12 training seeds, 3 pairings, 100 seat-swapped game seeds.'
    & $Python @cli >> $logPath 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Blind benchmark exited with code $LASTEXITCODE" }
    Save-State 'running' 'plots' 'Generating learning and blind-test figures.'
    & $Python -B -m experiments.visualization.v03_multiseed_curves --root $root >> $logPath 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Plot generation exited with code $LASTEXITCODE" }
    Save-State 'complete' 'complete' 'Training, blind benchmark and plots completed. See formal_benchmark/summary.json.'
} catch {
    Save-State 'failed' 'error' $_.Exception.Message
    $_ | Out-String | Add-Content -LiteralPath $logPath -Encoding UTF8
    exit 1
}
