<#
.SYNOPSIS
    One-click orchestrator: starts both VirtualBox VMs, runs 2-node PyTorch DDP (Gloo),
    generates benchmark plots + tumor overlays, syncs results back to Windows, and launches the GUI.
#>
param(
    [string]$Username = "ahmed",
    [string]$Node0Vm = "Ubuntu-DDP-Node0",
    [string]$Node1Vm = "Ubuntu-DDP-Node1",
    [string]$Node0Ip = "192.168.56.101",
    [string]$Node1Ip = "192.168.56.102",
    [int]$OmpThreads = 1,
    [int]$Epochs = 8,
    [int]$MaxSamples = 0,
    [switch]$FullDataset,
    [switch]$SkipDashboard
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VBoxManage = "C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"
if (-not (Test-Path $VBoxManage)) {
    throw "VBoxManage.exe not found at '$VBoxManage'."
}

function Start-VmIfNeeded {
    param([string]$VmName)
    $running = & $VBoxManage list runningvms
    if ($running -match "`"$([regex]::Escape($VmName))`"") {
        Write-Host "[OK] $VmName is already running."
    } else {
        Write-Host "Starting $VmName..."
        & $VBoxManage startvm $VmName | Out-Null
    }
}

function Wait-ForSsh {
    param([string]$Ip, [int]$TimeoutSeconds = 180)
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    Write-Host -NoNewline "Waiting for SSH on ${Ip}:22"
    while ((Get-Date) -lt $deadline) {
        $tcp = New-Object System.Net.Sockets.TcpClient
        try {
            $iar = $tcp.BeginConnect($Ip, 22, $null, $null)
            if ($iar.AsyncWaitHandle.WaitOne(1500, $false) -and $tcp.Connected) {
                Write-Host " [READY]"
                return
            }
        } finally {
            $tcp.Close()
        }
        Write-Host -NoNewline "."
        Start-Sleep -Seconds 2
    }
    Write-Host ""
    throw "Timed out waiting for SSH on ${Ip}:22."
}

Write-Host "=== 1/5 Starting Node 0 and waiting for SSH ==="
Start-VmIfNeeded -VmName $Node0Vm
Wait-ForSsh -Ip $Node0Ip

Write-Host "=== 2/5 Starting Node 1 and waiting for SSH ==="
Start-VmIfNeeded -VmName $Node1Vm
Wait-ForSsh -Ip $Node1Ip

Write-Host "=== 3/5 Verifying passwordless SSH keys ==="
& (Join-Path $PSScriptRoot "setup_ssh_keys.ps1") `
    -Username $Username -Hosts @($Node0Ip, $Node1Ip)

$extraFlags = "--epochs $Epochs --num-workers 0"
if (-not $FullDataset -and $MaxSamples -gt 0) {
    $extraFlags += " --max-samples $MaxSamples"
}

Write-Host "=== 4/5 Launching 2-VM PyTorch DDP (Gloo) Training ($Epochs epochs, $(if ($FullDataset -or $MaxSamples -le 0) { 'Full Dataset: 3,929 slices' } else { "MaxSamples=$MaxSamples" })) ==="
$workerCmd = "cd ~/distributed-medical-ml && source ~/ml_env/bin/activate && MASTER_ADDR=$Node0Ip NNODES=2 NODE_RANK=1 OMP_NUM_THREADS=$OmpThreads bash scripts/run_worker.sh $extraFlags"
$masterCmd = "cd ~/distributed-medical-ml && source ~/ml_env/bin/activate && MASTER_ADDR=$Node0Ip NNODES=2 OMP_NUM_THREADS=$OmpThreads bash scripts/run_master.sh $extraFlags && python3 -m scripts.plot_benchmarks --results-dir results && python3 -m scripts.predict_overlay --checkpoint checkpoints/best_medical_unet.pt"

$workerProc = Start-Process -FilePath "ssh.exe" `
    -ArgumentList @("-o", "BatchMode=yes", "$Username@$Node1Ip", "`"$workerCmd`"") `
    -PassThru

Write-Host "Running Master (Rank 0) on $Node0Ip while Worker (Rank 1) runs on $Node1Ip..."
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& ssh.exe -o BatchMode=yes "$Username@$Node0Ip" $masterCmd
$masterExit = $LASTEXITCODE
$ErrorActionPreference = $prevPref
if ($masterExit -ne 0) {
    throw "Master training on $Node0Ip exited with code $masterExit."
}

$workerProc.WaitForExit()
if ($workerProc.ExitCode -ne 0) {
    throw "Worker training on $Node1Ip exited with code $($workerProc.ExitCode)."
}

Write-Host "=== 5/5 Syncing results & model checkpoint back to Windows and Node 1 ==="
$localResults = Join-Path $ProjectRoot "results"
$localCheckpoints = Join-Path $ProjectRoot "checkpoints"
New-Item -ItemType Directory -Force -Path $localResults, $localCheckpoints | Out-Null
$ErrorActionPreference = "Continue"
& scp.exe -r -o BatchMode=yes "$Username@${Node0Ip}:~/distributed-medical-ml/results/*" $localResults
$scpExit = $LASTEXITCODE
if ($scpExit -ne 0) {
    $ErrorActionPreference = $prevPref
    throw "Failed to copy results from $Node0Ip."
}
& scp.exe -o BatchMode=yes "$Username@${Node0Ip}:~/distributed-medical-ml/checkpoints/best_medical_unet.pt" (Join-Path $localCheckpoints "best_medical_unet.pt")
if ($LASTEXITCODE -eq 0) {
    & ssh.exe -o BatchMode=yes "$Username@$Node1Ip" "mkdir -p ~/distributed-medical-ml/checkpoints"
    & scp.exe -o BatchMode=yes (Join-Path $localCheckpoints "best_medical_unet.pt") "$Username@${Node1Ip}:~/distributed-medical-ml/checkpoints/best_medical_unet.pt"
}
$ErrorActionPreference = $prevPref

Write-Host ""
Write-Host "Completed! Synced results into: $localResults"
if (-not $SkipDashboard) {
    Write-Host "Launching Streamlit Dashboard at http://localhost:8501 ..."
    Start-Process -FilePath "py" -ArgumentList @("-m", "streamlit", "run", (Join-Path $ProjectRoot "dashboard.py")) -WorkingDirectory $ProjectRoot
}
