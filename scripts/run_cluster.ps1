<#
.SYNOPSIS
    Cluster orchestrator with two modes:
      - Solo:        Starts both local VirtualBox VMs (Node 0 + Node 1) with boot-reset retry and runs 2-node DDP.
      - MultiDevice: Starts local Node 0 VM, detects/uses LAN IP, waits for Partner's Node 1 to connect, and runs 2-node DDP.
#>
param(
    [ValidateSet("Solo", "MultiDevice")]
    [string]$Mode = "Solo",
    [string]$Username = "ahmed",
    [string]$Node1Username = "",
    [string]$Node0Vm = "Ubuntu-DDP-Node0",
    [string]$Node1Vm = "Ubuntu-DDP-Node1",
    [string]$Node0Ip = "192.168.56.101",
    [string]$Node1Ip = "192.168.56.102",
    [string]$MasterLanIp = "",
    [int]$OmpThreads = 1,
    [int]$Epochs = 15,
    [int]$MaxSamples = 0,
    [int]$BootTimeoutSeconds = 160,
    [int]$BootRetries = 2,
    [int]$WaitPartnerTimeoutSeconds = 1800,
    [switch]$Headless,
    [switch]$PartnerSshMode,
    [switch]$FullDataset,
    [switch]$SkipDashboard
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Node1Username)) {
    $Node1Username = $Username
}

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
        if ($Headless) {
            & $VBoxManage startvm $VmName --type headless | Out-Null
        } else {
            & $VBoxManage startvm $VmName | Out-Null
        }
    }
}

function Test-SshPort {
    param([string]$Ip, [int]$TimeoutSeconds = 75)
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    Write-Host -NoNewline "Waiting for SSH on ${Ip}:22"
    while ((Get-Date) -lt $deadline) {
        $tcp = New-Object System.Net.Sockets.TcpClient
        try {
            $iar = $tcp.BeginConnect($Ip, 22, $null, $null)
            if ($iar.AsyncWaitHandle.WaitOne(1500, $false) -and $tcp.Connected) {
                Write-Host " [READY]"
                return $true
            }
        } finally {
            $tcp.Close()
        }
        Write-Host -NoNewline "."
        Start-Sleep -Seconds 2
    }
    Write-Host ""
    return $false
}

function Wait-ForSshWithReset {
    param([string]$VmName, [string]$Ip)
    $attempts = [Math]::Max(1, 1 + $BootRetries)
    for ($attempt = 1; $attempt -le $attempts; $attempt++) {
        if (Test-SshPort -Ip $Ip -TimeoutSeconds $BootTimeoutSeconds) {
            return
        }
        if ($attempt -lt $attempts) {
            if ($attempt -eq 1) {
                Write-Warning "$VmName ($Ip) SSH timed out after ${BootTimeoutSeconds}s (likely VirtualBox NEM boot hang). Resetting VM (attempt $attempt/$attempts)..."
                & $VBoxManage controlvm $VmName reset | Out-Null
            } else {
                Write-Warning "$VmName ($Ip) soft reset stalled. Power-cycling VM cleanly (attempt $attempt/$attempts)..."
                & $VBoxManage controlvm $VmName poweroff 2>$null | Out-Null
                Start-Sleep -Seconds 3
                Start-VmIfNeeded -VmName $VmName
            }
            Start-Sleep -Seconds 3
        }
    }
    throw "Timed out waiting for SSH on ${Ip}:22 after $attempts attempt(s)."
}

Write-Host "=== Mode: $Mode ==="
Write-Host "=== 1/5 Starting Node 0 and waiting for SSH ==="
Start-VmIfNeeded -VmName $Node0Vm
Wait-ForSshWithReset -VmName $Node0Vm -Ip $Node0Ip

$MasterAddrForTrain = $Node0Ip
$SkipLocalNode1 = ($Mode -eq "MultiDevice")

if ($Mode -eq "Solo") {
    Write-Host "=== 2/5 [Solo] Starting local Node 1 and waiting for SSH ==="
    Start-VmIfNeeded -VmName $Node1Vm
    Wait-ForSshWithReset -VmName $Node1Vm -Ip $Node1Ip
} else {
    Write-Host "=== 2/5 [MultiDevice] Detecting reachable LAN/VPN IP on Node 0 ==="
    if (-not [string]::IsNullOrWhiteSpace($MasterLanIp)) {
        $MasterAddrForTrain = $MasterLanIp.Trim()
    } else {
        $tsIp = (& ssh.exe -o BatchMode=yes "$Username@$Node0Ip" "command -v tailscale >/dev/null 2>&1 && tailscale ip -4 2>/dev/null | head -n 1 || true").Trim()
        if ($tsIp) {
            $MasterAddrForTrain = $tsIp
            Write-Host "[OK] Detected Node 0 Tailscale IP: $MasterAddrForTrain (works on any network)"
        } else {
            $detectedIps = & ssh.exe -o BatchMode=yes "$Username@$Node0Ip" "ip -o -4 addr show up scope global | awk '{split(`$4,a,\"/\"); print a[1]}'"
            $lanCandidate = $detectedIps | Where-Object {
                $_ -and ($_ -notlike "10.0.2.*") -and ($_ -notlike "192.168.56.*") -and ($_ -ne "127.0.0.1")
            } | Select-Object -First 1
            if ($lanCandidate) {
                $MasterAddrForTrain = $lanCandidate.Trim()
                Write-Host "[OK] Detected Node 0 LAN IP: $MasterAddrForTrain"
            } else {
                Write-Warning "Node 0 currently only has NAT (10.0.2.x) and Host-Only (192.168.56.101), which another device cannot reach."
                Write-Host "Run 'bash ~/distributed-medical-ml/scripts/setup_tailscale.sh --hostname medical-node0' inside Node 0 once for zero-IP cross-network access (college/home/hotspot)."
                Write-Host "Falling back to MASTER_ADDR=$Node0Ip for now."
            }
        }
    }

    if ($PartnerSshMode) {
        if ($Node1Ip -eq "192.168.56.102") {
            throw "In MultiDevice -PartnerSshMode, pass -Node1Ip <PARTNER_LAN_OR_VPN_IP>."
        }
        Write-Host "Checking SSH connectivity to Partner Node 1 at ${Node1Ip}:22..."
        if (-not (Test-SshPort -Ip $Node1Ip -TimeoutSeconds 60)) {
            throw "Partner Node 1 SSH at ${Node1Ip}:22 is unreachable."
        }
    } else {
        Write-Host ""
        Write-Host "--------------------------------------------------------------------------"
        Write-Host "WAITING FOR PARTNER (NODE 1) TO JOIN ON PORT 29500"
        Write-Host "Give your partner this exact command to run on their machine:"
        Write-Host "  bash scripts/join_cluster.sh --master-addr $MasterAddrForTrain --epochs $Epochs --skip-check"
        Write-Host "Master will wait up to $WaitPartnerTimeoutSeconds seconds for Partner Node 1."
        Write-Host "--------------------------------------------------------------------------"
        Write-Host ""
    }
}

Write-Host "=== 3/5 Verifying passwordless SSH keys ==="
& (Join-Path $PSScriptRoot "setup_ssh_keys.ps1") -Username $Username -Hosts @($Node0Ip)
if (($Mode -eq "Solo") -or $PartnerSshMode) {
    & (Join-Path $PSScriptRoot "setup_ssh_keys.ps1") -Username $Node1Username -Hosts @($Node1Ip)
}

$extraFlags = "--epochs $Epochs --num-workers 0"
if (-not $FullDataset -and $MaxSamples -gt 0) {
    $extraFlags += " --max-samples $MaxSamples"
}

Write-Host "=== 4/5 Launching 2-Node PyTorch DDP (Gloo) Training ($Epochs epochs, $(if ($FullDataset -or $MaxSamples -le 0) { 'Full Dataset: 3,929 slices' } else { "MaxSamples=$MaxSamples" })) ==="
$masterCmd = "cd ~/distributed-medical-ml && source ~/ml_env/bin/activate && DDP_WAIT_TIMEOUT_SEC=$WaitPartnerTimeoutSeconds MASTER_ADDR=$MasterAddrForTrain NNODES=2 OMP_NUM_THREADS=$OmpThreads bash scripts/run_master.sh $extraFlags && python3 -m scripts.plot_benchmarks --results-dir results && python3 -m scripts.predict_overlay --checkpoint checkpoints/best_medical_unet.pt"

$workerProc = $null
if (($Mode -eq "Solo") -or $PartnerSshMode) {
    $workerCmd = "cd ~/distributed-medical-ml && source ~/ml_env/bin/activate && DDP_WAIT_TIMEOUT_SEC=$WaitPartnerTimeoutSeconds MASTER_ADDR=$MasterAddrForTrain NNODES=2 NODE_RANK=1 OMP_NUM_THREADS=$OmpThreads bash scripts/run_worker.sh $extraFlags"
    $workerProc = Start-Process -FilePath "ssh.exe" `
        -ArgumentList @("-o", "BatchMode=yes", "$Node1Username@$Node1Ip", "`"$workerCmd`"") `
        -PassThru
}

Write-Host "Running Master (Rank 0) on $Node0Ip (MASTER_ADDR=$MasterAddrForTrain:29500)..."
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& ssh.exe -o BatchMode=yes "$Username@$Node0Ip" $masterCmd
$masterExit = $LASTEXITCODE
$ErrorActionPreference = $prevPref
if ($masterExit -ne 0) {
    throw "Master training on $Node0Ip exited with code $masterExit."
}

if ($null -ne $workerProc) {
    $workerProc.WaitForExit()
    if ($workerProc.ExitCode -ne 0) {
        throw "Worker training on $Node1Ip exited with code $($workerProc.ExitCode)."
    }
}

Write-Host "=== 5/5 Syncing results & model checkpoint back to Windows ==="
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
if ($LASTEXITCODE -eq 0 -and (($Mode -eq "Solo") -or $PartnerSshMode)) {
    & ssh.exe -o BatchMode=yes "$Node1Username@$Node1Ip" "mkdir -p ~/distributed-medical-ml/checkpoints"
    & scp.exe -o BatchMode=yes (Join-Path $localCheckpoints "best_medical_unet.pt") "$Node1Username@${Node1Ip}:~/distributed-medical-ml/checkpoints/best_medical_unet.pt"
}
$ErrorActionPreference = $prevPref

Write-Host ""
Write-Host "Completed! Synced results into: $localResults"
if (-not $SkipDashboard) {
    Write-Host "Launching Streamlit Dashboard at http://localhost:8501 ..."
    Start-Process -FilePath "py" -ArgumentList @("-m", "streamlit", "run", (Join-Path $ProjectRoot "dashboard.py")) -WorkingDirectory $ProjectRoot
}
