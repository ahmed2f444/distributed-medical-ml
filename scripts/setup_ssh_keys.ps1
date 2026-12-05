<#
.SYNOPSIS
    Configures passwordless ED25519 SSH key auth for Node0 and Node1 (one-time setup).
#>
param(
    [string]$Username = "ahmed",
    [string[]]$Hosts = @("192.168.56.101", "192.168.56.102")
)

$ErrorActionPreference = "Stop"

$sshDir = Join-Path $env:USERPROFILE ".ssh"
$privKey = Join-Path $sshDir "id_ed25519"
$pubKey = Join-Path $sshDir "id_ed25519.pub"

New-Item -ItemType Directory -Force -Path $sshDir | Out-Null
if (-not (Test-Path $privKey)) {
    Write-Host "Generating ED25519 SSH keypair at $privKey..."
    # Windows PowerShell 5.1 strips empty "" args to native EXEs; pass via cmd.exe.
    & cmd.exe /c "ssh-keygen -t ed25519 -q -N `"`" -f `"$privKey`""
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $pubKey)) {
        throw "ssh-keygen failed."
    }
}

$pubKeyContent = (Get-Content $pubKey -Raw).Trim()
$remoteInstallCmd = "mkdir -p ~/.ssh && chmod 700 ~/.ssh && (grep -qxF '$pubKeyContent' ~/.ssh/authorized_keys 2>/dev/null || echo '$pubKeyContent' >> ~/.ssh/authorized_keys) && chmod 600 ~/.ssh/authorized_keys"

$HostList = @($Hosts | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

foreach ($h in $HostList) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & cmd.exe /c "ssh -o BatchMode=yes -o ConnectTimeout=4 -o StrictHostKeyChecking=accept-new $Username@$h true >nul 2>nul"
    $probeExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    if ($probeExit -eq 0) {
        Write-Host "[OK] Passwordless SSH already active for $Username@$h"
        continue
    }

    Write-Host ""
    Write-Host "Installing SSH key on $Username@$h (enter your VM password once):"
    $ErrorActionPreference = "Continue"
    & ssh.exe -o StrictHostKeyChecking=accept-new "$Username@$h" $remoteInstallCmd
    $installExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    if ($installExit -ne 0) {
        throw "Failed to install SSH key on $Username@$h."
    }
    Write-Host "[OK] Key installed on $Username@$h"
}
