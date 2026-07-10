param(
    [string]$SSHHost = $env:SSH_HOST,
    [string]$RemoteRoot = "",
    [string]$QemuRoot = "",
    [string]$QemuSource = "",
    [string]$QemuVersion = "9.0.2",
    [switch]$InstallDeps,
    [switch]$BuildQemu,
    [switch]$DownloadImages,
    [switch]$GenerateCloudInit,
    [string]$PublicKeyFile = "",
    [switch]$Force,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($SSHHost)) {
    $SSHHost = "L20x1"
}

$LocalQemuDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalScript = Join-Path $LocalQemuDir "setup_qemu_riscv_env.sh"

if (-not (Test-Path -LiteralPath $LocalScript)) {
    throw "Missing local setup script: $LocalScript"
}

function Invoke-Checked {
    param(
        [string]$Program,
        [string[]]$Arguments
    )
    Write-Host "+ $Program $($Arguments -join ' ')"
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

function Invoke-RemoteCapture {
    param([string]$Command)
    Write-Host "+ ssh $SSHHost $Command"
    $Output = & ssh $SSHHost $Command
    if ($LASTEXITCODE -ne 0) {
        throw "ssh exited with code $LASTEXITCODE"
    }
    return ($Output -join "`n").Trim()
}

function ShellQuote {
    param([string]$Value)
    return "'" + $Value.Replace("'", "'\''") + "'"
}

if ([string]::IsNullOrWhiteSpace($RemoteRoot)) {
    $RemoteRoot = Invoke-RemoteCapture 'printf "%s/riscv" "$HOME"'
}

if ([string]::IsNullOrWhiteSpace($QemuRoot)) {
    $QemuRoot = "$RemoteRoot/qemu-$QemuVersion"
}

$RemoteSetupDir = "$RemoteRoot/lab1/qemu_setup"
$RemoteScript = "$RemoteSetupDir/setup_qemu_riscv_env.sh"

Write-Host "SSHHost:    $SSHHost"
Write-Host "RemoteRoot: $RemoteRoot"
Write-Host "QemuRoot:   $QemuRoot"
if (-not [string]::IsNullOrWhiteSpace($QemuSource)) {
    Write-Host "QemuSource: $QemuSource"
}

Invoke-Checked -Program "ssh" -Arguments @($SSHHost, "mkdir -p $(ShellQuote $RemoteSetupDir)")
Invoke-Checked -Program "scp" -Arguments @($LocalScript, "${SSHHost}:$RemoteScript")
Invoke-Checked -Program "ssh" -Arguments @($SSHHost, "chmod +x $(ShellQuote $RemoteScript)")

$RemoteArgs = @(
    "--root", (ShellQuote $RemoteRoot),
    "--qemu-root", (ShellQuote $QemuRoot),
    "--qemu-version", (ShellQuote $QemuVersion)
)

if (-not [string]::IsNullOrWhiteSpace($QemuSource)) {
    $RemoteArgs += @("--qemu-source", (ShellQuote $QemuSource))
}
if ($InstallDeps) {
    $RemoteArgs += "--install-deps"
}
if ($BuildQemu) {
    $RemoteArgs += "--build-qemu"
}
if ($DownloadImages) {
    $RemoteArgs += "--download-images"
}
if ($GenerateCloudInit) {
    $RemoteArgs += "--generate-cloud-init"
}
if (-not [string]::IsNullOrWhiteSpace($PublicKeyFile)) {
    $RemoteArgs += @("--public-key-file", (ShellQuote $PublicKeyFile))
}
if ($Force) {
    $RemoteArgs += "--force"
}
if ($DryRun) {
    $RemoteArgs += "--dry-run"
}

$RemoteCommand = "bash $(ShellQuote $RemoteScript) " + ($RemoteArgs -join " ")
Invoke-Checked -Program "ssh" -Arguments @($SSHHost, $RemoteCommand)

Write-Host ""
Write-Host "Remote QEMU environment setup command completed."
Write-Host "Next smoke command:"
Write-Host "pwsh -NoProfile -ExecutionPolicy Bypass -File lab1/QEMU测试/smoke_l20x1.ps1 -QemuBase $RemoteRoot -QemuRoot $QemuRoot -RemoteBase $RemoteRoot/lab1"
