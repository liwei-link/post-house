<#
.SYNOPSIS
    一键发送文件：把文件复制到 outbox/ 并提交、推送到远程仓库。

.DESCRIPTION
    本机作为发送方。接收方只需在另一台机器上执行 git pull 即可拿到文件。

.PARAMETER Files
    要发送的一个或多个文件/文件夹路径。也可以直接把文件拖拽到 send.bat 上。

.EXAMPLE
    .\send.ps1 C:\path\to\report.xlsx
    .\send.ps1 a.txt b.zip "C:\有空格 的路径\c.pdf"
#>

param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Files
)

$ErrorActionPreference = 'Stop'

# 切换到脚本所在目录（即仓库根目录）
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Fail($msg) {
    Write-Host ""
    Write-Host "[失败] $msg" -ForegroundColor Red
    exit 1
}

# 1. 校验参数
if (-not $Files -or $Files.Count -eq 0) {
    Write-Host "用法: 把要发送的文件拖到 send.bat 上，或运行  .\send.ps1 <文件路径> [更多文件...]" -ForegroundColor Yellow
    exit 1
}

# 2. 确保 outbox 目录存在
$Outbox = Join-Path $RepoRoot 'outbox'
if (-not (Test-Path $Outbox)) {
    New-Item -ItemType Directory -Path $Outbox | Out-Null
}

# 3. 发送前先同步远程，避免推送被拒
Write-Host "==> 同步远程仓库 (git pull --rebase) ..." -ForegroundColor Cyan
git pull --rebase --autostash
if ($LASTEXITCODE -ne 0) { Fail "git pull 失败，请先解决冲突后重试。" }

# 4. 复制文件到 outbox
$copied = @()
foreach ($f in $Files) {
    if (-not (Test-Path $f)) {
        Write-Host "[跳过] 找不到: $f" -ForegroundColor Yellow
        continue
    }
    $name = Split-Path $f -Leaf
    $dest = Join-Path $Outbox $name
    Copy-Item -Path $f -Destination $dest -Recurse -Force
    $copied += $name
    Write-Host "  + $name"
}

if ($copied.Count -eq 0) { Fail "没有任何有效文件被复制，已取消发送。" }

# 5. 提交
git add -- outbox
$status = git status --porcelain -- outbox
if ([string]::IsNullOrWhiteSpace($status)) {
    Write-Host "[提示] 文件内容与远程一致，无需提交。" -ForegroundColor Yellow
    exit 0
}

$stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
$msg = "send: " + ($copied -join ', ') + " @ $stamp"
git commit -m $msg
if ($LASTEXITCODE -ne 0) { Fail "git commit 失败。" }

# 6. 推送
Write-Host "==> 推送到远程 ..." -ForegroundColor Cyan
git push
if ($LASTEXITCODE -ne 0) { Fail "git push 失败，请检查网络或权限。" }

Write-Host ""
Write-Host "[成功] 已发送 $($copied.Count) 个文件：$($copied -join ', ')" -ForegroundColor Green
Write-Host "接收方执行 'git pull' 即可获取。" -ForegroundColor Green
