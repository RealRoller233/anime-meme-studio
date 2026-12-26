# Windows 便携版 ZIP 与可选 Inno Setup 安装包构建脚本
# 用法（在项目根目录 PowerShell 中执行）：
#   .\packaging\windows\build_windows.ps1 -Version 0.1.0
param(
    [string]$Version = "0.1.0"
)

$ErrorActionPreference = "Stop"
$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RootDir

Write-Host "[1/3] 运行 PyInstaller 构建 Windows 桌面包..."
pyinstaller --clean --noconfirm packaging/pyinstaller/anime-meme-studio.spec

$BundleDir = Join-Path $RootDir "dist\anime-meme-studio"
$OutDir = Join-Path $RootDir "dist\release"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$ZipPath = Join-Path $OutDir "anime-meme-studio-$Version-windows-x64-portable.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Write-Host "[2/3] 压缩便携版 ZIP -> $ZipPath"
Compress-Archive -Path $BundleDir -DestinationPath $ZipPath

$Iscc = Get-Command iscc -ErrorAction SilentlyContinue
if ($null -ne $Iscc) {
    Write-Host "[3/3] 检测到 Inno Setup，编译安装向导 .exe..."
    & $Iscc.Source "/DMyAppVersion=$Version" "packaging\windows\installer.iss"
} else {
    Write-Host "[3/3] 未安装 Inno Setup (iscc)，跳过 .exe 安装包，仅产出便携版 ZIP。"
}
Write-Host "Windows 打包完成 -> $OutDir"
