@echo off
chcp 65001 >nul
rem 一键发送：可将文件拖拽到本文件图标上，或双击后按提示操作。
setlocal

set "SCRIPT_DIR=%~dp0"

if "%~1"=="" (
    echo 请把要发送的文件拖到本 send.bat 图标上，即可一键发送。
    echo 或者在命令行运行:  send.bat 文件路径
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%send.ps1" %*

echo.
pause
