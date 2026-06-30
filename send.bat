@echo off
rem One-click send. Drag files onto this icon, or run: send.bat <file>
setlocal

set "SCRIPT_DIR=%~dp0"

if "%~1"=="" (
    echo Drag the files you want to send onto this send.bat icon.
    echo Or run from a terminal:  send.bat ^<file path^>
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%send.ps1" %*

echo.
pause
