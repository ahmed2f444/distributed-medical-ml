@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_cluster.ps1" -Mode Solo %*
if errorlevel 1 (
    echo.
    echo [ERROR] Solo cluster run exited with an error.
    pause
    exit /b 1
)
echo.
echo Done! Press any key to close.
pause >nul
