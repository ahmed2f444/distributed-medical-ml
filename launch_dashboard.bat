@echo off
setlocal
cd /d "%~dp0"
echo Starting Distributed Medical ML Dashboard at http://localhost:8501 ...
echo (Node 0 and Node 1 VMs will auto-boot and sync in the background as soon as the app loads.)
py -m streamlit run dashboard.py
if errorlevel 1 pause
