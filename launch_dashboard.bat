@echo off
setlocal
cd /d "%~dp0"
echo Starting Distributed Medical ML Dashboard at http://localhost:8501 ...
py -m streamlit run dashboard.py
if errorlevel 1 pause
