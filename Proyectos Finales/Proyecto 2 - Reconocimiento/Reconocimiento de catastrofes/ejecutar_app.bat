@echo off
cd /d "%~dp0"

set "TF_CPP_MIN_LOG_LEVEL=2"
set "TF_ENABLE_ONEDNN_OPTS=0"
set "PY312=C:\Users\djalt\AppData\Local\Programs\Python\Python312\python.exe"

if exist "%PY312%" (
    "%PY312%" app_catastrofes.py
) else (
    py -3.12 app_catastrofes.py 2>nul || python app_catastrofes.py
)

if errorlevel 1 (
    echo.
    echo La aplicacion termino con un error (codigo %errorlevel%).
    pause
)
