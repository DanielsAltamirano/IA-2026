@echo off
cd /d "%~dp0"

set "PY312=C:\Users\djalt\AppData\Local\Programs\Python\Python312\python.exe"

if exist "%PY312%" (
    "%PY312%" app_reconocimiento.py
) else (
    py -3.12 app_reconocimiento.py 2>nul || python app_reconocimiento.py
)

if errorlevel 1 (
    echo.
    echo La aplicacion termino con un error (codigo %errorlevel%).
    pause
)
