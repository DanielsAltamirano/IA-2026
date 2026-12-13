@echo off
cd /d "%~dp0"

set "PY312=C:\Users\djalt\AppData\Local\Programs\Python\Python312\python.exe"

if exist "%PY312%" (
    "%PY312%" juego_pygame_esquivar_centro.py
) else (
    py -3.12 juego_pygame_esquivar_centro.py 2>nul || python juego_pygame_esquivar_centro.py
)

if errorlevel 1 (
    echo.
    echo El juego termino con un error (codigo %errorlevel%).
    pause
)
