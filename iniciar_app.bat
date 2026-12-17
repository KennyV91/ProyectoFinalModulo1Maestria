@echo off
title Pronostico de demanda - SAVAL
cd /d "%~dp0"
if not exist venv_pronostico\Scripts\activate.bat (
    echo No se encontro el entorno venv_pronostico en esta carpeta.
    pause
    exit /b 1
)
call venv_pronostico\Scripts\activate.bat
python -m streamlit run app.py
pause
