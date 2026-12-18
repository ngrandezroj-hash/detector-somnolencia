@echo off
rem Abre el detector de somnolencia con la camara 0. Doble clic para iniciarlo.
rem Teclas dentro de la ventana: q salir, c recalibrar (ver README).
title Detector de somnolencia
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo No se encontro el entorno .venv. Ver "Instalacion" en README.md.
    pause
    exit /b 1
)
if not exist "models\face_landmarker.task" (
    echo Falta el modelo. Ejecuta: .venv\Scripts\python.exe scripts\download_model.py
    pause
    exit /b 1
)

set GLOG_minloglevel=2
set TF_CPP_MIN_LOG_LEVEL=2
".venv\Scripts\python.exe" scripts\run.py --camera 0
if errorlevel 1 (
    echo.
    echo La app se cerro con un error. Revisa el mensaje de arriba.
    pause
)
