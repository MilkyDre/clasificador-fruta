@echo off
rem Instala (solo la primera vez) y abre la web. Requiere Python 3.12 de 64 bits.
cd /d "%~dp0"
set "ENTORNO=%USERPROFILE%\venv_fruta"
if not exist "%ENTORNO%\Scripts\python.exe" (
    py -3.12 -m venv "%ENTORNO%"
    if errorlevel 1 goto sinpython
)
"%ENTORNO%\Scripts\python.exe" -m pip install -q -r requirements.txt
if errorlevel 1 goto fallo
"%ENTORNO%\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto fallo
exit /b 0

:sinpython
echo.
echo No se encontro Python 3.12. Instalelo desde https://www.python.org/downloads/
echo TensorFlow no tiene soporte oficial para Python 3.14.
pause
exit /b 1

:fallo
echo.
echo Algo fallo. Copie el mensaje de arriba para revisarlo.
pause
exit /b 1
