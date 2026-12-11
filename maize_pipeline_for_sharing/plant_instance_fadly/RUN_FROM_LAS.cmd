@echo off
setlocal
if "%~1"=="" (
  echo Drag a maize-row .las file onto this file, or see README.md.
  pause
  exit /b 1
)
set "PIPE_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PIPE_PY%" set "PIPE_PY=python"
"%PIPE_PY%" -u "%~dp0run_from_las.py" --las "%~1"
set "PIPE_EXIT=%ERRORLEVEL%"
echo.
if "%PIPE_EXIT%"=="0" echo Finished. Open the review folder to inspect candidate plants.
pause
exit /b %PIPE_EXIT%
