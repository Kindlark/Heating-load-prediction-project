@echo off
setlocal EnableExtensions
pushd "%~dp0" >nul 2>nul || (echo Cannot enter project folder & pause & exit /b 1)

where py >nul 2>nul
if %errorlevel%==0 (
  set "PY=py -3"
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3 was not found. Install Python 3 and try again.
    pause
    exit /b 1
  )
  set "PY=python"
)

%PY% -c "import streamlit, pandas, numpy, xgboost" >nul 2>nul
if errorlevel 1 (
  echo Installing dependencies from requirements.txt...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Dependency installation failed. Check your internet connection and try again.
    pause
    exit /b 1
  )
)

echo Starting HeatLoad AI at http://localhost:8501
start "HeatLoad AI server" cmd /k "%PY% -m streamlit run app\app.py --server.headless true --server.port 8501"
timeout /t 4 /nobreak >nul
start "" http://localhost:8501
echo.
echo The browser should open automatically. Close the "HeatLoad AI server" window to stop the app.
popd >nul 2>nul
endlocal
