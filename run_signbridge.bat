@echo off
cls
echo Starting SignBridge Desktop Application (Static + Dynamic ISL)...
pushd "%~dp0"
if exist "c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" (
    "c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" ui/app.py
) else (
    python ui/app.py
)
if errorlevel 1 (
    echo SignBridge exited with an error.
    pause
    exit /b
)
pause
