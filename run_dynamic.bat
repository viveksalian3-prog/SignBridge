@echo off
cls
echo Starting SignBridge Dynamic ISL Recognition (DTW + Fuzzy)...
pushd "%~dp0"
if exist "c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" (
    "c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" dynamic/dynamic_inference.py
) else (
    python dynamic/dynamic_inference.py
)
if errorlevel 1 (
    echo Dynamic inference exited with an error.
    pause
    exit /b
)
pause
