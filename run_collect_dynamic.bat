@echo off
cls
echo Starting SignBridge Dynamic ISL Sequence Collection...
pushd "%~dp0"
if exist "c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" (
    "c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" dynamic/collect_sequences.py
) else (
    python dynamic/collect_sequences.py
)
if errorlevel 1 (
    echo Data collection exited with an error.
    pause
    exit /b
)
pause
