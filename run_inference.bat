@echo off
cls
echo Starting Inference...
pushd "%~dp0"
"c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" src/inference.py
if errorlevel 1 (
   echo Inference crashed!
   pause
   exit /b
)
pause
