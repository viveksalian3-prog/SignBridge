@echo off
cls
echo Starting Training...
pushd "%~dp0"
"c:\Users\vivek Salian\AppData\Local\Programs\Python\Python312\python.exe" src/train_model.py
if errorlevel 1 (
   echo Training failed!
   pause
   exit /b
)
echo Training finished.
pause
