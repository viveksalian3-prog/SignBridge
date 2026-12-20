# Comprehensive Guide: Transferring & Running the Project on a New PC

To successfully share and run this project on another computer, you must follow these exact instructions. The `.venv` folder and current `.bat` files are specifically tied to *your* personal PC, so a direct copy-paste will result in errors. 

Follow this complete 4-stage guide.

---

## Stage 1: Preparation (On YOUR Current PC)

Before sharing the project, you need to package it correctly so it doesn't break.

1. **Open File Explorer** and navigate to your `IPPR event` folder on your Desktop.
2. **Delete or Ignore the `.venv` folder:** 
   * This folder contains megabytes of installed libraries that are hard-linked to your specific `C:\Users\vivek Salian\...` path. If you send this to another PC, Python will get confused and crash.
3. **Create a ZIP File:**
   * Select all the files **except `.venv`** (`data`, `models`, `src`, `requirements.txt`, `README.md`, etc.).
   * Right-click the selected files $\rightarrow$ **Compress to ZIP file** (or use WinRAR/7-Zip).
   * Name it `Hand_Sign_Project.zip`.
4. **Transfer the ZIP:** Copy this ZIP file to a Pen Drive, Google Drive, or email to transfer it.

---

## Stage 2: Setting up the Target PC (On the UNKNOWN PC)

Even if the other PC has a code editor (like VS Code), **Python must be installed** on the system to run the app.

1. **Extract the ZIP:** 
   * Move the ZIP file to the new PC's Desktop and extract it to a normal folder.
2. **Download Python:**
   * Go to [https://www.python.org/downloads/](https://www.python.org/downloads/) on the new PC.
   * Download the latest Python installer (e.g., Python 3.11 or 3.12).
3. **Install Python (CRITICAL STEP):**
   * > [!CAUTION]
     > When you run the Python installer, look at the very bottom of the first setup window. **You MUST check the box that says "Add Python to PATH" or "Add python.exe to PATH"**. If you forget this, the code editor will not be able to find Python!
   * Click "Install Now".
4. **Open the Code Editor:** 
   * Open VS Code (or whichever editor is installed).
   * Go to **File $\rightarrow$ Open Folder** and select the extracted `Hand_Sign_Project` folder.

---

## Stage 3: Installing the Libraries (On the UNKNOWN PC)

Because we deleted the `.venv` folder to make it portable, we need to redownload the required AI libraries (`mediapipe`, `opencv-python`, etc.) on the new PC.

1. **Open the Terminal in the Code Editor:**
   * In VS Code, go to the top menu: **Terminal $\rightarrow$ New Terminal**. A terminal window will open at the bottom.
2. **Install the Requirements:**
   * In the terminal, exactly type the following command and hit **Enter**:
     ```bash
     pip install -r requirements.txt
     ```
   * *Note: If it says `pip is not recognized`, try `pip3 install -r requirements.txt` or `python -m pip install -r requirements.txt`.*
3. Wait for the download to finish. It will take a minute or two to install everything.

---

## Stage 4: Running the Code (On the UNKNOWN PC)

The original `.bat` files (`run_collect.bat`, etc.) have your personal `c:\Users\vivek Salian\...` path written inside them, so they will **fail instantly** on the new PC. 

Instead, you have two options to run the project.

### Option A: Run manually from the Terminal (Recommended)
Inside the same terminal where you just installed the requirements, run the Python files manually:

* **To run the data collection:**
  ```bash
  python src/collect_data.py
  ```
* **To train the AI model:**
  ```bash
  python src/train_model.py
  ```
* **To run the real-time camera inference:**
  ```bash
  python src/inference.py
  ```

### Option B: Create Portable Batch Files on the New PC
If you want the "double-click to run" experience on the new PC, you can create new batch files inside the folder there. 

Create a new text file, name it `portable_inference.bat`, and paste this exact text inside:
```bat
@echo off
cls
echo Starting Inference...
pushd "%~dp0"
python src/inference.py
if errorlevel 1 (
   echo Inference crashed! Did you forget to run "pip install -r requirements.txt"?
   pause
   exit /b
)
pause
```
You can double-click this new `.bat` file to run the camera immediately without typing commands.
