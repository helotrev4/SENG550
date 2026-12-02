# first time setup

python -m venv venv

py -3.14 -m venv venv

.\venv\Scripts\Activate.ps1

# if PowerShell blocks it: Set-ExecutionPolicy -Scope Process Bypass

pip install -r requirements.txt

.\.venv\Scripts\python.exe -m pip install -r requirements.txt

<!-- Connect with MongoDB -->

mongodb://localhost:27017

<!-- Run the file  -->

.\venv\Scripts\python.exe trends\run_trends.py

.\.venv\Scripts\python.exe trends\run_trends.py
