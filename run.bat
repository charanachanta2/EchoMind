@echo off
cd /d "%~dp0"
python -c "import sklearn" 2>nul || pip install -r requirements.txt
python app.py
pause
