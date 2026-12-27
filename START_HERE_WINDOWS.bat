@echo off
title DED Melt Pool Project Setup
echo ==========================================
echo DED Melt Pool Project - Beginner Setup
echo ==========================================
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete. Running metadata check...
python run_pipeline.py --step metadata
echo.
echo Next: python run_pipeline.py --step extract --sample-fps 1
pause
