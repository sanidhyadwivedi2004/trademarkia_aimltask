@echo off
echo Creating virtual environment...
python -m venv venv

echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Setup complete!
echo.
echo Next steps:
echo 1. Run: python prepare_data.py
echo 2. Run: python fuzzy_clustering.py
echo 3. Run: uvicorn api:app --reload
echo.
