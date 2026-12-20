@echo off
chcp 65001 >nul
title Run House Price Project
cd /d "%~dp0"
echo ============================================
echo   Running the whole notebook (fresh kernel)
echo ============================================
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 "House_Price_Project.ipynb"
if errorlevel 1 (
  echo.
  echo [FAILED] there is an error - send me the message above.
) else (
  echo.
  echo [OK] DONE - 0 errors. App files refreshed.
  echo Next: python -m streamlit run app.py
)
echo.
pause
