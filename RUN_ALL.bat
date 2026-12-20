@echo off
chcp 65001 >nul
title Run House Price Project
echo ============================================
echo   Running the whole notebook (fresh kernel)
echo ============================================
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 "C:\Users\Momen\Desktop\House_Price_Project.ipynb"
if errorlevel 1 (
  echo.
  echo [FAILED] there is an error - send me the message above.
) else (
  echo.
  echo [OK] DONE - 0 errors. Open: http://localhost:8501
)
echo.
pause
