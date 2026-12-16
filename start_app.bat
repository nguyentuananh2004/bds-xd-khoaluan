@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   BDS-XD FORECAST - KHOI DONG HE THONG DU BAO 5 PHIEN
echo ========================================================

if not exist "data\bds_forecast.db" (
    echo [1/2] Dang khoi tao co so du lieu SQLite...
    python scripts\init_db.py
)

if not exist "models\rf_d4_full.joblib" (
    echo [2/2] Dang huan luyen va tich hop mo hinh RandomForest D4 + Supervised NLP...
    python scripts\train_and_integrate_models.py
)

set AUTO_SYNC_ENABLED=true
echo.
echo [SAN SANG] Dang mo trinh duyet tai http://127.0.0.1:8000 ...
echo (Che do tu dong cap nhat gia DNSE: BAT - AUTO_SYNC_ENABLED=true)
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

uvicorn app.main:app --host 127.0.0.1 --port 8000
