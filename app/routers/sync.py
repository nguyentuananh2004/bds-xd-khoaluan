"""DNSE & live news sync endpoints with public rate-limit cooldown."""

from datetime import datetime
from fastapi import APIRouter
from app.config import AUTO_SYNC_ENABLED
from app.database import db_session
from app.services.dnse_sync_service import sync_dnse_market_data

router = APIRouter(prefix="/api/sync", tags=["sync"])
SYNC_COOLDOWN_SECONDS = 300


@router.post("/dnse")
def trigger_dnse_sync():
    with db_session() as conn:
        last_ok = conn.execute(
            """
            SELECT executed_at, latest_date
            FROM sync_logs
            WHERE status = 'SUCCESS' AND trigger_type != 'initial_seed'
            ORDER BY id DESC LIMIT 1
            """
        ).fetchone()
        if last_ok:
            try:
                last_dt = datetime.strptime(last_ok["executed_at"], "%Y-%m-%d %H:%M:%S")
                elapsed = (datetime.now() - last_dt).total_seconds()
                if 0 <= elapsed < SYNC_COOLDOWN_SECONDS:
                    wait_sec = int(SYNC_COOLDOWN_SECONDS - elapsed)
                    msg = f"Dữ liệu vừa được cập nhật cách đây {int(elapsed)} giây. Vui lòng thử lại sau {wait_sec} giây."
                    return {
                        "ok": True,
                        "skipped": True,
                        "latest_date": last_ok["latest_date"],
                        "log": {
                            "executed_at": last_ok["executed_at"],
                            "trigger_type": "cooldown_cache",
                            "status": "SUCCESS",
                            "new_stock_rows": 0,
                            "new_news_articles": 0,
                            "latest_date": last_ok["latest_date"],
                            "message": msg,
                        },
                    }
            except ValueError:
                pass
        return sync_dnse_market_data(conn, trigger_type="manual_button")


@router.get("/status")
def get_sync_status():
    with db_session() as conn:
        row = conn.execute("SELECT MAX(date) AS max_dt FROM stocks_ohlcv").fetchone()
        logs = conn.execute(
            "SELECT executed_at, trigger_type, status, new_stock_rows, latest_date, message FROM sync_logs ORDER BY id DESC LIMIT 15"
        ).fetchall()
        return {
            "auto_sync_enabled": AUTO_SYNC_ENABLED,
            "latest_date": row["max_dt"] if row else None,
            "logs": [dict(r) for r in logs],
        }
