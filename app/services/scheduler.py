"""Optional background scheduler for automatic DNSE market data sync."""

import asyncio
from datetime import datetime
from app.config import AUTO_SYNC_ENABLED, AUTO_SYNC_HOUR, AUTO_SYNC_MINUTE
from app.database import db_session
from app.services.dnse_sync_service import sync_dnse_market_data


def _run_sync_once(trigger_type: str) -> None:
    try:
        with db_session() as conn:
            sync_dnse_market_data(conn, trigger_type=trigger_type)
    except Exception:
        # Keep app operational offline on existing SQLite data if DNSE API is unreachable
        pass


async def auto_sync_loop():
    """
    When AUTO_SYNC_ENABLED=true:
    1. Immediately check on startup in a worker thread if DB latest date < today.
    2. Periodically sync once per weekday after market close (15:35).
    """
    if not AUTO_SYNC_ENABLED:
        return

    today_str = datetime.now().strftime("%Y-%m-%d")
    try:
        with db_session() as conn:
            row_s = conn.execute("SELECT MAX(date) AS max_dt FROM stocks_ohlcv").fetchone()
            row_n = conn.execute("SELECT MAX(event_date) AS max_dt FROM news_articles").fetchone()
            max_s = row_s["max_dt"] if row_s else None
            max_n = row_n["max_dt"] if row_n else None
        if not max_s or max_s < today_str or not max_n or max_n < today_str:
            await asyncio.to_thread(_run_sync_once, "auto_startup")
    except Exception:
        pass

    last_run_date = None
    while True:
        now = datetime.now()
        cur_day = now.strftime("%Y-%m-%d")
        is_weekday = now.weekday() < 5
        past_close = (now.hour, now.minute) >= (AUTO_SYNC_HOUR, AUTO_SYNC_MINUTE)
        if is_weekday and past_close and last_run_date != cur_day:
            await asyncio.to_thread(_run_sync_once, "auto_scheduler")
            last_run_date = cur_day
        await asyncio.sleep(60)
