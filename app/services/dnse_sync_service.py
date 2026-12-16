"""Live sync service to pull latest OHLCV (15 tickers + VNINDEX) from DNSE Entrade Chart API."""

import sqlite3
from datetime import datetime, timedelta
import requests

from app.config import TICKERS
from app.services.feature_pipeline import rebuild_features_in_db
from app.services.ml_service import refresh_live_predictions_in_db
from app.services.news_sync_service import sync_live_news_data

DNSE_STOCK_URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/stock"
DNSE_INDEX_URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/index"


def sync_dnse_market_data(conn: sqlite3.Connection, trigger_type: str = "manual_button") -> dict:
    now_dt = datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    row = conn.execute("SELECT MAX(date) AS max_dt FROM stocks_ohlcv").fetchone()
    max_dt_str = row["max_dt"] if row and row["max_dt"] else "2025-01-01"
    start_dt = datetime.strptime(max_dt_str, "%Y-%m-%d") - timedelta(days=7)

    t_from = int(start_dt.timestamp())
    t_to = int((now_dt + timedelta(days=1)).timestamp())
    headers = {"User-Agent": "Mozilla/5.0"}

    existing_keys = set(
        (r["ticker"], r["date"])
        for r in conn.execute("SELECT ticker, date FROM stocks_ohlcv WHERE date >= ?", (start_dt.strftime("%Y-%m-%d"),)).fetchall()
    )

    new_stock_rows = 0
    try:
        # 1. Fetch 15 tickers
        stock_upserts = []
        for tk in TICKERS:
            r = requests.get(
                DNSE_STOCK_URL,
                params={"from": t_from, "to": t_to, "symbol": tk, "resolution": "1D"},
                headers=headers,
                timeout=12,
            )
            r.raise_for_status()
            d = r.json()
            for i in range(len(d.get("t", []))):
                dt_str = datetime.fromtimestamp(d["t"][i]).strftime("%Y-%m-%d")
                if (tk, dt_str) not in existing_keys:
                    new_stock_rows += 1
                stock_upserts.append(
                    (
                        tk,
                        dt_str,
                        round(float(d["o"][i]), 2),
                        round(float(d["h"][i]), 2),
                        round(float(d["l"][i]), 2),
                        round(float(d["c"][i]), 2),
                        int(d["v"][i]),
                        "dnse_api_live",
                        now_str,
                    )
                )

        conn.executemany(
            """
            INSERT INTO stocks_ohlcv (ticker, date, open, high, low, close, volume, source, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, date) DO UPDATE SET
                open=excluded.open, high=excluded.high, low=excluded.low,
                close=excluded.close, volume=excluded.volume,
                source=excluded.source, updated_at=excluded.updated_at
            """,
            stock_upserts,
        )

        # 2. Fetch VNINDEX
        rv = requests.get(
            DNSE_INDEX_URL,
            params={"from": t_from, "to": t_to, "symbol": "VNINDEX", "resolution": "1D"},
            headers=headers,
            timeout=12,
        )
        rv.raise_for_status()
        dv = rv.json()
        vni_upserts = []
        for i in range(len(dv.get("t", []))):
            dt_str = datetime.fromtimestamp(dv["t"][i]).strftime("%Y-%m-%d")
            vni_upserts.append(
                (
                    dt_str,
                    round(float(dv["o"][i]), 2),
                    round(float(dv["h"][i]), 2),
                    round(float(dv["l"][i]), 2),
                    round(float(dv["c"][i]), 2),
                    int(dv["v"][i]),
                    now_str,
                )
            )
        conn.executemany(
            """
            INSERT INTO vnindex_ohlcv (date, open, high, low, close, volume, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
                open=excluded.open, high=excluded.high, low=excluded.low,
                close=excluded.close, volume=excluded.volume, updated_at=excluded.updated_at
            """,
            vni_upserts,
        )

        # 3. Sync live financial & real-estate news + classify with Supervised NLP
        new_news_articles = 0
        news_note = ""
        try:
            news_res = sync_live_news_data(conn)
            new_news_articles = int(news_res.get("new_articles", 0))
        except Exception as n_exc:
            news_note = f" (lỗi kéo tin: {n_exc})"

        # 4. Rebuild features_d4 & refresh predictions (incorporating both new prices and new news!)
        rebuild_features_in_db(conn)
        refresh_live_predictions_in_db(conn)

        new_max = conn.execute("SELECT MAX(date) AS max_dt FROM stocks_ohlcv").fetchone()["max_dt"]
        msg = (
            f"Đồng bộ thành công: +{new_stock_rows} dòng giá DNSE, "
            f"+{new_news_articles} bài báo mới (phiên mới nhất: {new_max}){news_note}."
        )
        conn.execute(
            "INSERT INTO sync_logs (trigger_type, status, new_stock_rows, latest_date, message, executed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (trigger_type, "SUCCESS", new_stock_rows, new_max, msg, now_str),
        )
        return {
            "ok": True,
            "latest_date": new_max,
            "new_stock_rows": new_stock_rows,
            "new_news_articles": new_news_articles,
            "log": {
                "executed_at": now_str,
                "trigger_type": trigger_type,
                "status": "SUCCESS",
                "new_stock_rows": new_stock_rows,
                "new_news_articles": new_news_articles,
                "latest_date": new_max,
                "message": msg,
            },
        }
    except Exception as exc:
        err_msg = f"Lỗi kết nối DNSE API: {exc}"
        conn.execute(
            "INSERT INTO sync_logs (trigger_type, status, new_stock_rows, latest_date, message, executed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (trigger_type, "FAILED", 0, max_dt_str, err_msg, now_str),
        )
        return {
            "ok": False,
            "latest_date": max_dt_str,
            "log": {
                "executed_at": now_str,
                "trigger_type": trigger_type,
                "status": "FAILED",
                "new_stock_rows": 0,
                "latest_date": max_dt_str,
                "message": err_msg,
            },
        }
