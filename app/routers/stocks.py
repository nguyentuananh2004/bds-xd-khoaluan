"""Stock detail and direct D4 prediction endpoints."""

import math
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, Query

from app.config import D4_FEATURES, TICKERS
from app.database import db_session
from app.schemas import DirectPredictRequest
from app.services.ml_service import explain_d4_row, predict_d4_row

router = APIRouter(tags=["stocks"])


def _estimate_target_date(date_str: str) -> str:
    d = datetime.strptime(date_str, "%Y-%m-%d")
    added = 0
    while added < 5:
        d += timedelta(days=1)
        if d.weekday() < 5:
            added += 1
    return d.strftime("%Y-%m-%d")


@router.get("/api/stocks/{ticker}/detail")
def get_stock_detail(ticker: str, date: str = Query("latest"), days: int = Query(120, ge=20, le=500)):
    tk = ticker.upper().strip()
    if tk not in TICKERS:
        raise HTTPException(status_code=404, detail=f"Mã cổ phiếu '{ticker}' không thuộc danh mục 15 mã BĐS–XD.")

    with db_session() as conn:
        avail_rows = conn.execute(
            "SELECT DISTINCT date FROM features_d4 WHERE ticker = ? ORDER BY date DESC",
            (tk,),
        ).fetchall()
        available_dates = [r["date"] for r in avail_rows]
        if not available_dates:
            raise HTTPException(status_code=404, detail=f"Chưa có dữ liệu đặc trưng cho mã {tk}.")

        target_date = available_dates[0] if date == "latest" else date
        if target_date not in available_dates:
            raise HTTPException(status_code=404, detail=f"Không có dữ liệu phiên {target_date} cho mã {tk}.")

        feat_row = conn.execute(
            "SELECT * FROM features_d4 WHERE ticker = ? AND date = ?",
            (tk, target_date),
        ).fetchone()
        pred_row = conn.execute(
            "SELECT * FROM predictions WHERE ticker = ? AND date = ? AND mode = 'production_live'",
            (tk, target_date),
        ).fetchone()

        feat_dict = {k: float(feat_row[k]) for k in D4_FEATURES}
        if pred_row:
            prob_up = float(pred_row["prob_up"])
            pred_label = pred_row["pred_label"]
            signal_tier = pred_row["signal_tier"]
        else:
            p = predict_d4_row(feat_dict)
            prob_up, pred_label, signal_tier = p["prob_up"], p["pred_label"], p["signal_tier"]

        ohlcv_rows = conn.execute(
            """
            SELECT date AS time, open, high, low, close, volume
            FROM stocks_ohlcv
            WHERE ticker = ? AND date <= ?
            ORDER BY date DESC
            LIMIT ?
            """,
            (tk, target_date, days),
        ).fetchall()
        ohlcv = [dict(r) for r in reversed(ohlcv_rows)]

        min_chart_date = ohlcv[0]["time"] if ohlcv else target_date
        vni_rows = conn.execute(
            """
            SELECT date AS time, open, high, low, close, volume
            FROM vnindex_ohlcv
            WHERE date >= ? AND date <= ?
            ORDER BY date ASC
            """,
            (min_chart_date, target_date),
        ).fetchall()
        vnindex = [dict(r) for r in vni_rows]

        # 7-session window ending at target_date
        win7_rows = conn.execute(
            "SELECT date FROM stocks_ohlcv WHERE ticker = ? AND date <= ? ORDER BY date DESC LIMIT 7",
            (tk, target_date),
        ).fetchall()
        win7_start = win7_rows[-1]["date"] if win7_rows else target_date

        news_rows = conn.execute(
            """
            SELECT
                l.article_id,
                l.effective_session,
                a.pub_datetime,
                a.title,
                l.event_group_code,
                l.sentiment,
                l.severity,
                a.label_source
            FROM news_links l
            JOIN news_articles a ON l.article_id = a.article_id
            WHERE l.ticker = ? AND l.effective_session >= ? AND l.effective_session <= ?
            ORDER BY l.effective_session DESC, l.article_id DESC
            """,
            (tk, win7_start, target_date),
        ).fetchall()

        target_end_date = feat_row["target_end_date"] or _estimate_target_date(target_date)

        return {
            "ticker": tk,
            "date": target_date,
            "target_end_date": target_end_date,
            "close": float(feat_row["close"]),
            "prob_up": prob_up,
            "pred_label": pred_label,
            "signal_tier": signal_tier,
            "news_count_7s": int(round(math.expm1(float(feat_row["news_log_count_7s"])))),
            "available_dates": available_dates,
            "ohlcv": ohlcv,
            "vnindex": vnindex,
            "features_d4": feat_dict,
            "top_impacts": explain_d4_row(feat_dict),
            "recent_news": [dict(r) for r in news_rows],
        }


@router.post("/api/predict/direct")
def predict_direct(req: DirectPredictRequest):
    missing = [c for c in D4_FEATURES if c not in req.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Thiếu đặc trưng D4: {missing}")
    return predict_d4_row(req.features)
