"""Dashboard summary router."""

import math
from fastapi import APIRouter, HTTPException, Query
from app.database import db_session
from app.services.ml_service import get_model_version, is_real_model_loaded

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/summary")
def get_dashboard_summary(date: str = Query("latest")):
    with db_session() as conn:
        avail_rows = conn.execute(
            "SELECT DISTINCT date FROM predictions WHERE mode = 'production_live' ORDER BY date DESC"
        ).fetchall()
        available_dates = [r["date"] for r in avail_rows]
        if not available_dates:
            raise HTTPException(status_code=404, detail="Chưa có dữ liệu dự báo trong database.")

        target_date = available_dates[0] if date == "latest" else date
        if target_date not in available_dates:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy dữ liệu phiên {target_date}")

        vni_rows = conn.execute(
            "SELECT date, close FROM vnindex_ohlcv WHERE date <= ? ORDER BY date DESC LIMIT 2",
            (target_date,),
        ).fetchall()
        vni_close = float(vni_rows[0]["close"]) if vni_rows else 0.0
        vni_prev = float(vni_rows[1]["close"]) if len(vni_rows) > 1 else vni_close
        vni_chg = (vni_close / vni_prev - 1.0) if vni_prev else 0.0

        rows = conn.execute(
            """
            SELECT
                p.rank_in_date AS rank,
                p.ticker,
                p.date,
                f.close,
                f.return_1d AS change_1d,
                f.return_5d_past AS change_5d,
                f.news_log_count_7s,
                f.net_sentiment_7s,
                p.prob_up,
                p.pred_label,
                p.signal_tier
            FROM predictions p
            JOIN features_d4 f ON p.ticker = f.ticker AND p.date = f.date
            WHERE p.mode = 'production_live' AND p.date = ?
            ORDER BY p.rank_in_date ASC
            """,
            (target_date,),
        ).fetchall()

        rankings = []
        for r in rows:
            rankings.append(
                {
                    "rank": int(r["rank"]),
                    "ticker": r["ticker"],
                    "date": r["date"],
                    "close": float(r["close"]),
                    "change_1d": float(r["change_1d"]),
                    "change_5d": float(r["change_5d"]),
                    "news_count_7s": int(round(math.expm1(float(r["news_log_count_7s"])))),
                    "net_sentiment_7s": float(r["net_sentiment_7s"]),
                    "prob_up": float(r["prob_up"]),
                    "pred_label": r["pred_label"],
                    "signal_tier": r["signal_tier"],
                }
            )

        return {
            "latest_date": target_date,
            "available_dates": available_dates,
            "vnindex": {"close": round(vni_close, 2), "change_1d": round(vni_chg, 6)},
            "strong_buy_count": sum(1 for r in rankings if r["prob_up"] >= 0.55),
            "top3_qualified_count": sum(1 for r in rankings[:3] if r["prob_up"] >= 0.50),
            "top3": rankings[:3],
            "rankings": rankings,
            "model_loaded": is_real_model_loaded(),
            "model_version": get_model_version(),
        }
