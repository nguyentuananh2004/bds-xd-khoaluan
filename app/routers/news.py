"""News repository & Supervised NLP What-if simulation endpoints."""

import math
from datetime import datetime
from fastapi import APIRouter, HTTPException, Query

from app.config import D4_FEATURES, TICKERS
from app.database import db_session
from app.schemas import WhatIfRequest
from app.services.feature_pipeline import get_whatif_news_context
from app.services.ml_service import predict_d4_row
from app.services.nlp_service import classify_headline

router = APIRouter(prefix="/api/news", tags=["news"])


@router.get("")
def list_news(
    ticker: str = Query(""),
    sentiment: str = Query(""),
    severity: str = Query(""),
    source: str = Query(""),
    q: str = Query(""),
    page: int = Query(1, ge=1),
    page_size: int = Query(8, ge=1, le=100),
):
    with db_session() as conn:
        clauses = []
        params = []
        tk = ticker.upper().strip()
        if tk:
            clauses.append("EXISTS (SELECT 1 FROM news_links l WHERE l.article_id = a.article_id AND l.ticker = ?)")
            params.append(tk)
        if sentiment.strip():
            clauses.append("a.sentiment = ?")
            params.append(sentiment.strip().upper())
        if severity.strip():
            clauses.append("a.severity = ?")
            params.append(severity.strip().upper())
        if source.strip():
            clauses.append("a.label_source = ?")
            params.append(source.strip())
        if q.strip():
            clauses.append("LOWER(a.title) LIKE ?")
            params.append(f"%{q.strip().lower()}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        total = conn.execute(f"SELECT COUNT(*) AS cnt FROM news_articles a {where_sql}", params).fetchone()["cnt"]
        total_corpus = conn.execute("SELECT COUNT(*) AS cnt FROM news_articles").fetchone()["cnt"]

        offset = (page - 1) * page_size
        rows = conn.execute(
            f"""
            SELECT
                a.article_id,
                a.event_date AS effective_session,
                a.pub_datetime,
                a.tickers_csv AS ticker,
                a.title,
                a.event_group_code,
                a.sentiment,
                a.severity,
                a.label_source
            FROM news_articles a
            {where_sql}
            ORDER BY a.event_date DESC, a.article_id DESC
            LIMIT ? OFFSET ?
            """,
            params + [page_size, offset],
        ).fetchall()

        sent_rows = conn.execute(
            "SELECT sentiment, COUNT(*) AS cnt FROM news_articles GROUP BY sentiment"
        ).fetchall()
        cat_rows = conn.execute(
            "SELECT event_group_code, COUNT(*) AS cnt FROM news_articles GROUP BY event_group_code"
        ).fetchall()

        return {
            "total": int(total),
            "total_clean_corpus": int(total_corpus),
            "page": page,
            "page_size": page_size,
            "items": [dict(r) for r in rows],
            "sentiment_distribution": {r["sentiment"]: int(r["cnt"]) for r in sent_rows},
            "cat_distribution": {r["event_group_code"]: int(r["cnt"]) for r in cat_rows},
        }


@router.post("/whatif")
def run_whatif_simulation(req: WhatIfRequest):
    tk = req.ticker.upper().strip()
    if tk not in TICKERS:
        raise HTTPException(status_code=404, detail=f"Mã cổ phiếu '{req.ticker}' không hợp lệ.")

    title = req.title.strip()
    with db_session() as conn:
        if req.date:
            feat_row = conn.execute(
                "SELECT * FROM features_d4 WHERE ticker = ? AND date = ?",
                (tk, req.date),
            ).fetchone()
        else:
            feat_row = conn.execute(
                "SELECT * FROM features_d4 WHERE ticker = ? ORDER BY date DESC LIMIT 1",
                (tk,),
            ).fetchone()
        if not feat_row:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy dữ liệu đặc trưng cho mã {tk}.")

        base_date = feat_row["date"]
        feats_before = {k: float(feat_row[k]) for k in D4_FEATURES}
        pred_before = predict_d4_row(feats_before)

        pred_sent, pred_sev, pred_cat, explain = classify_headline(title)
        ctx = get_whatif_news_context(conn, tk, base_date)

        old_cnt = ctx["w_cnt"]
        new_cnt = old_cnt + 1
        new_pos = ctx["w_pos"] + (1 if pred_sent == "POSITIVE" else 0)
        new_neg = ctx["w_neg"] + (1 if pred_sent == "NEGATIVE" else 0)
        new_high = ctx["w_high"] + (1 if pred_sev in ("HIGH", "CRITICAL") else 0)

        feats_after = dict(feats_before)
        feats_after["news_log_count_7s"] = float(math.log1p(new_cnt))
        feats_after["has_news_7s"] = 1.0
        feats_after["news_abnormal_7s"] = float((new_cnt - ctx["roll_mean"]) / (ctx["roll_std"] + 1.0))
        feats_after["net_sentiment_7s"] = float((new_pos - new_neg) / (new_cnt + 1.0))
        feats_after["pos_share_7s"] = float(new_pos / (new_cnt + 1.0))
        feats_after["neg_share_7s"] = float(new_neg / (new_cnt + 1.0))
        feats_after["high_sev_share_7s"] = float(new_high / (new_cnt + 1.0))

        cat_col = f"news_{pred_cat}_7s"
        if cat_col in feats_after:
            feats_after[cat_col] = feats_after[cat_col] + 1.0

        pred_after = predict_d4_row(feats_after)
        delta_prob = round(pred_after["prob_up"] - pred_before["prob_up"], 6)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn.execute(
            """
            INSERT INTO whatif_history (
                ticker, base_date, input_title, pred_sentiment, pred_severity,
                pred_cat, prob_before, prob_after, delta_prob, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tk,
                base_date,
                title,
                pred_sent,
                pred_sev,
                pred_cat,
                pred_before["prob_up"],
                pred_after["prob_up"],
                delta_prob,
                now_str,
            ),
        )

        diff_keys = [
            "news_log_count_7s",
            "news_abnormal_7s",
            "net_sentiment_7s",
            "high_sev_share_7s",
        ]
        if cat_col in feats_after:
            diff_keys.append(cat_col)

        feature_diffs = [
            {"name": k, "before": round(feats_before[k], 4), "after": round(feats_after[k], 4)}
            for k in diff_keys
        ]

        return {
            "created_at": now_str,
            "ticker": tk,
            "base_date": base_date,
            "title": title,
            "pred_sentiment": pred_sent,
            "pred_severity": pred_sev,
            "pred_cat": pred_cat,
            "explain": explain,
            "prob_before": pred_before["prob_up"],
            "prob_after": pred_after["prob_up"],
            "delta_prob": delta_prob,
            "feature_diffs": feature_diffs,
        }


@router.get("/whatif/history")
def get_whatif_history(limit: int = Query(20, ge=1, le=100)):
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT
                created_at,
                ticker,
                base_date,
                input_title AS title,
                pred_sentiment,
                pred_severity,
                pred_cat,
                prob_before,
                prob_after,
                delta_prob
            FROM whatif_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return {"items": [dict(r) for r in rows]}
