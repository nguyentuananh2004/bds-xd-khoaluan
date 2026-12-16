"""ML inference service for RandomForest (D4). Supports real .joblib (Step 3C) and deterministic fallback (Step 3B)."""

import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from app.config import (
    D4_FEATURES,
    MODELS_DIR,
    SIGNAL_STRONG_THRESHOLD,
    SIGNAL_WATCH_THRESHOLD,
)

_MODEL_CACHE = {"model": None, "mtime": None, "medians": None}


def classify_signal(prob_up: float, rank_in_date: int) -> str:
    if prob_up >= SIGNAL_STRONG_THRESHOLD:
        return "STRONG_BUY"
    if prob_up >= SIGNAL_WATCH_THRESHOLD and rank_in_date <= 3:
        return "TOP3_WATCH"
    if prob_up >= SIGNAL_WATCH_THRESHOLD:
        return "WATCH"
    return "NEUTRAL_DOWN"


def get_loaded_rf_model():
    path = MODELS_DIR / "rf_d4_full.joblib"
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _MODEL_CACHE["model"] is None or _MODEL_CACHE["mtime"] != mtime:
        _MODEL_CACHE["model"] = joblib.load(path)
        _MODEL_CACHE["mtime"] = mtime
        meta_path = MODELS_DIR / "rf_d4_metadata.json"
        if meta_path.exists():
            _MODEL_CACHE["medians"] = json.loads(meta_path.read_text(encoding="utf-8")).get("feature_medians", {})
        else:
            _MODEL_CACHE["medians"] = {}
    return _MODEL_CACHE["model"]


def is_real_model_loaded() -> bool:
    return (MODELS_DIR / "rf_d4_full.joblib").exists()


def get_model_version() -> str:
    return "RandomForest_D4_v1" if is_real_model_loaded() else "placeholder_step3b"


def _placeholder_prob(row: Dict[str, float]) -> float:
    """Deterministic fallback scoring from real D4 features for Step 3B prior to Step 3C model export."""
    score = (
        0.04
        + 0.42 * float(row.get("net_sentiment_7s", 0.0))
        + 0.14 * float(row.get("news_abnormal_7s", 0.0))
        + 1.65 * float(row.get("vnindex_return_5d", 0.0))
        - 0.95 * float(row.get("return_5d_past", 0.0))
        - 3.20 * (float(row.get("volatility_20d", 0.02)) - 0.02)
        + 0.06 * float(row.get("news_CAT05_7s", 0.0))
        + 0.05 * float(row.get("news_CAT07_7s", 0.0))
    )
    prob = 1.0 / (1.0 + np.exp(-score))
    return float(np.clip(prob, 0.15, 0.85))


def predict_d4_batch(df_rows: pd.DataFrame) -> np.ndarray:
    model = get_loaded_rf_model()
    if model is not None:
        X = df_rows[D4_FEATURES].astype(float)
        return model.predict_proba(X)[:, 1]
    return np.array([_placeholder_prob(r) for r in df_rows[D4_FEATURES].to_dict(orient="records")], dtype=float)


def predict_d4_row(row_dict: Dict[str, float]) -> Dict[str, Any]:
    df_one = pd.DataFrame([{k: float(row_dict.get(k, 0.0)) for k in D4_FEATURES}])
    prob = float(predict_d4_batch(df_one)[0])
    pred_label = "UP" if prob >= SIGNAL_WATCH_THRESHOLD else "DOWN"
    tier = "STRONG_BUY" if prob >= SIGNAL_STRONG_THRESHOLD else ("WATCH" if prob >= SIGNAL_WATCH_THRESHOLD else "NEUTRAL_DOWN")
    return {
        "prob_up": round(prob, 6),
        "pred_label": pred_label,
        "signal_tier": tier,
        "model_loaded": is_real_model_loaded(),
        "model_version": get_model_version(),
    }


def explain_d4_row(row_dict: Dict[str, float]) -> List[Dict[str, Any]]:
    """
    Produce human-readable Vietnamese explanation of the top drivers for a D4 row.
    When rf_d4_full.joblib is loaded, computes true marginal probability shift
    P(UP | x) - P(UP | x with feature j set to dataset median) in a single batch call.
    """
    net_sent = float(row_dict.get("net_sentiment_7s", 0.0))
    vni_5d = float(row_dict.get("vnindex_return_5d", 0.0))
    ret_5d = float(row_dict.get("return_5d_past", 0.0))
    abn = float(row_dict.get("news_abnormal_7s", 0.0))
    vol_20 = float(row_dict.get("volatility_20d", 0.0))
    high_sev = float(row_dict.get("high_sev_share_7s", 0.0))

    specs = [
        (
            "net_sentiment_7s",
            "Cảm xúc tin tức 7 phiên",
            f"Cảm xúc ròng {net_sent:+.2f} ({'tích cực' if net_sent > 0 else 'tiêu cực' if net_sent < 0 else 'trung tính'})",
            net_sent * 0.08,
        ),
        (
            "vnindex_return_5d",
            "Xu hướng VNINDEX 5 phiên",
            f"Thị trường chung {vni_5d * 100:+.2f}%",
            vni_5d * 0.65,
        ),
        (
            "return_5d_past",
            "Đà giá 5 phiên quá khứ",
            f"Biến động giá {ret_5d * 100:+.2f}%",
            -ret_5d * 0.42,
        ),
        (
            "news_abnormal_7s",
            "Độ bất thường lượng tin",
            f"{'Cao hơn' if abn >= 0 else 'Thấp hơn'} TB 20 phiên ({abn:+.2f}σ)",
            abn * 0.032,
        ),
        (
            "volatility_20d",
            "Biến động giá 20 phiên",
            f"Độ lệch chuẩn {vol_20 * 100:.2f}%/phiên",
            -(vol_20 - 0.02) * 0.75,
        ),
        (
            "high_sev_share_7s",
            "Tin mức độ Cao / Nghiêm trọng",
            f"Tỷ trọng {high_sev * 100:.1f}% trong 7 phiên",
            high_sev * (0.04 if net_sent >= 0 else -0.06),
        ),
    ]

    model = get_loaded_rf_model()
    if model is not None:
        medians = _MODEL_CACHE.get("medians") or {}
        base_row = {k: float(row_dict.get(k, 0.0)) for k in D4_FEATURES}
        batch = [base_row]
        for feat, _, _, _ in specs:
            perturbed = dict(base_row)
            perturbed[feat] = float(medians.get(feat, 0.0))
            batch.append(perturbed)
        probs = model.predict_proba(pd.DataFrame(batch)[D4_FEATURES])[:, 1]
        p_base = float(probs[0])
        items = [
            {
                "feature": feat,
                "label": label,
                "detail": detail,
                "impact": round(p_base - float(probs[idx + 1]), 4),
            }
            for idx, (feat, label, detail, _) in enumerate(specs)
        ]
    else:
        items = [
            {"feature": feat, "label": label, "detail": detail, "impact": round(fallback_imp, 4)}
            for feat, label, detail, fallback_imp in specs
        ]

    items.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return items


def refresh_live_predictions_in_db(conn: sqlite3.Connection) -> int:
    feat_df = pd.read_sql_query("SELECT * FROM features_d4 ORDER BY date ASC, ticker ASC", conn)
    if feat_df.empty:
        return 0

    probs = predict_d4_batch(feat_df)
    feat_df["prob_up"] = probs
    feat_df["pred_label"] = np.where(feat_df["prob_up"] >= SIGNAL_WATCH_THRESHOLD, "UP", "DOWN")
    feat_df["rank_in_date"] = (
        feat_df.groupby("date")["prob_up"].rank(method="first", ascending=False).astype(int)
    )
    feat_df["signal_tier"] = [
        classify_signal(float(p), int(r)) for p, r in zip(feat_df["prob_up"], feat_df["rank_in_date"])
    ]

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    model_ver = get_model_version()
    rows = []
    for r in feat_df.itertuples(index=False):
        act_ret = None if pd.isna(r.forward_return_5s) else float(r.forward_return_5s)
        act_tr = None if pd.isna(r.trend_5s) else str(r.trend_5s)
        rows.append(
            (
                r.ticker,
                r.date,
                "production_live",
                round(float(r.prob_up), 6),
                r.pred_label,
                r.signal_tier,
                int(r.rank_in_date),
                None,
                act_ret,
                act_tr,
                model_ver,
                now_str,
            )
        )

    conn.execute("DELETE FROM predictions WHERE mode = 'production_live'")
    conn.executemany(
        """
        INSERT INTO predictions (
            ticker, date, mode, prob_up, pred_label, signal_tier,
            rank_in_date, fold_id, actual_return_5s, actual_trend, model_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)
