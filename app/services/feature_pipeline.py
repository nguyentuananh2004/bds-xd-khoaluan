"""Strictly causal D4 (Stock + News Rolling 7, 25 features) pipeline."""

import sqlite3
import numpy as np
import pandas as pd

from app.config import D4_FEATURES

TOP5_CAT_CODES = ["CAT05", "CAT07", "CAT08", "CAT10", "CAT12"]


def compute_d4_features(
    stocks_df: pd.DataFrame,
    vnindex_df: pd.DataFrame,
    news_links_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute the exact 25 D4 features (13 market + 7 rolling-7 news + 5 top CAT)
    from raw stocks_ohlcv, vnindex_ohlcv, and news_links tables.
    """
    stocks = stocks_df.copy()
    stocks["date"] = pd.to_datetime(stocks["date"]).dt.strftime("%Y-%m-%d")
    stocks = stocks.sort_values(["ticker", "date"]).reset_index(drop=True)

    vni = vnindex_df.copy()
    vni["date"] = pd.to_datetime(vni["date"]).dt.strftime("%Y-%m-%d")
    vni = vni.sort_values("date").reset_index(drop=True)
    vni["vnindex_return_1d"] = vni["close"].pct_change(1)
    vni["vnindex_return_5d"] = vni["close"].pct_change(5)
    vni["vnindex_return_20d"] = vni["close"].pct_change(20)

    g = stocks.groupby("ticker", group_keys=False)
    stocks["history_sessions"] = g.cumcount() + 1
    stocks["return_1d"] = g["close"].pct_change(1)
    stocks["return_5d_past"] = g["close"].pct_change(5)
    stocks["return_10d_past"] = g["close"].pct_change(10)
    stocks["return_20d_past"] = g["close"].pct_change(20)
    stocks["volatility_20d"] = g["return_1d"].transform(lambda s: s.rolling(20).std())
    stocks["intraday_return"] = stocks["close"] / stocks["open"] - 1.0
    stocks["day_range_pct"] = (stocks["high"] - stocks["low"]) / stocks["close"]
    stocks["log_volume"] = np.log1p(stocks["volume"])
    stocks["volume_change_1d"] = g["volume"].pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    stocks["volume_change_5d"] = g["volume"].pct_change(5).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    stocks["target_end_date"] = g["date"].shift(-5)
    stocks["forward_return_5s"] = g["close"].shift(-5) / stocks["close"] - 1.0

    def _trend_label(x):
        if pd.isna(x):
            return None
        if x > 0:
            return "UP"
        if x < 0:
            return "DOWN"
        return "FLAT"

    stocks["trend_5s"] = stocks["forward_return_5s"].apply(_trend_label)
    stocks["trend_5s_binary"] = stocks["trend_5s"].where(stocks["trend_5s"].isin(["UP", "DOWN"]), None)

    stocks = stocks.merge(
        vni[["date", "vnindex_return_1d", "vnindex_return_5d", "vnindex_return_20d"]],
        on="date",
        how="left",
    )

    # Daily news aggregation per (ticker, effective_session)
    if news_links_df is not None and len(news_links_df) > 0:
        links = news_links_df.copy()
        links["effective_session"] = pd.to_datetime(links["effective_session"]).dt.strftime("%Y-%m-%d")
        links["is_pos"] = (links["sentiment"] == "POSITIVE").astype(int)
        links["is_neg"] = (links["sentiment"] == "NEGATIVE").astype(int)
        links["is_high_sev"] = links["severity"].isin(["HIGH", "CRITICAL"]).astype(int)
        for code in TOP5_CAT_CODES:
            links[code] = (links["event_group_code"] == code).astype(int)

        agg_cols = ["is_pos", "is_neg", "is_high_sev"] + TOP5_CAT_CODES
        daily = (
            links.groupby(["ticker", "effective_session"], as_index=False)
            .agg(daily_news_count=("article_id", "count"), **{c: (c, "sum") for c in agg_cols})
            .rename(columns={"effective_session": "date"})
        )
        full = stocks.merge(daily, on=["ticker", "date"], how="left")
        for c in ["daily_news_count"] + agg_cols:
            full[c] = full[c].fillna(0.0)
    else:
        full = stocks.copy()
        for c in ["daily_news_count", "is_pos", "is_neg", "is_high_sev"] + TOP5_CAT_CODES:
            full[c] = 0.0

    full = full.sort_values(["ticker", "date"]).reset_index(drop=True)
    gf = full.groupby("ticker", group_keys=False)
    raw_cols = ["daily_news_count", "is_pos", "is_neg", "is_high_sev"] + TOP5_CAT_CODES
    for c in raw_cols:
        full[f"w_{c}"] = gf[c].transform(lambda s: s.rolling(7, min_periods=1).sum())

    cnt = full["w_daily_news_count"]
    roll_mean = full.groupby("ticker")["w_daily_news_count"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    ).fillna(0.0)
    roll_std = full.groupby("ticker")["w_daily_news_count"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).std()
    ).fillna(0.0)

    full["news_log_count_7s"] = np.log1p(cnt)
    full["has_news_7s"] = (cnt > 0).astype(int)
    full["news_abnormal_7s"] = (cnt - roll_mean) / (roll_std + 1.0)
    full["net_sentiment_7s"] = (full["w_is_pos"] - full["w_is_neg"]) / (cnt + 1.0)
    full["pos_share_7s"] = full["w_is_pos"] / (cnt + 1.0)
    full["neg_share_7s"] = full["w_is_neg"] / (cnt + 1.0)
    full["high_sev_share_7s"] = full["w_is_high_sev"] / (cnt + 1.0)

    for code in TOP5_CAT_CODES:
        full[f"news_{code}_7s"] = full[f"w_{code}"]

    # Keep rows with >= 21 history sessions (valid 20d indicators), including latest 5 sessions without t+5 yet
    mr = full[full["history_sessions"] >= 21].copy()
    mr[D4_FEATURES] = mr[D4_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    keep_cols = (
        ["ticker", "date", "close"]
        + D4_FEATURES
        + ["history_sessions", "target_end_date", "forward_return_5s", "trend_5s", "trend_5s_binary"]
    )
    return mr[keep_cols].sort_values(["date", "ticker"]).reset_index(drop=True)


def rebuild_features_in_db(conn: sqlite3.Connection) -> int:
    stocks_df = pd.read_sql_query("SELECT ticker, date, open, high, low, close, volume FROM stocks_ohlcv", conn)
    vni_df = pd.read_sql_query("SELECT date, open, high, low, close, volume FROM vnindex_ohlcv", conn)
    links_df = pd.read_sql_query(
        "SELECT article_id, ticker, effective_session, event_group_code, sentiment, severity FROM news_links",
        conn,
    )
    feat_df = compute_d4_features(stocks_df, vni_df, links_df)

    cols = list(feat_df.columns)
    placeholders = ",".join(["?"] * len(cols))
    col_list = ",".join(cols)
    rows = [
        tuple(None if pd.isna(v) else v for v in row)
        for row in feat_df.itertuples(index=False, name=None)
    ]

    conn.execute("DELETE FROM features_d4")
    conn.executemany(f"INSERT INTO features_d4 ({col_list}) VALUES ({placeholders})", rows)
    return len(rows)


def get_whatif_news_context(conn: sqlite3.Connection, ticker: str, base_date: str) -> dict:
    """Return raw rolling-7 counts & 20-session baseline (roll_mean, roll_std) for What-if perturbation."""
    dates_rows = conn.execute(
        "SELECT date FROM stocks_ohlcv WHERE ticker = ? AND date <= ? ORDER BY date DESC LIMIT 27",
        (ticker, base_date),
    ).fetchall()
    dates_asc = [r["date"] for r in reversed(dates_rows)]
    if not dates_asc:
        return {"w_cnt": 0, "w_pos": 0, "w_neg": 0, "w_high": 0, "roll_mean": 0.0, "roll_std": 0.0}

    links_rows = conn.execute(
        "SELECT effective_session, sentiment, severity FROM news_links WHERE ticker = ? AND effective_session <= ?",
        (ticker, base_date),
    ).fetchall()

    daily_cnt = {}
    daily_pos = {}
    daily_neg = {}
    daily_high = {}
    for lr in links_rows:
        dt = lr["effective_session"]
        daily_cnt[dt] = daily_cnt.get(dt, 0) + 1
        if lr["sentiment"] == "POSITIVE":
            daily_pos[dt] = daily_pos.get(dt, 0) + 1
        elif lr["sentiment"] == "NEGATIVE":
            daily_neg[dt] = daily_neg.get(dt, 0) + 1
        if lr["severity"] in ("HIGH", "CRITICAL"):
            daily_high[dt] = daily_high.get(dt, 0) + 1

    # Rolling-7 count for each of the last up to 21 sessions so we match shift(1).rolling(20)
    w_series = []
    for idx in range(len(dates_asc)):
        win = dates_asc[max(0, idx - 6) : idx + 1]
        w_series.append(sum(daily_cnt.get(d, 0) for d in win))

    past_20 = w_series[:-1][-20:]
    roll_mean = float(np.mean(past_20)) if len(past_20) >= 5 else 0.0
    roll_std = float(np.std(past_20, ddof=1)) if len(past_20) >= 5 else 0.0

    last_7_dates = dates_asc[-7:]
    w_cnt = sum(daily_cnt.get(d, 0) for d in last_7_dates)
    w_pos = sum(daily_pos.get(d, 0) for d in last_7_dates)
    w_neg = sum(daily_neg.get(d, 0) for d in last_7_dates)
    w_high = sum(daily_high.get(d, 0) for d in last_7_dates)
    return {
        "w_cnt": w_cnt,
        "w_pos": w_pos,
        "w_neg": w_neg,
        "w_high": w_high,
        "roll_mean": roll_mean,
        "roll_std": roll_std,
    }
