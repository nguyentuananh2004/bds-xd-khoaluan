"""Initialize SQLite database from clean thesis datasets and verify exact D4 parity (< 1e-9)."""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PRODUCT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PRODUCT_DIR))

from app.config import (
    D4_FEATURES,
    DB_PATH,
    SRC_D4_CSV,
    SRC_NEWS_AUTO_XLSX,
    SRC_NEWS_GROUPS_XLSX,
    SRC_NEWS_LINKS_CSV,
    SRC_STOCK_XLSX,
)
from app.database import db_session, init_schema
from app.services.feature_pipeline import rebuild_features_in_db
from app.services.ml_service import refresh_live_predictions_in_db


def main():
    if DB_PATH.exists():
        DB_PATH.unlink()
    init_schema()

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Load stocks & VNINDEX
    df_stocks = pd.read_excel(SRC_STOCK_XLSX, sheet_name="Sheet1")
    df_stocks["date"] = pd.to_datetime(df_stocks["date"]).dt.strftime("%Y-%m-%d")
    df_vni = pd.read_excel(SRC_STOCK_XLSX, sheet_name="VNINDEX")
    df_vni["date"] = pd.to_datetime(df_vni["date"]).dt.strftime("%Y-%m-%d")

    # 2. Load 1,490 clean news articles + group metadata + 2,100 links
    df_auto = pd.read_excel(SRC_NEWS_AUTO_XLSX, sheet_name="AUTO_TAGGED")
    groups_dict = pd.read_excel(SRC_NEWS_GROUPS_XLSX, sheet_name=None)
    df_cat = pd.concat([v for k, v in groups_dict.items() if k.startswith("CAT")], ignore_index=True)
    cat_meta = df_cat.set_index("ID")[["event_group_code", "event_group_name"]].to_dict(orient="index")

    df_links = pd.read_csv(SRC_NEWS_LINKS_CSV)
    df_links["effective_session"] = pd.to_datetime(df_links["effective_session"]).dt.strftime("%Y-%m-%d")

    with db_session() as conn:
        # Insert stocks_ohlcv
        stock_rows = [
            (
                str(r.ticker),
                str(r.date),
                float(r.open),
                float(r.high),
                float(r.low),
                float(r.close),
                int(r.volume),
                "dnse_seed",
                str(getattr(r, "crawl_timestamp", now_str)),
            )
            for r in df_stocks.itertuples(index=False)
        ]
        conn.executemany(
            "INSERT INTO stocks_ohlcv (ticker, date, open, high, low, close, volume, source, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            stock_rows,
        )

        # Insert vnindex_ohlcv
        vni_rows = [
            (
                str(r.date),
                float(r.open),
                float(r.high),
                float(r.low),
                float(r.close),
                int(r.volume),
                str(getattr(r, "crawl_timestamp", now_str)),
            )
            for r in df_vni.itertuples(index=False)
        ]
        conn.executemany(
            "INSERT INTO vnindex_ohlcv (date, open, high, low, close, volume, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            vni_rows,
        )

        # Insert news_articles
        art_rows = []
        for r in df_auto.itertuples(index=False):
            aid = int(r.ID)
            meta = cat_meta.get(aid, {})
            ev_dt = pd.to_datetime(r.event_date).strftime("%Y-%m-%d")
            pub_dt = None if pd.isna(r.pub_datetime) else str(r.pub_datetime)
            title = str(r.title_clean if pd.notna(r.title_clean) else getattr(r, "Tieu_de", ""))
            if not title or title == "nan":
                title = str(df_auto.loc[df_auto["ID"] == aid, "Tieu de"].iloc[0])
            art_rows.append(
                (
                    aid,
                    title,
                    str(r.URL),
                    str(r.Nguon),
                    pub_dt,
                    ev_dt,
                    int(bool(r.is_t_plus_1)),
                    str(getattr(r, "_10", "")) if False else str(df_auto.loc[df_auto["ID"] == aid, "Ma CP"].iloc[0]),
                    str(meta.get("event_group_code", "CAT12")),
                    str(meta.get("event_group_name", "")),
                    str(r.sentiment),
                    str(r.severity),
                    str(r.label_source),
                )
            )
        conn.executemany(
            """
            INSERT INTO news_articles (
                article_id, title, url, source, pub_datetime, event_date,
                is_t_plus_1, tickers_csv, event_group_code, event_group_name,
                sentiment, severity, label_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            art_rows,
        )

        # Insert news_links
        link_rows = [
            (
                int(r.article_id),
                str(r.ticker),
                str(r.effective_session),
                str(r.event_group_code),
                str(r.sentiment_auto),
                str(r.severity_auto),
            )
            for r in df_links.itertuples(index=False)
        ]
        conn.executemany(
            "INSERT INTO news_links (article_id, ticker, effective_session, event_group_code, sentiment, severity) VALUES (?, ?, ?, ?, ?, ?)",
            link_rows,
        )

        # Compute features_d4 & live predictions
        n_feat = rebuild_features_in_db(conn)
        n_pred = refresh_live_predictions_in_db(conn)

        max_dt = df_stocks["date"].max()
        conn.execute(
            "INSERT INTO sync_logs (trigger_type, status, new_stock_rows, latest_date, message, executed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "initial_seed",
                "SUCCESS",
                len(stock_rows),
                max_dt,
                f"Khởi tạo DB: {len(stock_rows)} OHLCV, {len(vni_rows)} VNINDEX, {len(art_rows)} bài báo, {n_feat} dòng D4.",
                now_str,
            ),
        )

        print(f"DB Counts -> stocks_ohlcv={len(stock_rows)}, vnindex_ohlcv={len(vni_rows)}, news_articles={len(art_rows)}, news_links={len(link_rows)}, features_d4={n_feat}, predictions={n_pred}")

        # Verify exact parity against D4_stock_news_rolling7_25feat.csv
        db_feat = pd.read_sql_query("SELECT * FROM features_d4", conn)
        src_d4 = pd.read_csv(SRC_D4_CSV)
        merged = src_d4.merge(db_feat, on=["ticker", "date"], suffixes=("_src", "_db"))
        assert len(merged) == len(src_d4), f"Row count mismatch: {len(merged)} vs {len(src_d4)}"

        max_overall = 0.0
        for col in D4_FEATURES:
            diff = (merged[f"{col}_src"] - merged[f"{col}_db"]).abs().max()
            if diff > max_overall:
                max_overall = diff
            assert diff < 1e-9, f"Feature {col} diff too large: {diff}"
        print(f"D4 25-feature parity check PASSED on {len(merged)} rows! max_abs_diff = {max_overall:.2e}")


if __name__ == "__main__":
    main()
