"""SQLite connection helper and schema initialization."""

import sqlite3
from contextlib import contextmanager
from app.config import DB_PATH


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_session():
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema() -> None:
    with db_session() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS stocks_ohlcv (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                source TEXT NOT NULL DEFAULT 'dnse_seed',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (ticker, date)
            );
            CREATE INDEX IF NOT EXISTS idx_stocks_date ON stocks_ohlcv(date);

            CREATE TABLE IF NOT EXISTS vnindex_ohlcv (
                date TEXT PRIMARY KEY,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS news_articles (
                article_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                url TEXT,
                source TEXT,
                pub_datetime TEXT,
                event_date TEXT NOT NULL,
                is_t_plus_1 INTEGER NOT NULL DEFAULT 0,
                tickers_csv TEXT,
                event_group_code TEXT NOT NULL,
                event_group_name TEXT,
                sentiment TEXT NOT NULL,
                severity TEXT NOT NULL,
                label_source TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_news_event_date ON news_articles(event_date);
            CREATE INDEX IF NOT EXISTS idx_news_cat ON news_articles(event_group_code);
            CREATE INDEX IF NOT EXISTS idx_news_sent ON news_articles(sentiment);

            CREATE TABLE IF NOT EXISTS news_links (
                article_id INTEGER NOT NULL,
                ticker TEXT NOT NULL,
                effective_session TEXT NOT NULL,
                event_group_code TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                severity TEXT NOT NULL,
                PRIMARY KEY (article_id, ticker)
            );
            CREATE INDEX IF NOT EXISTS idx_links_ticker_date ON news_links(ticker, effective_session);

            CREATE TABLE IF NOT EXISTS features_d4 (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                close REAL NOT NULL,
                return_1d REAL NOT NULL,
                return_5d_past REAL NOT NULL,
                return_10d_past REAL NOT NULL,
                return_20d_past REAL NOT NULL,
                volatility_20d REAL NOT NULL,
                intraday_return REAL NOT NULL,
                day_range_pct REAL NOT NULL,
                log_volume REAL NOT NULL,
                volume_change_1d REAL NOT NULL,
                volume_change_5d REAL NOT NULL,
                vnindex_return_1d REAL NOT NULL,
                vnindex_return_5d REAL NOT NULL,
                vnindex_return_20d REAL NOT NULL,
                news_log_count_7s REAL NOT NULL,
                has_news_7s INTEGER NOT NULL,
                news_abnormal_7s REAL NOT NULL,
                net_sentiment_7s REAL NOT NULL,
                pos_share_7s REAL NOT NULL,
                neg_share_7s REAL NOT NULL,
                high_sev_share_7s REAL NOT NULL,
                news_CAT05_7s REAL NOT NULL,
                news_CAT07_7s REAL NOT NULL,
                news_CAT08_7s REAL NOT NULL,
                news_CAT10_7s REAL NOT NULL,
                news_CAT12_7s REAL NOT NULL,
                history_sessions INTEGER NOT NULL,
                target_end_date TEXT,
                forward_return_5s REAL,
                trend_5s TEXT,
                trend_5s_binary TEXT,
                PRIMARY KEY (ticker, date)
            );
            CREATE INDEX IF NOT EXISTS idx_feat_date ON features_d4(date);

            CREATE TABLE IF NOT EXISTS predictions (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                mode TEXT NOT NULL,
                prob_up REAL NOT NULL,
                pred_label TEXT NOT NULL,
                signal_tier TEXT NOT NULL,
                rank_in_date INTEGER NOT NULL,
                fold_id INTEGER,
                actual_return_5s REAL,
                actual_trend TEXT,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (ticker, date, mode)
            );
            CREATE INDEX IF NOT EXISTS idx_pred_mode_date ON predictions(mode, date);

            CREATE TABLE IF NOT EXISTS whatif_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                base_date TEXT NOT NULL,
                input_title TEXT NOT NULL,
                pred_sentiment TEXT NOT NULL,
                pred_severity TEXT NOT NULL,
                pred_cat TEXT NOT NULL,
                prob_before REAL NOT NULL,
                prob_after REAL NOT NULL,
                delta_prob REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sync_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trigger_type TEXT NOT NULL,
                status TEXT NOT NULL,
                new_stock_rows INTEGER NOT NULL DEFAULT 0,
                latest_date TEXT,
                message TEXT,
                executed_at TEXT NOT NULL
            );
            """
        )
