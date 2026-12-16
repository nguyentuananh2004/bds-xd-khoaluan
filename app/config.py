"""Configuration for BDS-XD Forecast web application."""

import os
from pathlib import Path

PRODUCT_DIR = Path(__file__).resolve().parent.parent
THESIS_ROOT = PRODUCT_DIR.parent

# Read-only source datasets from thesis experiments
SRC_STOCK_XLSX = THESIS_ROOT / "data_DNSE" / "CRAWL_STOCK_DNSE.xlsx"
SRC_NEWS_AUTO_XLSX = THESIS_ROOT / "data_baibao" / "bds_news_autotagged.xlsx"
SRC_NEWS_GROUPS_XLSX = THESIS_ROOT / "data_baibao" / "bds_news_12_event_groups.xlsx"
SRC_NEWS_LINKS_CSV = THESIS_ROOT / "slides_workspace" / "Slide_04_Kiem_chung_Tin_tuc_RF" / "news_links_clean.csv"
SRC_D4_CSV = THESIS_ROOT / "slides_workspace" / "Phan_05_Chon_Mo_hinh_Chinh_D4" / "D4_stock_news_rolling7_25feat.csv"
SRC_SIM_CSV = THESIS_ROOT / "slides_workspace" / "Phan_06_Mo_phong_Giao_dich_Gia_lap" / "ket_qua_phan6_mo_phong.csv"

# Product paths
DB_PATH = PRODUCT_DIR / "data" / "bds_forecast.db"
MODELS_DIR = PRODUCT_DIR / "models"
FRONTEND_DIR = PRODUCT_DIR / "frontend"

TICKERS = [
    "CII", "CTD", "DIG", "DXG", "HBC",
    "HUT", "KDH", "LCG", "NLG", "NVL",
    "PDR", "VCG", "VHM", "VIC", "VRE",
]

STOCK_FEATURES = [
    "return_1d", "return_5d_past", "return_10d_past", "return_20d_past",
    "volatility_20d", "intraday_return", "day_range_pct",
    "log_volume", "volume_change_1d", "volume_change_5d",
    "vnindex_return_1d", "vnindex_return_5d", "vnindex_return_20d",
]

ENG_NEWS_7S = [
    "news_log_count_7s", "has_news_7s", "news_abnormal_7s",
    "net_sentiment_7s", "pos_share_7s", "neg_share_7s", "high_sev_share_7s",
]

TOP5_7S = [
    "news_CAT05_7s", "news_CAT07_7s", "news_CAT08_7s", "news_CAT10_7s", "news_CAT12_7s",
]

D4_FEATURES = STOCK_FEATURES + ENG_NEWS_7S + TOP5_7S
ALL12_CAT = [f"CAT{i:02d}" for i in range(1, 13)]

# Auto-sync scheduler (disabled by default until product acceptance)
AUTO_SYNC_ENABLED = os.getenv("AUTO_SYNC_ENABLED", "false").lower() == "true"
AUTO_SYNC_HOUR = int(os.getenv("AUTO_SYNC_HOUR", "15"))
AUTO_SYNC_MINUTE = int(os.getenv("AUTO_SYNC_MINUTE", "35"))

SIGNAL_STRONG_THRESHOLD = 0.55
SIGNAL_WATCH_THRESHOLD = 0.50
