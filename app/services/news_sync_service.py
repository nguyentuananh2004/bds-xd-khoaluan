"""Live financial & real-estate news crawler + Supervised NLP labeler for 15 tickers."""

import concurrent.futures
import re
import sqlite3
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

from app.config import TICKERS
from app.services.nlp_service import classify_headlines_batch

VN_TZ = timezone(timedelta(hours=7))
BASELINE_CUTOFF_DATE = "2026-11-18"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

CAT_NAME_MAP = {
    "CAT01": "Kết quả kinh doanh",
    "CAT02": "Dự án và sản phẩm",
    "CAT03": "Pháp lý và quy hoạch",
    "CAT04": "Tài chính và nguồn vốn",
    "CAT05": "Đầu tư và mở rộng",
    "CAT06": "Đấu thầu và thi công",
    "CAT07": "Hạ tầng và đầu tư công",
    "CAT08": "M&A và tái cấu trúc",
    "CAT09": "Thị trường bất động sản",
    "CAT10": "Chính sách và vĩ mô",
    "CAT11": "FDI và hợp tác quốc tế",
    "CAT12": "Hoạt động doanh nghiệp",
}

TICKER_PATTERNS: Dict[str, re.Pattern] = {
    "VIC": re.compile(r"\bVIC\b|vingroup|tập đoàn vin", re.IGNORECASE),
    "VHM": re.compile(r"\bVHM\b|vinhomes", re.IGNORECASE),
    "VRE": re.compile(r"\bVRE\b|vincom retail", re.IGNORECASE),
    "NVL": re.compile(r"\bNVL\b|novaland", re.IGNORECASE),
    "KDH": re.compile(r"\bKDH\b|khang điền", re.IGNORECASE),
    "NLG": re.compile(r"\bNLG\b|nam long", re.IGNORECASE),
    "DXG": re.compile(r"\bDXG\b|đất xanh", re.IGNORECASE),
    "DIG": re.compile(r"\bDIG\b|dic corp|dic group|đầu tư phát triển xây dựng", re.IGNORECASE),
    "PDR": re.compile(r"\bPDR\b|phát đạt", re.IGNORECASE),
    "CTD": re.compile(r"\bCTD\b|coteccons", re.IGNORECASE),
    "VCG": re.compile(r"\bVCG\b|vinaconex", re.IGNORECASE),
    "CII": re.compile(r"\bCII\b|hạ tầng kỹ thuật tp\.?hcm", re.IGNORECASE),
    "HUT": re.compile(r"\bHUT\b|tasco", re.IGNORECASE),
    "LCG": re.compile(r"\bLCG\b|lizen", re.IGNORECASE),
    "HBC": re.compile(r"\bHBC\b|xây dựng hòa bình|tập đoàn hòa bình|hòa bình corp", re.IGNORECASE),
}

RSS_FEEDS = [
    ("RSS:CafeF DN", "https://cafef.vn/doanh-nghiep.rss"),
    ("RSS:CafeF BDS", "https://cafef.vn/bat-dong-san.rss"),
    ("RSS:CafeF TTCK", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("RSS:CafeBiz KD", "https://cafebiz.vn/rss/cau-chuyen-kinh-doanh.rss"),
    ("RSS:VnExpress KD", "https://vnexpress.net/rss/kinh-doanh.rss"),
    ("RSS:Vietnamnet KD", "https://vietnamnet.vn/rss/kinh-doanh.rss"),
    ("RSS:Vietnamnet BDS", "https://vietnamnet.vn/rss/bat-dong-san.rss"),
    ("RSS:DanTri KD", "https://dantri.com.vn/rss/kinh-doanh.rss"),
    ("RSS:DanTri BDS", "https://dantri.com.vn/rss/bat-dong-san.rss"),
]

CAFEF_TIMELINE_CATS = [
    ("API:CafeF DN", "18836"),
    ("API:CafeF BDS", "18835"),
    ("API:CafeF TTCK", "18831"),
]


def _normalize_url(url: str, base: str = "https://cafef.vn") -> str:
    u = str(url or "").strip()
    if not u:
        return ""
    if u.startswith("/"):
        u = base + u
    u = u.split("?")[0].strip()
    return u


def _match_tickers(title: str, forced_ticker: Optional[str] = None) -> List[str]:
    matched = [tk for tk in TICKERS if TICKER_PATTERNS[tk].search(title)]
    if forced_ticker and forced_ticker in TICKERS and forced_ticker not in matched:
        matched.append(forced_ticker)
    return matched


def _parse_pub_datetime(raw: str) -> Optional[datetime]:
    if not raw:
        return None
    s = str(raw).strip()
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=VN_TZ)
        return dt.astimezone(VN_TZ).replace(tzinfo=None)
    except Exception:
        pass

    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(VN_TZ).replace(tzinfo=None)
        return dt
    except Exception:
        pass

    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _compute_effective_session(pub_dt: datetime, trading_dates: List[str]) -> Tuple[str, int]:
    """Map pub_datetime (UTC+7) to effective trading session; shift after 15:00 or non-trading days to T+1."""
    d_str = pub_dt.strftime("%Y-%m-%d")
    t_str = pub_dt.strftime("%H:%M:%S")
    trading_set = set(trading_dates)
    max_trade = trading_dates[-1] if trading_dates else d_str

    is_after_hours = t_str > "15:00:00"
    is_trading_day = (d_str in trading_set) if d_str <= max_trade else (pub_dt.weekday() < 5)

    if is_trading_day and not is_after_hours:
        return d_str, 0

    # Shift to next trading day
    for td in trading_dates:
        if td > d_str:
            return td, 1

    cur = pub_dt + timedelta(days=1)
    while cur.weekday() >= 5:
        cur += timedelta(days=1)
    return cur.strftime("%Y-%m-%d"), 1


def _fetch_cafef_ticker(ticker: str) -> List[dict]:
    url = (
        f"https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx"
        f"?symbol={ticker}&floorID=0&configID=0&PageIndex=1&PageSize=20&Type=2"
    )
    out = []
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return out
        soup = BeautifulSoup(r.text, "lxml")
        for li in soup.select("li"):
            a = li.select_one("a")
            t_el = li.select_one("span.timeTitle")
            if not a or not t_el:
                continue
            title = a.get_text(" ", strip=True)
            href = _normalize_url(a.get("href", ""), "https://cafef.vn")
            pub_dt = _parse_pub_datetime(t_el.get_text(" ", strip=True))
            if title and href and pub_dt:
                out.append(
                    {
                        "title": title,
                        "url": href,
                        "source": "CafeF DN (Ticker)",
                        "pub_dt": pub_dt,
                        "forced_ticker": ticker,
                    }
                )
    except Exception:
        pass
    return out


def _fetch_rss(source_name: str, rss_url: str) -> List[dict]:
    out = []
    try:
        r = requests.get(rss_url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return out
        root = ET.fromstring(r.content)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = _normalize_url(item.findtext("link") or "")
            pub_dt = _parse_pub_datetime(item.findtext("pubDate") or "")
            if title and link and pub_dt:
                out.append(
                    {
                        "title": title,
                        "url": link,
                        "source": source_name,
                        "pub_dt": pub_dt,
                        "forced_ticker": None,
                    }
                )
    except Exception:
        pass
    return out


def _fetch_cafef_timeline(source_name: str, cat_id: str, min_date_str: str) -> List[dict]:
    out = []
    for page in range(1, 10):
        url = f"https://cafef.vn/timelinelist/{cat_id}/{page}.chn"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200 or not r.text.strip():
                break
            soup = BeautifulSoup(r.text, "lxml")
            items = soup.select("div.tlitem")
            if not items:
                break
            oldest_in_page = None
            for it in items:
                a = it.select_one("h3 a")
                t_el = it.select_one("span.time")
                if not a or not t_el:
                    continue
                title = a.get_text(" ", strip=True)
                href = _normalize_url(a.get("href", ""), "https://cafef.vn")
                pub_dt = _parse_pub_datetime(t_el.get("title") or t_el.get_text(strip=True))
                if title and href and pub_dt:
                    d_str = pub_dt.strftime("%Y-%m-%d")
                    oldest_in_page = d_str if oldest_in_page is None else min(oldest_in_page, d_str)
                    out.append(
                        {
                            "title": title,
                            "url": href,
                            "source": source_name,
                            "pub_dt": pub_dt,
                            "forced_ticker": None,
                        }
                    )
            if oldest_in_page and oldest_in_page < min_date_str:
                break
        except Exception:
            break
    return out


def sync_live_news_data(conn: sqlite3.Connection) -> dict:
    """Crawl live articles after 2026-11-18, classify with Supervised NLP, and insert into SQLite."""
    row_max = conn.execute("SELECT MAX(article_id) AS max_id, MAX(event_date) AS max_dt FROM news_articles").fetchone()
    next_id = int(row_max["max_id"] or 0) + 1
    max_ev = row_max["max_dt"] or BASELINE_CUTOFF_DATE
    min_cutoff = max(BASELINE_CUTOFF_DATE, (datetime.strptime(max_ev, "%Y-%m-%d") - timedelta(days=3)).strftime("%Y-%m-%d"))

    existing_urls = set()
    existing_titles = set()
    for r in conn.execute("SELECT url, title FROM news_articles").fetchall():
        if r["url"]:
            existing_urls.add(_normalize_url(r["url"]))
        if r["title"]:
            existing_titles.add(r["title"].strip().lower())

    trading_dates = [r["date"] for r in conn.execute("SELECT date FROM stocks_ohlcv WHERE ticker = 'VHM' ORDER BY date ASC").fetchall()]

    # Fetch concurrently from CafeF ticker feeds, RSS feeds, and CafeF timeline
    raw_items: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futures = [ex.submit(_fetch_cafef_ticker, tk) for tk in TICKERS]
        futures.extend(ex.submit(_fetch_rss, name, url) for name, url in RSS_FEEDS)
        futures.extend(ex.submit(_fetch_cafef_timeline, name, cid, min_cutoff) for name, cid in CAFEF_TIMELINE_CATS)
        for fut in concurrent.futures.as_completed(futures):
            raw_items.extend(fut.result())

    # Deduplicate and filter strictly after BASELINE_CUTOFF_DATE (preserving 1,490 original articles untouched)
    candidates = []
    seen_urls = set(existing_urls)
    seen_titles = set(existing_titles)

    # Sort newest first, preferring CafeF ticker-forced entries first
    raw_items.sort(key=lambda x: (x["forced_ticker"] is None, -x["pub_dt"].timestamp()))

    for it in raw_items:
        pub_dt = it["pub_dt"]
        pub_date_str = pub_dt.strftime("%Y-%m-%d")
        if pub_date_str <= BASELINE_CUTOFF_DATE:
            continue
        url_norm = it["url"]
        title_clean = re.sub(r"\s+", " ", it["title"]).strip()
        title_key = title_clean.lower()
        if not url_norm or not title_clean:
            continue
        if url_norm in seen_urls or title_key in seen_titles:
            continue

        matched_tickers = _match_tickers(title_clean, it["forced_ticker"])
        if not matched_tickers:
            continue

        seen_urls.add(url_norm)
        seen_titles.add(title_key)
        eff_date, is_t1 = _compute_effective_session(pub_dt, trading_dates)
        candidates.append(
            {
                "title": title_clean,
                "url": url_norm,
                "source": it["source"],
                "pub_datetime": pub_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "event_date": eff_date,
                "is_t_plus_1": is_t1,
                "tickers": matched_tickers,
            }
        )

    if not candidates:
        return {
            "ok": True,
            "new_articles": 0,
            "new_links": 0,
            "latest_news_date": max_ev,
            "message": "Không có bài báo mới phù hợp 15 mã.",
        }

    # Sort chronologically before assigning article_id
    candidates.sort(key=lambda x: x["pub_datetime"])
    preds = classify_headlines_batch([c["title"] for c in candidates])

    art_rows = []
    link_rows = []
    for idx, (cand, (sent, sev, cat)) in enumerate(zip(candidates, preds)):
        aid = next_id + idx
        art_rows.append(
            (
                aid,
                cand["title"],
                cand["url"],
                cand["source"],
                cand["pub_datetime"],
                cand["event_date"],
                cand["is_t_plus_1"],
                ", ".join(cand["tickers"]),
                cat,
                CAT_NAME_MAP.get(cat, ""),
                sent,
                sev,
                "supervised_nlp_live",
            )
        )
        for tk in cand["tickers"]:
            link_rows.append((aid, tk, cand["event_date"], cat, sent, sev))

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
    conn.executemany(
        """
        INSERT INTO news_links (article_id, ticker, effective_session, event_group_code, sentiment, severity)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        link_rows,
    )

    latest_news = max(c["event_date"] for c in candidates)
    return {
        "ok": True,
        "new_articles": len(art_rows),
        "new_links": len(link_rows),
        "latest_news_date": latest_news,
        "message": f"Đã kéo & gán nhãn NLP {len(art_rows)} bài báo mới ({len(link_rows)} liên kết).",
    }
