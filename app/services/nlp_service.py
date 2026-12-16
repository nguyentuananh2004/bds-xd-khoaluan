"""Lightweight Supervised NLP service for What-if & live news analysis.
Uses PyVi word segmentation + Word/Char TF-IDF + domain financial cues
(zero PyTorch/Transformers runtime dependency, ~120 MB RAM friendly for Render Free).
"""

import re
from typing import List, Tuple
import joblib
import numpy as np
import pandas as pd
from pyvi import ViTokenizer
from scipy.sparse import csr_matrix, hstack

from app.config import MODELS_DIR

_NLP_CACHE = {"bundle": None, "mtime": None}


def extract_headline_domain_features(titles: List[str]) -> np.ndarray:
    """Deterministic financial/lexical cues extracted purely from headline text."""
    s = pd.Series(titles, dtype=str)
    t_low = s.str.lower()

    feats = pd.DataFrame(index=s.index)
    feats["has_usd"] = t_low.str.contains(r"\busd\b|triệu đô|tỷ đô", regex=True).astype(float)
    feats["has_nghin_ty"] = t_low.str.contains(r"nghìn tỷ|ngàn tỷ|\d+[\.,]\d{3}\s*tỷ", regex=True).astype(float)
    feats["has_ty"] = t_low.str.contains(r"\btỷ\b", regex=True).astype(float)
    feats["has_trieu"] = t_low.str.contains(r"\btriệu\b", regex=True).astype(float)
    feats["has_pct"] = t_low.str.contains(r"%|phần trăm|gấp\s+\d+\s+lần", regex=True).astype(float)
    feats["has_question"] = t_low.str.contains(r"\?|bao nhiêu|vì sao|ra sao|thế nào|như thế nào", regex=True).astype(float)
    feats["title_len_words"] = s.str.split().str.len().astype(float)

    def max_billion_vnd(txt: str) -> float:
        vals = [0.0]
        for m in re.finditer(r"(\d+(?:[\.,]\d+)?)\s*(nghìn tỷ|ngàn tỷ|tỷ usd|triệu usd|tỷ|triệu)", txt):
            raw_num = m.group(1).replace(".", "").replace(",", ".")
            try:
                v = float(raw_num)
            except ValueError:
                continue
            u = m.group(2)
            if "tỷ usd" in u:
                v *= 25000.0
            elif "triệu usd" in u:
                v *= 25.0
            elif "nghìn tỷ" in u or "ngàn tỷ" in u:
                v *= 1000.0
            elif "triệu" in u:
                v *= 0.001
            vals.append(v)
        return float(np.log1p(max(vals)))

    feats["log_max_money_ty"] = t_low.apply(max_billion_vnd)

    pos_pat = r"lãi lớn|lãi ròng|lãi kỷ lục|cao nhất|vượt kế hoạch|tăng trưởng|tăng mạnh|tăng đột biến|trúng thầu|khởi công|cháy hàng|thành công|phục hồi|cổ tức|mua lại trước hạn|hấp thụ|chấp thuận|phê duyệt|đồng hành|ký kết|mở bán"
    neg_pat = r"báo lỗ|thua lỗ|lỗ ròng|lỗ kỷ lục|bị phạt|xử phạt|khởi tố|bắt tạm giam|bị bắt|vi phạm|nợ thuế|nợ quá hạn|chậm trả|khất nợ|lỡ hẹn|hủy niêm yết|đình chỉ|thu hồi|giảm mạnh|lao dốc|thanh tra|cưỡng chế"
    crit_pat = r"khởi tố|bắt tạm giam|bị bắt|khất nợ|lỡ hẹn|hủy niêm yết|phá sản|cưỡng chế|đình chỉ giao dịch"

    feats["kw_pos_count"] = t_low.apply(lambda txt: len(re.findall(pos_pat, txt))).astype(float)
    feats["kw_neg_count"] = t_low.apply(lambda txt: len(re.findall(neg_pat, txt))).astype(float)
    feats["kw_net"] = feats["kw_pos_count"] - feats["kw_neg_count"]
    feats["kw_crit"] = t_low.str.contains(crit_pat, regex=True).astype(float)
    return feats.values.astype(np.float32)


def is_real_nlp_loaded() -> bool:
    return (MODELS_DIR / "nlp_whatif_bundle.joblib").exists()


def _get_nlp_bundle():
    path = MODELS_DIR / "nlp_whatif_bundle.joblib"
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _NLP_CACHE["bundle"] is None or _NLP_CACHE["mtime"] != mtime:
        _NLP_CACHE["bundle"] = joblib.load(path)
        _NLP_CACHE["mtime"] = mtime
    return _NLP_CACHE["bundle"]


def _build_lightweight_matrix(bundle: dict, titles: List[str]):
    cleaned = [str(t).strip() for t in titles]
    pyvi_list = [ViTokenizer.tokenize(t) for t in cleaned]
    Xw = bundle["vec_word"].transform(pyvi_list)
    Xc = bundle["vec_char"].transform(cleaned)
    Xd = bundle["dom_scaler"].transform(extract_headline_domain_features(cleaned))
    return hstack([Xw * 1.8, Xc * 1.2, csr_matrix(Xd * 0.5)])


def _fallback_classify(title: str) -> Tuple[str, str, str]:
    t = title.lower()
    pos_kw = [
        "trúng thầu", "lãi", "lợi nhuận", "tăng trưởng", "đột biến",
        "khởi công", "hấp thụ", "vượt kế hoạch", "mở bán", "phục hồi", "hợp tác", "cháy hàng",
    ]
    neg_kw = [
        "lỗ", "khất nợ", "khởi tố", "bị bắt", "phạt", "chậm trả",
        "vi phạm", "nợ xấu", "hủy niêm yết", "cưỡng chế", "lỡ hẹn",
    ]
    crit_kw = ["khởi tố", "bị bắt", "khất nợ", "hủy niêm yết", "phá sản", "cưỡng chế"]
    high_kw = ["tỷ usd", "nghìn tỷ", "siêu dự án", "đột biến", "trúng thầu", "phạt", "lớn nhất"]

    pos_hit = any(k in t for k in pos_kw)
    neg_hit = any(k in t for k in neg_kw)
    if pos_hit and not neg_hit:
        sentiment = "POSITIVE"
    elif neg_hit and not pos_hit:
        sentiment = "NEGATIVE"
    else:
        sentiment = "NEUTRAL"

    if any(k in t for k in crit_kw):
        severity = "CRITICAL"
    elif any(k in t for k in high_kw):
        severity = "HIGH"
    elif sentiment != "NEUTRAL":
        severity = "MEDIUM"
    else:
        severity = "LOW"
    return sentiment, severity, "CAT12"


def classify_headlines_batch(titles: List[str]) -> List[Tuple[str, str, str]]:
    """Batch-classify headlines into (sentiment, severity, event_group_code) using lightweight Supervised NLP."""
    if not titles:
        return []
    bundle = _get_nlp_bundle()
    if bundle is None:
        return [_fallback_classify(t) for t in titles]

    X = _build_lightweight_matrix(bundle, titles)
    p_sent = (
        0.45 * bundle["sent_lr"].predict_proba(X)
        + 0.35 * bundle["sent_svc"].predict_proba(X)
        + 0.20 * bundle["sent_bal"].predict_proba(X)
    )
    p_sev = (
        0.65 * bundle["sev_lr"].predict_proba(X)
        + 0.35 * bundle["sev_bal"].predict_proba(X)
    )
    p_cat = bundle["cat_clf"].predict_proba(X)

    results = []
    for i in range(len(titles)):
        s = str(bundle["sent_classes"][int(np.argmax(p_sent[i]))])
        sv = str(bundle["sev_classes"][int(np.argmax(p_sev[i]))])
        ct = str(bundle["cat_classes"][int(np.argmax(p_cat[i]))])
        results.append((s, sv, ct))
    return results


def classify_headline(title: str) -> Tuple[str, str, str, str]:
    """Return (sentiment, severity, event_group_code, explain_text)."""
    bundle = _get_nlp_bundle()
    if bundle is not None:
        X = _build_lightweight_matrix(bundle, [title])

        p_sent = (
            0.45 * bundle["sent_lr"].predict_proba(X)
            + 0.35 * bundle["sent_svc"].predict_proba(X)
            + 0.20 * bundle["sent_bal"].predict_proba(X)
        )[0]
        sent_idx = int(np.argmax(p_sent))
        sentiment = str(bundle["sent_classes"][sent_idx])
        sent_conf = float(p_sent[sent_idx]) * 100.0

        p_sev = (
            0.65 * bundle["sev_lr"].predict_proba(X)
            + 0.35 * bundle["sev_bal"].predict_proba(X)
        )[0]
        sev_idx = int(np.argmax(p_sev))
        severity = str(bundle["sev_classes"][sev_idx])
        sev_conf = float(p_sev[sev_idx]) * 100.0

        p_cat = bundle["cat_clf"].predict_proba(X)[0]
        cat_idx = int(np.argmax(p_cat))
        cat = str(bundle["cat_classes"][cat_idx])
        cat_conf = float(p_cat[cat_idx]) * 100.0

        explain = (
            f"Phân loại bằng Supervised NLP (PyVi Word+Char TF-IDF & Đặc trưng tài chính) · "
            f"Độ tin cậy: Sentiment {sent_conf:.1f}%, Severity {sev_conf:.1f}%, Nhóm {cat} {cat_conf:.1f}%."
        )
        return sentiment, severity, cat, explain

    s, sv, ct = _fallback_classify(title)
    return s, sv, ct, "Phân loại tạm bằng từ khóa tài chính (chưa có nlp_whatif_bundle.joblib)."
