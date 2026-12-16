"""
Train and export production ML & Supervised NLP models into San_pham/models/
and populate real OOS + production predictions in San_pham/data/bds_forecast.db.
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyvi import ViTokenizer
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PRODUCT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PRODUCT_DIR))

from app.config import D4_FEATURES, MODELS_DIR, SIGNAL_WATCH_THRESHOLD, THESIS_ROOT
from app.database import db_session
from app.services.ml_service import classify_signal, refresh_live_predictions_in_db
from app.services.nlp_service import extract_headline_domain_features

LAB_PATH = THESIS_ROOT / "data_baibao" / "labeled_sample.xlsx"


def train_rf_models():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with db_session() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM features_d4 WHERE date <= '2026-11-11' AND forward_return_5s IS NOT NULL ORDER BY date ASC, ticker ASC",
            conn,
        )

    all_dates = sorted(df["date"].unique())
    n_dates = len(all_dates)
    embargo = 5
    folds = [(0.50, 0.65), (0.65, 0.80), (0.80, 1.00)]

    fold_metrics = []
    oos_chunks = []

    for f_idx, (tr_p, te_p) in enumerate(folds, 1):
        tr_end = int(n_dates * tr_p)
        te_start = tr_end + embargo
        te_end = int(n_dates * te_p)

        tr = df[(df["date"].isin(all_dates[:tr_end])) & (df["trend_5s_binary"].notna())].copy()
        te_all = df[df["date"].isin(all_dates[te_start:te_end])].copy()
        te_bin = te_all[te_all["trend_5s_binary"].notna()].copy()

        tr["y"] = (tr["trend_5s_binary"] == "UP").astype(int)
        te_bin["y"] = (te_bin["trend_5s_binary"] == "UP").astype(int)

        rf = RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1
        )
        rf.fit(tr[D4_FEATURES], tr["y"])

        prob_bin = rf.predict_proba(te_bin[D4_FEATURES])[:, 1]
        pred_bin = (prob_bin >= 0.5).astype(int)
        fold_metrics.append(
            {
                "fold": f_idx,
                "accuracy": float(accuracy_score(te_bin["y"], pred_bin)),
                "roc_auc": float(roc_auc_score(te_bin["y"], prob_bin)),
                "f1_up": float(f1_score(te_bin["y"], pred_bin)),
                "log_loss": float(log_loss(te_bin["y"], prob_bin)),
            }
        )

        te_all["prob_up"] = rf.predict_proba(te_all[D4_FEATURES])[:, 1]
        te_all["fold_id"] = f_idx
        oos_chunks.append(te_all)

    mean_acc = float(np.mean([m["accuracy"] for m in fold_metrics]))
    mean_auc = float(np.mean([m["roc_auc"] for m in fold_metrics]))
    mean_f1 = float(np.mean([m["f1_up"] for m in fold_metrics]))
    mean_ll = float(np.mean([m["log_loss"] for m in fold_metrics]))
    print(
        f"[RF D4 3-Fold CV] Acc={mean_acc*100:.2f}% | ROC-AUC={mean_auc:.4f} | "
        f"F1={mean_f1:.4f} | Log-Loss={mean_ll:.4f}"
    )

    # Insert OOS predictions into DB
    oos_df = pd.concat(oos_chunks, ignore_index=True)
    oos_df["pred_label"] = np.where(oos_df["prob_up"] >= SIGNAL_WATCH_THRESHOLD, "UP", "DOWN")
    oos_df["rank_in_date"] = oos_df.groupby("date")["prob_up"].rank(method="first", ascending=False).astype(int)
    oos_df["signal_tier"] = [
        classify_signal(float(p), int(r)) for p, r in zip(oos_df["prob_up"], oos_df["rank_in_date"])
    ]

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    oos_rows = [
        (
            r.ticker,
            r.date,
            "oos_walkforward",
            round(float(r.prob_up), 6),
            r.pred_label,
            r.signal_tier,
            int(r.rank_in_date),
            int(r.fold_id),
            float(r.forward_return_5s),
            str(r.trend_5s),
            "RandomForest_D4_OOS_v1",
            now_str,
        )
        for r in oos_df.itertuples(index=False)
    ]

    # Train full model on all binary labeled rows (6,361 rows)
    df_bin = df[df["trend_5s_binary"].notna()].copy()
    df_bin["y"] = (df_bin["trend_5s_binary"] == "UP").astype(int)
    rf_full = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1
    )
    rf_full.fit(df_bin[D4_FEATURES], df_bin["y"])
    joblib.dump(rf_full, MODELS_DIR / "rf_d4_full.joblib", compress=3)

    medians = {col: float(df[col].median()) for col in D4_FEATURES}
    meta = {
        "model_version": "RandomForest_D4_v1",
        "trained_at": now_str,
        "train_binary_rows": int(len(df_bin)),
        "labeled_rows": int(len(df)),
        "cv_metrics": {
            "accuracy": round(mean_acc, 4),
            "roc_auc": round(mean_auc, 4),
            "f1_up": round(mean_f1, 4),
            "log_loss": round(mean_ll, 4),
            "per_fold": fold_metrics,
        },
        "feature_medians": medians,
    }
    (MODELS_DIR / "rf_d4_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    with db_session() as conn:
        conn.execute("DELETE FROM predictions WHERE mode = 'oos_walkforward'")
        conn.executemany(
            """
            INSERT INTO predictions (
                ticker, date, mode, prob_up, pred_label, signal_tier,
                rank_in_date, fold_id, actual_return_5s, actual_trend, model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            oos_rows,
        )
        n_live = refresh_live_predictions_in_db(conn)
    print(f"Saved OOS ({len(oos_rows)} rows) & refreshed production_live ({n_live} rows).")


def train_nlp_whatif_bundle():
    with db_session() as conn:
        news_df = pd.read_sql_query(
            "SELECT article_id, title, url, event_group_code, sentiment, severity, label_source "
            "FROM news_articles WHERE label_source IN ('manual', 'supervised_nlp') ORDER BY article_id ASC",
            conn,
        )

    titles = news_df["title"].astype(str).tolist()
    pyvi_all = [ViTokenizer.tokenize(t.strip()) for t in titles]
    dom_all = extract_headline_domain_features(titles)

    lab = pd.read_excel(LAB_PATH)
    url_to_idx = {u: i for i, u in enumerate(news_df["url"].tolist())}
    gold_idx = [url_to_idx[u] for u in lab["url"].tolist() if u in url_to_idx]
    assert len(gold_idx) == 260, f"Expected 260 gold labels, got {len(gold_idx)}"

    y_sent = lab["sentiment"].values
    y_sev = lab["severity"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_sent = np.empty_like(y_sent)
    oof_sev = np.empty_like(y_sev)
    pyvi_gold = [pyvi_all[i] for i in gold_idx]
    titles_gold = [titles[i] for i in gold_idx]
    dom_gold = dom_all[gold_idx]

    for tr, va in skf.split(titles_gold, y_sent):
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3500, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=4500, sublinear_tf=True)
        sc = StandardScaler()
        X_tr = hstack([
            vw.fit_transform([pyvi_gold[i] for i in tr]) * 1.8,
            vc.fit_transform([titles_gold[i] for i in tr]) * 1.2,
            csr_matrix(sc.fit_transform(dom_gold[tr]) * 0.5),
        ])
        X_va = hstack([
            vw.transform([pyvi_gold[i] for i in va]) * 1.8,
            vc.transform([titles_gold[i] for i in va]) * 1.2,
            csr_matrix(sc.transform(dom_gold[va]) * 0.5),
        ])
        m1 = LogisticRegression(C=1.5, max_iter=1000, random_state=42).fit(X_tr, y_sent[tr])
        m2 = SVC(kernel="linear", C=0.4, probability=True, random_state=42).fit(X_tr, y_sent[tr])
        m3 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr, y_sent[tr])
        p = 0.45 * m1.predict_proba(X_va) + 0.35 * m2.predict_proba(X_va) + 0.20 * m3.predict_proba(X_va)
        oof_sent[va] = m1.classes_[np.argmax(p, axis=1)]

    for tr, va in skf.split(titles_gold, y_sev):
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3500, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=4500, sublinear_tf=True)
        sc = StandardScaler()
        X_tr = hstack([
            vw.fit_transform([pyvi_gold[i] for i in tr]) * 1.8,
            vc.fit_transform([titles_gold[i] for i in tr]) * 1.2,
            csr_matrix(sc.fit_transform(dom_gold[tr]) * 0.5),
        ])
        X_va = hstack([
            vw.transform([pyvi_gold[i] for i in va]) * 1.8,
            vc.transform([titles_gold[i] for i in va]) * 1.2,
            csr_matrix(sc.transform(dom_gold[va]) * 0.5),
        ])
        s1 = LogisticRegression(C=1.2, max_iter=1000, random_state=42).fit(X_tr, y_sev[tr])
        s2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr, y_sev[tr])
        p = 0.65 * s1.predict_proba(X_va) + 0.35 * s2.predict_proba(X_va)
        oof_sev[va] = s1.classes_[np.argmax(p, axis=1)]

    print(
        f"[Lightweight NLP Pure-Headline 5-Fold CV (N=260)] "
        f"Sentiment Acc={accuracy_score(y_sent, oof_sent)*100:.2f}% (F1={f1_score(y_sent, oof_sent, average='macro')*100:.2f}%) | "
        f"Severity Acc={accuracy_score(y_sev, oof_sev)*100:.2f}%"
    )

    vec_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=4000, sublinear_tf=True)
    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=5000, sublinear_tf=True)
    dom_scaler = StandardScaler()

    X_all = hstack([
        vec_word.fit_transform(pyvi_all) * 1.8,
        vec_char.fit_transform(titles) * 1.2,
        csr_matrix(dom_scaler.fit_transform(dom_all) * 0.5),
    ]).tocsr()
    X_gold = X_all[gold_idx]

    sent_lr = LogisticRegression(C=1.5, max_iter=1000, random_state=42).fit(X_gold, y_sent)
    sent_svc = SVC(kernel="linear", C=0.4, probability=True, random_state=42).fit(X_gold, y_sent)
    sent_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(X_gold, y_sent)

    sev_lr = LogisticRegression(C=1.2, max_iter=1000, random_state=42).fit(X_gold, y_sev)
    sev_bal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(X_gold, y_sev)

    y_cat = news_df["event_group_code"].values
    cat_clf = LogisticRegression(C=2.0, max_iter=1000, random_state=42).fit(X_all, y_cat)

    bundle = {
        "vec_word": vec_word,
        "vec_char": vec_char,
        "dom_scaler": dom_scaler,
        "sent_lr": sent_lr,
        "sent_svc": sent_svc,
        "sent_bal": sent_bal,
        "sent_classes": sent_lr.classes_,
        "sev_lr": sev_lr,
        "sev_bal": sev_bal,
        "sev_classes": sev_lr.classes_,
        "cat_clf": cat_clf,
        "cat_classes": cat_clf.classes_,
    }
    joblib.dump(bundle, MODELS_DIR / "nlp_whatif_bundle.joblib", compress=3)
    print("Saved nlp_whatif_bundle.joblib successfully.")


if __name__ == "__main__":
    train_rf_models()
    train_nlp_whatif_bundle()
