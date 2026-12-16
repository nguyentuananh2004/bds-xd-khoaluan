"""
Step 4 Verification Suite:
Compare Website (FastAPI + SQLite + Saved Models) directly against independent Python runs
from the original thesis CSV datasets (`D4_stock_news_rolling7_25feat.csv` & `ket_qua_phan6_mo_phong.csv`),
plus API edge-case, error handling, and Supervised NLP What-if checks.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

PRODUCT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PRODUCT_DIR))

from app.config import D4_FEATURES, SRC_D4_CSV, SRC_SIM_CSV, TICKERS
from app.database import db_session
from app.main import app


def check_1_d4_feature_parity(src_d4: pd.DataFrame) -> dict:
    with db_session() as conn:
        db_feat = pd.read_sql_query("SELECT * FROM features_d4", conn)

    merged = src_d4.merge(db_feat, on=["ticker", "date"], suffixes=("_src", "_db"))
    assert len(merged) == len(src_d4), f"Row mismatch: {len(merged)} vs {len(src_d4)}"

    max_diff = 0.0
    for col in D4_FEATURES:
        d = float((merged[f"{col}_src"] - merged[f"{col}_db"]).abs().max())
        max_diff = max(max_diff, d)
        assert d < 1e-12, f"Feature {col} diff {d} >= 1e-12"

    return {"rows_checked": int(len(merged)), "features_checked": len(D4_FEATURES), "max_abs_diff": max_diff}


def check_2_direct_predict_parity(client: TestClient, src_d4: pd.DataFrame) -> dict:
    df_bin = src_d4[src_d4["trend_5s_binary"].notna()].sort_values(["date", "ticker"]).reset_index(drop=True)
    y = (df_bin["trend_5s_binary"] == "UP").astype(int)
    rf_py = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1)
    rf_py.fit(df_bin[D4_FEATURES], y)

    # Stratified 150 rows: 10 rows per ticker across 15 tickers
    sample_df = (
        src_d4.sort_values(["ticker", "date"])
        .groupby("ticker", group_keys=False)
        .apply(lambda g: g.iloc[np.linspace(0, len(g) - 1, 10, dtype=int)])
        .reset_index(drop=True)
    )
    py_probs = rf_py.predict_proba(sample_df[D4_FEATURES])[:, 1]

    web_probs = []
    web_labels = []
    for _, row in sample_df.iterrows():
        payload = {"features": {c: float(row[c]) for c in D4_FEATURES}}
        resp = client.post("/api/predict/direct", json=payload)
        assert resp.status_code == 200, f"Direct predict failed: {resp.status_code}"
        jd = resp.json()
        assert jd["model_loaded"] is True
        web_probs.append(float(jd["prob_up"]))
        web_labels.append(jd["pred_label"])

    web_probs = np.array(web_probs)
    py_labels = ["UP" if p >= 0.5 else "DOWN" for p in py_probs]
    max_prob_diff = float(np.max(np.abs(web_probs - py_probs)))
    label_match_rate = float(np.mean([w == p for w, p in zip(web_labels, py_labels)]))

    assert max_prob_diff <= 1e-6, f"Direct prob diff too high: {max_prob_diff}"
    assert label_match_rate == 1.0, f"Label match < 100%: {label_match_rate}"
    return {
        "samples_tested": int(len(sample_df)),
        "max_prob_abs_diff": max_prob_diff,
        "label_match_rate": label_match_rate,
    }


def check_3_oos_walkforward_parity(client: TestClient, src_d4: pd.DataFrame) -> dict:
    df = src_d4.sort_values(["date", "ticker"]).reset_index(drop=True)
    all_dates = sorted(df["date"].unique())
    n_dates = len(all_dates)
    folds = [(0.50, 0.65), (0.65, 0.80), (0.80, 1.00)]

    py_chunks = []
    cv_rows = []
    for f_idx, (tr_p, te_p) in enumerate(folds, 1):
        tr_end = int(n_dates * tr_p)
        te_start = tr_end + 5
        te_end = int(n_dates * te_p)
        tr = df[(df["date"].isin(all_dates[:tr_end])) & (df["trend_5s_binary"].notna())].copy()
        te_all = df[df["date"].isin(all_dates[te_start:te_end])].copy()
        te_bin = te_all[te_all["trend_5s_binary"].notna()].copy()

        rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1)
        rf.fit(tr[D4_FEATURES], (tr["trend_5s_binary"] == "UP").astype(int))

        pb = rf.predict_proba(te_bin[D4_FEATURES])[:, 1]
        yb = (te_bin["trend_5s_binary"] == "UP").astype(int)
        cv_rows.append(
            {
                "acc": accuracy_score(yb, (pb >= 0.5).astype(int)),
                "auc": roc_auc_score(yb, pb),
                "f1": f1_score(yb, (pb >= 0.5).astype(int)),
                "ll": log_loss(yb, pb),
            }
        )
        te_all["py_prob"] = rf.predict_proba(te_all[D4_FEATURES])[:, 1]
        te_all["py_pred"] = np.where(te_all["py_prob"] >= 0.5, "UP", "DOWN")
        te_all["fold_id"] = f_idx
        py_chunks.append(te_all[["ticker", "date", "fold_id", "py_prob", "py_pred"]])

    py_oos = pd.concat(py_chunks, ignore_index=True)

    with db_session() as conn:
        db_oos = pd.read_sql_query(
            "SELECT ticker, date, fold_id, prob_up, pred_label FROM predictions WHERE mode = 'oos_walkforward'",
            conn,
        )

    m = py_oos.merge(db_oos, on=["ticker", "date", "fold_id"])
    assert len(m) == len(py_oos), f"OOS count mismatch: {len(m)} vs {len(py_oos)}"
    max_db_diff = float((m["prob_up"] - m["py_prob"]).abs().max())
    assert max_db_diff <= 1e-6, f"OOS DB prob diff: {max_db_diff}"
    assert bool((m["pred_label"] == m["py_pred"]).all()), "OOS label mismatch in DB!"

    # Also verify via HTTP GET /api/predictions/history
    resp = client.get("/api/predictions/history?limit=150")
    assert resp.status_code == 200
    hist = resp.json()
    assert hist["mode"] == "oos_walkforward" and len(hist["items"]) == 150
    hist_df = pd.DataFrame(hist["items"]).merge(py_oos, on=["ticker", "date", "fold_id"])
    assert len(hist_df) == 150
    max_api_diff = float((hist_df["prob_up"] - hist_df["py_prob"]).abs().max())
    assert max_api_diff <= 1e-6

    return {
        "oos_rows_checked": int(len(m)),
        "api_history_rows_checked": int(len(hist_df)),
        "max_prob_abs_diff": max(max_db_diff, max_api_diff),
        "cv_accuracy": round(float(np.mean([r["acc"] for r in cv_rows])), 4),
        "cv_roc_auc": round(float(np.mean([r["auc"] for r in cv_rows])), 4),
        "cv_f1_up": round(float(np.mean([r["f1"] for r in cv_rows])), 4),
        "cv_log_loss": round(float(np.mean([r["ll"] for r in cv_rows])), 4),
    }


def check_4_backtest_parity(client: TestClient) -> dict:
    sim_csv = pd.read_csv(SRC_SIM_CSV)
    csv_map = {(str(r["Mo_hinh"]), str(r["Chien_luoc"])): r for _, r in sim_csv.iterrows()}

    resp100 = client.get("/api/backtest/simulation?initial_capital=100")
    assert resp100.status_code == 200
    bt100 = resp100.json()
    assert bt100["source"] == "oos_walkforward_db"

    key_to_csv = {
        "top3_p50": ("RF (D4_Stock_News_R7)", "top3_p50"),
        "thresh_p55": ("RF (D4_Stock_News_R7)", "thresh_p55"),
        "vnindex": ("Benchmark: VNINDEX cùng kỳ", "index"),
        "bds_ew": ("Benchmark: 15 mã BĐS đều tỷ trọng", "buy_hold"),
    }

    max_pct_diff = 0.0
    max_cap_diff = 0.0
    summary = {}
    for s in bt100["strategies"]:
        ref = csv_map[key_to_csv[s["key"]]]
        d_pct = abs(float(s["cum_net_pct"]) - round(float(ref["cum_net_%"]), 2))
        d_cap = abs(float(s["end_capital"]) - round(float(ref["end_capital_100tr"]), 2))
        d_dd = abs(float(s["max_dd_pct"]) - round(float(ref["max_dd_%"]), 2))
        d_wr = abs(float(s["win_rate_pct"]) - round(float(ref["win_rate_%"]), 2))
        max_pct_diff = max(max_pct_diff, d_pct, d_dd, d_wr)
        max_cap_diff = max(max_cap_diff, d_cap)
        assert d_pct == 0.0 and d_cap == 0.0 and d_dd == 0.0 and d_wr == 0.0, f"Mismatch on {s['key']}"
        summary[s["key"]] = {
            "cum_net_pct": s["cum_net_pct"],
            "end_capital_100tr": s["end_capital"],
            "max_dd_pct": s["max_dd_pct"],
            "win_rate_pct": s["win_rate_pct"],
        }

    # Verify capital scaling (250 tr)
    resp250 = client.get("/api/backtest/simulation?initial_capital=250")
    assert resp250.status_code == 200
    top3_250 = resp250.json()["strategies"][0]
    assert abs(top3_250["end_capital"] - 250.0 * (1.0 + 0.1558)) < 0.02

    return {"source": bt100["source"], "max_pct_diff": max_pct_diff, "max_cap_diff": max_cap_diff, "strategies": summary}


def check_5_api_edges_and_whatif(client: TestClient) -> dict:
    # Static assets & healthcheck
    assert client.get("/healthz").status_code == 200
    for path in ["/", "/css/style.css?v=20261216b", "/js/app.js?v=20261216b", "/js/api.js?v=20261216b", "/js/charts.js?v=20261216b"]:
        r = client.get(path)
        assert r.status_code == 200, f"Static {path} failed"

    # Expected 404 / 422
    assert client.get("/api/stocks/INVALID/detail").status_code == 404
    assert client.get("/api/dashboard/summary?date=1999-01-01").status_code == 404
    assert client.post("/api/news/whatif", json={"ticker": "VHM", "title": ""}).status_code == 422
    assert client.post("/api/predict/direct", json={"features": {"return_1d": 0.01}}).status_code == 422

    # Empty search filter
    r_empty = client.get("/api/news?q=__NON_EXISTENT_KEYWORD_XYZ__")
    assert r_empty.status_code == 200 and r_empty.json()["total"] == 0 and r_empty.json()["items"] == []

    # What-if real Supervised NLP + RF + clean up test row
    test_title = "Vinhomes trúng thầu và khởi công siêu dự án hạ tầng tỷ USD, lợi nhuận ròng tăng đột biến"
    r_wi = client.post("/api/news/whatif", json={"ticker": "VHM", "title": test_title})
    assert r_wi.status_code == 200
    wi = r_wi.json()
    assert "Supervised NLP" in wi["explain"] and "PyVi" in wi["explain"] and wi["pred_sentiment"] == "POSITIVE"
    r_hist = client.get("/api/news/whatif/history")
    assert r_hist.status_code == 200 and any(x["title"] == test_title for x in r_hist.json()["items"])

    with db_session() as conn:
        conn.execute("DELETE FROM whatif_history WHERE input_title = ?", (test_title,))

    # Sync status
    r_sync = client.get("/api/sync/status")
    assert r_sync.status_code == 200 and len(r_sync.json()["logs"]) >= 1

    return {"static_assets": "200 OK", "healthz": "200 OK", "error_handling": "404/422 OK", "whatif_nlp_mode": "PyVi Word+Char TF-IDF"}


def main():
    src_d4 = pd.read_csv(SRC_D4_CSV)
    report = {"verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

    with TestClient(app) as client:
        report["check_1_d4_features"] = check_1_d4_feature_parity(src_d4)
        print("Check 1 (25 D4 Features Parity)       : PASS ->", report["check_1_d4_features"])

        report["check_2_direct_predict"] = check_2_direct_predict_parity(client, src_d4)
        print("Check 2 (Direct Predict Web vs Python): PASS ->", report["check_2_direct_predict"])

        report["check_3_oos_walkforward"] = check_3_oos_walkforward_parity(client, src_d4)
        print("Check 3 (3-Fold OOS Web vs Python)    : PASS ->", report["check_3_oos_walkforward"])

        report["check_4_backtest_simulation"] = check_4_backtest_parity(client)
        print("Check 4 (43-Period Backtest Parity)   : PASS -> max_pct_diff =", report["check_4_backtest_simulation"]["max_pct_diff"])

        report["check_5_edges_and_whatif"] = check_5_api_edges_and_whatif(client)
        print("Check 5 (API Edges & Supervised NLP)  : PASS ->", report["check_5_edges_and_whatif"])

    out_path = PRODUCT_DIR / "scripts" / "verify_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nALL 5 VERIFICATION SUITES PASSED (0 errors). Report saved to:", out_path)


if __name__ == "__main__":
    main()
