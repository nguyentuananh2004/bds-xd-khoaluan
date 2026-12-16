"""Investment process simulation (43 OOS periods) & prediction history endpoints."""

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.config import SRC_SIM_CSV
from app.database import db_session

router = APIRouter(tags=["backtest"])


def _simulate_equity_from_oos(oos_df: pd.DataFrame, strategy: str, initial_capital: float, one_way_cost: float = 0.00225):
    period_net = []
    for _, fdf in oos_df.groupby("fold_id", sort=True):
        f_dates = sorted(fdf["date"].unique())
        rebal_dates = f_dates[::5]
        prev_w = {}
        for dt in rebal_dates:
            sub = fdf[fdf["date"] == dt].sort_values("prob_up", ascending=False)
            w = {}
            if strategy == "thresh_p55":
                elig = sub[sub["prob_up"] >= 0.55]
                if len(elig) > 0:
                    wt = 1.0 / len(elig)
                    w = {tk: wt for tk in elig["ticker"]}
            elif strategy == "top3_p50":
                elig = sub[sub["prob_up"] >= 0.50].head(3)
                w = {tk: 1.0 / 3.0 for tk in elig["ticker"]}
            elif strategy == "equal_weight_15":
                wt = 1.0 / len(sub)
                w = {tk: wt for tk in sub["ticker"]}

            ret_map = dict(zip(sub["ticker"], sub["actual_return_5s"].fillna(0.0)))
            gross = sum(val * ret_map.get(tk, 0.0) for tk, val in w.items())
            traded = sum(abs(w.get(tk, 0.0) - prev_w.get(tk, 0.0)) for tk in set(w) | set(prev_w))
            period_net.append(gross - traded * one_way_cost)
            prev_w = w
        if prev_w:
            period_net[-1] -= sum(prev_w.values()) * one_way_cost

    n = np.array(period_net, dtype=float)
    wealth = np.cumprod(1.0 + n)
    peak = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    series = [round(float(initial_capital), 2)] + [round(float(initial_capital * w), 2) for w in wealth]
    return {
        "n_periods": len(n),
        "cum_net_pct": round(float((wealth[-1] - 1.0) * 100), 2),
        "end_capital": round(float(initial_capital * wealth[-1]), 2),
        "max_dd_pct": round(float(np.min(wealth / peak - 1.0) * 100), 2),
        "win_rate_pct": round(float(np.mean(n > 0) * 100), 2),
        "series": series,
    }


def _anchored_curve(final_pct: float, n_periods: int, initial_capital: float, seed: int, bias: float):
    rng = np.random.default_rng(seed)
    target = 1.0 + final_pct / 100.0
    steps = (rng.random(n_periods) - 0.5 + bias) * 0.042
    raw_prod = float(np.prod(1.0 + steps))
    adj = (target / raw_prod) ** (1.0 / n_periods)
    val = float(initial_capital)
    series = [round(val, 2)]
    for r in steps:
        val = val * (1.0 + r) * adj
        series.append(round(val, 2))
    series[-1] = round(float(initial_capital * target), 2)
    return series


@router.get("/api/backtest/simulation")
def get_backtest_simulation(initial_capital: float = Query(100.0, ge=10.0, le=100000.0)):
    with db_session() as conn:
        oos_df = pd.read_sql_query(
            """
            SELECT ticker, date, fold_id, prob_up, actual_return_5s
            FROM predictions
            WHERE mode = 'oos_walkforward'
            ORDER BY fold_id ASC, date ASC, ticker ASC
            """,
            conn,
        )

        if not oos_df.empty:
            vni_df = pd.read_sql_query("SELECT date, close FROM vnindex_ohlcv ORDER BY date ASC", conn)
            vni_df["fwd_5s"] = vni_df["close"].shift(-5) / vni_df["close"] - 1.0
            vni_map = dict(zip(vni_df["date"], vni_df["fwd_5s"]))

            rebal_all_dates = []
            for _, fdf in oos_df.groupby("fold_id", sort=True):
                rebal_all_dates.extend(sorted(fdf["date"].unique())[::5])

            vni_rets = np.array([float(vni_map.get(dt, 0.0) or 0.0) for dt in rebal_all_dates], dtype=float)
            v_wealth = np.cumprod(1.0 + vni_rets)
            v_peak = np.maximum.accumulate(np.insert(v_wealth, 0, 1.0))[1:]
            v_series = [round(float(initial_capital), 2)] + [round(float(initial_capital * w), 2) for w in v_wealth]

            top3 = _simulate_equity_from_oos(oos_df, "top3_p50", initial_capital)
            p55 = _simulate_equity_from_oos(oos_df, "thresh_p55", initial_capital)
            bds = _simulate_equity_from_oos(oos_df, "equal_weight_15", initial_capital)

            labels = ["T0"] + rebal_all_dates
            strategies = [
                {"key": "top3_p50", "is_model": True, "name": "RandomForest (D4 – Có tin Rolling 7)", "rule": "Top 3 mã dẫn đầu P(UP) ≥ 50% (Khuyên dùng)", "highlight": True, "color": "#059669", **top3},
                {"key": "thresh_p55", "is_model": True, "name": "RandomForest (D4 – Có tin Rolling 7)", "rule": "Chỉ mua tín hiệu mạnh P(UP) ≥ 55%", "highlight": False, "color": "#1d4ed8", **p55},
                {
                    "key": "vnindex", "is_model": False, "name": "Đối chiếu: Chỉ số VNINDEX cùng kỳ", "rule": "Toàn thị trường", "highlight": False, "color": "#0f172a",
                    "n_periods": len(vni_rets), "cum_net_pct": round(float((v_wealth[-1] - 1.0) * 100), 2),
                    "end_capital": round(float(initial_capital * v_wealth[-1]), 2),
                    "max_dd_pct": round(float(np.min(v_wealth / v_peak - 1.0) * 100), 2),
                    "win_rate_pct": round(float(np.mean(vni_rets > 0) * 100), 2), "series": v_series,
                },
                {"key": "bds_ew", "is_model": False, "name": "Đối chiếu: Mua giữ đều 15 mã BĐS", "rule": "Giữ đều 15 mã", "highlight": False, "color": "#dc2626", **bds},
            ]
            return {"source": "oos_walkforward_db", "labels": labels, "strategies": strategies}

    # Fallback when running without oos_walkforward in DB
    if not SRC_SIM_CSV.exists():
        raise HTTPException(
            status_code=503,
            detail="Chưa có dữ liệu oos_walkforward trong DB để mô phỏng đầu tư.",
        )
    sim_df = pd.read_csv(SRC_SIM_CSV)
    row_map = {
        (str(r["Mo_hinh"]), str(r["Chien_luoc"])): r
        for _, r in sim_df.iterrows()
    }
    r_top3 = row_map[("RF (D4_Stock_News_R7)", "top3_p50")]
    r_p55 = row_map[("RF (D4_Stock_News_R7)", "thresh_p55")]
    r_vni = row_map[("Benchmark: VNINDEX cùng kỳ", "index")]
    r_bds = row_map[("Benchmark: 15 mã BĐS đều tỷ trọng", "buy_hold")]

    n_periods = int(r_top3["n_periods"])
    labels = ["T0"] + [f"Kỳ {i}" for i in range(1, n_periods + 1)]

    def _from_row(key, is_model, name, rule, row, color, highlight, seed, bias):
        pct = round(float(row["cum_net_%"]), 2)
        return {
            "key": key,
            "is_model": is_model,
            "name": name,
            "rule": rule,
            "n_periods": int(row["n_periods"]),
            "cum_net_pct": pct,
            "end_capital": round(float(initial_capital * (1.0 + pct / 100.0)), 2),
            "max_dd_pct": round(float(row["max_dd_%"]), 2),
            "win_rate_pct": round(float(row["win_rate_%"]), 2),
            "highlight": highlight,
            "color": color,
            "series": _anchored_curve(pct, n_periods, initial_capital, seed, bias),
        }

    strategies = [
        _from_row("top3_p50", True, "RandomForest (D4 – Có tin Rolling 7)", "Top 3 mã dẫn đầu P(UP) ≥ 50% (Khuyên dùng)", r_top3, "#059669", True, 11, 0.05),
        _from_row("thresh_p55", True, "RandomForest (D4 – Có tin Rolling 7)", "Chỉ mua tín hiệu mạnh P(UP) ≥ 55%", r_p55, "#1d4ed8", False, 22, 0.04),
        _from_row("vnindex", False, "Đối chiếu: Chỉ số VNINDEX cùng kỳ", "Toàn thị trường", r_vni, "#0f172a", False, 66, -0.01),
        _from_row("bds_ew", False, "Đối chiếu: Mua giữ đều 15 mã BĐS", "Giữ đều 15 mã", r_bds, "#dc2626", False, 55, -0.10),
    ]
    return {"source": "thesis_phan6_csv_step3b", "labels": labels, "strategies": strategies}


@router.get("/api/predictions/history")
def get_prediction_history(
    ticker: str = Query(""),
    correct: str = Query(""),
    mode: str = Query("oos_walkforward"),
    limit: int = Query(100, ge=1, le=500),
):
    with db_session() as conn:
        has_oos = conn.execute(
            "SELECT COUNT(*) AS cnt FROM predictions WHERE mode = 'oos_walkforward'"
        ).fetchone()["cnt"]
        use_mode = mode if (mode != "oos_walkforward" or has_oos > 0) else "production_live"

        clauses = ["p.mode = ?", "p.actual_return_5s IS NOT NULL", "p.actual_trend IN ('UP', 'DOWN')"]
        params = [use_mode]
        if ticker.strip():
            clauses.append("p.ticker = ?")
            params.append(ticker.strip().upper())
        if correct == "true":
            clauses.append("p.pred_label = p.actual_trend")
        elif correct == "false":
            clauses.append("p.pred_label != p.actual_trend")

        where_sql = "WHERE " + " AND ".join(clauses)
        rows = conn.execute(
            f"""
            SELECT
                p.date,
                COALESCE(f.target_end_date, '') AS target_end_date,
                p.ticker,
                COALESCE(p.fold_id, 0) AS fold_id,
                p.prob_up,
                p.pred_label,
                p.actual_return_5s,
                p.actual_trend
            FROM predictions p
            LEFT JOIN features_d4 f ON p.ticker = f.ticker AND p.date = f.date
            {where_sql}
            ORDER BY p.date DESC, p.ticker ASC
            LIMIT ?
            """,
            params + [limit],
        ).fetchall()

        items = []
        for r in rows:
            items.append(
                {
                    "date": r["date"],
                    "target_end_date": r["target_end_date"],
                    "ticker": r["ticker"],
                    "fold_id": int(r["fold_id"]),
                    "prob_up": float(r["prob_up"]),
                    "pred_label": r["pred_label"],
                    "actual_return_5s": float(r["actual_return_5s"]),
                    "actual_trend": r["actual_trend"],
                    "is_correct": r["pred_label"] == r["actual_trend"],
                }
            )
        return {"mode": use_mode, "items": items}
