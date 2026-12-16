import {
  getBacktestSimulation,
  getDashboardSummary,
  getNewsList,
  getPredictionHistory,
  getStockDetail,
  getWhatIfHistory,
  runWhatIf,
  triggerDnseSync,
} from "./api.js?v=20261216c";
import {
  renderCandlestickChart,
  renderCatChart,
  renderEquityCurveChart,
  renderFeatureImpactChart,
  renderSentimentChart,
} from "./charts.js?v=20261216c";

const TICKERS = [
  "CII", "CTD", "DIG", "DXG", "HBC",
  "HUT", "KDH", "LCG", "NLG", "NVL",
  "PDR", "VCG", "VHM", "VIC", "VRE",
];

const state = {
  activeTab: "dashboard",
  selectedTicker: "VHM",
  selectedDate: "latest",
  showVnindexOverlay: true,
  newsPage: 1,
  cachedRankings: [],
  cachedStockDetail: null,
};

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  const p = Number(v) * 100;
  return `${p >= 0 ? "+" : ""}${p.toFixed(digits)}%`;
}

function fmtProb(v) {
  if (v === null || v === undefined) return "--";
  return `${(Number(v) * 100).toFixed(2)}%`;
}

function signalBadgeHtml(tier) {
  if (tier === "STRONG_BUY") return `<span class="badge badge-strong-buy">Tích cực mạnh (≥55%)</span>`;
  if (tier === "TOP3_WATCH") return `<span class="badge badge-top3-watch">Top 3 nổi bật (≥50%)</span>`;
  if (tier === "WATCH") return `<span class="badge badge-watch">Khả quan (≥50%)</span>`;
  return `<span class="badge badge-neutral">Trung tính / Giảm</span>`;
}

function sentimentBadgeHtml(s) {
  if (s === "POSITIVE") return `<span class="badge badge-strong-buy">POSITIVE</span>`;
  if (s === "NEGATIVE") return `<span class="badge badge-neg">NEGATIVE</span>`;
  return `<span class="badge badge-neutral">${esc(s)}</span>`;
}

function severityBadgeHtml(sv) {
  if (sv === "CRITICAL") return `<span class="badge badge-neg">CRITICAL</span>`;
  if (sv === "HIGH") return `<span class="badge badge-watch">HIGH</span>`;
  if (sv === "MEDIUM") return `<span class="badge badge-top3-watch">MEDIUM</span>`;
  return `<span class="badge badge-neutral">${esc(sv)}</span>`;
}

function showToast(msg, type = "info") {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 3800);
}

function populateTickerSelects() {
  const ids = ["stock-select", "whatif-ticker", "news-filter-ticker", "hist-filter-ticker"];
  ids.forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    const keepFirst = id.includes("filter") ? `<option value="">Tất cả mã</option>` : "";
    sel.innerHTML = keepFirst + TICKERS.map((tk) => `<option value="${tk}">${tk}</option>`).join("");
  });
  document.getElementById("stock-select").value = state.selectedTicker;
  document.getElementById("whatif-ticker").value = state.selectedTicker;
}

function switchTab(tabId) {
  state.activeTab = tabId;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabId;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabId}`);
  });

  if (tabId === "stock") loadStockDetailView();
  if (tabId === "news") loadNewsTab();
  if (tabId === "backtest") loadBacktestTab();
}

// === TAB 1: DASHBOARD ===
async function loadDashboard() {
  const data = await getDashboardSummary("latest");
  state.cachedRankings = data.rankings;

  const modeBadge = document.getElementById("mode-badge");
  if (modeBadge) {
    if (data.model_loaded) {
      modeBadge.textContent = "Live Model · RandomForest D4";
      modeBadge.className = "pill pill-live";
    } else {
      modeBadge.textContent = "Backend Live (Bước 3B) · Chờ Model 3C";
      modeBadge.className = "pill pill-mode";
    }
  }

  document.getElementById("header-latest-date").textContent = data.latest_date;
  document.getElementById("header-vnindex").textContent = `${data.vnindex.close.toFixed(2)} (${fmtPct(data.vnindex.change_1d)})`;

  document.getElementById("kpi-date").textContent = data.latest_date;
  document.getElementById("kpi-vnindex").textContent = data.vnindex.close.toFixed(2);
  const vniEl = document.getElementById("kpi-vnindex-chg");
  vniEl.textContent = `Biến động 1 phiên: ${fmtPct(data.vnindex.change_1d)}`;
  vniEl.className = `kpi-foot ${data.vnindex.change_1d >= 0 ? "text-emerald" : "text-rose"}`;

  document.getElementById("kpi-strong-count").textContent = `${data.strong_buy_count} / 15 mã`;
  document.getElementById("kpi-top3-count").textContent = `${data.top3_qualified_count} / 3 mã`;

  // Top 3 Spotlight
  const spotEl = document.getElementById("top3-spotlight");
  spotEl.innerHTML = data.top3
    .map(
      (r) => `
      <div class="spotlight-card ${r.prob_up >= 0.55 ? "strong" : ""}" data-open-ticker="${esc(r.ticker)}">
        <div class="spotlight-top">
          <div>
            <span class="muted small-note">Hạng #${r.rank}</span>
            <div class="spotlight-ticker">${esc(r.ticker)}</div>
          </div>
          ${signalBadgeHtml(r.signal_tier)}
        </div>
        <div class="forecast-prob mono ${r.prob_up >= 0.55 ? "text-emerald" : "text-indigo"}">${fmtProb(r.prob_up)}</div>
        <div class="spotlight-metrics">
          <div><span class="muted">Giá đóng</span><br><strong class="mono">${r.close.toFixed(2)}</strong></div>
          <div><span class="muted">1 phiên</span><br><strong class="mono ${r.change_1d >= 0 ? "text-emerald" : "text-rose"}">${fmtPct(r.change_1d)}</strong></div>
          <div><span class="muted">Tin 7 phiên</span><br><strong class="mono">${r.news_count_7s} bài</strong></div>
        </div>
      </div>`
    )
    .join("");

  spotEl.querySelectorAll("[data-open-ticker]").forEach((card) => {
    card.addEventListener("click", () => openStockDetail(card.dataset.openTicker));
  });

  renderRankingTable();
}

function renderRankingTable() {
  const sig = document.getElementById("filter-signal").value;
  const q = document.getElementById("search-ticker").value.trim().toUpperCase();

  const rows = state.cachedRankings.filter((r) => {
    if (sig !== "ALL" && r.signal_tier !== sig) return false;
    if (q && !r.ticker.includes(q)) return false;
    return true;
  });

  const tbody = document.getElementById("ranking-tbody");
  tbody.innerHTML = rows
    .map((r) => {
      const fillCls = r.prob_up >= 0.55 ? "strong" : r.prob_up >= 0.5 ? "medium" : "";
      return `
        <tr>
          <td class="num mono">#${r.rank}</td>
          <td><span class="ticker-pill" data-open-ticker="${esc(r.ticker)}">${esc(r.ticker)}</span></td>
          <td class="num mono">${r.close.toFixed(2)}</td>
          <td class="num mono ${r.change_1d >= 0 ? "text-emerald" : "text-rose"}">${fmtPct(r.change_1d)}</td>
          <td class="num mono ${r.change_5d >= 0 ? "text-emerald" : "text-rose"}">${fmtPct(r.change_5d)}</td>
          <td class="num mono">${r.news_count_7s}</td>
          <td class="num mono ${r.net_sentiment_7s >= 0 ? "text-emerald" : "text-rose"}">${r.net_sentiment_7s >= 0 ? "+" : ""}${r.net_sentiment_7s.toFixed(3)}</td>
          <td>
            <div class="prob-cell">
              <div class="prob-bar-bg"><div class="prob-bar-fill ${fillCls}" style="width:${(r.prob_up * 100).toFixed(1)}%"></div></div>
              <span class="mono">${fmtProb(r.prob_up)}</span>
            </div>
          </td>
          <td>${signalBadgeHtml(r.signal_tier)}</td>
          <td class="right"><button class="btn btn-sm" type="button" data-open-ticker="${esc(r.ticker)}">Chi tiết</button></td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll("[data-open-ticker]").forEach((el) => {
    el.addEventListener("click", () => openStockDetail(el.dataset.openTicker));
  });
}

function openStockDetail(ticker) {
  state.selectedTicker = ticker;
  document.getElementById("stock-select").value = ticker;
  switchTab("stock");
}

// === TAB 2: STOCK DETAIL ===
async function loadStockDetailView() {
  const data = await getStockDetail(state.selectedTicker, state.selectedDate);
  state.cachedStockDetail = data;

  const dateSel = document.getElementById("stock-date-select");
  if (Array.isArray(data.available_dates) && data.available_dates.length > 0) {
    const latestAvail = data.available_dates[0];
    if (dateSel.options.length === 0 || dateSel.dataset.latest !== latestAvail) {
      dateSel.innerHTML = data.available_dates.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
      dateSel.dataset.latest = latestAvail;
    }
  }
  dateSel.value = data.date;

  document.getElementById("stock-horizon-note").textContent = `Horizon 5 phiên: ${data.date} → ${data.target_end_date}`;
  document.getElementById("stock-chart-title").textContent = `${data.ticker} · Biểu đồ Nến Nhật OHLCV & Khối lượng`;
  const lastBar = data.ohlcv[data.ohlcv.length - 1];
  document.getElementById("stock-ohlcv-summary").textContent = `O:${lastBar.open.toFixed(2)}  H:${lastBar.high.toFixed(2)}  L:${lastBar.low.toFixed(2)}  C:${lastBar.close.toFixed(2)}`;

  renderCandlestickChart(
    document.getElementById("tv-candlestick-chart"),
    data.ohlcv,
    data.vnindex,
    state.showVnindexOverlay
  );

  document.getElementById("detail-prob-up").textContent = fmtProb(data.prob_up);
  document.getElementById("detail-signal-badge").outerHTML = `<div id="detail-signal-badge">${signalBadgeHtml(data.signal_tier)}</div>`;
  const meter = document.getElementById("detail-prob-fill");
  meter.style.width = `${(data.prob_up * 100).toFixed(1)}%`;
  meter.style.background = data.prob_up >= 0.55 ? "#059669" : data.prob_up >= 0.5 ? "#1d4ed8" : "#64748b";

  document.getElementById("detail-pred-label").textContent = data.pred_label;
  document.getElementById("detail-target-date").textContent = data.target_end_date;
  document.getElementById("detail-close").textContent = `${data.close.toFixed(2)} nghìn VND`;
  document.getElementById("detail-news-count").textContent = `${data.news_count_7s} bài`;

  renderFeatureImpactChart(document.getElementById("chart-feature-impact"), data.top_impacts);

  document.getElementById("feature-impact-notes").innerHTML = data.top_impacts
    .map((item) => {
      const cls = item.impact >= 0 ? "text-emerald" : "text-rose";
      const sign = item.impact >= 0 ? "+" : "";
      return `
        <li class="impact-note-item">
          <div>
            <strong>${esc(item.label || item.feature)}</strong>
            <span class="muted"> · ${esc(item.detail || "")}</span>
          </div>
          <span class="mono ${cls}"><strong>${sign}${(item.impact * 100).toFixed(2)}%</strong></span>
        </li>`;
    })
    .join("");

  const newsBody = document.getElementById("stock-news-tbody");
  if (!data.recent_news.length) {
    newsBody.innerHTML = `<tr><td colspan="7" class="muted">Không có bài báo nào trong cửa sổ 7 phiên gần nhất của mã này.</td></tr>`;
  } else {
    newsBody.innerHTML = data.recent_news
      .map(
        (n) => `
        <tr>
          <td class="mono">${esc(n.effective_session)}</td>
          <td class="mono">${esc((n.pub_datetime || "").slice(11, 16) || "--")}</td>
          <td>${esc(n.title)}</td>
          <td class="mono">${esc(n.event_group_code)}</td>
          <td>${sentimentBadgeHtml(n.sentiment)}</td>
          <td>${severityBadgeHtml(n.severity)}</td>
          <td class="mono">${esc(n.label_source)}</td>
        </tr>`
      )
      .join("");
  }
}

// === TAB 3: NEWS & WHAT-IF ===
async function loadNewsTab() {
  const ticker = document.getElementById("news-filter-ticker").value;
  const sentiment = document.getElementById("news-filter-sentiment").value;
  const severity = document.getElementById("news-filter-severity").value;
  const source = document.getElementById("news-filter-source").value;
  const q = document.getElementById("news-search").value;

  const data = await getNewsList({
    ticker,
    sentiment,
    severity,
    source,
    q,
    page: state.newsPage,
    pageSize: 8,
  });

  renderSentimentChart(document.getElementById("chart-news-sentiment"), data.sentiment_distribution);
  renderCatChart(document.getElementById("chart-news-cat"), data.cat_distribution);

  const totalFmt = Number(data.total_clean_corpus || 0).toLocaleString("vi-VN");
  const sentTitleEl = document.getElementById("news-sentiment-title");
  if (sentTitleEl) sentTitleEl.textContent = `Phân bố Sentiment (${totalFmt} bài)`;
  const corpTitleEl = document.getElementById("news-corpus-title");
  if (corpTitleEl) corpTitleEl.textContent = `Kho Tra cứu Dữ liệu Tin tức Sạch (${totalFmt} bài báo)`;

  document.getElementById("news-list-tbody").innerHTML = data.items.length
    ? data.items
        .map(
          (n) => `
        <tr>
          <td class="num mono">${n.article_id}</td>
          <td class="mono">${esc(n.effective_session)}</td>
          <td class="mono">${esc((n.pub_datetime || "").slice(11, 16) || "--")}</td>
          <td class="mono"><strong>${esc(n.ticker)}</strong></td>
          <td>${esc(n.title)}</td>
          <td class="mono">${esc(n.event_group_code)}</td>
          <td>${sentimentBadgeHtml(n.sentiment)}</td>
          <td>${severityBadgeHtml(n.severity)}</td>
          <td class="mono">${esc(n.label_source)}</td>
        </tr>`
        )
        .join("")
    : `<tr><td colspan="9" class="muted">Không tìm thấy bài báo phù hợp bộ lọc.</td></tr>`;

  const totalPages = Math.max(1, Math.ceil(data.total / data.page_size));
  document.getElementById("news-pagination").innerHTML = `
    <span>Hiển thị ${data.items.length} / ${data.total} bài khớp lọc (Tổng kho sạch: ${data.total_clean_corpus} bài)</span>
    <div class="toolbar">
      <button id="btn-prev-news" class="btn btn-sm" ${state.newsPage <= 1 ? "disabled" : ""}>Trước</button>
      <span class="mono">Trang ${state.newsPage} / ${totalPages}</span>
      <button id="btn-next-news" class="btn btn-sm" ${state.newsPage >= totalPages ? "disabled" : ""}>Sau</button>
    </div>`;

  document.getElementById("btn-prev-news")?.addEventListener("click", () => {
    if (state.newsPage > 1) {
      state.newsPage -= 1;
      loadNewsTab();
    }
  });
  document.getElementById("btn-next-news")?.addEventListener("click", () => {
    if (state.newsPage < totalPages) {
      state.newsPage += 1;
      loadNewsTab();
    }
  });

  await renderWhatIfHistory();
}

async function renderWhatIfHistory() {
  const h = await getWhatIfHistory();
  document.getElementById("whatif-history-tbody").innerHTML = h.items
    .map(
      (r) => `
      <tr>
        <td class="mono">${esc(r.created_at)}</td>
        <td class="mono"><strong>${esc(r.ticker)}</strong></td>
        <td>${esc(r.title)}</td>
        <td class="mono">${esc(r.pred_sentiment)} / ${esc(r.pred_severity)} / ${esc(r.pred_cat)}</td>
        <td class="num mono">${fmtProb(r.prob_before)}</td>
        <td class="num mono">${fmtProb(r.prob_after)}</td>
        <td class="num mono ${r.delta_prob >= 0 ? "text-emerald" : "text-rose"}">${fmtPct(r.delta_prob)}</td>
      </tr>`
    )
    .join("");
}

async function handleRunWhatIf() {
  const ticker = document.getElementById("whatif-ticker").value;
  const title = document.getElementById("whatif-title").value.trim();
  if (!title) {
    showToast("Vui lòng nhập tiêu đề tin tức để mô phỏng.", "error");
    return;
  }
  const res = await runWhatIf(ticker, title);

  document.getElementById("whatif-result").classList.remove("hidden");
  document.getElementById("whatif-nlp-badges").innerHTML = `
    ${sentimentBadgeHtml(res.pred_sentiment)}
    ${severityBadgeHtml(res.pred_severity)}
    <span class="badge badge-top3-watch">${esc(res.pred_cat)}</span>`;
  document.getElementById("whatif-nlp-explain").textContent = res.explain;
  document.getElementById("whatif-prob-before").textContent = fmtProb(res.prob_before);
  document.getElementById("whatif-prob-after").textContent = fmtProb(res.prob_after);

  const deltaEl = document.getElementById("whatif-delta");
  deltaEl.textContent = fmtPct(res.delta_prob);
  deltaEl.className = `badge ${res.delta_prob >= 0 ? "badge-strong-buy" : "badge-neg"}`;
  document.getElementById("whatif-signal-change").textContent =
    res.prob_after >= 0.55 ? "Đạt ngưỡng Tích cực mạnh (≥55%)" : res.prob_after >= 0.5 ? "Đạt ngưỡng Khả quan (≥50%)" : "Dưới ngưỡng 50% (Giữ quan sát)";

  document.getElementById("whatif-diff-tbody").innerHTML = res.feature_diffs
    .map((d) => {
      const diff = d.after - d.before;
      return `
        <tr>
          <td class="mono">${esc(d.name)}</td>
          <td class="num mono">${d.before}</td>
          <td class="num mono">${d.after}</td>
          <td class="num mono ${diff >= 0 ? "text-emerald" : "text-rose"}">${diff >= 0 ? "+" : ""}${diff.toFixed(4)}</td>
        </tr>`;
    })
    .join("");

  await renderWhatIfHistory();
  showToast(`Đã mô phỏng tác động tin mới cho mã ${ticker}.`, "success");
}

// === TAB 4: INVESTMENT PROCESS SIMULATION & HISTORY ===
async function loadBacktestTab() {
  const cap = Math.max(10, Number(document.getElementById("bt-initial-capital").value) || 100);
  const selectedKey = document.getElementById("bt-strategy-select").value || "top3_p50";
  const bt = await getBacktestSimulation(cap);

  const activeStrat = bt.strategies.find((s) => s.key === selectedKey) || bt.strategies[0];
  const vniBench = bt.strategies.find((s) => s.key === "vnindex");
  const bdsBench = bt.strategies.find((s) => s.key === "bds_ew");

  const profitM = activeStrat.end_capital - cap;
  const alphaBds = bdsBench ? activeStrat.cum_net_pct - bdsBench.cum_net_pct : 0;
  const alphaVni = vniBench ? activeStrat.cum_net_pct - vniBench.cum_net_pct : 0;

  document.getElementById("bt-kpi-endcap").textContent = `${activeStrat.end_capital.toFixed(2)} tr`;
  document.getElementById("bt-kpi-startcap-note").textContent = `Từ vốn gốc ${cap.toFixed(0)} triệu VND`;

  const profitEl = document.getElementById("bt-kpi-profit");
  profitEl.textContent = `${profitM >= 0 ? "+" : ""}${profitM.toFixed(2)} tr (${activeStrat.cum_net_pct >= 0 ? "+" : ""}${activeStrat.cum_net_pct.toFixed(2)}%)`;
  profitEl.className = `kpi-value mono ${profitM >= 0 ? "text-emerald" : "text-rose"}`;
  document.getElementById("bt-kpi-verdict").textContent =
    profitM > 0 ? "KẾT LUẬN: Mô hình CÓ LÃI thực tế sau phí 0,45%" : "Chưa có lãi trong giai đoạn kiểm định";

  document.getElementById("bt-kpi-alpha-bds").textContent = `${alphaBds >= 0 ? "+" : ""}${alphaBds.toFixed(2)}%`;
  document.getElementById("bt-kpi-alpha-vni").textContent = `Vượt VNINDEX: ${alphaVni >= 0 ? "+" : ""}${alphaVni.toFixed(2)}%`;
  document.getElementById("bt-kpi-maxdd").textContent = `${activeStrat.max_dd_pct.toFixed(2)}%`;
  document.getElementById("bt-kpi-winrate").textContent = `Tỷ lệ kỳ có lãi: ${activeStrat.win_rate_pct.toFixed(2)}%`;

  // Chỉ vẽ 3 đường: Chiến lược đang chọn + VNINDEX + Mua đều 15 mã BĐS
  const chartStrategies = [
    { ...activeStrat, highlight: true, color: "#059669" },
    vniBench,
    bdsBench,
  ].filter(Boolean);
  renderEquityCurveChart(document.getElementById("chart-equity-curve"), bt.labels, chartStrategies);

  const tbody = document.getElementById("bt-summary-tbody");
  tbody.innerHTML = bt.strategies
    .map((s) => {
      const isSelected = s.key === activeStrat.key;
      const actionCell = s.is_model
        ? isSelected
          ? `<span class="badge badge-strong-buy">Đang chọn</span>`
          : `<button class="btn btn-sm" type="button" data-select-strat="${esc(s.key)}">Chọn phương án</button>`
        : `<span class="badge badge-neutral">Mốc đối chiếu</span>`;
      return `
        <tr class="${isSelected ? "row-highlight" : ""}">
          <td><strong>${esc(s.name)}</strong></td>
          <td>${esc(s.rule)}</td>
          <td class="num mono">${s.n_periods}</td>
          <td class="num mono ${s.cum_net_pct >= 0 ? "text-emerald" : "text-rose"}"><strong>${s.cum_net_pct >= 0 ? "+" : ""}${s.cum_net_pct.toFixed(2)}%</strong></td>
          <td class="num mono"><strong>${s.end_capital.toFixed(2)} tr</strong></td>
          <td class="num mono text-rose">${s.max_dd_pct.toFixed(2)}%</td>
          <td class="num mono">${s.win_rate_pct.toFixed(2)}%</td>
          <td class="right">${actionCell}</td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll("[data-select-strat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("bt-strategy-select").value = btn.dataset.selectStrat;
      loadBacktestTab();
    });
  });

  await loadPredictionHistoryTable();
}

async function loadPredictionHistoryTable() {
  const ticker = document.getElementById("hist-filter-ticker").value;
  const correct = document.getElementById("hist-filter-correct").value;
  const res = await getPredictionHistory({ ticker, correct });

  document.getElementById("pred-history-tbody").innerHTML = res.items
    .map(
      (r) => `
      <tr>
        <td class="mono">${esc(r.date)}</td>
        <td class="mono">${esc(r.target_end_date)}</td>
        <td class="mono"><strong>${esc(r.ticker)}</strong></td>
        <td class="num mono">Fold ${r.fold_id}</td>
        <td class="num mono">${fmtProb(r.prob_up)}</td>
        <td><span class="badge ${r.pred_label === "UP" ? "badge-strong-buy" : "badge-neg"}">${esc(r.pred_label)}</span></td>
        <td class="num mono ${r.actual_return_5s >= 0 ? "text-emerald" : "text-rose"}">${fmtPct(r.actual_return_5s)}</td>
        <td class="mono">${esc(r.actual_trend)}</td>
        <td>${r.is_correct ? '<span class="badge badge-strong-buy">ĐÚNG</span>' : '<span class="badge badge-neg">SAI</span>'}</td>
      </tr>`
    )
    .join("");
}

async function handleDnseSync(btnEl) {
  btnEl.classList.add("loading");
  btnEl.disabled = true;
  try {
    const res = await triggerDnseSync();
    showToast(res.log.message, res.ok ? "success" : "error");
    await loadDashboard();
    if (state.activeTab === "stock") await loadStockDetailView();
    if (state.activeTab === "news") await loadNewsTab();
  } catch (err) {
    showToast(`Lỗi đồng bộ DNSE: ${err.message}`, "error");
  } finally {
    btnEl.classList.remove("loading");
    btnEl.disabled = false;
  }
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.addEventListener("click", () => switchTab(b.dataset.tab));
  });

  document.getElementById("filter-signal").addEventListener("change", renderRankingTable);
  document.getElementById("search-ticker").addEventListener("input", renderRankingTable);

  document.getElementById("stock-select").addEventListener("change", (e) => {
    state.selectedTicker = e.target.value;
    loadStockDetailView();
  });
  document.getElementById("stock-date-select").addEventListener("change", (e) => {
    state.selectedDate = e.target.value;
    loadStockDetailView();
  });
  document.getElementById("toggle-vnindex-overlay").addEventListener("change", (e) => {
    state.showVnindexOverlay = e.target.checked;
    if (state.cachedStockDetail) {
      renderCandlestickChart(
        document.getElementById("tv-candlestick-chart"),
        state.cachedStockDetail.ohlcv,
        state.cachedStockDetail.vnindex,
        state.showVnindexOverlay
      );
    }
  });

  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("whatif-title").value = btn.dataset.sample;
    });
  });
  document.getElementById("btn-run-whatif").addEventListener("click", handleRunWhatIf);

  ["news-filter-ticker", "news-filter-sentiment", "news-filter-severity", "news-filter-source"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      state.newsPage = 1;
      loadNewsTab();
    });
  });
  document.getElementById("news-search").addEventListener("input", () => {
    state.newsPage = 1;
    loadNewsTab();
  });

  document.getElementById("bt-strategy-select").addEventListener("change", loadBacktestTab);
  document.getElementById("bt-initial-capital").addEventListener("change", loadBacktestTab);
  document.getElementById("hist-filter-ticker").addEventListener("change", loadPredictionHistoryTable);
  document.getElementById("hist-filter-correct").addEventListener("change", loadPredictionHistoryTable);

  document.getElementById("btn-header-sync").addEventListener("click", (e) => handleDnseSync(e.currentTarget));
}

async function init() {
  populateTickerSelects();
  bindEvents();
  await loadDashboard();
}

init();
