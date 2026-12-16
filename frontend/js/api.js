export const API_BASE = "";

async function requestJson(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json();
}

export async function getDashboardSummary(date = "latest") {
  return requestJson(`/api/dashboard/summary?date=${encodeURIComponent(date)}`);
}

export async function getStockDetail(ticker, date = "latest") {
  return requestJson(`/api/stocks/${encodeURIComponent(ticker)}/detail?date=${encodeURIComponent(date)}&days=120`);
}

export async function getNewsList({ ticker = "", sentiment = "", severity = "", source = "", q = "", page = 1, pageSize = 10 } = {}) {
  const params = new URLSearchParams({ ticker, sentiment, severity, source, q, page, page_size: pageSize });
  return requestJson(`/api/news?${params.toString()}`);
}

export async function runWhatIf(ticker, title) {
  return requestJson("/api/news/whatif", {
    method: "POST",
    body: JSON.stringify({ ticker, title }),
  });
}

export async function getWhatIfHistory() {
  return requestJson("/api/news/whatif/history");
}

export async function getBacktestSimulation(initialCapital = 100) {
  return requestJson(`/api/backtest/simulation?initial_capital=${encodeURIComponent(initialCapital)}`);
}

export async function getPredictionHistory({ ticker = "", correct = "" } = {}) {
  const params = new URLSearchParams({ ticker, correct, mode: "oos_walkforward" });
  return requestJson(`/api/predictions/history?${params.toString()}`);
}

export async function triggerDnseSync() {
  return requestJson("/api/sync/dnse", { method: "POST" });
}

export async function getSyncStatus() {
  return requestJson("/api/sync/status");
}
