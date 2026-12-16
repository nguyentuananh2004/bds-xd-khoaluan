// Module vẽ biểu đồ (TradingView Lightweight Charts + Chart.js)

let tvChart = null;
let tvResizeObserver = null;
const chartInstances = {};

function destroyChart(id) {
  if (chartInstances[id]) {
    chartInstances[id].destroy();
    delete chartInstances[id];
  }
}

export function renderCandlestickChart(container, ohlcv, vnindex, showVnindex) {
  if (!container || typeof window.LightweightCharts === "undefined") return;

  if (tvResizeObserver) {
    tvResizeObserver.disconnect();
    tvResizeObserver = null;
  }
  if (tvChart) {
    tvChart.remove();
    tvChart = null;
  }

  tvChart = window.LightweightCharts.createChart(container, {
    width: container.clientWidth || 720,
    height: container.clientHeight || 410,
    layout: {
      background: { color: "#ffffff" },
      textColor: "#334155",
      fontFamily: "'Be Vietnam Pro', sans-serif",
    },
    grid: {
      vertLines: { color: "#f1f5f9" },
      horzLines: { color: "#f1f5f9" },
    },
    rightPriceScale: {
      borderColor: "#e2e8f0",
      scaleMargins: { top: 0.08, bottom: 0.25 },
    },
    leftPriceScale: {
      visible: Boolean(showVnindex),
      borderColor: "#e2e8f0",
      scaleMargins: { top: 0.1, bottom: 0.25 },
    },
    timeScale: {
      borderColor: "#e2e8f0",
      timeVisible: false,
    },
  });

  const candleSeries = tvChart.addCandlestickSeries({
    upColor: "#059669",
    downColor: "#dc2626",
    borderUpColor: "#059669",
    borderDownColor: "#dc2626",
    wickUpColor: "#059669",
    wickDownColor: "#dc2626",
  });
  candleSeries.setData(
    ohlcv.map((b) => ({
      time: b.time,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
    }))
  );

  const volSeries = tvChart.addHistogramSeries({
    priceFormat: { type: "volume" },
    priceScaleId: "",
    lastValueVisible: false,
    priceLineVisible: false,
  });
  volSeries.priceScale().applyOptions({
    scaleMargins: { top: 0.8, bottom: 0 },
  });
  volSeries.setData(
    ohlcv.map((b) => ({
      time: b.time,
      value: b.volume,
      color: b.close >= b.open ? "rgba(5, 150, 105, 0.35)" : "rgba(220, 38, 38, 0.35)",
    }))
  );

  if (showVnindex && Array.isArray(vnindex) && vnindex.length > 0) {
    const vniSeries = tvChart.addLineSeries({
      priceScaleId: "left",
      color: "#1d4ed8",
      lineWidth: 2,
      title: "VNINDEX",
    });
    vniSeries.setData(
      vnindex.map((v) => ({
        time: v.time,
        value: v.close,
      }))
    );
  }

  tvChart.timeScale().fitContent();

  if (typeof ResizeObserver !== "undefined") {
    tvResizeObserver = new ResizeObserver((entries) => {
      if (!tvChart || !entries.length) return;
      const { width, height } = entries[0].contentRect;
      if (width > 0 && height > 0) {
        tvChart.applyOptions({ width, height });
      }
    });
    tvResizeObserver.observe(container);
  }
}

export function renderFeatureImpactChart(canvas, items) {
  if (!canvas || typeof window.Chart === "undefined") return;
  destroyChart("impact");

  chartInstances.impact = new window.Chart(canvas, {
    type: "bar",
    data: {
      labels: items.map((x) => x.label || x.feature),
      datasets: [
        {
          label: "Đóng góp tín hiệu",
          data: items.map((x) => +(x.impact * 100).toFixed(2)),
          backgroundColor: items.map((x) => (x.impact >= 0 ? "rgba(5, 150, 105, 0.78)" : "rgba(220, 38, 38, 0.78)")),
          borderRadius: 4,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => ` ${ctx.parsed.x >= 0 ? "+" : ""}${ctx.parsed.x.toFixed(2)}% điểm xác suất`,
            afterLabel: (ctx) => {
              const item = items[ctx.dataIndex];
              return item && item.detail ? ` (${item.detail})` : "";
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: "#f1f5f9" },
          ticks: { callback: (v) => `${v}%` },
        },
        y: { grid: { display: false } },
      },
    },
  });
}

export function renderSentimentChart(canvas, counts) {
  if (!canvas || typeof window.Chart === "undefined") return;
  destroyChart("sentiment");

  chartInstances.sentiment = new window.Chart(canvas, {
    type: "doughnut",
    data: {
      labels: ["POSITIVE", "NEUTRAL", "NEGATIVE"],
      datasets: [
        {
          data: [counts.POSITIVE || 0, counts.NEUTRAL || 0, counts.NEGATIVE || 0],
          backgroundColor: ["#059669", "#64748b", "#dc2626"],
          borderWidth: 2,
          borderColor: "#ffffff",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });
}

export function renderCatChart(canvas, catCounts) {
  if (!canvas || typeof window.Chart === "undefined") return;
  destroyChart("cat");

  const entries = Object.entries(catCounts).sort((a, b) => b[1] - a[1]);
  const top5 = new Set(["CAT05", "CAT07", "CAT08", "CAT10", "CAT12"]);

  chartInstances.cat = new window.Chart(canvas, {
    type: "bar",
    data: {
      labels: entries.map(([k]) => k),
      datasets: [
        {
          label: "Số bài báo",
          data: entries.map(([, v]) => v),
          backgroundColor: entries.map(([k]) => (top5.has(k) ? "#1d4ed8" : "#cbd5e1")),
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            afterLabel: (ctx) => (top5.has(ctx.label) ? " (Thuộc Top 5 CAT trong mô hình D4)" : ""),
          },
        },
      },
      scales: {
        x: { grid: { display: false } },
        y: { grid: { color: "#f1f5f9" } },
      },
    },
  });
}

export function renderEquityCurveChart(canvas, labels, strategies) {
  if (!canvas || typeof window.Chart === "undefined") return;
  destroyChart("equity");

  chartInstances.equity = new window.Chart(canvas, {
    type: "line",
    data: {
      labels,
      datasets: strategies.map((s) => ({
        label: `${s.name} — ${s.rule}`,
        data: s.series,
        borderColor: s.color,
        backgroundColor: s.color,
        borderWidth: s.highlight ? 3 : 1.8,
        borderDash: s.name.includes("Đối chiếu") ? [5, 4] : [],
        pointRadius: 0,
        pointHoverRadius: 4,
        tension: 0.15,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "bottom",
          labels: { boxWidth: 14, font: { size: 11.5 } },
        },
        tooltip: {
          callbacks: {
            label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)} tr`,
          },
        },
      },
      scales: {
        x: { grid: { display: false }, ticks: { maxTicksLimit: 12 } },
        y: {
          grid: { color: "#f1f5f9" },
          ticks: { callback: (v) => `${v} tr` },
        },
      },
    },
  });
}
