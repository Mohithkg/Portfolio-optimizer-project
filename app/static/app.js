const tickers = ["SPY", "AGG", "GLD", "IEFA", "VEA"];

const scenarios = [
  {
    label: "Case 1",
    strategy: "equal_weight",
    weights: { IEFA: 25, SPY: 75 },
    constraints: {}
  },
  {
    label: "Case 2",
    strategy: "risk_parity",
    weights: { VEA: 25, AGG: 75 },
    constraints: {}
  },
  {
    label: "Case 3",
    strategy: "minimize_volatility",
    weights: { SPY: 60, AGG: 30, GLD: 10 },
    constraints: {}
  },
  {
    label: "Case 4",
    strategy: "maximize_sharpe_ratio",
    weights: { IEFA: 20, GLD: 20, AGG: 20, VEA: 20, SPY: 20 },
    constraints: {}
  },
  {
    label: "Case 5",
    strategy: "maximize_sharpe_ratio",
    weights: { IEFA: 20, GLD: 20, AGG: 20, VEA: 20, SPY: 20 },
    constraints: { min_weight: 0.05, max_weight: 0.4, min_dividend_yield: 2.5 }
  },
  {
    label: "Case 6",
    strategy: "optimize_factor_exposure",
    weights: { IEFA: 20, GLD: 20, AGG: 20, VEA: 20, SPY: 20 },
    constraints: {}
  }
];

const colors = ["#0f766e", "#2563eb", "#b7791f", "#2e7d32", "#7c3aed"];

const elements = {
  status: document.getElementById("status"),
  strategy: document.getElementById("strategy"),
  minWeight: document.getElementById("minWeight"),
  maxWeight: document.getElementById("maxWeight"),
  minDividendYield: document.getElementById("minDividendYield"),
  minCagr: document.getElementById("minCagr"),
  maxDrawdown: document.getElementById("maxDrawdown"),
  securitiesBody: document.getElementById("securitiesBody"),
  scenarioRow: document.getElementById("scenarioRow"),
  runButton: document.getElementById("runButton"),
  copyButton: document.getElementById("copyButton"),
  metricsGrid: document.getElementById("metricsGrid"),
  allocationBody: document.getElementById("allocationBody"),
  weightTotal: document.getElementById("weightTotal"),
  strategyLabel: document.getElementById("strategyLabel"),
  jsonOutput: document.getElementById("jsonOutput"),
  allocationCanvas: document.getElementById("allocationCanvas"),
  factorCanvas: document.getElementById("factorCanvas")
};

function init() {
  renderSecurityInputs({ SPY: 20, AGG: 20, GLD: 20, IEFA: 20, VEA: 20 });
  renderScenarioButtons();
  renderEmptyState();
  elements.runButton.addEventListener("click", runOptimization);
  elements.copyButton.addEventListener("click", copyJson);
  elements.strategy.addEventListener("change", () => {
    elements.strategyLabel.textContent = elements.strategy.value;
  });
  runOptimization();
}

function renderSecurityInputs(weights) {
  elements.securitiesBody.innerHTML = "";
  tickers.forEach((ticker) => {
    const value = weights[ticker] ?? 0;
    const row = document.createElement("tr");
    row.innerHTML = `
      <td><strong>${ticker}</strong></td>
      <td><input data-ticker="${ticker}" class="weight-input" type="number" min="0" max="100" step="0.01" value="${value}"></td>
    `;
    elements.securitiesBody.appendChild(row);
  });
}

function renderScenarioButtons() {
  scenarios.forEach((scenario) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "scenario-button";
    button.textContent = scenario.label;
    button.addEventListener("click", () => applyScenario(scenario));
    elements.scenarioRow.appendChild(button);
  });
}

function applyScenario(scenario) {
  elements.strategy.value = scenario.strategy;
  elements.strategyLabel.textContent = scenario.strategy;
  renderSecurityInputs(scenario.weights);
  elements.minWeight.value = scenario.constraints.min_weight ?? 0;
  elements.maxWeight.value = scenario.constraints.max_weight ?? 1;
  elements.minDividendYield.value = scenario.constraints.min_dividend_yield ?? "";
  elements.minCagr.value = "";
  elements.maxDrawdown.value = "";
  runOptimization();
}

function buildPayload() {
  const securities = [...document.querySelectorAll(".weight-input")]
    .map((input) => ({
      ticker: input.dataset.ticker,
      current_weight: parseFloat(input.value || "0")
    }))
    .filter((security) => security.current_weight > 0);

  return {
    strategy: elements.strategy.value,
    securities,
    constraints: {
      min_weight: parseOptionalNumber(elements.minWeight.value, 0),
      max_weight: parseOptionalNumber(elements.maxWeight.value, 1),
      min_dividend_yield: parseNullableNumber(elements.minDividendYield.value),
      min_cagr: parseNullableNumber(elements.minCagr.value),
      volatility_range: null,
      max_drawdown: parseNullableNumber(elements.maxDrawdown.value)
    }
  };
}

function parseOptionalNumber(value, fallback) {
  if (value === "" || value === null || value === undefined) {
    return fallback;
  }
  return parseFloat(value);
}

function parseNullableNumber(value) {
  if (value === "" || value === null || value === undefined) {
    return null;
  }
  return parseFloat(value);
}

async function runOptimization() {
  const payload = buildPayload();
  setStatus("Running", "");
  elements.runButton.disabled = true;
  try {
    const response = await fetch("/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok) {
      const message = data?.detail?.error || data?.detail || "Request failed";
      throw new Error(typeof message === "string" ? message : JSON.stringify(message));
    }
    renderResults(data);
    setStatus("Optimized", "success");
  } catch (error) {
    renderError(error.message);
    setStatus("Validation Error", "error");
  } finally {
    elements.runButton.disabled = false;
  }
}

function renderResults(data) {
  elements.strategyLabel.textContent = data.optimization_strategy;
  renderMetrics(data.portfolio_metrics);
  renderAllocationTable(data.allocation_changes);
  drawAllocationChart(data.allocation_changes);
  drawFactorChart(data.factor_betas);
  elements.jsonOutput.textContent = JSON.stringify(data, null, 2);
}

function renderMetrics(metrics) {
  const labels = {
    expected_return: "Expected Return",
    volatility: "Volatility",
    sharpe_ratio: "Sharpe",
    max_drawdown: "Max Drawdown",
    sortino_ratio: "Sortino",
    calmar_ratio: "Calmar",
    cagr: "CAGR"
  };
  elements.metricsGrid.innerHTML = Object.entries(labels)
    .map(([key, label]) => {
      const suffix = ["expected_return", "volatility", "max_drawdown", "cagr"].includes(key) ? "%" : "";
      return `<div class="metric"><span>${label}</span><strong>${metrics[key]}${suffix}</strong></div>`;
    })
    .join("");
}

function renderAllocationTable(changes) {
  elements.allocationBody.innerHTML = changes
    .map((item) => {
      const direction = item.change > 0 ? "positive" : item.change < 0 ? "negative" : "";
      return `
        <tr>
          <td><strong>${item.ticker}</strong></td>
          <td>${item.security_name}</td>
          <td>${item.current_weight.toFixed(2)}%</td>
          <td>${item.optimized_weight.toFixed(2)}%</td>
          <td class="${direction}">${item.change.toFixed(2)}%</td>
        </tr>
      `;
    })
    .join("");
  const total = changes.reduce((sum, item) => sum + item.optimized_weight, 0);
  elements.weightTotal.textContent = `${total.toFixed(2)}%`;
}

function renderEmptyState() {
  renderMetrics({
    expected_return: 0,
    volatility: 0,
    sharpe_ratio: 0,
    max_drawdown: 0,
    sortino_ratio: 0,
    calmar_ratio: 0,
    cagr: 0
  });
  drawAllocationChart([]);
  drawFactorChart({ current_portfolio: {}, optimized_portfolio: {} });
}

function renderError(message) {
  elements.jsonOutput.textContent = JSON.stringify({ error: message }, null, 2);
}

function setStatus(message, state) {
  elements.status.textContent = message;
  elements.status.className = `status ${state || ""}`.trim();
}

function copyJson() {
  navigator.clipboard.writeText(elements.jsonOutput.textContent);
  setStatus("Copied", "success");
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * scale));
  canvas.height = Math.max(1, Math.floor(rect.height * scale));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  return { ctx, width: rect.width, height: rect.height };
}

function drawAllocationChart(changes) {
  const { ctx, width, height } = setupCanvas(elements.allocationCanvas);
  ctx.clearRect(0, 0, width, height);
  if (!changes.length) {
    drawNoData(ctx, width, height);
    return;
  }

  const leftX = 58;
  const rightX = width / 2 + 44;
  const chartTop = 34;
  const chartHeight = height - 82;
  const barWidth = Math.min(32, (width / 2 - 100) / changes.length);

  drawAxis(ctx, leftX, chartTop, chartHeight, "Current");
  drawAxis(ctx, rightX, chartTop, chartHeight, "Optimized");

  changes.forEach((item, index) => {
    const x1 = leftX + 24 + index * (barWidth + 16);
    const x2 = rightX + 24 + index * (barWidth + 16);
    drawBar(ctx, x1, chartTop, chartHeight, barWidth, item.current_weight, colors[index % colors.length]);
    drawBar(ctx, x2, chartTop, chartHeight, barWidth, item.optimized_weight, colors[index % colors.length]);
    ctx.fillStyle = "#66736e";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(item.ticker, x2 + barWidth / 2, height - 18);
  });
}

function drawAxis(ctx, x, top, height, label) {
  ctx.strokeStyle = "#d9e1dd";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, top);
  ctx.lineTo(x, top + height);
  ctx.lineTo(x + 210, top + height);
  ctx.stroke();
  ctx.fillStyle = "#17201d";
  ctx.font = "700 12px sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(label, x, 18);
}

function drawBar(ctx, x, top, height, width, value, color) {
  const scaledHeight = Math.max(1, (value / 100) * height);
  ctx.fillStyle = color;
  ctx.fillRect(x, top + height - scaledHeight, width, scaledHeight);
}

function drawFactorChart(factorBetas) {
  const { ctx, width, height } = setupCanvas(elements.factorCanvas);
  ctx.clearRect(0, 0, width, height);
  const current = factorBetas.current_portfolio || {};
  const optimized = factorBetas.optimized_portfolio || {};
  const factors = [...new Set([...Object.keys(current), ...Object.keys(optimized)])];
  if (!factors.length) {
    drawNoData(ctx, width, height);
    return;
  }

  const values = factors.flatMap((factor) => [current[factor] || 0, optimized[factor] || 0]);
  const maxAbs = Math.max(0.1, ...values.map((value) => Math.abs(value)));
  const centerY = height / 2;
  const left = 58;
  const plotWidth = width - 100;
  const groupWidth = plotWidth / factors.length;

  ctx.strokeStyle = "#d9e1dd";
  ctx.beginPath();
  ctx.moveTo(left, centerY);
  ctx.lineTo(width - 30, centerY);
  ctx.stroke();

  factors.forEach((factor, index) => {
    const groupX = left + index * groupWidth + groupWidth / 2;
    drawBetaBar(ctx, groupX - 18, centerY, current[factor] || 0, maxAbs, height, "#2563eb");
    drawBetaBar(ctx, groupX + 6, centerY, optimized[factor] || 0, maxAbs, height, "#0f766e");
    ctx.fillStyle = "#66736e";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(factor, groupX, height - 18);
  });

  ctx.fillStyle = "#2563eb";
  ctx.fillRect(width - 150, 16, 10, 10);
  ctx.fillStyle = "#17201d";
  ctx.fillText("Current", width - 134, 25);
  ctx.fillStyle = "#0f766e";
  ctx.fillRect(width - 76, 16, 10, 10);
  ctx.fillStyle = "#17201d";
  ctx.fillText("Optimized", width - 60, 25);
}

function drawBetaBar(ctx, x, centerY, value, maxAbs, height, color) {
  const maxHeight = height / 2 - 44;
  const barHeight = Math.max(1, Math.abs(value) / maxAbs * maxHeight);
  ctx.fillStyle = color;
  const y = value >= 0 ? centerY - barHeight : centerY;
  ctx.fillRect(x, y, 16, barHeight);
}

function drawNoData(ctx, width, height) {
  ctx.fillStyle = "#66736e";
  ctx.font = "13px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("No data", width / 2, height / 2);
}

window.addEventListener("resize", () => {
  const json = elements.jsonOutput.textContent;
  try {
    const data = JSON.parse(json);
    if (data.allocation_changes) {
      drawAllocationChart(data.allocation_changes);
      drawFactorChart(data.factor_betas);
    }
  } catch {
    renderEmptyState();
  }
});

init();
