const csvInput = document.querySelector("#csv-file");
const uploadZone = document.querySelector(".upload-zone");
const fileLabel = document.querySelector("#file-label");
const modelSelect = document.querySelector("#model-select");
const thresholdInput = document.querySelector("#threshold");
const scoreButton = document.querySelector("#score-button");
const formError = document.querySelector("#form-error");
let selectedFile = null;

const requiredColumns = [
  "Time",
  ...Array.from({ length: 28 }, (_, index) => `V${index + 1}`),
  "Amount",
];
const allowedColumns = [...requiredColumns, "Class"];

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;

  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        field += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        field += character;
      }
    } else if (character === '"' && field.length === 0) {
      quoted = true;
    } else if (character === ",") {
      row.push(field);
      field = "";
    } else if (character === "\n" || character === "\r") {
      if (character === "\r" && text[index + 1] === "\n") index += 1;
      row.push(field);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += character;
    }
  }
  if (field.length || row.length) {
    row.push(field);
    if (row.some((cell) => cell.trim() !== "")) rows.push(row);
  }
  return rows;
}

function parseTransactions(text) {
  const parsed = parseCsv(text);
  if (parsed.length < 2) throw new Error("The CSV must include a header and at least one transaction.");
  const headers = parsed[0].map((header) => header.trim().replace(/^\uFEFF/, ""));
  const missing = requiredColumns.filter((column) => !headers.includes(column));
  const unexpected = headers.filter((column) => !allowedColumns.includes(column));
  if (missing.length || unexpected.length) {
    const details = [];
    if (missing.length) details.push(`Missing: ${missing.join(", ")}.`);
    if (unexpected.length) details.push(`Unexpected: ${unexpected.join(", ")}.`);
    throw new Error(details.join(" "));
  }
  if (parsed.length - 1 > 500) throw new Error("A request can contain at most 500 transaction rows.");

  return parsed.slice(1).map((cells, rowIndex) => {
    if (cells.length !== headers.length) {
      throw new Error(`Row ${rowIndex + 2} has ${cells.length} values; expected ${headers.length}.`);
    }
    const record = {};
    for (const column of requiredColumns) {
      const value = Number(cells[headers.indexOf(column)].trim());
      if (!Number.isFinite(value)) {
        throw new Error(`Row ${rowIndex + 2} has a missing or invalid value for ${column}.`);
      }
      record[column] = value;
    }
    if (headers.includes("Class")) {
      const actualLabel = Number(cells[headers.indexOf("Class")].trim());
      if (![0, 1].includes(actualLabel)) {
        throw new Error(`Row ${rowIndex + 2} has an invalid Class label; expected 0 or 1.`);
      }
      record.Class = actualLabel;
    }
    return record;
  });
}

function updateFile(file) {
  selectedFile = file;
  formError.textContent = "";
  fileLabel.textContent = file ? file.name : "Choose a transaction CSV";
  scoreButton.disabled = !file;
}

csvInput.addEventListener("change", () => updateFile(csvInput.files[0] || null));

for (const eventName of ["dragenter", "dragover"]) {
  uploadZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  uploadZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadZone.classList.remove("dragging");
  });
}
uploadZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (file && file.name.toLowerCase().endsWith(".csv")) updateFile(file);
  else formError.textContent = "Select a .csv file.";
});

scoreButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  scoreButton.disabled = true;
  scoreButton.querySelector("span:first-child").textContent = "Scoring…";
  formError.textContent = "";
  try {
    const threshold = Number(thresholdInput.value);
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
      throw new Error("Threshold must be between 0 and 1.");
    }
    const records = parseTransactions(await selectedFile.text());
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: modelSelect.value,
        threshold,
        records,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const message = typeof payload.detail === "string"
        ? payload.detail
        : JSON.stringify(payload.detail);
      throw new Error(message || "Prediction request failed.");
    }
    renderPredictions(payload);
  } catch (error) {
    formError.textContent = error.message;
  } finally {
    scoreButton.disabled = !selectedFile;
    scoreButton.querySelector("span:first-child").textContent = "Score transactions";
  }
});

function renderPredictions(result) {
  const grouped = new Map();
  for (const prediction of result.predictions) {
    if (!grouped.has(prediction.row)) {
      grouped.set(prediction.row, new Map());
    }
    grouped.get(prediction.row).set(prediction.model, prediction);
  }

  const rows = [...grouped.entries()]
    .sort(([firstRow], [secondRow]) => firstRow - secondRow)
    .map(([rowNumber, modelResults]) => {
      const results = result.models
        .map((modelName) => modelResults.get(modelName))
        .filter(Boolean);
      const fraudVotes = results.filter((item) => item.prediction === "Fraud").length;
      const legitimateVotes = results.length - fraudVotes;
      const tied = fraudVotes === legitimateVotes;
      return {
        rowNumber,
        results,
        fraudVotes,
        legitimateVotes,
        tied,
        consensus: tied
          ? "No consensus"
          : fraudVotes > legitimateVotes
            ? "Fraud"
            : "Legitimate",
        actualLabel: results.find((item) => item.actual_label)?.actual_label || "—",
      };
    });

  const fraudCount = rows.filter((row) => row.consensus === "Fraud").length;
  const legitimateCount = rows.filter((row) => row.consensus === "Legitimate").length;
  const uncertainCount = rows.filter((row) => row.tied).length;
  document.querySelector("#transaction-count").textContent = rows.length;
  document.querySelector("#fraud-count").textContent = fraudCount;
  document.querySelector("#legitimate-count").textContent = legitimateCount;
  document.querySelector("#uncertain-count").textContent = uncertainCount;
  document.querySelector("#empty-state").classList.add("hidden");
  document.querySelector("#result-summary").classList.remove("hidden");
  document.querySelector("#result-explainer").classList.remove("hidden");

  const head = document.querySelector("#results-head");
  head.replaceChildren();
  const headerRow = document.createElement("tr");
  for (const label of ["ROW", "OVERALL RESULT", "VOTE SPLIT", ...result.models, "DATA LABEL"]) {
    const header = document.createElement("th");
    header.textContent = label;
    headerRow.append(header);
  }
  head.append(headerRow);

  const body = document.querySelector("#results-body");
  body.replaceChildren();
  for (const rowResult of rows) {
    const row = document.createElement("tr");
    const rowNumber = document.createElement("td");
    rowNumber.textContent = rowResult.rowNumber;

    const overallResult = document.createElement("td");
    const consensusBadge = document.createElement("span");
    consensusBadge.className = `prediction-badge ${rowResult.consensus.toLowerCase().replaceAll(" ", "-")}`;
    consensusBadge.textContent = rowResult.consensus;
    overallResult.append(consensusBadge);

    const voteSplit = document.createElement("td");
    voteSplit.textContent = `Fraud ${rowResult.fraudVotes} · Legitimate ${rowResult.legitimateVotes}`;

    const modelCells = result.models.map((modelName) => {
      const cell = document.createElement("td");
      const modelResult = rowResult.results.find((item) => item.model === modelName);
      if (!modelResult) {
        cell.textContent = "Unavailable";
        return cell;
      }
      const badge = document.createElement("span");
      badge.className = `prediction-badge ${modelResult.prediction.toLowerCase()}`;
      badge.textContent = modelResult.prediction;
      const probability = document.createElement("span");
      probability.className = "probability-detail";
      probability.textContent = `${(modelResult.fraud_probability * 100).toFixed(2)}% fraud probability`;
      cell.append(badge, probability);
      return cell;
    });

    const actual = document.createElement("td");
    actual.textContent = rowResult.actualLabel;
    row.append(rowNumber, overallResult, voteSplit, ...modelCells, actual);
    body.append(row);
  }
  document.querySelector("#table-wrap").classList.remove("hidden");
}

async function loadDashboard() {
  const statusText = document.querySelector("#service-status");
  const statusIndicator = document.querySelector("#status-indicator");
  try {
    const [healthResponse, modelResponse, metricsResponse] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/models"),
      fetch("/api/metrics"),
    ]);
    if (!healthResponse.ok || !modelResponse.ok || !metricsResponse.ok) {
      throw new Error("The local API did not return all dashboard data.");
    }
    const [health, modelData, metrics] = await Promise.all([
      healthResponse.json(),
      modelResponse.json(),
      metricsResponse.json(),
    ]);
    statusText.textContent = `${health.available_models.length} models ready · local`;
    statusIndicator.classList.add("online");

    modelSelect.replaceChildren();
    const allModelsOption = document.createElement("option");
    allModelsOption.value = "All models";
    allModelsOption.textContent = "All models";
    modelSelect.append(allModelsOption);
    for (const model of modelData.models.filter((item) => item.available)) {
      const option = document.createElement("option");
      option.value = model.name;
      option.textContent = model.name;
      modelSelect.append(option);
    }
    if (!modelSelect.options.length) throw new Error("No fitted models are available. Run make train.");
    modelSelect.value = "All models";
    thresholdInput.value = modelData.default_threshold.toFixed(2);

    const sorted = [...metrics.models].sort((a, b) => b.pr_auc - a.pr_auc);
    document.querySelector("#best-pr-auc").textContent = sorted[0].pr_auc.toFixed(3);
    document.querySelector("#best-model").textContent = `${sorted[0].model} · held-out test`;
    const metricsBody = document.querySelector("#metrics-body");
    metricsBody.replaceChildren();
    for (const model of sorted) {
      const row = document.createElement("tr");
      const values = [
        model.model,
        model.pr_auc.toFixed(4),
        model.roc_auc.toFixed(4),
        model.precision.toFixed(4),
        model.recall.toFixed(4),
        model.f1.toFixed(4),
      ];
      for (const value of values) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }
      metricsBody.append(row);
    }
  } catch (error) {
    statusText.textContent = "Local API unavailable";
    statusIndicator.classList.add("offline");
    document.querySelector("#best-model").textContent = error.message;
    document.querySelector("#metrics-body").innerHTML =
      '<tr><td colspan="6" class="muted">Start the backend with `make app`.</td></tr>';
  }
}

loadDashboard();
