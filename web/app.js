const form = document.querySelector("#profile-form");
const scoreButton = document.querySelector("#score-button");
const exampleButton = document.querySelector("#example-button");
const errorBox = document.querySelector("#error");
const emptyState = document.querySelector("#empty-state");
const result = document.querySelector("#result");
const examplesBox = document.querySelector("#examples");

const fields = [
  "age",
  "department",
  "job_role",
  "education",
  "monthly_income",
  "stock_options",
  "num_promotions",
  "training_hours",
  "job_satisfaction",
  "work_life_balance",
  "overtime",
  "remote_ratio",
  "tenure_years",
  "distance_from_home",
];

let examples = [];

function metricCard(label, value) {
  const card = document.createElement("div");
  card.className = "metric";
  const strong = document.createElement("b");
  strong.textContent = value;
  const span = document.createElement("span");
  span.textContent = label;
  card.append(strong, span);
  return card;
}

function setText(selector, value) {
  const node = document.querySelector(selector);
  if (node) node.textContent = value;
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function readProfile() {
  const profile = {};
  for (const name of fields) {
    const input = form.elements.namedItem(name);
    profile[name] = input.type === "number" ? Number(input.value) : input.value;
  }
  return profile;
}

function fillProfile(profile) {
  for (const name of fields) {
    const input = form.elements.namedItem(name);
    if (input && profile[name] !== undefined) input.value = profile[name];
  }
}

async function loadModel() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error(`model info failed (${response.status})`);
    const info = await response.json();
    const metrics = info.metrics || {};
    const percent = (value) => `${(Number(value) * 100).toFixed(1)}%`;

    setText("#model-name", info.best_model.replaceAll("_", " "));
    setText("#hero-auc", Number(metrics.roc_auc || 0).toFixed(3));
    setText("#threshold", Number(info.threshold || 0.5).toFixed(2));

    const metricsBox = document.querySelector("#metrics");
    metricsBox.replaceChildren(
      metricCard("holdout accuracy", percent(metrics.accuracy)),
      metricCard("balanced accuracy", percent(metrics.balanced_accuracy)),
      metricCard("macro F1", percent(metrics.macro_f1)),
      metricCard("ROC AUC", percent(metrics.roc_auc)),
      metricCard("training rows", "1,600"),
    );

    examples = info.examples || [];
    renderExamples();
  } catch (error) {
    showError(`Could not load the trained model: ${error.message}`);
  }
}

function renderExamples() {
  examplesBox.replaceChildren();
  if (!examples.length) {
    const note = document.createElement("span");
    note.className = "muted small";
    note.textContent = "No reference profiles available.";
    examplesBox.append(note);
    return;
  }
  for (const example of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example";

    const verdict = document.createElement("b");
    verdict.textContent = `${example.verdict} · ${Math.round(example.probability * 100)}%`;

    const detail = document.createElement("span");
    detail.textContent = `${example.profile.department} / ${example.profile.job_role} · ${example.profile.tenure_years} yrs`;

    const band = document.createElement("span");
    band.textContent = `risk band: ${example.risk_band}`;

    button.append(verdict, detail, band);
    button.addEventListener("click", () => {
      fillProfile(example.profile);
      clearError();
      scoreButton.focus();
    });
    examplesBox.append(button);
  }
}

function bandColor(band) {
  if (band === "low") return "var(--green)";
  if (band === "moderate") return "var(--amber)";
  return "var(--red)";
}

function renderResult(prediction) {
  const probability = Number(prediction.probability || 0);
  const percent = Math.round(probability * 100);
  const band = prediction.risk_band || "low";

  emptyState.classList.add("hidden");
  result.classList.remove("hidden");

  const ring = document.querySelector("#score-ring");
  ring.style.setProperty("--p", percent);
  ring.style.setProperty("--ring", bandColor(band));
  setText("#score-value", `${percent}%`);

  const bandPill = document.querySelector("#risk-band");
  bandPill.textContent = `${band} risk`;
  bandPill.className = `band-pill ${band}`;

  setText("#verdict", prediction.prediction === "attrition" ? "Attrition risk detected" : "Retention likely");
  setText("#confidence", `${Math.round((prediction.confidence || 0) * 100)}% model confidence · label ${prediction.label}`);

  const verdictPill = document.querySelector("#verdict-pill");
  verdictPill.textContent = prediction.prediction;
  verdictPill.className = `verdict-pill ${band}`;

  const flagsBox = document.querySelector("#flags");
  flagsBox.replaceChildren();
  const flags = prediction.profile_flags || [];
  if (!flags.length) {
    const clean = document.createElement("span");
    clean.className = "flag";
    clean.textContent = "no risk flags raised";
    flagsBox.append(clean);
  } else {
    for (const flag of flags) {
      const chip = document.createElement("span");
      chip.className = "flag";
      chip.textContent = flag;
      flagsBox.append(chip);
    }
  }

  const driversBox = document.querySelector("#drivers");
  driversBox.replaceChildren();
  const drivers = prediction.top_drivers || [];
  const maxImportance = Math.max(...drivers.map((driver) => Math.abs(driver.importance)), 0.0001);
  drivers.forEach((driver, index) => {
    const item = document.createElement("li");

    const rank = document.createElement("span");
    rank.className = "rank";
    rank.textContent = String(index + 1).padStart(2, "0");

    const track = document.createElement("span");
    track.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = `${Math.max((Math.abs(driver.importance) / maxImportance) * 100, 3)}%`;
    track.append(fill);

    const value = document.createElement("span");
    value.className = "value";
    value.textContent = driver.feature.replaceAll("_", " ");

    item.append(rank, track, value);
    driversBox.append(item);
  });
}

async function scoreProfile(event) {
  event.preventDefault();
  clearError();
  scoreButton.disabled = true;
  scoreButton.textContent = "Scoring…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readProfile()),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(payload.detail)
        ? payload.detail.map((item) => item.msg).join("; ")
        : payload.detail;
      throw new Error(detail || `scoring failed (${response.status})`);
    }
    renderResult(payload);
  } catch (error) {
    showError(`Could not score this profile: ${error.message}`);
  } finally {
    scoreButton.disabled = false;
    scoreButton.textContent = "Score profile →";
  }
}

exampleButton.addEventListener("click", () => {
  if (!examples.length) return;
  const example = examples[Math.floor(Math.random() * examples.length)];
  fillProfile(example.profile);
  clearError();
});

form.addEventListener("submit", scoreProfile);
loadModel();
