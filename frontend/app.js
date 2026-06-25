const PRESETS = [
  { label: "Student", input_type: "degree", language: "English", text: "Bachelor in Computer Science preparing for software developer roles." },
  { label: "Recruiter", input_type: "job_title", language: "French", text: "Nous recrutons un chef de projet informatique. Listez les compétences essentielles et optionnelles." },
  { label: "Teacher", input_type: "module", language: "Arabic", text: "مادة: قواعد البيانات — مسار مهندس برمجيات" },
  { label: "Career Changer", input_type: "target_occupation", language: "French", text: "Je souhaite devenir analyste de données. Quelles compétences sont requises ?" },
];

const PLACEHOLDERS = {
  target_occupation: "Describe your career aspiration, paste a job posting, or outline course objectives here...",
  job_title: "Paste a job posting or hiring profile. List responsibilities and requirements...",
  degree: "Describe the degree programme and target career outcomes...",
  module: "Describe the course module, learning objectives, and career track...",
};

let inputType = "target_occupation";
let jsonPayload = null;
let essentialText = "";
let optionalText = "";
let generating = false;
let currentScreen = "input";

const screenInput = document.getElementById("screen-input");
const screenResults = document.getElementById("screen-results");
const loadingOverlay = document.getElementById("loading-overlay");
const resultsContent = document.getElementById("results-content");
const generateBtn = document.getElementById("generate-btn");
const sourceText = document.getElementById("source-text");
const languageSelect = document.getElementById("language");
const detailSelect = document.getElementById("detail-level");
const statusBanner = document.getElementById("status-banner");
const etaHint = document.getElementById("eta-hint");
const charCount = document.getElementById("char-count");
const loadingStage = document.getElementById("loading-stage");
const loadingProgress = document.getElementById("loading-progress");
const mainNav = document.getElementById("main-nav");

function showScreen(name) {
  currentScreen = name;
  screenInput.classList.toggle("hidden", name !== "input");
  screenResults.classList.toggle("hidden", name !== "results");
  loadingOverlay.classList.toggle("hidden", name !== "loading");
  document.body.classList.toggle("is-loading", name === "loading");
  mainNav.classList.toggle("dimmed", name === "loading");
}

function updateLoadingUI(stage, elapsed, remaining, percent) {
  loadingStage.textContent = `${stage} · ${elapsed}s elapsed · ~${remaining}s remaining`;
  loadingProgress.style.width = `${percent}%`;
}

function updateCharCount() {
  const len = sourceText.value.length;
  charCount.textContent = `${len} / 5000 chars`;
}

function setInputType(value) {
  inputType = value;
  document.querySelectorAll("#input-type-segment .segment").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.value === value);
  });
  sourceText.placeholder = PLACEHOLDERS[value] || PLACEHOLDERS.target_occupation;
}

function initPresets() {
  const row = document.getElementById("preset-row");
  PRESETS.forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = preset.label;
    btn.addEventListener("click", () => {
      setInputType(preset.input_type);
      languageSelect.value = preset.language;
      sourceText.value = preset.text;
      updateCharCount();
    });
    row.appendChild(btn);
  });

  document.querySelectorAll("#input-type-segment .segment").forEach((btn) => {
    btn.addEventListener("click", () => setInputType(btn.dataset.value));
  });
}

async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    statusBanner.textContent = data.message || "System ready";
    statusBanner.className = "status-banner " + (data.ready ? "status-online" : "status-loading");
    if (data.hf_url) {
      document.getElementById("hf-link").href = data.hf_url;
    }
    etaHint.textContent = data.ready
      ? "Ready. Click Generate Profile — expected wait ~60–90 seconds on GPU."
      : "Loading model… first run may take a few minutes.";
  } catch {
    statusBanner.textContent = "Could not reach server";
    statusBanner.className = "status-banner status-offline";
  }
}

function resetToInput() {
  jsonPayload = null;
  essentialText = "";
  optionalText = "";
  resultsContent.innerHTML = "";
  showScreen("input");
  etaHint.textContent = "Ready for a new profile.";
}

async function generateProfile() {
  if (generating) return;

  const text = sourceText.value.trim();
  if (!text) {
    alert("Please enter source text.");
    return;
  }

  generating = true;
  generateBtn.disabled = true;
  showScreen("loading");
  updateLoadingUI("Starting analysis…", 0, 90, 10);

  const body = {
    input_type: inputType,
    language: languageSelect.value,
    text,
    detail_level: detailSelect.value,
  };

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      throw new Error(`Server error ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        if (!part.trim()) continue;
        let event = "message";
        let dataLine = "";
        for (const line of part.split("\n")) {
          if (line.startsWith("event: ")) event = line.slice(7);
          if (line.startsWith("data: ")) dataLine = line.slice(6);
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);

        if (event === "progress") {
          updateLoadingUI(payload.stage, payload.elapsed, payload.remaining, payload.percent);
        } else if (event === "complete") {
          resultsContent.innerHTML = payload.html;
          jsonPayload = payload.json;
          essentialText = payload.essential_text || "";
          optionalText = payload.optional_text || "";
          showScreen("results");
          statusBanner.textContent = `Profile generated in ${payload.elapsed}s`;
          statusBanner.className = "status-banner status-online";
        } else if (event === "error") {
          throw new Error(payload.message);
        }
      }
    }
  } catch (err) {
    showScreen("input");
    statusBanner.textContent = `Generation failed: ${err.message}`;
    statusBanner.className = "status-banner status-offline";
  } finally {
    generating = false;
    generateBtn.disabled = false;
  }
}

async function copyText(text) {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
  }
}

function downloadJson() {
  if (!jsonPayload) return;
  const blob = new Blob([JSON.stringify(jsonPayload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "skill_bridge_profile.json";
  a.click();
  URL.revokeObjectURL(url);
}

document.getElementById("new-generation-btn").addEventListener("click", resetToInput);
document.getElementById("export-json-btn").addEventListener("click", downloadJson);
document.getElementById("copy-essential-btn").addEventListener("click", () => copyText(essentialText));
document.getElementById("copy-optional-btn").addEventListener("click", () => copyText(optionalText));

resultsContent.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-copy]");
  if (!btn) return;
  const kind = btn.dataset.copy;
  if (kind === "essential") copyText(essentialText);
  if (kind === "optional") copyText(optionalText);
});

generateBtn.addEventListener("click", generateProfile);
sourceText.addEventListener("input", updateCharCount);

initPresets();
updateCharCount();
loadStatus();
