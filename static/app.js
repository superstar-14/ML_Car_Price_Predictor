const NUM_FIELDS = [
  { name: "Power_bhp", unit: "bhp" },
  { name: "Torque_Nm", unit: "Nm" },
  { name: "Displacement", unit: "cc" },
  { name: "Kerb_Weight", unit: "kg" },
  { name: "Boot_Space", unit: "litres" },
  { name: "ARAI_Certified_Mileage", unit: "km/l" },
];

const state = {
  allModels: [],
  makeModels: {},
  availableModels: [],
  activeIndex: -1,
  unit: "₹ (INR)",
};

const form = document.getElementById("predict-form");
const makeSelect = document.getElementById("Make");
const fuelSelect = document.getElementById("Fuel_Type");
const modelInput = document.getElementById("Model");
const modelListbox = document.getElementById("model-listbox");
const modelHint = document.getElementById("model-hint");
const clearModelBtn = document.getElementById("clear-model-btn");
const predictBtn = document.getElementById("predict-btn");
const resetBtn = document.getElementById("reset-btn");
const startupBanner = document.getElementById("startup-banner");

const resultPlaceholder = document.getElementById("result-placeholder");
const resultLoading = document.getElementById("result-loading");
const resultError = document.getElementById("result-error");
const resultSuccess = document.getElementById("result-success");
const predictedPriceEl = document.getElementById("predicted-price");
const predictedUnitEl = document.getElementById("predicted-unit");
const usedSummaryEl = document.getElementById("used-summary");

function toTitleCase(str) {
  return String(str)
    .split(" ")
    .map((word) =>
      word
        .split("-")
        .map((part) => (part ? part.charAt(0).toUpperCase() + part.slice(1) : ""))
        .join("-")
    )
    .join(" ");
}

function formatINR(value) {
  const rounded = Math.round(Number(value));
  return "₹" + new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(rounded);
}

function formatNumber(val) {
  return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 }).format(val);
}

function setResultView(mode, payload = null) {
  resultPlaceholder.classList.add("hidden");
  resultLoading.classList.add("hidden");
  resultError.classList.add("hidden");
  resultSuccess.classList.add("hidden");

  if (mode === "placeholder") {
    resultPlaceholder.classList.remove("hidden");
  } else if (mode === "loading") {
    resultLoading.classList.remove("hidden");
  } else if (mode === "error") {
    resultError.textContent = payload;
    resultError.classList.remove("hidden");
  } else if (mode === "success") {
    predictedPriceEl.textContent = formatINR(payload.price);
    predictedUnitEl.textContent = payload.unit || state.unit;
    usedSummaryEl.textContent = `Based on ${payload.filledCount} provided field${payload.filledCount === 1 ? "" : "s"}.`;
    resultSuccess.classList.remove("hidden");
  }
}

function populateSelect(selectEl, values) {
  values.forEach((val) => {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = toTitleCase(val);
    selectEl.appendChild(opt);
  });
}

function updateAvailableModels() {
  const selectedMake = makeSelect.value.trim().toLowerCase();
  if (selectedMake && state.makeModels[selectedMake]) {
    state.availableModels = state.makeModels[selectedMake];
    modelHint.textContent = `Showing ${state.availableModels.length} model(s) for ${toTitleCase(selectedMake)}`;
  } else {
    state.availableModels = state.allModels;
    modelHint.textContent = `Showing all ${state.allModels.length} models`;
  }

  // Clear typed Model if a Make is selected and the current Model does not belong to it
  const currentModel = modelInput.value.trim().toLowerCase();
  if (selectedMake && currentModel && !state.availableModels.includes(currentModel)) {
    modelInput.value = "";
    toggleClearModelBtn();
  }
}

function toggleClearModelBtn() {
  if (modelInput.value.trim().length > 0) {
    clearModelBtn.classList.remove("hidden");
  } else {
    clearModelBtn.classList.add("hidden");
  }
}

function renderModelSuggestions(query) {
  const q = query.trim().toLowerCase();
  const matches = q
    ? state.availableModels.filter((m) => m.includes(q))
    : state.availableModels;

  modelListbox.innerHTML = "";
  state.activeIndex = -1;

  if (matches.length === 0) {
    const li = document.createElement("li");
    li.className = "empty-item";
    li.textContent = "No matching models";
    modelListbox.appendChild(li);
  } else {
    matches.slice(0, 80).forEach((m, idx) => {
      const li = document.createElement("li");
      li.setAttribute("role", "option");
      li.dataset.value = m;
      li.textContent = toTitleCase(m);
      li.addEventListener("mousedown", (e) => {
        e.preventDefault();
        selectModel(m);
      });
      if (idx === state.activeIndex) {
        li.classList.add("active");
      }
      modelListbox.appendChild(li);
    });
  }

  modelListbox.classList.remove("hidden");
  modelInput.setAttribute("aria-expanded", "true");
}

function closeModelSuggestions() {
  modelListbox.classList.add("hidden");
  modelInput.setAttribute("aria-expanded", "false");
  state.activeIndex = -1;
}

function selectModel(value) {
  modelInput.value = toTitleCase(value);
  toggleClearModelBtn();
  closeModelSuggestions();
}

async function initOptions() {
  try {
    const res = await fetch("/options");
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Unable to load model options.");
    }

    state.unit = data.unit || "₹ (INR)";
    state.makeModels = data.make_models || {};
    state.allModels = (data.cat_options && data.cat_options.Model) || [];

    const makes = (data.cat_options && data.cat_options.Make) || [];
    const fuels = (data.cat_options && data.cat_options.Fuel_Type) || [];
    populateSelect(makeSelect, makes);
    populateSelect(fuelSelect, fuels);
    updateAvailableModels();

    const numFeatures = data.num_features || {};
    NUM_FIELDS.forEach(({ name, unit }) => {
      const hintEl = document.getElementById(`hint-${name}`);
      const bounds = numFeatures[name];
      if (hintEl && Array.isArray(bounds) && bounds.length === 2) {
        hintEl.textContent = `Range: ${formatNumber(bounds[0])} – ${formatNumber(bounds[1])} ${unit}`;
      }
    });

    // Populate "About the Model"
    const metrics = data.metrics || {};
    const numCount = Object.keys(numFeatures).length;
    const catCount = Object.keys(data.cat_options || {}).length;
    document.getElementById("meta-model-type").textContent =
      data.model_type || "Gradient Boosting";
    document.getElementById("meta-dataset-size").textContent =
      data.n_rows ? `${formatNumber(data.n_rows)} cars` : "—";
    document.getElementById("meta-features").textContent =
      `${numCount} numeric, ${catCount} categorical`;
    document.getElementById("meta-r2").textContent =
      typeof metrics.r2 === "number" ? metrics.r2.toFixed(3) : "—";
    document.getElementById("meta-mae").textContent =
      typeof metrics.mae === "number" ? `${formatINR(metrics.mae)}` : "—";
  } catch (err) {
    startupBanner.textContent = err.message || "Failed to initialize app options.";
    startupBanner.classList.remove("hidden");
  }
}

makeSelect.addEventListener("change", () => {
  updateAvailableModels();
  if (!modelListbox.classList.contains("hidden")) {
    renderModelSuggestions(modelInput.value);
  }
});

modelInput.addEventListener("focus", () => {
  renderModelSuggestions(modelInput.value);
});

modelInput.addEventListener("input", () => {
  toggleClearModelBtn();
  renderModelSuggestions(modelInput.value);
});

modelInput.addEventListener("keydown", (e) => {
  const items = Array.from(modelListbox.querySelectorAll("li[role='option']"));
  if (e.key === "Escape") {
    closeModelSuggestions();
    return;
  }
  if (!items.length) return;

  if (e.key === "ArrowDown") {
    e.preventDefault();
    state.activeIndex = (state.activeIndex + 1) % items.length;
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    state.activeIndex = (state.activeIndex - 1 + items.length) % items.length;
  } else if (e.key === "Enter" && state.activeIndex >= 0 && !modelListbox.classList.contains("hidden")) {
    e.preventDefault();
    selectModel(items[state.activeIndex].dataset.value);
    return;
  } else {
    return;
  }

  items.forEach((el, idx) => el.classList.toggle("active", idx === state.activeIndex));
  items[state.activeIndex].scrollIntoView({ block: "nearest" });
});

modelInput.addEventListener("blur", () => {
  setTimeout(closeModelSuggestions, 120);
});

clearModelBtn.addEventListener("click", () => {
  modelInput.value = "";
  toggleClearModelBtn();
  modelInput.focus();
  renderModelSuggestions("");
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const payload = {};
  let filledCount = 0;

  ["Make", "Model", "Fuel_Type"].forEach((name) => {
    const raw = document.getElementById(name).value.trim().toLowerCase();
    payload[name] = raw === "" ? null : raw;
    if (payload[name] !== null) filledCount += 1;
  });

  NUM_FIELDS.forEach(({ name }) => {
    const raw = document.getElementById(name).value.trim();
    payload[name] = raw === "" ? null : Number(raw);
    if (payload[name] !== null) filledCount += 1;
  });

  predictBtn.disabled = true;
  setResultView("loading");

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Prediction failed.");
    }
    setResultView("success", {
      price: data.price,
      unit: data.unit,
      filledCount,
    });
  } catch (err) {
    setResultView("error", err.message || "Unable to reach prediction service.");
  } finally {
    predictBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", () => {
  form.reset();
  toggleClearModelBtn();
  updateAvailableModels();
  closeModelSuggestions();
  setResultView("placeholder");
});

initOptions();
