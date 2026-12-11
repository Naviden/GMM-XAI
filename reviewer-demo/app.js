const COLORS = {
  navy: "#18324b",
  blue: "#2f75b5",
  orange: "#d97706",
  green: "#148a79",
  ink: "#1d2b38",
  muted: "#667789",
  rule: "#dbe3e9"
};

const FEATURES = ["Age", "Income", "Debt ratio", "Savings"];
const WEIGHTS = [0.12, 0.28, 0.28, 0.22, 0.10];
const PROFILES = {
  A: {
    values: [0.36, 0.68, 0.22, 0.62],
    components: [[0.24, 0.60, 0.17, 0.52], [0.48, 0.78, 0.28, 0.73]],
    housing: { Rent: 0.16, Mortgage: 0.61, Own: 0.23 }
  },
  B: {
    values: [0.59, 0.34, 0.65, 0.27],
    components: [[0.49, 0.43, 0.55, 0.36], [0.69, 0.26, 0.74, 0.18]],
    housing: { Rent: 0.57, Mortgage: 0.29, Own: 0.14 }
  }
};
const PRESETS = {
  approved: { age: 38, income: 72, debt: 26, savings: 64, housing: "Mortgage" },
  review: { age: 58, income: 38, debt: 64, savings: 18, housing: "Rent" },
  borderline: { age: 45, income: 62, debt: 36, savings: 49, housing: "Mortgage" }
};

let state = { mode: "local", language: "plain" };

function clamp(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, value));
}

function normalized(raw) {
  return {
    values: [
      (raw.age - 20) / 50,
      (raw.income - 20) / 100,
      raw.debt / 90,
      raw.savings / 120
    ].map(function (value) { return clamp(value, 0, 1); }),
    housing: raw.housing
  };
}

function denormalized(query) {
  return {
    age: Math.round(20 + query.values[0] * 50),
    income: Math.round(20 + query.values[1] * 100),
    debt: Math.round(query.values[2] * 90),
    savings: Math.round(query.values[3] * 120),
    housing: query.housing
  };
}

function blackBox(query) {
  const housingEffect = { Rent: -0.08, Mortgage: 0.03, Own: 0.08 }[query.housing];
  const score = 0.34 * query.values[1] + 0.30 * query.values[3] - 0.32 * query.values[2] + housingEffect - 0.17;
  return { fact: score >= 0 ? "A" : "B", foil: score >= 0 ? "B" : "A", score: score };
}

function profileDelta(query, className) {
  const profile = PROFILES[className];
  const numeric = query.values.map(function (value, index) { return Math.abs(value - profile.values[index]); });
  return numeric.concat(1 - profile.housing[query.housing]);
}

function similarity(query, className) {
  const delta = profileDelta(query, className);
  const distance = Math.sqrt(delta.reduce(function (sum, value, index) {
    return sum + WEIGHTS[index] * value * value;
  }, 0));
  return Math.round(100 * (1 - Math.min(distance, 1)));
}

function contrastiveEvidence(query, fact, foil) {
  const factDelta = profileDelta(query, fact);
  const foilDelta = profileDelta(query, foil);
  return factDelta.map(function (value, index) {
    return WEIGHTS[index] * (foilDelta[index] * foilDelta[index] - value * value);
  });
}

function rowDistance(one, two) {
  let total = 0;
  one.values.forEach(function (value, index) {
    const difference = value - two.values[index];
    total += WEIGHTS[index] * difference * difference;
  });
  total += WEIGHTS[4] * (one.housing === two.housing ? 0 : 1);
  return Math.sqrt(total);
}

function counterfactualSearch(query, target) {
  const targetProfile = PROFILES[target].values;
  const fractions = [0, 0.25, 0.5, 0.75, 1];
  const options = query.values.map(function (value, index) {
    return fractions.map(function (fraction) {
      return clamp(value + fraction * (targetProfile[index] - value), 0, 1);
    });
  });
  let best = null;
  options[0].forEach(function (age) {
    options[1].forEach(function (income) {
      options[2].forEach(function (debt) {
        options[3].forEach(function (savings) {
          [query.housing, "Rent", "Mortgage", "Own"].forEach(function (housing) {
            const candidate = { values: [age, income, debt, savings], housing: housing };
            const prediction = blackBox(candidate);
            if (prediction.fact !== target) return;
            const distance = rowDistance(query, candidate);
            if (!best || distance < best.distance) {
              best = { query: candidate, distance: distance, score: prediction.score };
            }
          });
        });
      });
    });
  });
  return best;
}

function readRaw() {
  return {
    age: Number(document.getElementById("age").value),
    income: Number(document.getElementById("income").value),
    debt: Number(document.getElementById("debt").value),
    savings: Number(document.getElementById("savings").value),
    housing: document.getElementById("housing").value
  };
}

function updateInputLabels() {
  const raw = readRaw();
  document.getElementById("age-output").textContent = raw.age + " years";
  document.getElementById("income-output").textContent = "€" + raw.income + "k";
  document.getElementById("debt-output").textContent = raw.debt + "%";
  document.getElementById("savings-output").textContent = "€" + raw.savings + "k";
}

function applyPreset(name) {
  const preset = PRESETS[name];
  ["age", "income", "debt", "savings"].forEach(function (key) {
    document.getElementById(key).value = preset[key];
  });
  document.getElementById("housing").value = preset.housing;
  updateInputLabels();
}

function linePath(values, left, width, top, height) {
  const gap = width / (values.length - 1);
  return values.map(function (value, index) {
    return (index ? "L" : "M") + (left + index * gap) + "," + (top + (1 - value) * height);
  }).join(" ");
}

function profilePlot(query, includeQuery) {
  const left = 72;
  const width = 546;
  const top = 65;
  const height = 238;
  const gap = width / (FEATURES.length - 1);
  let axes = "";
  FEATURES.forEach(function (feature, index) {
    const x = left + index * gap;
    axes += '<line x1="' + x + '" y1="' + top + '" x2="' + x + '" y2="' + (top + height) + '" stroke="' + COLORS.rule + '"/>';
    axes += '<text x="' + x + '" y="42" text-anchor="middle" fill="' + COLORS.muted + '" font-size="13" font-weight="700">' + feature + '</text>';
    axes += '<text x="' + x + '" y="322" text-anchor="middle" fill="' + COLORS.muted + '" font-size="10">low</text>';
  });
  let lines = "";
  ["A", "B"].forEach(function (className) {
    const color = className === "A" ? COLORS.blue : COLORS.orange;
    PROFILES[className].components.forEach(function (component) {
      lines += '<path d="' + linePath(component, left, width, top, height) + '" fill="none" stroke="' + color + '" stroke-opacity=".22" stroke-width="3"/>';
    });
    lines += '<path d="' + linePath(PROFILES[className].values, left, width, top, height) + '" fill="none" stroke="' + color + '" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>';
  });
  if (includeQuery) {
    lines += '<path d="' + linePath(query.values, left, width, top, height) + '" fill="none" stroke="' + COLORS.green + '" stroke-width="4" stroke-dasharray="8 7" stroke-linecap="round"/>';
  }
  let legend = '<circle cx="74" cy="352" r="5" fill="' + COLORS.blue + '"/><text x="86" y="356" fill="' + COLORS.ink + '" font-size="12">Class A profile</text>';
  legend += '<circle cx="218" cy="352" r="5" fill="' + COLORS.orange + '"/><text x="230" y="356" fill="' + COLORS.ink + '" font-size="12">Class B profile</text>';
  if (includeQuery) legend += '<circle cx="362" cy="352" r="5" fill="' + COLORS.green + '"/><text x="374" y="356" fill="' + COLORS.ink + '" font-size="12">Current query</text>';
  return '<svg viewBox="0 0 690 380" role="img" aria-label="Class profiles and current query"><g font-family="Arial, sans-serif">' + axes + lines + legend + '</g></svg>';
}

function evidencePlot(evidence, fact, foil) {
  const labels = FEATURES.concat("Housing");
  const max = Math.max.apply(null, evidence.map(Math.abs).concat(0.01));
  const factColor = fact === "A" ? COLORS.blue : COLORS.orange;
  const foilColor = foil === "A" ? COLORS.blue : COLORS.orange;
  let bars = "";
  evidence.forEach(function (value, index) {
    const length = Math.abs(value) / max * 215;
    const x = value >= 0 ? 345 : 345 - length;
    const y = 62 + index * 54;
    const color = value >= 0 ? factColor : foilColor;
    bars += '<text x="22" y="' + (y + 17) + '" fill="' + COLORS.ink + '" font-size="13">' + labels[index] + '</text>';
    bars += '<rect x="' + x + '" y="' + y + '" width="' + length + '" height="24" rx="5" fill="' + color + '"/>';
    bars += '<text x="' + (value >= 0 ? x + length + 8 : x - 8) + '" y="' + (y + 17) + '" text-anchor="' + (value >= 0 ? "start" : "end") + '" fill="' + color + '" font-size="11" font-weight="700">' + (value >= 0 ? "+" : "") + value.toFixed(3) + '</text>';
  });
  return '<svg viewBox="0 0 690 350" role="img" aria-label="Feature evidence for fact versus foil"><g font-family="Arial, sans-serif"><line x1="345" y1="42" x2="345" y2="320" stroke="' + COLORS.navy + '"/><text x="115" y="28" fill="' + foilColor + '" font-size="12" font-weight="700">supports foil ' + foil + '</text><text x="458" y="28" fill="' + factColor + '" font-size="12" font-weight="700">supports fact ' + fact + '</text>' + bars + '</g></svg>';
}

function formatValue(key, value) {
  if (key === "age") return value + " years";
  if (key === "income" || key === "savings") return "€" + value + "k";
  if (key === "debt") return value + "%";
  return value;
}

function counterfactualTable(original, candidate) {
  const keys = ["age", "income", "debt", "savings", "housing"];
  const labels = ["Age", "Annual income", "Debt ratio", "Savings", "Housing"];
  let rows = "";
  keys.forEach(function (key, index) {
    const changed = original[key] !== candidate[key];
    rows += '<tr><th scope="row">' + labels[index] + '</th><td>' + formatValue(key, original[key]) + '</td><td class="' + (changed ? "changed" : "") + '">' + formatValue(key, candidate[key]) + '</td></tr>';
  });
  return '<table class="cf-table"><thead><tr><th>Feature</th><th>Query</th><th>Counterfactual</th></tr></thead><tbody>' + rows + '</tbody></table>';
}

function topEvidence(evidence, sign) {
  const labels = FEATURES.concat("housing");
  return evidence.map(function (value, index) { return { label: labels[index], value: value }; })
    .filter(function (item) { return sign > 0 ? item.value > 0 : item.value < 0; })
    .sort(function (one, two) { return Math.abs(two.value) - Math.abs(one.value); })
    .map(function (item) { return item.label; });
}

function changedFeatures(original, candidate) {
  const labels = { age: "age", income: "income", debt: "debt ratio", savings: "savings", housing: "housing" };
  return Object.keys(labels).filter(function (key) { return original[key] !== candidate[key]; }).map(function (key) { return labels[key]; });
}

function detail(label, value) {
  return '<div class="detail"><span>' + label + '</span><strong>' + value + '</strong></div>';
}

function render() {
  const raw = readRaw();
  const query = normalized(raw);
  const prediction = blackBox(query);
  const fact = prediction.fact;
  const foil = prediction.foil;
  const factSimilarity = similarity(query, fact);
  const foilSimilarity = similarity(query, foil);
  const evidence = contrastiveEvidence(query, fact, foil);
  const output = document.querySelector(".output-panel");
  output.setAttribute("aria-busy", "true");

  document.getElementById("prediction-chip").textContent = "Predicted " + fact;
  document.getElementById("prediction-chip").classList.toggle("class-b", fact === "B");
  document.getElementById("similarities").innerHTML = '<span class="similarity ' + fact.toLowerCase() + '">' + factSimilarity + '% · ' + fact + '</span><span class="similarity ' + foil.toLowerCase() + '">' + foilSimilarity + '% · ' + foil + '</span>';

  let title = "";
  let question = "";
  let visual = "";
  let explanation = "";
  let details = "";

  if (state.mode === "global") {
    title = "Global class patterns";
    question = "Which patterns does the model associate with each class?";
    visual = profilePlot(query, false);
    explanation = state.language === "plain"
      ? "The model sees class A as a pattern of higher income and savings with lower debt. Class B is characterized by lower income and savings with higher debt. The lighter lines show alternative patterns inside each class."
      : "The black box induces two class-conditional partitions. Their fitted profiles differ primarily along income, debt ratio, and savings; thin trajectories represent mixture components and thick trajectories represent the class-level profiles.";
    details = detail("Class A housing", "Mortgage · 61%") + detail("Class B housing", "Rent · 57%") + detail("Components", "2 per class");
  }

  if (state.mode === "local") {
    title = "Local explanation";
    question = "Why did the model predict this instance as class " + fact + "?";
    visual = profilePlot(query, true);
    explanation = state.language === "plain"
      ? "This case is more similar to the pattern the model associates with class " + fact + " (" + factSimilarity + "%) than to class " + foil + " (" + foilSimilarity + "%). That is why the prediction is described as class " + fact + "."
      : "Under the shared weighted mixed-profile distance, the query has similarity " + factSimilarity + "% to the fact profile and " + foilSimilarity + "% to the foil profile. The smaller fact-profile distance provides the local plain-fact account.";
    details = detail("Fact", fact) + detail("Foil", foil) + detail("Similarity margin", (factSimilarity - foilSimilarity) + " pp");
  }

  if (state.mode === "contrastive") {
    const supporting = topEvidence(evidence, 1);
    const opposing = topEvidence(evidence, -1);
    title = "Contrastive explanation";
    question = "Why class " + fact + " rather than class " + foil + "?";
    visual = evidencePlot(evidence, fact, foil);
    explanation = state.language === "plain"
      ? "The strongest reasons this case resembles class " + fact + " rather than class " + foil + " are " + (supporting.slice(0, 2).join(" and ") || "the combined profile") + ". " + (opposing.length ? "The main feature pulling toward class " + foil + " is " + opposing[0] + "." : "No feature strongly pulls it toward the alternative class.")
      : "Each bar is the featurewise reduction in squared weighted profile distance for the fact relative to the foil. Positive terms favour class " + fact + "; negative terms favour class " + foil + ". These are profile-geometry contributions, not SHAP values or causal effects.";
    details = detail("Strongest support", supporting[0] || "combined pattern") + detail("Main opposition", opposing[0] || "none") + detail("Comparison", fact + " rather than " + foil);
  }

  if (state.mode === "counterfactual") {
    const result = counterfactualSearch(query, foil);
    const candidateRaw = denormalized(result.query);
    const changes = changedFeatures(raw, candidateRaw);
    title = "Counterfactual explanation";
    question = "What nearby case would the model predict as class " + foil + "?";
    visual = counterfactualTable(raw, candidateRaw);
    explanation = state.language === "plain"
      ? "The nearest generated case found for class " + foil + " changes " + changes.join(", ") + ". With those values, the illustrative model changes its prediction from " + fact + " to " + foil + "."
      : "Finite deterministic search returned the lowest weighted mixed-feature distance candidate attaining target class " + foil + ". This is an observational counterfactual within the search grid, not a causal or globally minimal intervention.";
    details = detail("Target attained", foil) + detail("Changed features", String(changes.length)) + detail("Weighted distance", result.distance.toFixed(3));
    document.getElementById("similarities").innerHTML = '<span class="similarity ' + fact.toLowerCase() + '">Original · ' + fact + '</span><span class="similarity ' + foil.toLowerCase() + '">Target · ' + foil + '</span>';
  }

  document.getElementById("result-title").textContent = title;
  document.getElementById("answered-question").textContent = question;
  document.getElementById("visualization").innerHTML = visual;
  document.getElementById("explanation-text").textContent = explanation;
  document.getElementById("detail-list").innerHTML = details;
  document.getElementById("dirty-note").hidden = true;
  output.setAttribute("aria-busy", "false");
}

function markDirty() {
  updateInputLabels();
  document.getElementById("dirty-note").hidden = false;
}

document.getElementById("preset").addEventListener("change", function (event) {
  applyPreset(event.target.value);
  markDirty();
});
["age", "income", "debt", "savings", "housing"].forEach(function (id) {
  document.getElementById(id).addEventListener("input", markDirty);
});
document.getElementById("mode-controls").addEventListener("click", function (event) {
  const button = event.target.closest("[data-mode]");
  if (!button) return;
  state.mode = button.dataset.mode;
  document.querySelectorAll("[data-mode]").forEach(function (item) {
    item.setAttribute("aria-pressed", String(item === button));
  });
  document.getElementById("dirty-note").hidden = false;
});
document.getElementById("language-controls").addEventListener("click", function (event) {
  const button = event.target.closest("[data-language]");
  if (!button) return;
  state.language = button.dataset.language;
  document.querySelectorAll("[data-language]").forEach(function (item) {
    item.setAttribute("aria-pressed", String(item === button));
  });
  document.getElementById("dirty-note").hidden = false;
});
document.getElementById("generate").addEventListener("click", render);

updateInputLabels();
render();
