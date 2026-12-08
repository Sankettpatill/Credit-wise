const $ = (s) => document.querySelector(s);
const rupees = (n) => "₹" + n.toLocaleString("en-IN");

document.querySelectorAll(".reveal").forEach((el, i) => setTimeout(() => el.classList.add("show"), 120 * i));

function countTo(el, end, suffix = "", decimals = 0) {
  const start = parseFloat(el.textContent) || 0, t0 = performance.now();
  cancelAnimationFrame(el.raf);
  const step = (t) => {
    const k = Math.max(0, Math.min((t - t0) / 700, 1));
    el.textContent = (start + (end - start) * (1 - (1 - k) ** 3)).toFixed(decimals) + suffix;
    if (k < 1) el.raf = requestAnimationFrame(step);
  };
  el.raf = requestAnimationFrame(step);
}

async function send(url, form) {
  const error = form.querySelector(".error");
  error.textContent = "";
  try {
    const res = await fetch(url, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(form))),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    return data;
  } catch (e) {
    error.textContent = e.message;
    return null;
  }
}

const loan = $("#loanForm");
if (loan) loan.addEventListener("submit", async (e) => {
  e.preventDefault();
  const d = await send("/api/predict", loan);
  if (!d) return;
  const gauge = $("#gauge");
  gauge.style.setProperty("--c", { Low: "var(--b)", Medium: "var(--warn)", High: "var(--bad)" }[d.band]);
  const t0 = performance.now();
  (function sweep(t) {
    const k = Math.max(0, Math.min((t - t0) / 700, 1));
    gauge.style.setProperty("--p", d.probability * k);
    if (k < 1) requestAnimationFrame(sweep);
  })(t0);
  countTo($("#prob"), d.probability, "%", 1);
  $("#decision").textContent = `${d.band} risk · ${d.decision}`;
  $("#emi").textContent = rupees(d.emi);
  $("#foir").textContent = d.foir + "%";
  $("#interest").textContent = rupees(d.total_interest);
  $("#factors").innerHTML = d.factors.map((f) =>
    `<li><span>${f.name}</span><span class="${f.impact > 0 ? "bad" : "good"}">${f.impact > 0 ? "▲ +" : "▼ "}${f.impact} pts</span></li>`).join("");
  $("#segment").textContent = `You resemble the "${d.segment.name}" (${d.segment.default_rate.toFixed(1)}% of them defaulted in training data).`;
  $("#suggestions").innerHTML = d.suggestions.length
    ? d.suggestions.map((s) => `<li><span>${s.text}</span><span class="good">risk → ${s.new_risk}%</span></li>`).join("")
    : "<li>No simple change tested here lowers the risk much.</li>";
  $("#allModels").innerHTML = d.all_models.map((m) =>
    `<div class="bar"><span>${m.name}${m.best ? " ★" : ""}</span><span>${m.probability}%</span><i style="--w:${m.probability}%"></i></div>`).join("");
  saveHistory({ when: new Date().toLocaleString("en-IN"), loan: Number(new FormData(loan).get("loan_amount")), risk: d.probability, band: d.band });
});

function readHistory() {
  try { return JSON.parse(localStorage.getItem("history")) || []; } catch { return []; }
}
function showHistory(items = readHistory()) {
  const list = $("#history");
  if (!list) return;
  list.replaceChildren(...(items.length ? items : [null]).map((h) => {
    const li = document.createElement("li");
    li.textContent = h ? `${h.when} · ${rupees(h.loan)} · ${h.risk}% (${h.band})` : "No checks yet.";
    return li;
  }));
}
function saveHistory(item) {
  const items = [item, ...readHistory()].slice(0, 5);
  try { localStorage.setItem("history", JSON.stringify(items)); } catch {}
  showHistory(items);
}
showHistory();
$("#clearHistory")?.addEventListener("click", () => {
  try { localStorage.removeItem("history"); } catch {}
  showHistory([]);
});

const scoreForm = $("#scoreForm");
if (scoreForm) {
  let latest = 0, timer;
  const update = async () => {
    const id = ++latest;
    const d = await send("/api/score", scoreForm);
    if (!d || id !== latest) return;
    countTo($("#score"), d.score);
    $("#rating").textContent = d.rating;
    const arc = $("#arc");
    arc.style.strokeDashoffset = 100 - (d.score - 300) / 6;
    arc.style.stroke = d.score >= 750 ? "var(--b)" : d.score >= 650 ? "var(--warn)" : "var(--bad)";
    $("#parts").innerHTML = d.parts.map((p) =>
      `<div class="bar"><span>${p.name} (${p.weight}% weight)</span><span>${p.value}/100</span><i style="--w:${p.value}%"></i></div>`).join("");
    $("#tips").innerHTML = d.tips.length
      ? d.tips.map((t) => `<li><span>${t.text}</span><span class="good">+${t.gain} pts</span></li>`).join("")
      : "<li>Great habits. Keep it up!</li>";
  };
  scoreForm.addEventListener("input", (e) => {
    e.target.parentElement.querySelector("output").textContent = e.target.value;
    clearTimeout(timer);
    timer = setTimeout(update, 150);
  });
  scoreForm.addEventListener("submit", (e) => e.preventDefault());
  update();
}

// theme switch
try { if (localStorage.getItem("theme") === "light") document.body.classList.add("light"); } catch {}
$("#theme").addEventListener("click", () => {
  const light = document.body.classList.toggle("light");
  try { localStorage.setItem("theme", light ? "light" : "dark"); } catch {}
});

// EMI planner
const emiForm = $("#emiForm");
if (emiForm) {
  const draw = () => {
    const [amount, rate, years] = ["amount", "rate", "years"].map((n) => {
      const input = emiForm.elements[n];
      input.parentElement.querySelector("output").textContent = n === "amount" ? rupees(+input.value) : input.value;
      return +input.value;
    });
    const r = rate / 1200, months = years * 12;
    const monthly = r ? (amount * r * (1 + r) ** months) / ((1 + r) ** months - 1) : amount / months;
    let balance = amount, rows = "";
    for (let y = 1; y <= years; y++) {
      let interest = 0, principal = 0;
      for (let m = 0; m < 12; m++) {
        const i = balance * r, p = Math.min(monthly - i, balance);
        interest += i; principal += p; balance -= p;
      }
      const share = (principal / (principal + interest)) * 100;
      rows += `<div class="bar"><span>Year ${y}: principal ${rupees(Math.round(principal))} · interest ${rupees(Math.round(interest))}</span><span>left ${rupees(Math.max(0, Math.round(balance)))}</span><i style="--w:${share}%"></i></div>`;
    }
    $("#monthly").textContent = rupees(Math.round(monthly));
    $("#interestTotal").textContent = rupees(Math.round(monthly * months - amount));
    $("#payTotal").textContent = rupees(Math.round(monthly * months));
    $("#schedule").innerHTML = rows;
  };
  emiForm.addEventListener("input", draw);
  emiForm.addEventListener("submit", (e) => e.preventDefault());
  draw();
}

// bulk check
const batchForm = $("#batchForm");
if (batchForm) {
  let rows = [];
  batchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const error = batchForm.querySelector(".error");
    error.textContent = "Scoring…";
    try {
      const res = await fetch("/api/batch", { method: "POST", body: new FormData(batchForm) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error);
      rows = data.rows;
    } catch (err) {
      error.textContent = err.message;
      return;
    }
    error.textContent = "";
    const count = (b) => rows.filter((r) => r.band === b).length;
    $("#summary").textContent = `${rows.length} applicants · Low ${count("Low")} · Medium ${count("Medium")} · High ${count("High")}`;
    $("#batchRows").innerHTML = rows.slice(0, 200).map((r) =>
      `<tr><td>${r.row}</td><td>${r.probability}%</td><td>${r.foir}%</td><td class="${r.band === "High" ? "bad" : "good"}">${r.band}</td><td>${r.decision}</td></tr>`).join("");
    $("#batchResult").hidden = false;
  });
  $("#download").addEventListener("click", () => {
    const csv = ["row,risk_percent,emi_to_income_percent,band,decision",
      ...rows.map((r) => [r.row, r.probability, r.foir, r.band, r.decision].join(","))].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "results.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  });
}

// threshold simulator
const slider = $("#threshold");
if (slider) {
  const table = JSON.parse($("#thresholdData").textContent);
  const show = () => {
    const r = table[slider.value];
    $("#tValue").textContent = Math.round(r.t * 100) + "%";
    for (const k of ["tp", "fp", "fn", "tn"]) $("#" + k).textContent = r[k];
    $("#tSummary").textContent = `Catches ${((r.tp / (r.tp + r.fn)) * 100).toFixed(1)}% of defaulters · wrongly flags ${((r.fp / (r.fp + r.tn)) * 100).toFixed(1)}% of good applicants · cost ${r.cost}`;
  };
  slider.addEventListener("input", show);
  show();
}
