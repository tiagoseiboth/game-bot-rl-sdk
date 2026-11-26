"use strict";

const state = {
  logs: [],
  activeLogId: null,
  records: [],
  filtered: [],
  selectedIndex: 0,
};

const els = {
  btnSelectLog: document.getElementById("btn-select-log"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  modalBackdrop: document.getElementById("modal-backdrop"),
  logModal: document.getElementById("log-modal"),
  logCards: document.getElementById("log-cards"),
  localFileInput: document.getElementById("local-file-input"),
  activeBadge: document.getElementById("active-log-badge"),
  kpiTotal: document.getElementById("kpi-total"),
  kpiEntropy: document.getElementById("kpi-entropy"),
  kpiLatency: document.getElementById("kpi-latency"),
  kpiBackend: document.getElementById("kpi-backend"),
  kpiFallbacks: document.getElementById("kpi-fallbacks"),
  filterAgent: document.getElementById("filter-agent"),
  filterReason: document.getElementById("filter-reason"),
  filterSearch: document.getElementById("filter-search"),
  btnMaxEntropy: document.getElementById("btn-max-entropy"),
  btnFirstFallback: document.getElementById("btn-first-fallback"),
  btnPrev: document.getElementById("btn-prev"),
  btnNext: document.getElementById("btn-next"),
  timelineChart: document.getElementById("timeline-chart"),
  decisionList: document.getElementById("decision-list"),
  emptyState: document.getElementById("empty-state"),
  treeView: document.getElementById("tree-view"),
};

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatReason(reason) {
  if (typeof reason === "object" && reason !== null && reason.Fallback) {
    return `Fallback:${reason.Fallback}`;
  }
  return String(reason || "Unknown");
}

function explainReason(reasonStr) {
  switch (reasonStr) {
    case "GreedyMaxProb":
      return "Escolha gulosa (argmax): selecionou a ação válida com maior probabilidade na distribuição da política.";
    case "SampledByProbability":
      return "Amostragem estocástica controlada: sorteou uma ação válida proporcionalmente às probabilidades pós-máscara.";
    case "ReusedBetweenDecisionTicks":
      return "Cache entre ticks de decisão: reutilizou a última ação válida para economizar inferência em 60 FPS.";
    default:
      if (reasonStr.startsWith("Fallback:")) {
        return `Fallback seguro acionado (${reasonStr.split(":")[1]}): retornou ação segura padrão para proteger o jogo.`;
      }
      return reasonStr;
  }
}

function primaryBranch(rec) {
  const branches = rec.discrete_branches || [];
  return branches.length > 0 ? branches[0] : null;
}

function openModal() {
  renderLogCards();
  els.logModal.classList.remove("hidden");
}

function closeModal() {
  els.logModal.classList.add("hidden");
}

async function fetchAvailableLogs() {
  const res = await fetch("/api/logs");
  const data = await res.json();
  state.logs = data.logs || [];
  renderLogCards();
  if (!state.activeLogId && state.logs.length > 0) {
    await loadServerLog(state.logs[0].id);
  }
}

function renderLogCards() {
  if (state.logs.length === 0) {
    els.logCards.innerHTML = `<p class="subtitle">Nenhum arquivo <code>.jsonl</code> encontrado em <code>artifacts/</code>. Rode um jogo ou carregue um arquivo local abaixo.</p>`;
    return;
  }
  els.logCards.innerHTML = state.logs
    .map((log) => {
      const active = log.id === state.activeLogId ? "active" : "";
      const kb = (log.size_bytes / 1024).toFixed(1);
      return `
        <button class="log-card ${active}" type="button" data-log-id="${escapeHtml(log.id)}">
          <div>
            <div class="log-card-title">${escapeHtml(log.title)}</div>
            <div class="log-card-sub">${escapeHtml(log.subtitle)}</div>
          </div>
          <div class="log-card-stats">
            <div>${log.decisions_count} decisões</div>
            <div>${kb} KB</div>
          </div>
        </button>
      `;
    })
    .join("");

  els.logCards.querySelectorAll(".log-card").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-log-id");
      if (id) {
        await loadServerLog(id);
        closeModal();
      }
    });
  });
}

async function loadServerLog(logId) {
  const res = await fetch(`/api/log?id=${encodeURIComponent(logId)}`);
  if (!res.ok) {
    return;
  }
  const payload = await res.json();
  applyLoadedLog(payload.meta, payload.stats, payload.records);
}

function computeClientStats(records) {
  let entSum = 0;
  let entCount = 0;
  let latSum = 0;
  let latCount = 0;
  let fallbacks = 0;
  const backends = {};
  const agents = new Set();

  for (const r of records) {
    agents.add(Number(r.agent_id ?? 0));
    if (typeof r.latency_us === "number") {
      latSum += r.latency_us;
      latCount += 1;
    }
    const b = String(r.backend_used || "Unknown");
    backends[b] = (backends[b] || 0) + 1;
    if (formatReason(r.reason).startsWith("Fallback")) {
      fallbacks += 1;
    }
    const br = primaryBranch(r);
    if (br && typeof br.entropy === "number") {
      entSum += Math.max(0, br.entropy);
      entCount += 1;
    }
  }
  return {
    total: records.length,
    avg_entropy: entCount ? entSum / entCount : 0,
    avg_latency_us: latCount ? latSum / latCount : 0,
    fallback_count: fallbacks,
    backends,
    agents: Array.from(agents).sort((a, b) => a - b),
  };
}

function applyLoadedLog(meta, stats, records) {
  state.activeLogId = meta.id;
  state.records = records || [];
  els.activeBadge.textContent = `${meta.title} (${records.length})`;

  els.kpiTotal.textContent = String(stats.total);
  els.kpiEntropy.textContent = Number(stats.avg_entropy || 0).toFixed(3);
  els.kpiLatency.textContent = `${Number(stats.avg_latency_us || 0).toFixed(1)} µs`;
  const backendKeys = Object.keys(stats.backends || {});
  els.kpiBackend.textContent = backendKeys.length ? backendKeys.join(", ") : "—";
  els.kpiFallbacks.textContent = String(stats.fallback_count || 0);
  els.kpiFallbacks.style.color = stats.fallback_count > 0 ? "var(--rose)" : "var(--emerald)";

  const agents = stats.agents || [];
  els.filterAgent.innerHTML =
    `<option value="all">Todos</option>` +
    agents.map((a) => `<option value="${a}">Agente ${a}</option>`).join("");

  els.filterReason.value = "all";
  els.filterSearch.value = "";
  applyFilters();
}

function applyFilters() {
  const agentVal = els.filterAgent.value;
  const reasonVal = els.filterReason.value;
  const query = els.filterSearch.value.trim().toLowerCase();

  state.filtered = state.records.filter((rec) => {
    if (agentVal !== "all" && String(rec.agent_id) !== agentVal) {
      return false;
    }
    const reasonStr = formatReason(rec.reason);
    if (reasonVal !== "all") {
      if (reasonVal === "Fallback" && !reasonStr.startsWith("Fallback")) {
        return false;
      }
      if (reasonVal !== "Fallback" && reasonStr !== reasonVal) {
        return false;
      }
    }
    if (query) {
      const br = primaryBranch(rec);
      const label = br && br.chosen_label ? br.chosen_label : "";
      const ctxStr = rec.context ? JSON.stringify(rec.context) : "";
      const hay = `${label} ${reasonStr} ${ctxStr}`.toLowerCase();
      if (!hay.includes(query)) {
        return false;
      }
    }
    return true;
  });

  state.selectedIndex = 0;
  renderTimelineChart();
  renderDecisionList();
  renderDecisionTree();
}

function renderTimelineChart() {
  const recs = state.filtered;
  if (!recs.length) {
    els.timelineChart.innerHTML = "";
    return;
  }
  const w = 300;
  const h = 72;
  const maxShow = Math.min(recs.length, 150);
  const step = recs.length / maxShow;
  const entPts = [];
  const probPts = [];

  for (let i = 0; i < maxShow; i++) {
    const idx = Math.floor(i * step);
    const br = primaryBranch(recs[idx]);
    const ent = br ? Math.min(2.2, Math.max(0, Number(br.entropy || 0))) : 0;
    const prob = br ? Math.min(1, Math.max(0, Number(br.chosen_prob || 0))) : 0;
    const x = maxShow === 1 ? w / 2 : (i / (maxShow - 1)) * w;
    const yEnt = h - 6 - (ent / 2.2) * (h - 12);
    const yProb = h - 6 - prob * (h - 12);
    entPts.push(`${x.toFixed(1)},${yEnt.toFixed(1)}`);
    probPts.push(`${x.toFixed(1)},${yProb.toFixed(1)}`);
  }

  const selX = recs.length === 1 ? w / 2 : (state.selectedIndex / (recs.length - 1)) * w;
  els.timelineChart.innerHTML = `
    <polyline fill="none" stroke="#10b981" stroke-width="1.6" points="${probPts.join(" ")}" />
    <polyline fill="none" stroke="#f43f5e" stroke-width="1.6" points="${entPts.join(" ")}" />
    <line x1="${selX.toFixed(1)}" y1="2" x2="${selX.toFixed(1)}" y2="${h - 2}" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="3,2" />
  `;
}

function renderDecisionList() {
  const recs = state.filtered;
  if (!recs.length) {
    els.decisionList.innerHTML = `<li class="decision-item">Nenhuma decisão encontrada para este filtro.</li>`;
    return;
  }
  const sliceLimit = Math.min(recs.length, 400);
  const items = [];
  for (let i = 0; i < sliceLimit; i++) {
    const r = recs[i];
    const br = primaryBranch(r);
    const label = br ? br.chosen_label || `Ação ${br.chosen_action}` : "Contínua";
    const pct = br ? `${(Number(br.chosen_prob || 0) * 100).toFixed(1)}%` : "—";
    const ent = br ? Number(br.entropy || 0).toFixed(2) : "—";
    const active = i === state.selectedIndex ? "active" : "";
    items.push(`
      <li class="decision-item ${active}" data-idx="${i}">
        <div>
          <div><strong>${escapeHtml(label)}</strong></div>
          <div class="meta-line">Tick ${r.tick} • Ag ${r.agent_id} • H=${ent}</div>
        </div>
        <span class="prob-pill">${pct}</span>
      </li>
    `);
  }
  els.decisionList.innerHTML = items.join("");
  els.decisionList.querySelectorAll(".decision-item").forEach((li) => {
    li.addEventListener("click", () => {
      const idx = Number(li.getAttribute("data-idx"));
      selectDecision(idx);
    });
  });
}

function selectDecision(idx) {
  if (!state.filtered.length) return;
  state.selectedIndex = Math.max(0, Math.min(state.filtered.length - 1, idx));
  renderTimelineChart();
  renderDecisionList();
  renderDecisionTree();
}

function renderCompassSvg(title, xVal, yVal) {
  const cx = 46;
  const cy = 46;
  const r = 34;
  const x = Math.max(-1, Math.min(1, Number(xVal || 0)));
  const y = Math.max(-1, Math.min(1, Number(yVal || 0)));
  const tx = cx + x * r;
  const ty = cy - y * r;
  return `
    <div class="compass-box">
      <svg class="compass-svg" viewBox="0 0 92 92">
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#273552" stroke-width="1.5" />
        <line x1="${cx}" y1="8" x2="${cx}" y2="84" stroke="#1e293b" stroke-width="1" />
        <line x1="8" y1="${cy}" x2="84" y2="${cy}" stroke="#1e293b" stroke-width="1" />
        <line x1="${cx}" y1="${cy}" x2="${tx.toFixed(1)}" y2="${ty.toFixed(1)}" stroke="#38bdf8" stroke-width="2.5" />
        <circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="4" fill="#10b981" />
      </svg>
      <div>${escapeHtml(title)}: (${x.toFixed(2)}, ${y.toFixed(2)})</div>
    </div>
  `;
}

function renderContextChips(ctx) {
  if (!ctx || typeof ctx !== "object") return "";
  const chips = [];
  if (ctx.screen) chips.push(`<span class="ctx-chip">Tela: <strong>${escapeHtml(ctx.screen)}</strong></span>`);
  if (ctx.chamber !== undefined) chips.push(`<span class="ctx-chip">Câmara: <strong>${escapeHtml(ctx.chamber)}</strong></span>`);
  if (ctx.hp !== undefined) chips.push(`<span class="ctx-chip">HP: <strong>${escapeHtml(ctx.hp)}/${escapeHtml(ctx.max_hp ?? "")}</strong></span>`);
  if (ctx.gold !== undefined) chips.push(`<span class="ctx-chip">Ouro: <strong>${escapeHtml(ctx.gold)}g</strong></span>`);
  if (ctx.weapon) chips.push(`<span class="ctx-chip">Arma: <strong>${escapeHtml(ctx.weapon)}</strong></span>`);
  if (ctx.alive_enemies !== undefined) chips.push(`<span class="ctx-chip">Inimigos vivos: <strong>${escapeHtml(ctx.alive_enemies)}</strong></span>`);
  if (Array.isArray(ctx.offers)) {
    ctx.offers.forEach((o, i) => {
      chips.push(`<span class="ctx-chip">Opção ${i}: <strong>${escapeHtml(o)}</strong></span>`);
    });
  }
  return chips.length ? `<div class="context-grid">${chips.join("")}</div>` : "";
}

function renderDecisionTree() {
  const rec = state.filtered[state.selectedIndex];
  if (!rec) {
    els.emptyState.classList.remove("hidden");
    els.treeView.classList.add("hidden");
    return;
  }
  els.emptyState.classList.add("hidden");
  els.treeView.classList.remove("hidden");

  const reasonStr = formatReason(rec.reason);
  const modeStr =
    typeof rec.policy_mode === "object" && rec.policy_mode.Stochastic
      ? `Stochastic (T=${rec.policy_mode.Stochastic.temperature})`
      : String(rec.policy_mode || "Greedy");

  const branches = rec.discrete_branches || [];
  let branchHtml = "";
  let maskSummary = "Sem cabeça discreta";

  if (branches.length > 0) {
    const br = branches[0];
    const probs = br.probs || [];
    const mask = br.action_mask || [];
    const totalChoices = probs.length || (br.top_k ? br.top_k.length : 0);
    const legalCount = mask.length ? mask.filter((m) => m !== 0).length : totalChoices;
    const blockedCount = mask.length ? mask.length - legalCount : 0;
    maskSummary = `${legalCount} ações permitidas • ${blockedCount} bloqueadas pela máscara`;

    const labelByIdx = new Map();
    for (const entry of br.top_k || []) {
      if (entry.label) labelByIdx.set(entry.action, entry.label);
    }
    if (br.chosen_label) labelByIdx.set(br.chosen_action, br.chosen_label);

    let offerOverrides = [];
    if (rec.context && Array.isArray(rec.context.offers)) {
      offerOverrides = rec.context.offers;
    }

    const nodes = [];
    if (probs.length > 0) {
      for (let i = 0; i < probs.length; i++) {
        const isMasked = mask.length > 0 && mask[i] === 0;
        const isChosen = i === br.chosen_action;
        const baseName = labelByIdx.get(i) || `Ação ${i}`;
        const displayName = i < offerOverrides.length ? `${baseName} — ${offerOverrides[i]}` : baseName;
        nodes.push({
          action: i,
          name: displayName,
          prob: Number(probs[i] || 0),
          isMasked,
          isChosen,
        });
      }
      nodes.sort((a, b) => Number(b.isChosen) - Number(a.isChosen) || Number(a.isMasked) - Number(b.isMasked) || b.prob - a.prob);
    } else {
      for (const entry of br.top_k || []) {
        nodes.push({
          action: entry.action,
          name: entry.label || `Ação ${entry.action}`,
          prob: Number(entry.prob || 0),
          isMasked: false,
          isChosen: entry.action === br.chosen_action,
        });
      }
    }

    branchHtml = `
      <div class="branches-grid">
        ${nodes
          .map((n) => {
            const cls = n.isChosen ? "chosen" : n.isMasked ? "masked" : "";
            const badge = n.isChosen
              ? `<span class="branch-badge badge-chosen">★ ESCOLHIDA • ${(n.prob * 100).toFixed(1)}%</span>`
              : n.isMasked
                ? `<span class="branch-badge badge-masked">BLOQUEADA • 0.0%</span>`
                : `<span class="branch-badge badge-legal">Candidata • ${(n.prob * 100).toFixed(1)}%</span>`;
            return `
              <div class="branch-card ${cls}">
                <div class="branch-top">
                  <span class="branch-name">[#${n.action}] ${escapeHtml(n.name)}</span>
                  ${badge}
                </div>
                <div class="bar-track"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, n.prob * 100)).toFixed(2)}%"></div></div>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  let contHtml = "";
  if (rec.continuous) {
    const c = rec.continuous;
    const act = c.sampled_action || [];
    const compasses = [];
    if (act.length >= 2) compasses.push(renderCompassSvg("Movimento", act[0], act[1]));
    if (act.length >= 4) compasses.push(renderCompassSvg("Mira / Ataque", act[2], act[3]));
    const rows = act
      .map(
        (v, idx) => `
          <tr>
            <td>dim[${idx}]</td>
            <td>${Number((c.mean || [])[idx] ?? 0).toFixed(3)}</td>
            <td>${Number((c.std || [])[idx] ?? 0).toFixed(3)}</td>
            <td><strong>${Number(v).toFixed(3)}</strong></td>
          </tr>
        `
      )
      .join("");
    contHtml = `
      <div class="tree-connector"></div>
      <div class="tree-node">
        <div class="node-title">Ramo Contínuo (Ações Analógicas • log_prob=${Number(c.log_prob || 0).toFixed(3)})</div>
        <div class="continuous-panel">
          <div class="compass-row">${compasses.join("")}</div>
          <table class="cont-table">
            <thead><tr><th>Eixo</th><th>Média (mean)</th><th>Desvio (std)</th><th>Saída Pós-Clamp</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>
    `;
  }

  const br0 = primaryBranch(rec);
  const entropy = br0 ? Math.max(0, Number(br0.entropy || 0)) : 0;
  const maxEnt = br0 && br0.probs && br0.probs.length > 1 ? Math.log(br0.probs.length) : 1.5;
  const entPct = Math.min(100, (entropy / Math.max(0.1, maxEnt)) * 100);
  const confidenceTag =
    entropy < 0.25 ? "Alta Confiança" : entropy < 0.75 ? "Confiança Moderada" : "Decisão Disputada / Exploratória";

  els.treeView.innerHTML = `
    <div class="tree-node tree-root">
      <div class="node-title">Nó Raiz — Estado &amp; Execução</div>
      <div class="root-headline">
        <strong>Tick #${escapeHtml(rec.tick)} • Agente #${escapeHtml(rec.agent_id)}</strong>
        <span>Backend: <strong>${escapeHtml(rec.backend_used)}</strong> • Latência: <strong>${escapeHtml(rec.latency_us)} µs</strong></span>
      </div>
      ${renderContextChips(rec.context)}
    </div>

    <div class="tree-connector"></div>

    <div class="tree-node tree-constraints">
      <div class="node-title">Nível 1 — Política &amp; Máscara de Ações Legais</div>
      <div>Modo: <strong>${escapeHtml(modeStr)}</strong> • ${escapeHtml(maskSummary)}</div>
    </div>

    ${branchHtml ? `<div class="tree-connector"></div>${branchHtml}` : ""}
    ${contHtml}

    <div class="tree-connector"></div>

    <div class="tree-node tree-audit">
      <div class="node-title">Nível Final — Motivo da Tomada de Decisão &amp; Entropia</div>
      <div><strong>${escapeHtml(reasonStr)}:</strong> ${escapeHtml(explainReason(reasonStr))}</div>
      <div class="entropy-meter">
        <span>Entropia: <strong>${entropy.toFixed(4)} nats</strong> (${confidenceTag})</span>
        <div class="entropy-track"><div class="entropy-fill" style="width:${entPct.toFixed(1)}%"></div></div>
      </div>
      <details class="raw-json">
        <summary>Ver JSON bruto deste DecisionRecord</summary>
        <pre>${escapeHtml(JSON.stringify(rec, null, 2))}</pre>
      </details>
    </div>
  `;
}

els.btnSelectLog.addEventListener("click", openModal);
els.btnCloseModal.addEventListener("click", closeModal);
els.modalBackdrop.addEventListener("click", closeModal);

els.filterAgent.addEventListener("change", applyFilters);
els.filterReason.addEventListener("change", applyFilters);
els.filterSearch.addEventListener("input", applyFilters);

els.btnPrev.addEventListener("click", () => selectDecision(state.selectedIndex - 1));
els.btnNext.addEventListener("click", () => selectDecision(state.selectedIndex + 1));

els.btnMaxEntropy.addEventListener("click", () => {
  if (!state.filtered.length) return;
  let bestIdx = 0;
  let bestEnt = -1;
  state.filtered.forEach((r, idx) => {
    const br = primaryBranch(r);
    const e = br ? Number(br.entropy || 0) : -1;
    if (e > bestEnt) {
      bestEnt = e;
      bestIdx = idx;
    }
  });
  selectDecision(bestIdx);
});

els.btnFirstFallback.addEventListener("click", () => {
  const idx = state.filtered.findIndex((r) => formatReason(r.reason).startsWith("Fallback"));
  if (idx >= 0) selectDecision(idx);
});

els.timelineChart.addEventListener("click", (ev) => {
  if (!state.filtered.length) return;
  const rect = els.timelineChart.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
  selectDecision(Math.round(frac * (state.filtered.length - 1)));
});

els.localFileInput.addEventListener("change", async (ev) => {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const text = await file.text();
  const records = [];
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object") records.push(parsed);
    } catch {
      // ignore malformed line
    }
  }
  const meta = { id: `local:${file.name}`, title: `Arquivo Local — ${file.name}` };
  applyLoadedLog(meta, computeClientStats(records), records);
  closeModal();
});

fetchAvailableLogs();
