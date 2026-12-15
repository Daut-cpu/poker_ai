"use strict";
const $ = (id) => document.getElementById(id);
const SUIT = { c: "♣", d: "♦", h: "♥", s: "♠" };
const ACT = { fold: "Fold", check: "Check", call: "Call", bet: "Bet", raise: "Raise", all_in: "All-in" };
const pct = (x) => (x === null || x === undefined ? "—" : (x * 100).toFixed(1) + "%");
const num = (x) => (x === null || x === undefined ? "—" : (+x).toFixed(2).replace(/\.?0+$/, ""));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, body, method) {
  const r = await fetch(path, { method: method || (body ? "POST" : "GET"), headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

// --- minimal markdown (bold, code, lists, tables, paragraphs) ---
function md(src) {
  const lines = String(src).split("\n");
  let html = "", i = 0;
  const inline = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>").replace(/(^|\s)_(.+?)_(?=\s|$)/g, "$1<i>$2</i>");
  while (i < lines.length) {
    const l = lines[i];
    if (/^\|/.test(l)) {
      const rows = [];
      while (i < lines.length && /^\|/.test(lines[i])) rows.push(lines[i++]);
      html += "<table>" + rows.filter((r) => !/^\|[-:| ]+\|$/.test(r)).map((r, k) => {
        const cells = r.replace(/^\||\|$/g, "").split("|");
        return "<tr>" + cells.map((c) => (k === 0 ? `<th>${inline(c.trim())}</th>` : `<td>${inline(c.trim())}</td>`)).join("") + "</tr>";
      }).join("") + "</table>";
      continue;
    }
    if (/^\s*[-·] /.test(l)) {
      html += "<ul>";
      while (i < lines.length && /^\s*[-·] /.test(lines[i])) html += "<li>" + inline(lines[i++].replace(/^\s*[-·] /, "")) + "</li>";
      html += "</ul>";
      continue;
    }
    if (l.trim()) html += "<p>" + inline(l) + "</p>";
    i++;
  }
  return html;
}

function cardHtml(c, status) {
  if (!c) return `<div class="card unk">?</div>`;
  const s = c[1], red = s === "h" || s === "d";
  return `<div class="card ${red ? "r" : ""} ${status === "uncertain" ? "unc" : ""}">${c[0] === "T" ? "10" : c[0]}${SUIT[s]}</div>`;
}

let lastFrameIndex = -1, lastHand = null;
function renderState(st) {
  if (!st) return;
  // ignore out-of-order updates (HTTP responses and websocket pushes may interleave)
  if (st.hand_id === lastHand && st.frame_index < lastFrameIndex) return;
  lastHand = st.hand_id; lastFrameIndex = st.frame_index;
  const hc = st.hero_cards, b = st.board;
  const heroList = hc.value ? hc.value.split(" ") : [null, null];
  $("heroCards").innerHTML = heroList.map((c) => cardHtml(c, hc.status)).join("");
  const bl = b.value ? b.value.split(" ") : [];
  $("boardCards").innerHTML = bl.length ? bl.map((c) => cardHtml(c, b.status)).join("") : '<span class="lbl">—</span>';
  const rows = [
    ["Раздача", `#${st.hand_number} · ${st.street}`],
    ["Банк / с текущими ставками", `${num(st.pot.value)} / ${num(st.pot_including_bets)}`],
    ["К коллу", num(st.to_call)],
    ["Эффективный стек", num(st.effective_stack)],
    ["Блайнды", `${num(st.blinds.sb)} / ${num(st.blinds.bb)}`],
    ["Достоверность", `карты: ${hc.status} (${pct(hc.confidence)}) · борд: ${b.status} · банк: ${st.pot.status}`],
  ];
  $("gameInfo").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("") +
    (st.warnings.length ? `<tr><td colspan=2 class="warn">⚠ ${st.warnings.slice(-3).map(esc).join("<br>⚠ ")}</td></tr>` : "");
  $("players").innerHTML = "<tr><th>Место</th><th>Поз.</th><th class=n>Стек</th><th class=n>Ставка</th><th>Статус</th></tr>" +
    st.players.map((p) => `<tr class="${p.is_hero ? "hero" : ""} ${p.in_hand && !p.sitting_out ? "" : "out"}"><td>${p.seat}${p.is_hero ? " (Hero)" : ""}</td><td>${esc(p.position || "")}</td><td class=n>${num(p.stack.value)}</td><td class=n>${num(p.bet.value)}</td><td>${p.sitting_out ? "нет" : p.in_hand ? "в игре" : "фолд"}</td></tr>`).join("");
}

function renderAnalysis(a) {
  if (!a || !a.status) return;
  const p = a.probabilities || {};
  $("sEquity").textContent = pct(p.equity);
  $("sWin").textContent = pct(p.win);
  $("sPotOdds").textContent = a.situation && a.situation.to_call ? pct(p.pot_odds) : "—";
  $("sOuts").textContent = p.outs ? p.outs.count : "—";
  $("barWin").style.width = pct(p.win); $("barTie").style.width = pct(p.tie); $("barLose").style.width = pct(p.lose);
  const prob = [["Lose", pct(p.lose)], ["Tie", pct(p.tie)], ["Метод", p.method ? `${p.method === "exact" ? "точный перебор" : "Monte Carlo"} · ${p.samples} · ${p.equity_ms} мс` : "—"]];
  if (p.pot_odds_ratio && a.situation.to_call) prob.push(["Pot odds", `${p.pot_odds_ratio} → нужна ${pct(p.required_equity)}`]);
  if (p.outs) prob.push(["Улучшение: след. карта / до ривера", `${pct(p.outs.prob_next_card)} / ${p.outs.cards_to_come === 2 ? pct(p.outs.prob_by_river) : "—"}`], ["Дро", (p.outs.draws || []).join(", ") || "—"]);
  if (a.situation && a.situation.made_hand) prob.unshift(["Рука", a.situation.made_hand]);
  if (a.situation && a.situation.texture) prob.push(["Борд", a.situation.texture.description]);
  const r = a.ranges || {};
  if (r.range_advantage) prob.push(["Range / Nut advantage", `${r.range_advantage.leader} / ${r.nut_advantage.leader}`]);
  $("probTable").innerHTML = prob.map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("");
  $("ranges").innerHTML = (r.villains || []).map((v) => `<div class="lbl">Место ${v.seat}: ~${v.percent}% рук, ${v.combos} комбо</div><ul>${v.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`).join("") || '<span class="lbl">—</span>';

  if (a.status === "need_input") {
    $("recBox").innerHTML = `Нужны данные<small>${esc((a.missing || []).join(", "))} — исправьте вручную или в чате</small>`;
    $("actions").innerHTML = ""; $("assumptions").innerHTML = (a.risks || []).map((x) => `<li>${esc(x)}</li>`).join("");
    $("confidence").textContent = "";
    return;
  }
  const rec = a.recommendation || {};
  $("recBox").innerHTML = rec.text ? `${esc(rec.text)}<small>EV ${num(rec.ev)} · отрыв ${num(rec.margin_vs_next)} от ${ACT[rec.next_best] || "—"}</small>` : "—<small>нужен размер банка для EV</small>";
  const bb = (a.situation && a.situation.big_blind) || 1;
  $("actions").innerHTML = "<tr><th>Действие</th><th class=n>Размер</th><th class=n>EV</th><th class=n>BB</th><th>Детали</th></tr>" +
    (a.actions || []).map((x) => {
      const best = rec.action === x.action && Math.abs(rec.amount - x.amount) < 1e-9;
      const det = [];
      if (x.required_equity != null) det.push("нужна " + pct(x.required_equity));
      if (x.fold_equity != null) det.push("фолд " + pct(x.fold_equity));
      if (x.equity_when_called != null && x.action !== "call") det.push("eq при колле " + pct(x.equity_when_called));
      return `<tr class="${best ? "best" : ""}"><td>${ACT[x.action]}</td><td class=n>${["fold", "check"].includes(x.action) ? "—" : num(x.amount)}</td><td class="n ${x.ev >= 0 ? "pos" : "neg"}">${x.ev.toFixed(2)}</td><td class=n>${(x.ev / bb).toFixed(2)}</td><td>${det.join(" · ")}</td></tr>`;
    }).join("");
  $("assumptions").innerHTML = [...new Set([...(a.assumptions || []), ...(a.risks || [])])].map((x) => `<li>${esc(x)}</li>`).join("");
  $("confidence").textContent = a.confidence ? `${a.confidence.summary} · ${a.confidence.math_precision} · ${(a.elapsed * 1000).toFixed(0)} мс` : "";
}

function addMsg(role, text) {
  const d = document.createElement("div");
  d.className = "msg " + role;
  d.innerHTML = role === "user" ? esc(text) : md(text);
  $("messages").appendChild(d);
  $("messages").scrollTop = 1e9;
}

async function ask(text) {
  addMsg("user", text);
  try {
    const r = await api("/api/chat", { text });
    addMsg("assistant", r.text);
    renderState(r.state);
  } catch (e) { addMsg("system", "Ошибка: " + e.message); }
}

let frameTimer = null;
function refreshFrame() {
  const img = $("frame");
  const probe = new Image();
  probe.onload = () => { img.src = probe.src; img.style.display = "block"; $("noframe").style.display = "none"; };
  probe.src = "/api/frame.jpg?t=" + Date.now();
}
function scheduleFrame() { if (!frameTimer) frameTimer = setTimeout(() => { frameTimer = null; refreshFrame(); }, 250); }

function renderStatus(s) {
  $("status").textContent = `${s.capturing ? "● захват" : "○ захват выключен"} · профиль: ${s.profile || "нет"} · CV: ${s.vision_ready ? "готово" : "нет шаблонов"} · LLM: ${s.llm ? "вкл" : "выкл"}` +
    (s.quality && s.quality.issues && s.quality.issues.length ? " · ⚠ " + s.quality.issues.join("; ") : "");
}

function connect() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.kind === "state") { renderState(msg.state); scheduleFrame(); }
    else if (msg.kind === "analysis") renderAnalysis(msg.analysis);
    else if (msg.kind === "event") {
      const e = msg.event;
      if (e.type === "new_hand") addMsg("system", `Новая раздача #${e.hand_number}`);
      if (e.type === "street") addMsg("system", `Улица: ${e.new} · ${e.board}`);
    }
  };
  ws.onclose = () => setTimeout(connect, 1500);
}

async function init() {
  const s = await api("/api/state");
  renderState(s.state); renderAnalysis(s.analysis); renderStatus(s.status);
  (await api("/api/chat/history")).forEach((m) => addMsg(m.role, m.text));
  if (s.status.capturing || s.observation.hero_cards) refreshFrame();
  setInterval(async () => renderStatus(await api("/api/status")), 3000);
  connect();
}

$("chatForm").onsubmit = (e) => { e.preventDefault(); const t = $("chatInput").value.trim(); if (t) { $("chatInput").value = ""; ask(t); } };
document.querySelectorAll(".suggest button").forEach((b) => (b.onclick = () => ask(b.textContent)));
$("btnCapture").onclick = async () => { try { renderStatus(await api("/api/capture/start", { fps: 4 })); } catch (e) { addMsg("system", e.message); } };
$("btnStop").onclick = async () => renderStatus(await api("/api/capture/stop", {}));
$("btnDemo").onclick = async () => { if ($("btnDemo").disabled) return; $("btnDemo").disabled = true; try { const r = await api("/api/demo/step", {}); renderState(r.state); refreshFrame(); } catch (e) { addMsg("system", e.message); } finally { $("btnDemo").disabled = false; } };
$("fileFrame").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const r = await fetch("/api/frame", { method: "POST", body: fd });
  const j = await r.json(); if (!r.ok) return addMsg("system", j.detail);
  renderState(j.state); refreshFrame();
};
$("manual").onsubmit = async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target), body = {};
  for (const [k, v] of fd.entries()) {
    if (v === "" || v === null) continue;
    body[k] = ["pot", "to_call", "hero_stack", "villain_stack", "big_blind"].includes(k) ? parseFloat(v) : k === "opponents" ? parseInt(v) : k === "new_hand" ? true : v;
  }
  try { const r = await api("/api/manual", body); renderState(r.state); renderAnalysis(r.analysis); }
  catch (err) { addMsg("system", "Ошибка ввода: " + err.message); }
};
init();
