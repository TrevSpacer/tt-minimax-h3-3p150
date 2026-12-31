# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency pure-stdlib Live Control Room HTML/CSS/JS renderer for MiniMax H3 (TORCH_MAPS=0)."""

from __future__ import annotations

import html
import json
import re
import secrets
from typing import Any

CONTROL_UI_ACTION_HEADER = "X-TT-H3-Action"
CONTROL_UI_POLL_MS = 5000
CONTROL_UI_NONCE_BYTES = 16
CONTROL_UI_TEMP_WARN_C = 86.0
CONTROL_UI_TEMP_CRIT_C = 90.0
CONTROL_UI_TEMP_AMBER_C = 75.0
CONTROL_UI_DEFAULT_INSIGHTS_DAYS = 7
VALID_UI_ROLES = frozenset({"operator", "friend"})
SAFE_API_BASE_RE = re.compile(r"^/(?!/)([A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*)$")

_CSS = """
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--ok:#3fb950;--warn:#d29922;--crit:#f85149;--accent:#58a6ff;--pill:#21262d}
*{box-sizing:border-box}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:13px/1.45 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
h1{margin:0;font-size:17px;font-weight:600;letter-spacing:.2px}
h2{margin:0 0 10px;font-size:13px;font-weight:600;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
.wrap{max-width:1360px;margin:0 auto;display:grid;gap:14px}
.hdr{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:12px 16px;background:var(--panel);border:1px solid var(--border);border-radius:10px}
.hdr-left,.hdr-right{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.badge{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;background:var(--pill);border:1px solid var(--border);font-size:12px;font-weight:500}
.badge.ok{border-color:var(--ok);color:var(--ok)}.badge.warn{border-color:var(--warn);color:var(--warn)}.badge.crit{border-color:var(--crit);color:var(--crit)}.badge.accent{border-color:var(--accent);color:var(--accent)}
.btn{cursor:pointer;padding:5px 11px;border-radius:6px;border:1px solid var(--border);background:var(--pill);color:var(--fg);font-size:12px;font-weight:500}
.btn:hover{border-color:var(--accent);color:var(--accent)}.btn.warn{border-color:var(--warn);color:var(--warn)}.btn.ok{border-color:var(--ok);color:var(--ok)}.btn:disabled{opacity:.45;cursor:not-allowed}
.banner{padding:9px 14px;border-radius:8px;border:1px solid var(--warn);background:rgba(210,153,34,.12);color:var(--warn);font-weight:500;display:none}
.banner.show{display:block}.banner.crit{border-color:var(--crit);background:rgba(248,81,73,.14);color:var(--crit)}
.grid4{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:13px 15px}
.kv{display:flex;justify-content:space-between;gap:8px;padding:2px 0;font-size:12px}.kv .k{color:var(--muted)}.kv .v{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.temp{font-size:22px;font-weight:700;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.temp.ok{color:var(--ok)}.temp.warn{color:var(--warn)}.temp.crit{color:var(--crit)}
.pills{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.muted{color:var(--muted)}.bar-track{height:8px;background:var(--pill);border-radius:4px;overflow:hidden;display:flex;margin:6px 0}
.bar-seg{height:100%}.seg0{background:var(--accent)}.seg1{background:var(--ok)}.seg2{background:var(--warn)}.seg3{background:#a371f7}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin-bottom:10px}
.kpi{padding:8px 10px;background:var(--bg);border:1px solid var(--border);border-radius:8px}
.kpi .kl{font-size:11px;color:var(--muted)}.kpi .kv2{font-size:16px;font-weight:700;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;margin-top:2px}
.row-actions{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.mt12{margin-top:12px}
.toast{position:fixed;right:16px;bottom:16px;padding:9px 14px;border-radius:8px;background:var(--panel);border:1px solid var(--accent);color:var(--fg);font-size:12px;display:none;z-index:99}
.toast.show{display:block}.toast.err{border-color:var(--crit);color:var(--crit)}
""".strip()

_JS = r"""
(function () {
  "use strict";
  const cfgEl = document.getElementById("h3-ui-config");
  const cfg = cfgEl ? JSON.parse(cfgEl.textContent || "{}") : {};
  const API = cfg.api_base || "";
  const ROLE = cfg.role || "friend";
  const ACTION_HDR = cfg.action_header || "X-TT-H3-Action";
  const POLL_MS = Number(cfg.poll_ms) || 5000;
  const TEMP_AMBER = Number(cfg.temp_amber_c) || 75;
  const TEMP_WARN = Number(cfg.temp_warn_c) || 86;
  const TEMP_CRIT = Number(cfg.temp_crit_c) || 90;
  const DAYS = Number(cfg.insights_days) || 7;

  let autoOn = true;
  let inFlight = false;
  let lastInsightsAt = 0;

  function el(tag, cls, txt) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt !== undefined && txt !== null) n.textContent = String(txt);
    return n;
  }
  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }
  function kv(k, v) {
    const r = el("div", "kv");
    r.appendChild(el("span", "k", k));
    r.appendChild(el("span", "v", v));
    return r;
  }
  function fmtS(v) {
    if (typeof v !== "number" || !isFinite(v)) return "-";
    return v >= 120 ? (v / 60).toFixed(1) + "m" : v.toFixed(1) + "s";
  }
  function fmtGiB(mib) {
    if (typeof mib !== "number" || !isFinite(mib)) return "-";
    return (mib / 1024).toFixed(2) + " GiB";
  }
  function toast(msg, isErr) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.className = "toast show" + (isErr ? " err" : "");
    window.setTimeout(function () { t.className = "toast"; }, 4200);
  }
  async function getJson(path) {
    const r = await fetch(API + path, { cache: "no-store", credentials: "same-origin" });
    if (!r.ok) throw new Error(path + " HTTP " + r.status);
    return await r.json();
  }
  async function postJson(path, body) {
    const hdrs = { "Content-Type": "application/json" };
    hdrs[ACTION_HDR] = "1";
    const r = await fetch(API + path, {
      method: "POST",
      headers: hdrs,
      credentials: "same-origin",
      body: JSON.stringify(body || {}),
    });
    let data = {};
    try { data = await r.json(); } catch (_e) {}
    if (!r.ok) throw new Error((data && data.error) ? data.error : ("HTTP " + r.status));
    return data;
  }

  function renderHeader(metrics, stack, loras) {
    const healthB = document.getElementById("b-health");
    const stackB = document.getElementById("b-stack");
    const lockB = document.getElementById("b-lock");
    const roleB = document.getElementById("b-role");
    const ok = Boolean(metrics && metrics.ok);
    healthB.textContent = ok ? "ONLINE" : "DEGRADED";
    healthB.className = "badge " + (ok ? "ok" : "crit");
    const actStack = (stack && stack.active_stack) || (metrics && metrics.active_stack) || "unknown";
    stackB.textContent = "stack: " + actStack;
    stackB.className = "badge accent";
    const locked = Boolean((stack && stack.locked) || (metrics && metrics.stack_locked));
    const reason = (stack && stack.lock_reason) || (metrics && metrics.stack_lock_reason) || "";
    lockB.textContent = locked ? ("LOCKED: " + (reason || "operator")) : "unlocked";
    lockB.className = "badge " + (locked ? "warn" : "ok");
    roleB.textContent = "role: " + ROLE;

    const strip = document.getElementById("stack-strip");
    clear(strip);
    const ckpt = (metrics && metrics.active_ckpt) ? String(metrics.active_ckpt).split("/").pop() : "-";
    const prof = (metrics && metrics.active_profile) || "-";
    const hi4 = metrics && metrics.pristine_hifi4 ? " (HiFi4)" : "";
    const actLora = (metrics && metrics.active_lora) ? (metrics.active_lora + " @" + (metrics.active_lora_scale ?? 1.0)) : "none";
    const infoCol = el("div");
    infoCol.appendChild(kv("Checkpoint", ckpt));
    infoCol.appendChild(kv("Video / Image Profile", prof + hi4 + " / " + ((metrics && metrics.image_profile) || "-")));
    infoCol.appendChild(kv("Active LoRA", actLora));
    infoCol.appendChild(kv("Free Card DRAM", fmtGiB(metrics && metrics.dram_free_mib_per_card)));
    infoCol.appendChild(kv("EDAC CE / UE", String(metrics && metrics.edac_ce != null ? metrics.edac_ce : "-") + " / " + String(metrics && metrics.edac_ue != null ? metrics.edac_ue : "-")));
    strip.appendChild(infoCol);

    const loraBox = el("div");
    loraBox.appendChild(el("div", "muted", "Installed LoRAs (" + ((loras && Array.isArray(loras.loras)) ? loras.loras.length : 0) + ")"));
    const lp = el("div", "pills");
    const items = (loras && Array.isArray(loras.loras)) ? loras.loras : [];
    if (!items.length) {
      lp.appendChild(el("span", "badge", "none"));
    } else {
      items.slice(0, 12).forEach(function (it) {
        const nm = (it && (it.id || it.name)) ? String(it.id || it.name) : String(it);
        const isAct = metrics && metrics.active_lora && nm === metrics.active_lora;
        lp.appendChild(el("span", "badge" + (isAct ? " ok" : ""), nm));
      });
    }
    loraBox.appendChild(lp);
    if (ROLE === "operator") {
      const actRow = el("div", "row-actions");
      actRow.style.marginTop = "10px";
      ["h3image", "flux3"].forEach(function (target) {
        const b = el("button", "btn" + (actStack === target ? " ok" : ""), "Switch -> " + target);
        b.disabled = (actStack === target) || locked || Boolean(stack && stack.switching);
        b.addEventListener("click", async function () {
          if (!window.confirm("Switch active 4x P150 stack to " + target + "?")) return;
          b.disabled = true;
          try {
            const res = await postJson("/stack", { stack: target });
            toast("Switched stack -> " + (res.active_stack || target), false);
            await refreshAll(true);
          } catch (err) {
            toast("Stack switch failed: " + err.message, true);
            b.disabled = false;
          }
        });
        actRow.appendChild(b);
      });
      loraBox.appendChild(actRow);
    }
    strip.appendChild(loraBox);
  }

  function renderCards(metrics) {
    const grid = document.getElementById("cards-grid");
    const banner = document.getElementById("thermal-banner");
    clear(grid);
    const cards = (metrics && Array.isArray(metrics.cards)) ? metrics.cards : [];
    const overCrit = (metrics && Array.isArray(metrics.over_crit_cards)) ? metrics.over_crit_cards : [];
    const overWarn = (metrics && Array.isArray(metrics.over_warn_cards)) ? metrics.over_warn_cards : [];
    const spreadWarn = Boolean(metrics && metrics.temp_spread_warn);
    if (overCrit.length || overWarn.length || spreadWarn) {
      const parts = [];
      if (overCrit.length) parts.push("CRITICAL >=" + TEMP_CRIT + "C: " + overCrit.join(", "));
      if (overWarn.length) parts.push("HOT >=" + TEMP_WARN + "C: " + overWarn.join(", "));
      if (spreadWarn) parts.push("Spread " + metrics.temp_spread_c + "C (p150b passive cards run warmer)");
      banner.textContent = "Thermal Notice — " + parts.join(" | ");
      banner.className = "banner show" + (overCrit.length ? " crit" : "");
    } else {
      banner.className = "banner";
    }
    if (!cards.length) {
      grid.appendChild(el("div", "card muted", "No passive Blackhole sysfs cards reported."));
      return;
    }
    cards.forEach(function (c) {
      const card = el("div", "card");
      const top = el("div", "kv");
      top.appendChild(el("strong", "", String(c.dev || "card") + " (" + String(c.type || "?") + ")"));
      const cool = c.cooling === "active_fan" ? "active fan" : (c.cooling === "passive_chassis" ? "passive chassis" : "unknown");
      top.appendChild(el("span", "badge", cool));
      card.appendChild(top);
      const tc = typeof c.temp_c === "number" ? c.temp_c : null;
      const tCls = tc === null ? "" : (tc >= TEMP_CRIT ? "crit" : (tc >= TEMP_WARN ? "warn" : (tc >= TEMP_AMBER ? "warn" : "ok")));
      card.appendChild(el("div", "temp " + tCls, tc !== null ? (tc.toFixed(1) + " °C") : "n/a"));
      card.appendChild(kv("Power", typeof c.power_w === "number" ? (c.power_w.toFixed(1) + " W") : "-"));
      card.appendChild(kv("Fan RPM", c.fan_rpm != null ? (c.fan_rpm + " RPM") : "chassis/passive"));
      card.appendChild(kv("PCIe Link", c.pcie_link || "-"));
      card.appendChild(kv("AICLK", c.aiclk_mhz != null ? (c.aiclk_mhz + " MHz") : "-"));
      grid.appendChild(card);
    });
  }

  function renderQueue(q) {
    const box = document.getElementById("queue-box");
    clear(box);
    const nowItems = [];
    if (q && q.now) nowItems.push({ kind: "video", item: q.now });
    if (q && q.now_image) nowItems.push({ kind: "image", item: q.now_image });
    if (!nowItems.length) {
      box.appendChild(el("div", "muted", "Active render: idle"));
    } else {
      nowItems.forEach(function (entry) {
        const it = entry.item;
        const row = el("div", "card");
        row.style.marginBottom = "8px";
        row.appendChild(el("strong", "", "[" + entry.kind.toUpperCase() + "] " + (it.summary || it.model || it.work_id || "running")));
        row.appendChild(kv("Owner / Model", String(it.owner || "-") + " / " + String(it.model || "-")));
        row.appendChild(kv("Elapsed / Est / Left", fmtS(it.elapsed_s) + " / " + fmtS(it.est_s) + " / " + fmtS(it.left_s)));
        box.appendChild(row);
      });
    }
    const waiting = [].concat((q && q.waiting) || [], (q && q.waiting_images) || []);
    if (waiting.length) {
      const tbl = el("table");
      const thead = el("thead");
      const hr = el("tr");
      ["#", "Owner", "Model", "Summary", "Starts In", "Est"].forEach(function (h) { hr.appendChild(el("th", "", h)); });
      thead.appendChild(hr);
      tbl.appendChild(thead);
      const tb = el("tbody");
      waiting.slice(0, 15).forEach(function (w, idx) {
        const tr = el("tr");
        tr.appendChild(el("td", "mono", String(w.position != null ? w.position : (idx + 1))));
        tr.appendChild(el("td", "", String(w.owner || "-")));
        tr.appendChild(el("td", "mono", String(w.model || w.kind || "-")));
        tr.appendChild(el("td", "", String(w.summary || w.work_id || "-")));
        tr.appendChild(el("td", "mono", fmtS(w.starts_in_s)));
        tr.appendChild(el("td", "mono", fmtS(w.est_s)));
        tb.appendChild(tr);
      });
      tbl.appendChild(tb);
      box.appendChild(tbl);
    } else {
      box.appendChild(el("div", "muted", "Waiting queue: empty"));
    }

    const extBox = document.getElementById("ext-tasks");
    clear(extBox);
    const tasks = (q && Array.isArray(q.external_tasks)) ? q.external_tasks : [];
    if (!tasks.length) {
      extBox.appendChild(el("div", "muted", "No active external card tasks (SeedVR2 / LoRA / CLI)."));
      return;
    }
    tasks.forEach(function (t) {
      const row = el("div", "card");
      row.style.marginBottom = "8px";
      const head = el("div", "kv");
      head.appendChild(el("strong", "", String(t.name || t.task_id) + " [" + String(t.state || "running") + "]"));
      head.appendChild(el("span", "badge", String(t.owner || t.tenant || "-")));
      row.appendChild(head);
      row.appendChild(kv("Progress", String(t.progress || "-")));
      row.appendChild(kv("Model / Resumable", String(t.model || t.source || "-") + " / " + (t.resumable ? "yes" : "no")));
      if (t.resumable && (t.state === "running" || t.state === "paused")) {
        const acts = el("div", "row-actions");
        acts.style.marginTop = "6px";
        const isPaused = t.state === "paused" || Boolean(t.pause_requested);
        const btn = el("button", "btn " + (isPaused ? "ok" : "warn"), isPaused ? "Resume AI task" : "Pause AI task safely");
        btn.addEventListener("click", async function () {
          btn.disabled = true;
          try {
            const action = isPaused ? "resume_external_task" : "pause_external_task";
            await postJson("/queue/turns", { action: action, task_id: String(t.task_id) });
            toast((isPaused ? "Resume" : "Pause") + " requested for " + String(t.task_id), false);
            await refreshAll(true);
          } catch (err) {
            toast("Task action failed: " + err.message, true);
            btn.disabled = false;
          }
        });
        acts.appendChild(btn);
        row.appendChild(acts);
      }
      extBox.appendChild(row);
    });
  }

  function renderInsights(ins, metrics) {
    const kpis = document.getElementById("insights-kpis");
    const modelsBox = document.getElementById("insights-models");
    const failsBox = document.getElementById("insights-fails");
    clear(kpis);
    clear(modelsBox);
    clear(failsBox);
    if (!ins || !ins.ok) {
      kpis.appendChild(el("div", "muted", "Insights unavailable."));
      return;
    }
    const items = [
      ["Jobs (" + DAYS + "d)", String(ins.total_jobs ?? 0)],
      ["Success %", (ins.success_rate_pct != null ? ins.success_rate_pct + "%" : "-")],
      ["Card Hours", String(ins.card_hours ?? 0) + "h"],
      ["Utilization", (ins.utilization_pct != null ? ins.utilization_pct + "%" : "-")],
      ["Switch Ovhd", (ins.switch_overhead_pct != null ? ins.switch_overhead_pct + "%" : "-")],
      ["Vid ETA Err", fmtS(ins.est_median_abs_err_video_s)],
      ["Img ETA Err", fmtS(ins.est_median_abs_err_image_s)],
    ];
    items.forEach(function (pair) {
      const k = el("div", "kpi");
      k.appendChild(el("div", "kl", pair[0]));
      k.appendChild(el("div", "kv2", pair[1]));
      kpis.appendChild(k);
    });

    const byTenant = ins.by_tenant || {};
    const tKeys = Object.keys(byTenant);
    if (tKeys.length) {
      const bar = el("div", "bar-track");
      const leg = el("div", "pills");
      tKeys.forEach(function (tk, i) {
        const pct = Number(byTenant[tk].share_pct) || 0;
        const seg = el("div", "bar-seg seg" + (i % 4));
        seg.style.width = Math.max(0, Math.min(100, pct)) + "%";
        bar.appendChild(seg);
        leg.appendChild(el("span", "badge", tk + ": " + pct.toFixed(1) + "% (" + byTenant[tk].jobs + " jobs)"));
      });
      modelsBox.appendChild(bar);
      modelsBox.appendChild(leg);
    }

    const byModel = ins.by_model || {};
    const mKeys = Object.keys(byModel);
    if (mKeys.length) {
      const tbl = el("table");
      tbl.style.marginTop = "8px";
      const thead = el("thead");
      const hr = el("tr");
      ["Model", "Jobs", "Card-h", "Avg", "Max °C", "Stages (q/d/v/io)"].forEach(function (h) { hr.appendChild(el("th", "", h)); });
      thead.appendChild(hr);
      tbl.appendChild(thead);
      const tb = el("tbody");
      mKeys.forEach(function (mk) {
        const mv = byModel[mk] || {};
        const st = mv.stages || null;
        const stStr = st
          ? ("q:" + (st.qwen_s ?? 0) + " d:" + (st.dit_s ?? 0) + " v:" + (st.vae_s ?? 0) + " io:" + (st.io_s ?? 0))
          : "-";
        const tr = el("tr");
        tr.appendChild(el("td", "mono", mk));
        tr.appendChild(el("td", "mono", String(mv.jobs ?? 0)));
        tr.appendChild(el("td", "mono", String(mv.card_hours ?? 0)));
        tr.appendChild(el("td", "mono", fmtS(mv.avg_render_s)));
        tr.appendChild(el("td", "mono", mv.max_temp_c != null ? (mv.max_temp_c + "°C") : "-"));
        tr.appendChild(el("td", "mono", stStr));
        tb.appendChild(tr);
      });
      tbl.appendChild(tb);
      modelsBox.appendChild(tbl);
    }

    const fails = (ins.errors && Array.isArray(ins.errors.recent)) ? ins.errors.recent : [];
    if (!fails.length) {
      failsBox.appendChild(el("div", "muted", "No recent failures in window."));
    } else {
      const tbl = el("table");
      const thead = el("thead");
      const hr = el("tr");
      ["Owner", "Category", "Summary"].forEach(function (h) { hr.appendChild(el("th", "", h)); });
      thead.appendChild(hr);
      tbl.appendChild(thead);
      const tb = el("tbody");
      fails.slice(0, 8).forEach(function (f) {
        const tr = el("tr");
        tr.appendChild(el("td", "", String(f.owner || "-")));
        tr.appendChild(el("td", "mono", String(f.error_category || f.status || "-")));
        tr.appendChild(el("td", "", String(f.error_summary || f.summary || "-")));
        tb.appendChild(tr);
      });
      tbl.appendChild(tb);
      failsBox.appendChild(tbl);
    }
  }

  function renderNvme(metrics) {
    const nvmeBox = document.getElementById("nvme-strip");
    clear(nvmeBox);
    const nc = metrics && metrics.nvme_cache;
    if (nc && typeof nc === "object") {
      nvmeBox.appendChild(kv("Ref NVMe Cache", String(nc.entries ?? 0) + " entries (" + ((Number(nc.bytes) || 0) / (1024 * 1024)).toFixed(1) + " MiB)"));
      nvmeBox.appendChild(kv("Cache Root", String(nc.root || nc.weight_root || "-")));
    } else {
      nvmeBox.appendChild(el("div", "muted", "NVMe cache telemetry unavailable."));
    }
  }

  async function refreshAll(forceInsights) {
    if (inFlight) return;
    inFlight = true;
    try {
      const now = Date.now();
      const wantIns = Boolean(forceInsights) || (now - lastInsightsAt >= 25000);
      const reqs = [
        getJson("/metrics").catch(function () { return null; }),
        getJson("/stack").catch(function () { return null; }),
        getJson("/queue?slim=1").catch(function () { return null; }),
        getJson("/v1/loras").catch(function () { return null; }),
      ];
      if (wantIns) reqs.push(getJson("/queue/insights?days=" + DAYS).catch(function () { return null; }));
      const res = await Promise.all(reqs);
      const metrics = res[0], stack = res[1], queue = res[2], loras = res[3];
      renderHeader(metrics, stack, loras);
      renderCards(metrics);
      renderQueue(queue);
      renderNvme(metrics);
      if (wantIns && res[4]) {
        lastInsightsAt = now;
        renderInsights(res[4], metrics);
      }
      document.getElementById("last-sync").textContent = "updated " + new Date().toLocaleTimeString();
    } finally {
      inFlight = false;
    }
  }

  document.getElementById("btn-refresh").addEventListener("click", function () { refreshAll(true); });
  const btnAuto = document.getElementById("btn-auto");
  btnAuto.addEventListener("click", function () {
    autoOn = !autoOn;
    btnAuto.textContent = autoOn ? "Auto 5s: ON" : "Auto 5s: OFF";
    btnAuto.className = "btn" + (autoOn ? " ok" : "");
  });
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible" && autoOn) refreshAll(false);
  });
  refreshAll(true);
  window.setInterval(function () {
    if (autoOn && document.visibilityState === "visible") refreshAll(false);
  }, POLL_MS);
})();
""".strip()


def _safe_json_for_script_tag(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
    return (
        raw.replace("</", "<\\/")
        .replace("<\x21--", "<\\\x21--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_security_headers(nonce: str) -> dict[str, str]:
    """Return strict nonce-based CSP + browser hardening headers for the Control Room."""
    csp = (
        "default-src 'none'; "
        f"script-src 'nonce-{nonce}'; "
        f"style-src 'nonce-{nonce}'; "
        "connect-src 'self'; "
        "img-src 'self' data:; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "frame-ancestors 'self'"
    )
    return {
        "Content-Type": "text/html; charset=utf-8",
        "Content-Security-Policy": csp,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "SAMEORIGIN",
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
    }


def render_control_room_page(
    *,
    api_base: str = "",
    role: str = "operator",
    title: str = "MiniMax H3 Control Room",
) -> tuple[bytes, dict[str, str]]:
    """Render self-contained Control Room HTML + per-render fixed-length nonce CSP headers."""
    if not isinstance(role, str) or role not in VALID_UI_ROLES:
        raise ValueError(f"Invalid role {role!r}; expected one of {sorted(VALID_UI_ROLES)}")
    if not isinstance(api_base, str):
        raise ValueError("api_base must be a string")
    if api_base != "" and not SAFE_API_BASE_RE.fullmatch(api_base):
        raise ValueError(f"Unsafe api_base {api_base!r}: must be '' or a strict relative path like '/tt_h3/proxy'")
    if not isinstance(title, str):
        raise ValueError("title must be a string")

    nonce = secrets.token_hex(CONTROL_UI_NONCE_BYTES)
    safe_title = html.escape(title.replace("\u2028", " ").replace("\u2029", " "), quote=True)
    cfg_json = _safe_json_for_script_tag(
        {
            "api_base": api_base,
            "role": role,
            "action_header": CONTROL_UI_ACTION_HEADER,
            "poll_ms": CONTROL_UI_POLL_MS,
            "temp_amber_c": CONTROL_UI_TEMP_AMBER_C,
            "temp_warn_c": CONTROL_UI_TEMP_WARN_C,
            "temp_crit_c": CONTROL_UI_TEMP_CRIT_C,
            "insights_days": CONTROL_UI_DEFAULT_INSIGHTS_DAYS,
        }
    )

    page = (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{safe_title}</title>"
        f'<style nonce="{nonce}">{_CSS}</style>'
        "</head><body>\n"
        '<div class="wrap">\n'
        '  <div class="hdr">\n'
        '    <div class="hdr-left">\n'
        f"      <h1>{safe_title}</h1>\n"
        '      <span id="b-health" class="badge">...</span>\n'
        '      <span id="b-stack" class="badge accent">stack: ...</span>\n'
        '      <span id="b-lock" class="badge">...</span>\n'
        '      <span id="b-role" class="badge">role: ...</span>\n'
        "    </div>\n"
        '    <div class="hdr-right">\n'
        '      <span id="last-sync" class="muted">connecting...</span>\n'
        '      <button id="btn-auto" class="btn ok" type="button">Auto 5s: ON</button>\n'
        '      <button id="btn-refresh" class="btn" type="button">Refresh</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div id="thermal-banner" class="banner"></div>\n'
        '  <div><h2>4x Blackhole P150 Telemetry</h2><div id="cards-grid" class="grid4"></div></div>\n'
        '  <div class="card"><h2>Stack, Precision &amp; LoRAs</h2><div id="stack-strip" class="grid2"></div></div>\n'
        '  <div class="grid2">\n'
        '    <div class="card"><h2>Live Queue</h2><div id="queue-box"></div></div>\n'
        '    <div class="card"><h2>External Card Tasks</h2><div id="ext-tasks"></div></div>\n'
        "  </div>\n"
        '  <div class="card"><h2>7-Day Insights &amp; Stage Breakdown</h2>\n'
        '    <div id="insights-kpis" class="kpis"></div>\n'
        '    <div class="grid2">\n'
        '      <div id="insights-models"></div>\n'
        '      <div><h2>Recent Failures</h2><div id="insights-fails"></div><h2 class="mt12">NVMe Cache</h2><div id="nvme-strip"></div></div>\n'
        "    </div>\n"
        "  </div>\n"
        "</div>\n"
        '<div id="toast" class="toast"></div>\n'
        f'<script id="h3-ui-config" type="application/json">{cfg_json}</script>\n'
        f'<script nonce="{nonce}">{_JS}</script>\n'
        "</body></html>\n"
    )
    return page.encode("utf-8"), build_security_headers(nonce)
