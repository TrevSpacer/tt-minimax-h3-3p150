// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: Apache-2.0
// Zero-dependency ComfyUI live status pill for the MiniMax H3 4x Blackhole P150 Control Room.

import { app } from "../../scripts/app.js";

const POLL_MS = 5000;
const TEMP_WARN_C = 86;
const TEMP_CRIT_C = 90;

function mountStatusPill() {
  if (document.getElementById("tt-h3-control-pill")) return;

  const pill = document.createElement("button");
  pill.id = "tt-h3-control-pill";
  pill.type = "button";
  pill.title = "Open MiniMax H3 Control Room (/tt_h3/ui)";
  pill.textContent = "H3 P150 ...";
  Object.assign(pill.style, {
    position: "fixed",
    right: "14px",
    bottom: "14px",
    zIndex: "9999",
    padding: "6px 12px",
    borderRadius: "999px",
    border: "1px solid #30363d",
    background: "rgba(22, 27, 34, 0.94)",
    color: "#e6edf3",
    font: "12px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace",
    cursor: "pointer",
    boxShadow: "0 2px 10px rgba(0, 0, 0, 0.4)",
    display: "none",
  });

  pill.addEventListener("click", () => {
    window.open("/tt_h3/ui", "_blank", "noopener");
  });

  document.body.appendChild(pill);

  let inFlight = false;
  let disabled = false;

  async function pollOnce() {
    if (disabled || inFlight || document.visibilityState !== "visible") return;
    inFlight = true;
    try {
      const [mRes, qRes] = await Promise.all([
        fetch("/tt_h3/proxy/metrics", { cache: "no-store", credentials: "same-origin" }),
        fetch("/tt_h3/proxy/queue?slim=1", { cache: "no-store", credentials: "same-origin" }),
      ]);
      if (mRes.status === 403 || mRes.status === 404) {
        disabled = true;
        pill.style.display = "none";
        return;
      }
      if (!mRes.ok) return;
      const m = await mRes.json();
      const q = qRes.ok ? await qRes.json() : null;

      const stack = m.active_stack || (m.ok ? "h3" : "down");
      const temp = typeof m.max_temp_c === "number" ? `${m.max_temp_c.toFixed(0)}C` : "-";
      const dram = typeof m.dram_free_mib_per_card === "number" ? `${(m.dram_free_mib_per_card / 1024).toFixed(1)}G` : "-";
      const qWait = q && Array.isArray(q.waiting) ? q.waiting.length : 0;
      const qNow = q && (q.now || q.now_image) ? 1 : 0;
      const qStr = qNow ? `run+${qWait}` : (qWait ? `q:${qWait}` : "idle");
      const lora = m.active_lora ? ` | lora:${m.active_lora}` : "";

      pill.textContent = `${stack} | ${temp} | ${dram} | ${qStr}${lora}`;
      pill.style.display = "inline-flex";

      if (typeof m.max_temp_c === "number" && m.max_temp_c >= TEMP_CRIT_C) {
        pill.style.borderColor = "#f85149";
        pill.style.color = "#f85149";
      } else if ((typeof m.max_temp_c === "number" && m.max_temp_c >= TEMP_WARN_C) || m.stack_locked) {
        pill.style.borderColor = "#d29922";
        pill.style.color = "#d29922";
      } else if (m.ok) {
        pill.style.borderColor = "#3fb950";
        pill.style.color = "#e6edf3";
      } else {
        pill.style.borderColor = "#f85149";
        pill.style.color = "#f85149";
      }
    } catch (_err) {
      // Fail open silently: never interfere with ComfyUI canvas.
    } finally {
      inFlight = false;
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") pollOnce();
  });
  pollOnce();
  window.setInterval(pollOnce, POLL_MS);
}

app.registerExtension({
  name: "tt_minimax_h3.control_room",
  setup() {
    mountStatusPill();
  },
});
