(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    apiBase: "",
    wsPort: 9000,
    models: [],
    streams: [],
    activeOutput: "",
    es: null,
    ws: null,
    pollTimer: null,
  };

  function defaultBase() {
    const { protocol, hostname, port } = window.location;
    if (protocol === "http:" || protocol === "https:") {
      // 挂在 /console/ 时与 vp_service 同源
      if (port) return `${protocol}//${hostname}:${port}`;
      return `${protocol}//${hostname}`;
    }
    return "http://127.0.0.1:8000";
  }

  function normalizeBase(raw) {
    let s = (raw || "").trim().replace(/\/+$/, "");
    if (!s) s = defaultBase();
    if (!/^https?:\/\//i.test(s)) s = "http://" + s;
    return s.replace(/\/+$/, "");
  }

  function apiUrl(path) {
    return state.apiBase + path;
  }

  async function apiGet(path) {
    const res = await fetch(apiUrl(path), { cache: "no-store" });
    const text = await res.text();
    let json = null;
    try { json = JSON.parse(text); } catch (_) {}
    if (!res.ok) {
      throw new Error((json && json.message) || text || res.statusText);
    }
    return json;
  }

  async function apiPost(body) {
    const res = await fetch(apiUrl("/"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    let json = null;
    try { json = JSON.parse(text); } catch (_) {}
    if (!res.ok) {
      throw new Error((json && json.message) || text || res.statusText);
    }
    return json;
  }

  function setHealth(ok, text) {
    const el = $("healthPill");
    el.textContent = text;
    el.className = "pill " + (ok ? "ok" : "bad");
  }

  function fillModelSelects() {
    const opts = ['<option value="">（使用服务默认）</option>']
      .concat(state.models.map((m) =>
        `<option value="${escapeAttr(m.id)}">${escapeHtml(m.id)} · ${m.classes?.length || 0} 类</option>`
      ));
    $("modelSelect").innerHTML = opts.join("");
    $("dlgModel").innerHTML = state.models
      .map((m) => `<option value="${escapeAttr(m.id)}">${escapeHtml(m.id)}</option>`)
      .join("") || '<option value="">无模型</option>';
  }

  function healthClass(h) {
    if (h === "ok") return "ok";
    if (h === "waiting" || h === "starting") return "waiting";
    return h || "stopped";
  }

  function previewUrl(outputUrl) {
    return apiUrl("/mjpeg?output_url=" + encodeURIComponent(outputUrl));
  }

  function streamMetaHtml(s) {
    return `ch=${s.channel} · ${escapeHtml(s.model_id || s.model_path || "-")}<br/>
      push: ${escapeHtml(s.push_url || "-")}<br/>
      fps=${Number(s.fps || 0).toFixed(1)} · latency=${s.latency_ms ?? "-"}ms · age=${s.last_frame_age_ms ?? "-"}ms
      ${s.error ? `<br/>err: ${escapeHtml(s.error)}` : ""}`;
  }

  function bindStreamItem(el) {
    el.addEventListener("click", () => openStreamDlg(el.dataset.output));
  }

  function createStreamItem(s) {
    const el = document.createElement("article");
    el.className = "stream-item";
    el.dataset.output = s.output_url;
    el.innerHTML = `
      <div class="stream-preview">
        <img alt="预览 ${escapeAttr(s.task_id || s.output_url)}"
          src="${escapeAttr(previewUrl(s.output_url))}"
          loading="lazy" />
        <div class="preview-fallback">等待画面…</div>
      </div>
      <div class="row">
        <div class="title">${escapeHtml(s.task_id || "(no task)")}</div>
        <span class="health ${healthClass(s.health)}">${escapeHtml(s.health || "?")}</span>
      </div>
      <div class="meta">${streamMetaHtml(s)}</div>
    `;
    const img = el.querySelector("img");
    const fallback = el.querySelector(".preview-fallback");
    img.addEventListener("load", () => {
      fallback.hidden = true;
      img.dataset.broken = "";
    });
    img.addEventListener("error", () => {
      fallback.hidden = false;
      img.dataset.broken = "1";
    });
    bindStreamItem(el);
    return el;
  }

  function updateStreamItem(el, s) {
    const title = el.querySelector(".title");
    const health = el.querySelector(".health");
    const meta = el.querySelector(".meta");
    if (title) title.textContent = s.task_id || "(no task)";
    if (health) {
      health.className = "health " + healthClass(s.health);
      health.textContent = s.health || "?";
    }
    if (meta) meta.innerHTML = streamMetaHtml(s);

    // 流仍在跑但 img 断流时，重挂 mjpeg（不每 3s 重设，避免闪断）
    const img = el.querySelector(".stream-preview img");
    if (img && s.running && (img.naturalWidth === 0 || img.dataset.broken === "1")) {
      img.dataset.broken = "";
      img.src = previewUrl(s.output_url) + "&_=" + Date.now();
    }
  }

  function renderStreams() {
    const box = $("streamList");
    if (!state.streams.length) {
      box.innerHTML = '<p class="empty">暂无运行中的流</p>';
      return;
    }

    // 增量更新：保留已有 <img> 的 MJPEG 连接，避免轮询刷新打断画面
    const empty = box.querySelector(".empty");
    if (empty) empty.remove();

    const want = new Set(state.streams.map((s) => s.output_url));
    box.querySelectorAll(".stream-item").forEach((el) => {
      if (!want.has(el.dataset.output)) el.remove();
    });

    const byOutput = new Map();
    box.querySelectorAll(".stream-item").forEach((el) => {
      byOutput.set(el.dataset.output, el);
    });

    state.streams.forEach((s) => {
      const existing = byOutput.get(s.output_url);
      if (existing) {
        updateStreamItem(existing, s);
      } else {
        box.appendChild(createStreamItem(s));
      }
    });
  }

  function renderModels() {
    const box = $("modelList");
    if (!state.models.length) {
      box.innerHTML = '<p class="empty">models 目录为空</p>';
      return;
    }
    box.innerHTML = state.models.map((m) => `
      <article class="model-item">
        <strong>${escapeHtml(m.id)}</strong>
        <div class="meta">${escapeHtml(m.onnx || "")}<br/>
          ${(m.classes || []).map(escapeHtml).join(" · ") || "(无 .names)"}
        </div>
      </article>
    `).join("");
  }

  function openStreamDlg(outputUrl) {
    const s = state.streams.find((x) => x.output_url === outputUrl);
    if (!s) return;
    state.activeOutput = outputUrl;
    $("dlgTitle").textContent = s.task_id || "流操作";
    $("dlgMeta").textContent = `${s.push_url || s.output_url} · ${s.health}`;
    if (s.model_id) $("dlgModel").value = s.model_id;
    $("dlgResult").hidden = true;
    $("streamDlg").showModal();
  }

  async function refreshModels() {
    const data = await apiGet("/models");
    state.models = data.models || [];
    fillModelSelects();
    renderModels();
  }

  async function refreshStreams() {
    const data = await apiGet("/streams");
    state.streams = data.streams || [];
    renderStreams();
  }

  async function connect() {
    state.apiBase = normalizeBase($("apiBase").value);
    $("apiBase").value = state.apiBase;
    localStorage.setItem("vp_api_base", state.apiBase);

    try {
      const h = await apiGet("/health");
      state.wsPort = h.ws_port || 9000;
      setHealth(true, `已连接 · HTTP ok · WS :${state.wsPort}`);
      await refreshModels();
      await refreshStreams();
      startEventFeed();
      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pollTimer = setInterval(() => {
        refreshStreams().catch(() => {});
      }, 3000);
    } catch (e) {
      setHealth(false, "连接失败: " + e.message);
      stopEventFeed();
    }
  }

  function selectedEventSrc() {
    const el = document.querySelector('input[name="eventSrc"]:checked');
    return el ? el.value : "sse";
  }

  function stopEventFeed() {
    if (state.es) {
      state.es.close();
      state.es = null;
    }
    if (state.ws) {
      try { state.ws.close(); } catch (_) {}
      state.ws = null;
    }
  }

  function startEventFeed() {
    stopEventFeed();
    const mode = selectedEventSrc();
    if (mode === "ws") {
      const u = new URL(state.apiBase);
      const wsUrl = `${u.protocol === "https:" ? "wss" : "ws"}://${u.hostname}:${state.wsPort}/`;
      try {
        state.ws = new WebSocket(wsUrl);
        state.ws.onmessage = (ev) => pushEvent(ev.data);
        state.ws.onerror = () => setHealth(false, "WebSocket 异常（WSL/Windows 可改用 SSE）");
      } catch (e) {
        setHealth(false, "WS 无法建立: " + e.message);
      }
      return;
    }
    state.es = new EventSource(apiUrl("/sse"));
    state.es.onmessage = (ev) => pushEvent(ev.data);
    state.es.onerror = () => {
      /* 浏览器会自动重连；不立刻标红避免闪烁 */
    };
  }

  function pushEvent(raw) {
    let obj;
    try { obj = JSON.parse(raw); } catch (_) { return; }
    const feed = $("eventFeed");
    const card = document.createElement("article");
    card.className = "event-card";
    const thumb = obj.base64_image
      ? `<img alt="" src="${escapeAttr(obj.base64_image)}" />`
      : `<div></div>`;
    const tags = (obj.detections || [])
      .slice(0, 8)
      .map((d) => {
        const name = d.class_name || d.class_id;
        const tid = d.track_id != null ? `#${d.track_id}` : "";
        return `<span class="tag">${escapeHtml(String(name))}${tid}</span>`;
      })
      .join("");
    card.innerHTML = `
      ${thumb}
      <div>
        <div class="who">${escapeHtml(obj.task_id || "-")} · ${escapeHtml(obj.output_url || "")}</div>
        <div class="when">${escapeHtml(obj.date_time || "")}</div>
        <div class="tags">${tags || '<span class="tag">无目标明细</span>'}</div>
      </div>
    `;
    feed.prepend(card);
    while (feed.children.length > 40) feed.removeChild(feed.lastChild);
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapeAttr(s) {
    return escapeHtml(s).replace(/'/g, "&#39;");
  }

  function showCode(el, obj) {
    el.hidden = false;
    el.textContent = typeof obj === "string" ? obj : JSON.stringify(obj, null, 2);
  }

  // ---- events ----
  $("btnConnect").addEventListener("click", () => connect());
  $("btnRefreshStreams").addEventListener("click", () => refreshStreams().catch(alert));
  $("btnRefreshModels").addEventListener("click", () => refreshModels().catch(alert));
  $("btnClearEvents").addEventListener("click", () => { $("eventFeed").innerHTML = ""; });

  document.querySelectorAll('input[name="eventSrc"]').forEach((r) => {
    r.addEventListener("change", () => {
      if (state.apiBase) startEventFeed();
    });
  });

  $("startForm").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fd = new FormData(ev.target);
    const body = {
      flag: 0,
      video_file: fd.get("video_file"),
      output_url: fd.get("output_url"),
      task_id: fd.get("task_id"),
    };
    const mid = fd.get("model_id");
    if (mid) body.model_id = mid;
    const sn = fd.get("device_sn");
    if (sn) body.device_sn = sn;
    try {
      const r = await apiPost(body);
      showCode($("startResult"), r);
      await refreshStreams();
    } catch (e) {
      showCode($("startResult"), { status: "error", message: e.message });
    }
  });

  $("dlgSwitch").addEventListener("click", async () => {
    try {
      const r = await apiPost({
        flag: 2,
        output_url: state.activeOutput,
        model_id: $("dlgModel").value,
      });
      showCode($("dlgResult"), r);
      await refreshStreams();
    } catch (e) {
      showCode($("dlgResult"), { status: "error", message: e.message });
    }
  });

  async function setTrack(enabled) {
    try {
      const r = await apiPost({
        flag: 7,
        output_url: state.activeOutput,
        track_enabled: enabled,
      });
      showCode($("dlgResult"), r);
      await refreshStreams();
    } catch (e) {
      showCode($("dlgResult"), { status: "error", message: e.message });
    }
  }
  $("dlgTrackOn").addEventListener("click", () => setTrack(true));
  $("dlgTrackOff").addEventListener("click", () => setTrack(false));

  $("dlgStop").addEventListener("click", async () => {
    if (!confirm("确认停流？")) return;
    try {
      const r = await apiPost({ flag: 1, output_url: state.activeOutput });
      showCode($("dlgResult"), r);
      await refreshStreams();
    } catch (e) {
      showCode($("dlgResult"), { status: "error", message: e.message });
    }
  });

  // boot
  const saved = localStorage.getItem("vp_api_base");
  $("apiBase").value = saved || defaultBase();
  if (location.protocol === "file:") {
    $("fileHint").hidden = false;
  }
  connect();
})();
