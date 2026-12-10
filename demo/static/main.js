/* Phone shell: home screen, app store install flow, assistant bar, and the "under the hood" panel. */
const S = { apps: [], current: null, mode: "B", grammar: true, busy: false };
const $ = (id) => document.getElementById(id);

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
function log(html) { const li = document.createElement("li"); li.innerHTML = html; $("log").prepend(li); }
function kv(el, rows) { el.classList.remove("empty"); el.innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join(""); }
const mb = (b) => (b / 1e6).toFixed(1) + " MB";

async function refresh() {
  const st = await api("/api/state");
  S.apps = st.apps;
  $("badges").innerHTML = `<span class="badge ok">● offline-capable</span><span class="badge">${st.model}</span><span class="badge">${st.threads} CPU threads</span>`;
  if (st.memory_mb) kv($("device"), [["llama-server RAM", st.memory_mb.llama_server + " MB"], ["hypernet + app RAM", st.memory_mb.python + " MB"], ["installed apps", st.apps.filter((a) => a.installed).length]]);
  return st;
}

/* ------------------------------------------------------------------ home */
function home() {
  S.current = null;
  $("assistant").classList.add("hidden");
  const installed = S.apps.filter((a) => a.installed), store = S.apps.filter((a) => !a.installed);
  const filler = [["💬", "Messages"], ["📷", "Camera"], ["🗓️", "Calendar"], ["🎵", "Music"], ["⚙️", "Settings"], ["🗺️", "Maps"]];
  $("view").innerHTML = `<div class="home">
    <h3>Apps</h3>
    <div class="app-grid">${installed.map((a) => `<button class="app-icon" data-app="${a.app_id}"><span class="ic ${APP_STYLE[a.app_id].cls}">${APP_STYLE[a.app_id].e}</span>${a.name}</button>`).join("")}
      ${filler.map(([e, n]) => `<div class="app-icon"><span class="ic gray dim">${e}</span>${n}</div>`).join("")}</div>
    <h3>App Store</h3>
    ${S.apps.map((a) => `<div class="store-card"><span class="ic ${APP_STYLE[a.app_id].cls}">${APP_STYLE[a.app_id].e}</span>
      <div class="meta"><b>${a.name}${a.seen_in_training ? '<span class="tag seen">seen in training</span>' : '<span class="tag new">never seen</span>'}</b>
      <small>${a.description} · ${a.n_tools} tools</small></div>
      <button class="get-btn ${a.installed ? "installed" : ""}" data-get="${a.app_id}">${a.installed ? "OPEN" : "GET"}</button></div>`).join("")}
    ${store.length ? "" : `<p class="muted" style="padding:4px">Every demo app is installed. Adapters are cached by manifest hash, so a reinstall is instant.</p>`}
  </div>`;
  document.querySelectorAll("[data-app]").forEach((b) => (b.onclick = () => openApp(b.dataset.app)));
  document.querySelectorAll("[data-get]").forEach((b) => (b.onclick = () => {
    const a = S.apps.find((x) => x.app_id === b.dataset.get);
    a.installed ? openApp(a.app_id) : installFlow(a);
  }));
}

/* ------------------------------------------------------------------ install */
async function installFlow(app) {
  const ov = $("overlay");
  ov.classList.remove("hidden");
  const tools = app.tools.map((t) => `${t.name}(${t.params.join(", ")})`).join("\n");
  ov.innerHTML = `<div class="sheet"><h4>Installing ${app.name}</h4>
    <p>The app ships only its manifest (${(app.manifest_bytes / 1024).toFixed(1)} KB). The assistant builds its own adapter for it, on this device.</p>
    <div class="manifest-tools">${tools.replace(/\n/g, "<br>")}</div>
    <ol class="steps" id="steps">
      <li class="run"><span class="st">1</span><div>Encode manifest (${app.n_tools} tools)<small>MiniLM embeddings of app, tools and parameters</small></div></li>
      <li><span class="st">2</span><div>Hypernetwork → LoRA adapter<small id="s2">generating…</small></div></li>
      <li><span class="st">3</span><div>Grammar from the manifest<small>tool names, parameter names, types, enums</small></div></li>
      <li><span class="st">4</span><div>Load into llama.cpp<small id="s4">…</small></div></li>
    </ol><button class="primary" id="ok" disabled>Working…</button></div>`;
  const steps = ov.querySelectorAll("#steps li");
  const t0 = performance.now();
  let res;
  try { res = await api("/api/install", { app_id: app.app_id }); }
  catch (e) { ov.querySelector("#ok").textContent = "Install failed: " + e.message; ov.querySelector("#ok").disabled = false; ov.querySelector("#ok").onclick = closeOverlay; return; }
  const ad = res.event.adapters[0];
  const mark = async (i) => { steps[i].classList.remove("run"); steps[i].classList.add("done"); steps[i].querySelector(".st").textContent = "✓"; if (steps[i + 1]) steps[i + 1].classList.add("run"); await sleep(380); };
  await mark(0);
  $("s2").textContent = `rank ${ad.rank} · ${(ad.n_params / 1e6).toFixed(2)}M params · ${mb(ad.bytes)} · ${(ad.hypernet_seconds * 1000).toFixed(0)} ms${ad.cached ? " (cached)" : ""}`;
  await mark(1); await mark(2);
  $("s4").textContent = `${res.event.server_start_seconds.toFixed(2)} s reload with ${S.apps.filter((a) => a.installed).length + 1} adapters`;
  await mark(3);
  const total = ((performance.now() - t0) / 1000).toFixed(1);
  log(`<b>Installed ${app.name}</b>: adapter rank ${ad.rank}, ${mb(ad.bytes)}, hypernet ${(ad.hypernet_seconds * 1000).toFixed(0)} ms, total ${res.event.total_seconds.toFixed(2)} s`);
  const ok = ov.querySelector("#ok");
  ok.disabled = false; ok.textContent = `Open ${app.name}  ·  ready in ${res.event.total_seconds.toFixed(1)} s`;
  ok.onclick = async () => { closeOverlay(); await refresh(); openApp(app.app_id); };
}
function closeOverlay() { $("overlay").classList.add("hidden"); $("overlay").innerHTML = ""; }

/* ------------------------------------------------------------------ app + assistant */
function openApp(id) {
  S.current = id;
  const ui = APP_UI[id];
  ui.render($("view"));
  $("assistant").classList.remove("hidden");
  $("bubble").classList.add("hidden");
  $("chips").innerHTML = ui.chips.map((c) => `<button class="chip">${c}</button>`).join("");
  $("chips").querySelectorAll(".chip").forEach((c) => (c.onclick = () => { $("ask-input").value = c.textContent; ask(); }));
  const a = S.apps.find((x) => x.app_id === id);
  if (a && a.adapter) kv($("adapter"), [["app", a.name], ["trained on it?", a.seen_in_training ? "yes" : "<b style='color:#f5b74e'>never seen</b>"], ["rank", a.adapter.rank], ["size", mb(a.adapter.bytes)], ["params", (a.adapter.n_params / 1e6).toFixed(2) + "M"], ["hypernet", (a.adapter.hypernet_seconds * 1000).toFixed(0) + " ms"]]);
}

async function ask() {
  const text = $("ask-input").value.trim();
  if (!text || S.busy || !S.current) return;
  S.busy = true;
  const b = $("bubble");
  b.classList.remove("hidden");
  b.innerHTML = `<span class="dots">Thinking on-device</span>`;
  try {
    const r = await api("/api/ask", { app_id: S.current, text, mode: S.mode, grammar: S.grammar });
    showHood(r);
    if (!r.call) { b.innerHTML = `<span class="err">Couldn't turn that into an app action.</span>`; return; }
    const args = Object.entries(r.call.arguments || {}).map(([k, v]) => `<span class="arg">${k}</span>=${esc(JSON.stringify(v))}`).join(", ");
    b.innerHTML = `<span class="fn">${r.call.name}</span>(${args})<br><span style="opacity:.6">${r.timings.wall_ms.toFixed(0)} ms on CPU · ${r.prompt_tokens ?? "?"} new prompt tokens</span>`;
    $("ask-input").value = "";
    await APP_UI[S.current].apply(r.call);
  } catch (e) {
    b.innerHTML = `<span class="err">Error: ${esc(e.message)}</span>`;
  } finally { S.busy = false; }
}

function showHood(r) {
  const tc = r.token_counts, max = Math.max(tc.A, tc.B, tc.C);
  const label = { A: "A · full JSON schemas", B: "B · signatures", C: "C · no tool info" };
  $("tokens").classList.remove("empty");
  $("tokens").innerHTML = ["A", "B", "C"].map((m) => `<div class="bar ${m === r.mode ? "cur" : ""}"><span>${label[m]}</span>
    <div class="track"><div class="fill" style="width:${(100 * tc[m] / max).toFixed(1)}%"></div></div><span class="num">${tc[m]}</span></div>`).join("")
    + `<div class="note">This request used <b>${tc[r.mode]}</b> prompt tokens: <b>${(tc.A / tc[r.mode]).toFixed(1)}×</b> fewer than putting the app's full tool schemas in the prompt.</div>`;
  $("call-json").classList.remove("empty");
  $("call-json").innerHTML = r.call ? hl(JSON.stringify(r.call, null, 2)) : `<span class="b">no valid call</span>\n${esc(r.raw)}`;
  const t = r.timings;
  kv($("latency"), [["prompt", t.prompt_ms.toFixed(0) + " ms"], ["generate", t.gen_ms.toFixed(0) + " ms"], ["tokens out", t.gen_tokens], ["speed", t.gen_tok_per_s + " tok/s"], ["total", "<b>" + t.wall_ms.toFixed(0) + " ms</b>"]]);
  if (r.memory_mb) kv($("device"), [["llama-server RAM", r.memory_mb.llama_server + " MB"], ["hypernet + app RAM", r.memory_mb.python + " MB"], ["installed apps", S.apps.filter((a) => a.installed).length]]);
  log(`<b>${S.current}</b> [${r.mode}${r.grammar ? "+G" : ""}] “${esc(r.request)}” → ${r.call ? r.call.name : "none"} (${t.wall_ms.toFixed(0)} ms)`);
}
function hl(s) {
  return esc(s).replace(/(&quot;[^&]*?&quot;)(\s*:)?|\b(-?\d+(?:\.\d+)?)\b|\b(true|false|null)\b/g, (m, str, colon, num, lit) =>
    str ? (colon ? `<span class="k">${str}</span>${colon}` : `<span class="s">${str}</span>`) : num ? `<span class="n">${num}</span>` : `<span class="b">${lit}</span>`);
}

/* ------------------------------------------------------------------ wiring */
$("ask-form").onsubmit = (e) => { e.preventDefault(); ask(); };
$("home-btn").onclick = () => { refresh().then(home); };
$("grammar").onchange = (e) => { S.grammar = e.target.checked; log(`grammar <b>${S.grammar ? "on" : "off"}</b>`); };
document.querySelectorAll("#mode-seg button").forEach((b) => (b.onclick = () => {
  S.mode = b.dataset.mode;
  document.querySelectorAll("#mode-seg button").forEach((x) => x.classList.toggle("on", x === b));
  log(`prompt mode <b>${S.mode}</b>`);
}));
setInterval(() => { const d = new Date(); $("clock").textContent = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" }).replace(/ [AP]M/, ""); }, 10000);
refresh().then((st) => { home(); (st.history || []).forEach((h) => h.apps && h.apps.length && log(`<b>Boot</b>: installed ${h.apps.join(", ")} in ${h.total_seconds}s`)); });
