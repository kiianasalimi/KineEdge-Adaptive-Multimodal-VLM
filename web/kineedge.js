"use strict";
// KineEdge unified demo: Setup → Teach → Confirm → Practice → Summary.
const $ = id => document.getElementById(id);
const wait = ms => new Promise(r => setTimeout(r, ms));
const video = $("video"), overlay = $("overlay"), grab = document.createElement("canvas");
const STEPS = ["setup", "teach", "confirm", "practice", "summary"];
const S = { health: null, source: null, stream: null, fileUrl: null, session: null, reps: 1, decision: null,
            teachId: null, reference: null, lastSaid: "", busy: false };

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(typeof body.detail === "string" ? body.detail : `Request failed (${r.status})`), { status: r.status });
  return body;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
const show = (pre, obj) => { $(pre).textContent = obj == null ? "—" : JSON.stringify(obj, null, 2); };
function error(msg) { $("error").hidden = !msg; $("error").textContent = msg || ""; }
function el(tag, text, cls) { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; }
function button(text, cls, fn) { const b = el("button", text, "btn " + (cls || "")); b.onclick = fn; return b; }
function say(text) {
  if (!text || text === S.lastSaid) return;
  S.lastSaid = text;
  if ($("speak").checked && "speechSynthesis" in window) { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text)); }
}

// ---------- navigation ----------
function go(step) {
  STEPS.forEach(s => { $(s).hidden = s !== step; });
  const i = STEPS.indexOf(step);
  document.querySelectorAll(".steps li").forEach((li, k) => { li.classList.toggle("on", k === i); li.classList.toggle("done", k < i); });
  $("main").classList.toggle("no-stage", step === "confirm" || step === "summary");
  error(""); S.lastSaid = "";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ---------- system status ----------
async function checkHealth() {
  let h;
  try { h = await api("/api/health"); } catch (e) { setStatus("bad", "Server not reachable"); return; }
  S.health = h; show("techHealth", h);
  $("chkPose").className = h.pose_ready ? "ok" : "bad";
  const dev = h.product_mode === "development", qwenOk = h.vlm_status !== "unavailable" && !dev;
  $("chkQwen").className = qwenOk ? "ok" : "bad";
  $("qwenSmall").textContent = dev ? "Switched off (development mode)" : qwenOk ? `Qwen vision model · ${h.vlm_model || "ready"}` : "Qwen vision model is not available";
  $("qwenHelp").hidden = qwenOk || dev || !h.vlm_help;
  if (h.vlm_help) {
    $("qwenHelpMsg").textContent = h.vlm_help.message;
    $("qwenSteps").replaceChildren(...(h.vlm_help.steps || []).map(s => el("li", s)));
  }
  if (!h.pose_ready) setStatus("bad", "Movement tracking unavailable");
  else if (dev) setStatus("warn", "Development mode");
  else if (!qwenOk) setStatus("warn", "Qwen not ready");
  else setStatus("ok", "Ready · runs on this computer");
  updateSetup();
}
function setStatus(kind, text) { $("statusDot").className = "dot " + kind; $("statusText").textContent = text; }

// ---------- camera / video file ----------
async function release() {
  await stopSession();
  if (S.stream) S.stream.getTracks().forEach(t => t.stop());
  if (S.fileUrl) URL.revokeObjectURL(S.fileUrl);
  S.stream = S.fileUrl = S.source = null;
  video.pause(); video.removeAttribute("src"); video.srcObject = null;
  $("stageEmpty").hidden = false; $("replayTag").hidden = true; clearOverlay();
}
function sourceReady(kind) {
  S.source = kind;
  $("stageEmpty").hidden = true; $("replayTag").hidden = kind !== "replay";
  $("stage").classList.toggle("mirror", kind === "camera");
  if (video.videoWidth) $("stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  updateSetup(); preview();
}
function needConsent() { if ($("consent").checked) return false; error("Please tick the consent box first."); return true; }
$("camBtn").onclick = async () => {
  if (needConsent()) return;
  await release(); error("");
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    video.srcObject = S.stream; await video.play(); sourceReady("camera");
  } catch (e) { error(`Camera unavailable (${e.name}). Allow camera access and close other apps using the camera, or use a video file.`); }
};
$("fileBtn").onclick = () => { if (!needConsent()) $("file").click(); };
$("file").onchange = async () => {
  const f = $("file").files[0]; if (!f) return;
  await release(); error("");
  S.fileUrl = URL.createObjectURL(f); video.src = S.fileUrl;
  video.onloadeddata = () => { video.onloadeddata = null; video.currentTime = 0; sourceReady("replay"); };
  video.onerror = () => error("This browser cannot play that video file.");
  $("file").value = "";
};
$("consent").onchange = () => { updateSetup(); if (!$("consent").checked) release(); else preview(); };
document.querySelectorAll(".seg button").forEach(b => b.onclick = () => {
  S.reps = +b.dataset.reps;
  document.querySelectorAll(".seg button").forEach(x => x.setAttribute("aria-checked", String(x === b)));
});
$("recheck").onclick = checkHealth;

function updateSetup() {
  const h = S.health, consent = $("consent").checked;
  const poseOk = h && h.pose_ready, qwenOk = h && (h.product_mode === "development" || h.vlm_status !== "unavailable");
  $("teachBtn").disabled = !(consent && S.source && poseOk);
  $("setupHint").textContent = !consent ? "Tick the consent box to begin." : !S.source ? "Start the camera or choose a video file."
    : !poseOk ? "Movement tracking is not available." : !qwenOk ? "Qwen is not ready yet. You can teach now, but confirming needs Qwen." : "";
  $("bodyCheck").hidden = !S.source;
  loadSaved();
}

// ---------- frame loop ----------
function jpeg(canvas) {  // synchronous: toBlob can stall to about one frame per second
  const raw = atob(canvas.toDataURL("image/jpeg", 0.8).split(",")[1]), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Blob([bytes], { type: "image/jpeg" });
}
async function openSession(body, kind) {
  const { session_id } = await post("/api/session", { consent: true, ...body });
  return { id: session_id, kind, t0: performance.now(), lastT: -1, onFrame: null };
}
async function stopSession() {
  const s = S.session; S.session = null;
  if (s && s.kind !== "teach") { try { await post(`/api/session/${s.id}/stop`); } catch (_) {} }
}
async function loop(s) {
  while (S.session === s) {
    const began = performance.now();
    const replayIdle = S.source === "replay" && (video.paused || video.ended);
    if (video.videoWidth && !replayIdle) {
      const t = Math.round(S.source === "replay" ? video.currentTime * 1000 : performance.now() - s.t0);
      if (t > s.lastT) {
        s.lastT = t;
        const scale = Math.min(1, 640 / video.videoWidth);
        grab.width = Math.round(video.videoWidth * scale); grab.height = Math.round(video.videoHeight * scale);
        grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
        try {
          const res = await api(`/api/session/${s.id}/frame?t_ms=${t}`, { method: "POST", body: jpeg(grab), signal: AbortSignal.timeout(5000) });
          if (S.session === s) { drawSkeleton(res.landmarks); bodyCheck(res.body); show("techFrame", { ...res, landmarks: `${(res.landmarks || []).length} points` }); s.onFrame && s.onFrame(res); }
        } catch (e) {
          if (S.session !== s) return;
          if (e.status !== 409) { error("Frame processing failed: " + e.message); S.session = null; return; }
        }
      }
    }
    if (S.source === "replay" && video.ended && s.onEnded) { s.onEnded(); return; }
    await wait(Math.max(5, 1000 / 15 - (performance.now() - began)));
  }
}
async function preview() {
  if (!S.source || S.session || !$("consent").checked || $("setup").hidden) return;
  try {
    const s = await openSession({ mode: "preview", side: "left" }, "preview");
    if (S.session || !S.source) { post(`/api/session/${s.id}/stop`).catch(() => {}); return; }
    S.session = s; loop(s);
  } catch (e) { /* preview is a convenience; ignore */ }
}

// ---------- skeleton overlay ----------
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32], [0, 11], [0, 12]];
function clearOverlay() { overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height); }
function drawSkeleton(lm) {
  const w = overlay.width = video.videoWidth || 640, h = overlay.height = video.videoHeight || 360, g = overlay.getContext("2d");
  g.clearRect(0, 0, w, h);
  if (!lm || !lm.length) return;
  const ok = i => lm[i] && lm[i][2] > 0.5, lw = Math.max(3, w / 220);
  g.lineCap = "round"; g.lineWidth = lw; g.strokeStyle = "rgba(184, 168, 255, .95)";
  BONES.forEach(([a, b]) => { if (ok(a) && ok(b)) { g.beginPath(); g.moveTo(lm[a][0] * w, lm[a][1] * h); g.lineTo(lm[b][0] * w, lm[b][1] * h); g.stroke(); } });
  g.fillStyle = "#fff";
  [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28].forEach(i => { if (ok(i)) { g.beginPath(); g.arc(lm[i][0] * w, lm[i][1] * h, lw * 1.3, 0, 7); g.fill(); } });
}
function bodyCheck(body) {
  if (!body) return;
  document.querySelectorAll("#bodyCheck span").forEach(s => s.classList.toggle("in", !!body[s.dataset.part]));
}

// ---------- countdown ----------
async function countdown(token, n = 3) {
  for (let k = n; k > 0; k--) {
    if (S.token !== token) return false;
    $("countdown").hidden = false; $("countdown").textContent = k; await wait(1000);
  }
  $("countdown").hidden = true;
  return S.token === token;
}
async function startReplay() { if (S.source === "replay") { video.currentTime = 0; await video.play(); } }

// ---------- 2. Teach ----------
$("teachBtn").onclick = startTeach;
async function startTeach() {
  if (needConsent() || !S.source) return;
  const token = S.token = {};
  await stopSession();
  go("teach");
  $("teachSeen").textContent = "0"; $("teachTarget").textContent = S.reps; $("teachSay").textContent = "Get ready";
  if (S.source === "camera" && !(await countdown(token))) return;
  try {
    const s = await openSession({ mode: "teach", reps: S.reps }, "teach");
    if (S.token !== token) return;
    S.session = s; S.teachId = s.id;
    s.onFrame = r => {
      $("teachSeen").textContent = r.reps_seen ?? 0;
      $("teachSay").textContent = r.feedback ? r.feedback.text : "";
      if (r.feedback && /READY|DONE|NO_PERSON/.test(r.feedback.code)) say(r.feedback.text);
      if (r.finished) finishTeach(s);
    };
    s.onEnded = () => finishTeach(s);
    await startReplay();
    loop(s);
  } catch (e) { error(e.message); }
}
$("teachDone").onclick = () => { if (S.session && S.session.kind === "teach") finishTeach(S.session); };
$("teachCancel").onclick = async () => { S.token = null; $("countdown").hidden = true; await stopTeach(); backToSetup(); };
async function stopTeach() { const s = S.session; S.session = null; if (S.source === "replay") video.pause(); if (s) post(`/api/session/${s.id}/stop`).catch(() => {}); }
async function finishTeach(s) {
  if (S.session !== s) return;
  S.session = null;
  if (S.source === "replay") video.pause();
  understand(false);
}

// ---------- 3. Confirm ----------
async function understand(retry) {
  go("confirm");
  $("thinking").hidden = false; $("decision").hidden = true;
  const keepAlive = setInterval(() => api(`/api/session/${S.teachId}/understand`).catch(() => {}), 30000);
  let d;
  try { d = await post(`/api/session/${S.teachId}/understand${retry ? "?retry=true" : ""}`); }
  catch (e) { clearInterval(keepAlive); renderDecision({ status: "error", message: e.message, options: [], next_step: "teach_again" }); return; }
  clearInterval(keepAlive);
  renderDecision(d);
}
const TAGS = { agreed: ["Recognised", "ok"], conflict: ["Please choose", ""], unsupported: ["Not supported yet", "warn"],
               unclear_framing: ["Camera position", "warn"], vlm_unavailable: ["Qwen not available", "warn"], error: ["Something went wrong", "warn"] };
function renderDecision(d) {
  S.decision = d; show("techDecision", d.vlm ? { ...d, vlm: { ...d.vlm, image: d.vlm.image ? "(keyframe strip)" : null } } : d);
  $("thinking").hidden = true; $("decision").hidden = false;
  const img = d.vlm && d.vlm.image;
  $("stripFig").hidden = !img; if (img) $("strip").src = img;
  $("stripCap").textContent = d.status === "vlm_unavailable" ? "Key moments: start, furthest point, end" : "What Qwen looked at: start, furthest point, end";
  document.querySelector(".decision").classList.toggle("solo", !img);
  const [tag, cls] = TAGS[d.status] || [d.status, ""];
  $("verdictTag").textContent = d.development_mode ? tag + " · development mode" : tag;
  $("verdictTag").className = "tag " + cls;
  $("verdictMsg").textContent = d.message || "";
  const steps = d.status === "vlm_unavailable" && d.vlm && d.vlm.steps;
  $("verdictSteps").hidden = !steps; $("verdictSteps").replaceChildren(...(steps || []).map(s => el("li", s)));
  say(d.message);

  const choices = $("choices"), actions = $("confirmActions");
  choices.replaceChildren(); actions.replaceChildren();
  const teachAgain = button("Teach again", "ghost", backToSetup);
  if (d.status === "agreed" && d.options.length) {
    const o = d.options[0];
    actions.append(button("Confirm and save", "primary", () => save(o)), teachAgain);
  } else if (d.status === "conflict" && d.options.length) {
    choices.append(el("p", "Which one did you do?", "label"));
    d.options.forEach(o => choices.append(button(o.text, "", () => save(o))));
    actions.append(teachAgain);
  } else if (d.status === "vlm_unavailable" && !d.development_mode) {
    actions.append(button("Try again", "primary", () => understand(true)), teachAgain);
  } else {
    actions.append(button("Teach again", "primary", backToSetup));
  }
  if (d.development_mode && d.status !== "agreed") {
    const manual = (d.evidence || []).filter(e => e.supported);
    if (manual.length) {
      choices.append(el("p", "Development mode: choose the movement yourself", "label"));
      manual.forEach(e => choices.append(button(`${e.exercise_id.replace(/_/g, " ")} · ${e.side}`, "", () => save(e))));
    } else if (d.status === "vlm_unavailable") {
      $("verdictMsg").textContent = "No complete repetition of a supported movement was found. Start still, do the movement, return to the start, then hold still.";
    }
  }
}
async function save(o) {
  if (S.busy) return; S.busy = true;
  try {
    const r = await post(`/api/session/${S.teachId}/confirm`, { exercise_id: o.exercise_id, side: o.side });
    S.reference = r.reference;
    say("Saved. Let's practise.");
    startPractice(r.reference.reference_id);
  } catch (e) { error(e.message); }
  finally { S.busy = false; }
}

// ---------- 4. Practice ----------
async function startPractice(refId) {
  if (!S.source) { backToSetup(); error("Start the camera or choose a video file to practise."); return; }
  const token = S.token = {};
  await stopSession();
  const ref = (await api("/api/references").catch(() => ({ references: [] }))).references.find(r => r.reference_id === refId) || S.reference || {};
  S.reference = { ...ref, reference_id: refId };
  go("practice");
  $("pracName").textContent = `Practice · ${ref.exercise_name || ref.label || "your movement"}${ref.side ? " · " + ref.side : ""}`;
  $("pracCount").textContent = "0"; $("pracSay").textContent = "Get ready"; $("meterFill").style.width = "0";
  if (S.source === "camera" && !(await countdown(token))) return;
  try {
    const s = await openSession({ mode: "practice", scheduler: "adaptive", reference_id: refId }, "practice");
    if (S.token !== token) { post(`/api/session/${s.id}/stop`).catch(() => {}); return; }
    S.session = s; S.practiceId = s.id;
    s.onFrame = r => {
      $("pracCount").textContent = r.rep_count;
      const text = r.feedback ? r.feedback.text.replace(/\s*\(.*$/, ".") : "";
      $("pracSay").textContent = text;
      if (r.last_rep && r.last_rep.index !== s.saidRep) { s.saidRep = r.last_rep.index; say(text); }
      meter(r);
    };
    s.onEnded = () => finishPractice();
    await startReplay();
    loop(s);
  } catch (e) { error(e.message); }
}
function meter(r) {
  const th = r.thresholds, a = r.observed_angle_deg, peak = r.reference_peak_deg;
  if (!th || a == null || peak == null || peak === th.start) { $("meterFill").style.width = "0"; return; }
  const frac = Math.max(0, Math.min(1.2, (a - th.start) / (peak - th.start)));
  $("meterFill").style.width = (frac / 1.2 * 100) + "%";
}
$("pracFinish").onclick = finishPractice;
async function finishPractice() {
  const id = S.practiceId; if (!id) return;
  S.practiceId = null; S.session = null; S.token = null; $("countdown").hidden = true;
  if (S.source === "replay") video.pause();
  let out;
  for (let i = 0; ; i++) {
    try { out = await post(`/api/session/${id}/finish`); break; }
    catch (e) { if (i > 3) { error(e.message); backToSetup(); return; } await wait(200); }
  }
  renderSummary(out.summary);
}

// ---------- 5. Summary ----------
function renderSummary(sum) {
  show("techSummary", sum);
  go("summary"); clearOverlay();
  const n = sum.rep_count;
  $("sumTitle").textContent = n ? `${n} repetition${n === 1 ? "" : "s"} done` : "No repetitions counted";
  $("sumLead").textContent = n ? "Each repetition compared with your own reference." :
    "Try again with your whole body in view, and return to the start position after each movement.";
  $("sumReps").replaceChildren(...(sum.reps || []).map(r => {
    const li = el("li");
    li.append(el("b", `Rep ${r.index}`));
    if (!r.assessable) { li.append(el("span", "Seen, but not enough data to compare"), el("span", "", "t")); return li; }
    const d = r.peak_delta_deg, close = Math.abs(d) < 5;
    li.append(el("span", close ? "Close to your reference" : d < 0 ? "Less than your reference" : "More than your reference"),
              el("span", `${d > 0 ? "+" : ""}${Math.round(d)}° · ${(r.duration_ms / 1000).toFixed(1)} s (ref ${(r.reference_duration_ms / 1000).toFixed(1)} s)`, "t"));
    return li;
  }));
  say($("sumTitle").textContent);
}
$("againBtn").onclick = () => S.reference && startPractice(S.reference.reference_id);
$("newBtn").onclick = backToSetup;

// ---------- setup: saved movements ----------
async function loadSaved() {
  let list = [];
  try { list = (await api("/api/references")).references || []; } catch (_) {}
  $("saved").hidden = !list.length;
  $("savedList").replaceChildren(...list.slice(0, 6).map(r => {
    const li = el("li"), info = el("div");
    info.append(el("b", r.label || r.exercise_name), el("small", `${r.exercise_name} · ${r.side} · ${new Date(r.created_at).toLocaleDateString()}`));
    const b = button("Practise", "small", () => { if (!needConsent() && S.source) startPractice(r.reference_id); else if (!S.source) error("Start the camera or choose a video file first."); });
    li.append(info, b); return li;
  }));
}
function backToSetup() {
  S.token = null; $("countdown").hidden = true;
  stopSession().then(() => { go("setup"); clearOverlay(); updateSetup(); preview(); });
}

window.addEventListener("pagehide", () => { if (S.session) navigator.sendBeacon && navigator.sendBeacon(`/api/session/${S.session.id}/stop`); });
go("setup");
checkHealth();
