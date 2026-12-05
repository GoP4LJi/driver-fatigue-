/**
 * Browser-compatible frontend controller for Driver Fatigue & Distraction Detection.
 *
 * Architecture:
 * - Captures webcam frames locally in the browser using navigator.mediaDevices.getUserMedia().
 * - Runs MediaPipe FaceLandmarker in the browser via @mediapipe/tasks-vision (WASM/WebGL).
 * - Renders horizontally mirrored preview + landmark contours on <canvas>.
 * - Sends unmirrored compact landmark coordinates to FastAPI (/api/analyze/landmarks).
 * - Also includes a Demo Simulation mode calling /api/analyze/features so users can
 *   verify ALERT / DROWSY / DISTRACTED transitions even without a webcam.
 */

const MEDIAPIPE_VISION_CDN =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";
const MEDIAPIPE_WASM_CDN =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MEDIAPIPE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// Minimal landmark indices consumed by backend EyeDetector, MouthDetector, HeadPoseEstimator
const REQUIRED_INDICES = [
  1, 13, 14, 33, 61, 78, 133, 144, 153, 158, 160, 199,
  263, 291, 308, 362, 373, 380, 385, 387,
];

const LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398];
const RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const MOUTH_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];

const DEFAULT_THRESHOLDS = {
  ear_threshold: 0.21,
  mar_threshold: 0.60,
  head_pitch_threshold: 20,
  head_yaw_threshold: 25,
  head_roll_threshold: 22,
  ear_consec_frames: 10,
  distraction_consec_frames: 12,
};

const state = {
  sessionId: `web-${crypto.randomUUID().slice(0, 8)}`,
  cameraActive: false,
  demoActive: false,
  demoScenario: "alert",
  demoTimerId: null,
  stream: null,
  faceLandmarker: null,
  rafId: null,
  inFlight: false,
  lastApiCallMs: 0,
  lastVideoTime: -1,
  fpsWindow: [],
  counters: null,
  audioMuted: false,
  lastAudioAtMs: 0,
  audioCtx: null,
  sessionStartMs: Date.now(),
  stateChangedAtMs: Date.now(),
  currentDriverState: "ALERT",
  dwellTotalsMs: { ALERT: 0, DROWSY: 0, DISTRACTED: 0 },
  totalFrames: 0,
  detectedFrames: 0,
  history: [], // bounded to 120 samples
  alerts: [],  // bounded to 200 entries
  thresholds: { ...DEFAULT_THRESHOLDS },
};

// DOM References
const el = {
  badgeApi: document.getElementById("badge-api"),
  badgeMode: document.getElementById("badge-mode"),
  badgeCam: document.getElementById("badge-cam"),
  badgeAudio: document.getElementById("badge-audio"),
  clock: document.getElementById("header-clock"),
  globalAlert: document.getElementById("global-alert-banner"),
  globalAlertText: document.getElementById("global-alert-text"),

  btnStartCam: document.getElementById("btn-start-cam"),
  btnStopCam: document.getElementById("btn-stop-cam"),
  btnDemoToggle: document.getElementById("btn-demo-toggle"),
  btnScreenshot: document.getElementById("btn-screenshot"),
  btnTestAudio: document.getElementById("btn-test-audio"),
  btnResetSession: document.getElementById("btn-reset-session"),
  btnExportCsv: document.getElementById("btn-export-csv"),
  btnClearHistory: document.getElementById("btn-clear-history"),
  btnRefreshHealth: document.getElementById("btn-refresh-health"),
  btnResetDefaults: document.getElementById("btn-reset-defaults"),

  chkLandmarks: document.getElementById("chk-landmarks"),
  chkAudioMute: document.getElementById("chk-audio-mute"),

  video: document.getElementById("webcam-video"),
  canvas: document.getElementById("overlay-canvas"),
  placeholder: document.getElementById("video-placeholder"),
  noFacePill: document.getElementById("no-face-pill"),
  demoBar: document.getElementById("demo-bar"),

  stateCard: document.getElementById("driver-state-card"),
  stateValue: document.getElementById("state-value"),
  stateReason: document.getElementById("state-reason"),
  stateConfidence: document.getElementById("state-confidence"),
  stateArbitration: document.getElementById("state-arbitration"),
  stateDwell: document.getElementById("state-dwell"),
  stateFace: document.getElementById("state-face"),
  calibrationStatus: document.getElementById("calibration-status"),
  cntEye: document.getElementById("cnt-eye"),
  cntYawn: document.getElementById("cnt-yawn"),
  cntDistract: document.getElementById("cnt-distract"),

  metricEar: document.getElementById("metric-ear"),
  metricMar: document.getElementById("metric-mar"),
  metricPitch: document.getElementById("metric-pitch"),
  metricYaw: document.getElementById("metric-yaw"),
  metricRoll: document.getElementById("metric-roll"),
  metricFps: document.getElementById("metric-fps"),

  statDuration: document.getElementById("stat-duration"),
  statAlertTime: document.getElementById("stat-alert-time"),
  statDrowsyTime: document.getElementById("stat-drowsy-time"),
  statDistractedTime: document.getElementById("stat-distracted-time"),
  statTotalAlerts: document.getElementById("stat-total-alerts"),
  statDetectionRate: document.getElementById("stat-detection-rate"),

  chartEarMar: document.getElementById("chart-ear-mar"),
  chartPose: document.getElementById("chart-pose"),
  alertTableBody: document.getElementById("alert-table-body"),
  healthJson: document.getElementById("health-json"),
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function formatDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const secs = String(totalSec % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function setBadge(node, text, level) {
  node.textContent = text;
  node.className = `status-badge status-${level}`;
}

async function fetchJson(url, options = {}, timeoutMs = 6000) {
  const response = await fetch(url, {
    ...options,
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} from ${url}`);
  }
  return await response.json();
}

// ---------------------------------------------------------------------------
// Web Audio API alert chime
// ---------------------------------------------------------------------------

function playWarningTone(driverState) {
  if (state.audioMuted) return;
  const now = Date.now();
  if (now - state.lastAudioAtMs < 3000) return;
  state.lastAudioAtMs = now;

  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!state.audioCtx) {
      state.audioCtx = new AudioCtx();
    }
    if (state.audioCtx.state === "suspended") {
      state.audioCtx.resume().catch(() => {});
    }
    const osc = state.audioCtx.createOscillator();
    const gain = state.audioCtx.createGain();
    osc.type = driverState === "DROWSY" ? "sine" : "triangle";
    osc.frequency.value = driverState === "DROWSY" ? 660 : 880;
    gain.gain.setValueAtTime(0.08, state.audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, state.audioCtx.currentTime + 0.35);
    osc.connect(gain);
    gain.connect(state.audioCtx.destination);
    osc.start();
    osc.stop(state.audioCtx.currentTime + 0.36);
  } catch {
    // Audio playback blocked or unavailable in browser
  }
}

// ---------------------------------------------------------------------------
// Navigation Tabs
// ---------------------------------------------------------------------------

function setupTabs() {
  const tabs = document.querySelectorAll(".nav-tab");
  const panels = document.querySelectorAll(".tab-panel");

  for (const tab of tabs) {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      for (const t of tabs) {
        const active = t.dataset.tab === target;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
      }
      for (const p of panels) {
        const active = p.id === `panel-${target}`;
        p.classList.toggle("is-active", active);
        p.hidden = !active;
      }
      if (target === "analytics") {
        renderCharts();
        renderAnalyticsStats();
      }
    });
  }
}

// ---------------------------------------------------------------------------
// API Health & Config
// ---------------------------------------------------------------------------

async function checkApiHealth() {
  try {
    const health = await fetchJson("/api/health");
    setBadge(el.badgeApi, `API: Online (${health.runtime})`, "ok");
    const modeLabel = health.ml_model_loaded ? "Hybrid ML + Rules" : "Rule-Only Fallback";
    setBadge(el.badgeMode, `Mode: ${modeLabel}`, health.ml_model_loaded ? "ok" : "warn");
    el.stateArbitration.textContent = modeLabel;
    el.healthJson.textContent = JSON.stringify(health, null, 2);
  } catch (err) {
    setBadge(el.badgeApi, "API: Offline", "error");
    el.healthJson.textContent = `Health check failed: ${err.message}`;
  }
}

// ---------------------------------------------------------------------------
// Result application & Analytics updates
// ---------------------------------------------------------------------------

function applyAnalysisResponse(data, clientFps = 0) {
  const now = Date.now();
  const prev = state.currentDriverState;
  const next = data.driver_state || "ALERT";
  const features = data.features || {};
  const telemetry = data.rule_telemetry || {};
  const calibration = data.calibration || {};

  // Accumulate state dwell time
  const delta = now - state.stateChangedAtMs;
  state.dwellTotalsMs[prev] = (state.dwellTotalsMs[prev] || 0) + delta;
  if (next !== prev) {
    state.currentDriverState = next;
    state.stateChangedAtMs = now;

    if (next !== "ALERT") {
      state.alerts.push({
        time: new Date(now).toLocaleTimeString(),
        state: next,
        ear: Number(features.average_ear || 0),
        mar: Number(features.mar || 0),
        pitch: Number(features.pitch || 0),
        yaw: Number(features.yaw || 0),
        trigger: data.trigger_reason || next,
      });
      if (state.alerts.length > 200) {
        state.alerts.shift();
      }
      renderAlertTable();
      playWarningTone(next);
    }
  } else {
    state.stateChangedAtMs = now;
    if (next !== "ALERT") {
      playWarningTone(next);
    }
  }

  state.counters = data.counters || null;
  state.totalFrames += 1;
  if (features.face_detected) {
    state.detectedFrames += 1;
  }

  // Record bounded history for charts
  state.history.push({
    ear: Number(features.average_ear || 0),
    mar: Number(features.mar || 0),
    pitch: Number(features.pitch || 0),
    yaw: Number(features.yaw || 0),
    roll: Number(features.roll || 0),
    state: next,
  });
  if (state.history.length > 120) {
    state.history.shift();
  }

  // Update State Card
  el.stateCard.className = `card state-card state-${next.toLowerCase()}`;
  el.stateValue.textContent = next;
  el.stateReason.textContent = data.trigger_reason || "Monitoring active.";
  el.stateConfidence.textContent =
    data.confidence !== undefined ? `${(Number(data.confidence) * 100).toFixed(1)}%` : "—";
  el.stateArbitration.textContent =
    data.arbitration_method === "rule_fallback" ? "Rule-Only Fallback" : data.arbitration_method;
  el.stateFace.textContent = features.face_detected ? "Detected" : "Not Detected";
  el.noFacePill.hidden = Boolean(features.face_detected);

  // Banner
  if (next === "DROWSY") {
    el.globalAlert.hidden = false;
    el.globalAlert.className = "alert-banner is-drowsy";
    el.globalAlertText.textContent = `DROWSY ALERT: ${data.trigger_reason || "Fatigue detected"}`;
  } else if (next === "DISTRACTED") {
    el.globalAlert.hidden = false;
    el.globalAlert.className = "alert-banner";
    el.globalAlertText.textContent = `DISTRACTION ALERT: ${data.trigger_reason || "Head pose deviation"}`;
  } else {
    el.globalAlert.hidden = true;
  }

  // Calibration & counters
  if (calibration.calibrated) {
    el.calibrationStatus.textContent = `Ready (EAR th: ${calibration.recommended_ear_threshold ?? "default"})`;
  } else {
    const pct = Math.round(Number(calibration.progress || 0) * 100);
    el.calibrationStatus.textContent = pct > 0 ? `Warming up (${pct}%)` : "Not calibrated";
  }

  el.cntEye.textContent = String(telemetry.closed_eyes_counter ?? 0);
  el.cntYawn.textContent = String(telemetry.yawn_counter ?? 0);
  el.cntDistract.textContent = String(telemetry.distraction_counter ?? 0);

  // Metrics strip
  el.metricEar.textContent = Number(features.average_ear || 0).toFixed(3);
  el.metricMar.textContent = Number(features.mar || 0).toFixed(3);
  el.metricPitch.textContent = `${Number(features.pitch || 0).toFixed(1)}°`;
  el.metricYaw.textContent = `${Number(features.yaw || 0).toFixed(1)}°`;
  el.metricRoll.textContent = `${Number(features.roll || 0).toFixed(1)}°`;
  el.metricFps.textContent = clientFps.toFixed(1);

  renderAnalyticsStats();
  if (!document.getElementById("panel-analytics").hidden) {
    renderCharts();
  }
}

function renderAnalyticsStats() {
  const totalMs = Date.now() - state.sessionStartMs;
  el.statDuration.textContent = formatDuration(totalMs);
  el.statAlertTime.textContent = formatDuration(state.dwellTotalsMs.ALERT);
  el.statDrowsyTime.textContent = formatDuration(state.dwellTotalsMs.DROWSY);
  el.statDistractedTime.textContent = formatDuration(state.dwellTotalsMs.DISTRACTED);
  el.statTotalAlerts.textContent = String(state.alerts.length);
  const detRate = state.totalFrames > 0 ? (state.detectedFrames / state.totalFrames) * 100 : 0;
  el.statDetectionRate.textContent = `${detRate.toFixed(0)}%`;
}

// ---------------------------------------------------------------------------
// SVG Charts (dependency-free)
// ---------------------------------------------------------------------------

function buildPolylinePoints(values, minVal, maxVal, width, height, pad) {
  if (values.length === 0) return "";
  const usableW = width - pad * 2;
  const usableH = height - pad * 2;
  const span = Math.max(1e-6, maxVal - minVal);
  return values
    .map((val, i) => {
      const x = pad + (values.length === 1 ? usableW / 2 : (i / (values.length - 1)) * usableW);
      const normY = Math.min(1, Math.max(0, (val - minVal) / span));
      const y = height - pad - normY * usableH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function renderSvgLines(svgNode, seriesList, minVal, maxVal) {
  const w = 600;
  const h = 200;
  const pad = 16;
  const ns = "http://www.w3.org/2000/svg";
  const children = [];

  // Reference horizontal grid lines
  for (let i = 1; i <= 3; i += 1) {
    const line = document.createElementNS(ns, "line");
    const y = (h / 4) * i;
    line.setAttribute("x1", String(pad));
    line.setAttribute("x2", String(w - pad));
    line.setAttribute("y1", String(y));
    line.setAttribute("y2", String(y));
    line.setAttribute("stroke", "#1e293b");
    line.setAttribute("stroke-width", "1");
    children.push(line);
  }

  for (const series of seriesList) {
    if (series.values.length === 0) continue;
    const poly = document.createElementNS(ns, "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", series.color);
    poly.setAttribute("stroke-width", "2.2");
    poly.setAttribute("stroke-linejoin", "round");
    poly.setAttribute("points", buildPolylinePoints(series.values, minVal, maxVal, w, h, pad));
    children.push(poly);
  }

  svgNode.replaceChildren(...children);
}

function renderCharts() {
  renderSvgLines(
    el.chartEarMar,
    [
      { values: state.history.map((r) => r.ear), color: "#00e676" },
      { values: state.history.map((r) => r.mar), color: "#ff9100" },
    ],
    0,
    1.0,
  );
  renderSvgLines(
    el.chartPose,
    [
      { values: state.history.map((r) => r.pitch), color: "#38bdf8" },
      { values: state.history.map((r) => r.yaw), color: "#f472b6" },
      { values: state.history.map((r) => r.roll), color: "#c084fc" },
    ],
    -60,
    60,
  );
}

// ---------------------------------------------------------------------------
// Alert Table & CSV Export
// ---------------------------------------------------------------------------

function renderAlertTable() {
  if (state.alerts.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "empty-cell";
    td.textContent = "No alerts recorded in this session yet.";
    tr.appendChild(td);
    el.alertTableBody.replaceChildren(tr);
    return;
  }

  const rows = state.alerts.toReversed().map((item) => {
    const tr = document.createElement("tr");
    const cells = [
      item.time,
      item.state,
      item.ear.toFixed(3),
      item.mar.toFixed(3),
      `${item.pitch.toFixed(1)}°`,
      `${item.yaw.toFixed(1)}°`,
      item.trigger,
    ];
    for (const val of cells) {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    }
    return tr;
  });
  el.alertTableBody.replaceChildren(...rows);
}

function exportAlertsCsv() {
  const header = "time,driver_state,ear,mar,pitch,yaw,trigger";
  const lines = state.alerts.map((a) => {
    const safeTrigger = `"${String(a.trigger).replace(/"/g, '""')}"`;
    return `${a.time},${a.state},${a.ear.toFixed(4)},${a.mar.toFixed(4)},${a.pitch.toFixed(2)},${a.yaw.toFixed(2)},${safeTrigger}`;
  });
  const csv = [header, ...lines].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `driver_alerts_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

// ---------------------------------------------------------------------------
// Browser Webcam + MediaPipe FaceLandmarker
// ---------------------------------------------------------------------------

async function ensureFaceLandmarker() {
  if (state.faceLandmarker) return state.faceLandmarker;
  const visionMod = await import(MEDIAPIPE_VISION_CDN);
  const { FaceLandmarker, FilesetResolver } = visionMod;
  const filesetResolver = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN);
  state.faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath: MEDIAPIPE_MODEL_URL,
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numFaces: 1,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  return state.faceLandmarker;
}

function drawMirroredContour(ctx, landmarks, indices, width, height, color) {
  ctx.beginPath();
  for (let i = 0; i < indices.length; i += 1) {
    const pt = landmarks[indices[i]];
    if (!pt) continue;
    // Mirror X coordinate so overlay aligns with mirrored video feed
    const x = (1 - pt.x) * width;
    const y = pt.y * height;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.stroke();
}

function renderVideoFrameLoop() {
  if (!state.cameraActive) return;

  const video = el.video;
  const canvas = el.canvas;
  const ctx = canvas.getContext("2d");

  if (video.readyState >= 2) {
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    // Draw horizontally mirrored camera feed onto canvas
    ctx.save();
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, w, h);
    ctx.restore();

    const nowMs = performance.now();
    state.fpsWindow.push(nowMs);
    while (state.fpsWindow.length > 0 && nowMs - state.fpsWindow[0] > 1000) {
      state.fpsWindow.shift();
    }
    const measuredFps = state.fpsWindow.length;

    if (state.faceLandmarker && video.currentTime !== state.lastVideoTime) {
      state.lastVideoTime = video.currentTime;
      const result = state.faceLandmarker.detectForVideo(video, nowMs);
      const landmarks = result.faceLandmarks?.[0] || null;

      if (landmarks && el.chkLandmarks.checked) {
        drawMirroredContour(ctx, landmarks, LEFT_EYE_CONTOUR, w, h, "#38bdf8");
        drawMirroredContour(ctx, landmarks, RIGHT_EYE_CONTOUR, w, h, "#38bdf8");
        drawMirroredContour(ctx, landmarks, MOUTH_OUTER, w, h, "#fb923c");
      }

      // Throttle backend API inference calls (~8 req/sec, single in-flight request)
      if (!state.inFlight && nowMs - state.lastApiCallMs >= 120) {
        state.lastApiCallMs = nowMs;
        state.inFlight = true;

        const landmarksMap = {};
        if (landmarks) {
          for (const idx of REQUIRED_INDICES) {
            const pt = landmarks[idx];
            if (pt) {
              landmarksMap[String(idx)] = [
                Number(pt.x.toFixed(5)),
                Number(pt.y.toFixed(5)),
                Number((pt.z || 0).toFixed(5)),
              ];
            }
          }
        }

        fetchJson("/api/analyze/landmarks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: state.sessionId,
            frame_width: w,
            frame_height: h,
            face_detected: Boolean(landmarks),
            landmarks_map: landmarks ? landmarksMap : null,
            thresholds: state.thresholds,
            counters: state.counters,
          }),
        })
          .then((res) => applyAnalysisResponse(res, measuredFps))
          .catch(() => {})
          .finally(() => {
            state.inFlight = false;
          });
      }
    }
  }

  state.rafId = requestAnimationFrame(renderVideoFrameLoop);
}

async function startWebcam() {
  stopDemo();
  if (!navigator.mediaDevices?.getUserMedia) {
    setBadge(el.badgeCam, "Camera: Unsupported", "error");
    el.stateReason.textContent = "Browser does not support getUserMedia; use Demo Simulation instead.";
    return;
  }

  setBadge(el.badgeCam, "Camera: Starting…", "warn");
  el.btnStartCam.disabled = true;

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.stream = stream;
    el.video.srcObject = stream;
    await el.video.play();

    setBadge(el.badgeCam, "Camera: Loading Landmarker…", "warn");
    await ensureFaceLandmarker();

    state.cameraActive = true;
    el.placeholder.hidden = true;
    el.btnStopCam.disabled = false;
    el.btnScreenshot.disabled = false;
    setBadge(el.badgeCam, "Camera: Active", "ok");
    renderVideoFrameLoop();
  } catch (err) {
    stopWebcam();
    setBadge(el.badgeCam, "Camera: Unavailable", "error");
    el.stateReason.textContent = `Webcam error (${err.message}). Try Demo Simulation instead.`;
    el.btnStartCam.disabled = false;
  }
}

function stopWebcam() {
  state.cameraActive = false;
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.stream) {
    for (const track of state.stream.getTracks()) {
      track.stop();
    }
    state.stream = null;
  }
  el.video.srcObject = null;
  el.placeholder.hidden = false;
  el.noFacePill.hidden = true;
  el.btnStartCam.disabled = false;
  el.btnStopCam.disabled = state.demoActive ? false : true;
  el.btnScreenshot.disabled = true;
  if (!state.demoActive) {
    setBadge(el.badgeCam, "Camera: Idle", "neutral");
  }
}

// ---------------------------------------------------------------------------
// Demo Simulation Mode (no physical webcam required)
// ---------------------------------------------------------------------------

function getDemoSample(scenario) {
  const jitter = () => (Math.random() - 0.5) * 0.02;
  if (scenario === "drowsy_eyes") {
    return { ear: 0.14 + jitter(), mar: 0.14, pitch: 8, yaw: 2, roll: 1, face_detected: true };
  }
  if (scenario === "drowsy_yawn") {
    return { ear: 0.27 + jitter(), mar: 0.74 + jitter(), pitch: 4, yaw: 1, roll: 0, face_detected: true };
  }
  if (scenario === "distracted") {
    return { ear: 0.31 + jitter(), mar: 0.12, pitch: 5, yaw: 38, roll: 6, face_detected: true };
  }
  return { ear: 0.32 + jitter(), mar: 0.12, pitch: 2, yaw: 1, roll: 0, face_detected: true };
}

function drawDemoOverlay(sample) {
  const canvas = el.canvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#080d17";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "#1e293b";
  ctx.strokeRect(16, 16, w - 32, h - 32);

  ctx.fillStyle = "#38bdf8";
  ctx.font = "600 18px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`DEMO SIMULATION — ${state.demoScenario.toUpperCase()}`, w / 2, h / 2 - 14);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "14px system-ui, sans-serif";
  ctx.fillText(
    `EAR: ${sample.ear.toFixed(3)} · MAR: ${sample.mar.toFixed(3)} · Yaw: ${sample.yaw.toFixed(1)}°`,
    w / 2,
    h / 2 + 16,
  );
}

function startDemo() {
  stopWebcam();
  state.demoActive = true;
  el.placeholder.hidden = true;
  el.demoBar.hidden = false;
  el.btnStopCam.disabled = false;
  el.btnScreenshot.disabled = false;
  setBadge(el.badgeCam, "Camera: Demo Mode", "warn");

  if (state.demoTimerId) clearInterval(state.demoTimerId);
  state.demoTimerId = setInterval(async () => {
    if (!state.demoActive || state.inFlight) return;
    state.inFlight = true;
    const sample = getDemoSample(state.demoScenario);
    drawDemoOverlay(sample);

    try {
      const res = await fetchJson("/api/analyze/features", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.sessionId,
          ...sample,
          thresholds: state.thresholds,
          counters: state.counters,
        }),
      });
      applyAnalysisResponse(res, 10.0);
    } catch {
      // ignore transient network errors
    } finally {
      state.inFlight = false;
    }
  }, 150);
}

function stopDemo() {
  state.demoActive = false;
  if (state.demoTimerId) {
    clearInterval(state.demoTimerId);
    state.demoTimerId = null;
  }
  el.demoBar.hidden = true;
  if (!state.cameraActive) {
    el.placeholder.hidden = false;
    el.btnStopCam.disabled = true;
    el.btnScreenshot.disabled = true;
    setBadge(el.badgeCam, "Camera: Idle", "neutral");
  }
}

// ---------------------------------------------------------------------------
// Settings & Session Controls
// ---------------------------------------------------------------------------

function bindThresholdSlider(inputId, outputId, key, decimals = 2) {
  const input = document.getElementById(inputId);
  const output = document.getElementById(outputId);
  input.addEventListener("input", () => {
    const val = Number(input.value);
    state.thresholds[key] = val;
    output.textContent = decimals === 0 ? String(Math.round(val)) : val.toFixed(decimals);
  });
}

function setupEventListeners() {
  el.btnStartCam.addEventListener("click", startWebcam);
  el.btnStopCam.addEventListener("click", () => {
    stopWebcam();
    stopDemo();
  });
  el.btnDemoToggle.addEventListener("click", () => {
    if (state.demoActive) stopDemo();
    else startDemo();
  });

  document.querySelectorAll("#demo-bar [data-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.demoScenario = btn.dataset.scenario;
      document.querySelectorAll("#demo-bar [data-scenario]").forEach((b) => {
        b.classList.toggle("is-selected", b === btn);
      });
    });
  });

  el.btnScreenshot.addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = `driver_monitor_${Date.now()}.png`;
    link.href = el.canvas.toDataURL("image/png");
    link.click();
  });

  el.chkAudioMute.addEventListener("change", () => {
    state.audioMuted = el.chkAudioMute.checked;
    setBadge(
      el.badgeAudio,
      state.audioMuted ? "Audio: Muted" : "Audio: On",
      state.audioMuted ? "warn" : "ok",
    );
  });

  el.btnTestAudio.addEventListener("click", () => {
    state.lastAudioAtMs = 0;
    playWarningTone("DROWSY");
  });

  el.btnResetSession.addEventListener("click", async () => {
    state.counters = null;
    state.history = [];
    state.alerts = [];
    state.totalFrames = 0;
    state.detectedFrames = 0;
    state.sessionStartMs = Date.now();
    state.stateChangedAtMs = Date.now();
    state.dwellTotalsMs = { ALERT: 0, DROWSY: 0, DISTRACTED: 0 };
    state.currentDriverState = "ALERT";
    renderAlertTable();
    renderAnalyticsStats();
    renderCharts();
    try {
      await fetchJson("/api/session/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: state.sessionId }),
      });
    } catch {
      // ignore if offline
    }
  });

  el.btnExportCsv.addEventListener("click", exportAlertsCsv);
  el.btnClearHistory.addEventListener("click", () => {
    state.alerts = [];
    renderAlertTable();
    renderAnalyticsStats();
  });

  el.btnRefreshHealth.addEventListener("click", checkApiHealth);

  bindThresholdSlider("inp-ear-th", "out-ear-th", "ear_threshold", 2);
  bindThresholdSlider("inp-mar-th", "out-mar-th", "mar_threshold", 2);
  bindThresholdSlider("inp-pitch-th", "out-pitch-th", "head_pitch_threshold", 0);
  bindThresholdSlider("inp-yaw-th", "out-yaw-th", "head_yaw_threshold", 0);
  bindThresholdSlider("inp-roll-th", "out-roll-th", "head_roll_threshold", 0);
  bindThresholdSlider("inp-consec-eye", "out-consec-eye", "ear_consec_frames", 0);
  bindThresholdSlider("inp-consec-dist", "out-consec-dist", "distraction_consec_frames", 0);

  el.btnResetDefaults.addEventListener("click", () => {
    state.thresholds = { ...DEFAULT_THRESHOLDS };
    document.getElementById("inp-ear-th").value = String(DEFAULT_THRESHOLDS.ear_threshold);
    document.getElementById("out-ear-th").textContent = DEFAULT_THRESHOLDS.ear_threshold.toFixed(2);
    document.getElementById("inp-mar-th").value = String(DEFAULT_THRESHOLDS.mar_threshold);
    document.getElementById("out-mar-th").textContent = DEFAULT_THRESHOLDS.mar_threshold.toFixed(2);
    document.getElementById("inp-pitch-th").value = String(DEFAULT_THRESHOLDS.head_pitch_threshold);
    document.getElementById("out-pitch-th").textContent = String(DEFAULT_THRESHOLDS.head_pitch_threshold);
    document.getElementById("inp-yaw-th").value = String(DEFAULT_THRESHOLDS.head_yaw_threshold);
    document.getElementById("out-yaw-th").textContent = String(DEFAULT_THRESHOLDS.head_yaw_threshold);
    document.getElementById("inp-roll-th").value = String(DEFAULT_THRESHOLDS.head_roll_threshold);
    document.getElementById("out-roll-th").textContent = String(DEFAULT_THRESHOLDS.head_roll_threshold);
    document.getElementById("inp-consec-eye").value = String(DEFAULT_THRESHOLDS.ear_consec_frames);
    document.getElementById("out-consec-eye").textContent = String(DEFAULT_THRESHOLDS.ear_consec_frames);
    document.getElementById("inp-consec-dist").value = String(DEFAULT_THRESHOLDS.distraction_consec_frames);
    document.getElementById("out-consec-dist").textContent = String(DEFAULT_THRESHOLDS.distraction_consec_frames);
  });
}

function startClock() {
  const tick = () => {
    el.clock.textContent = new Date().toLocaleTimeString();
    if (state.cameraActive || state.demoActive) {
      el.stateDwell.textContent = formatDuration(Date.now() - state.stateChangedAtMs);
    }
  };
  tick();
  setInterval(tick, 1000);
}

// Init
setupTabs();
setupEventListeners();
startClock();
checkApiHealth();
