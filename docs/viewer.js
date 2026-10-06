// Plays back EEG excerpts exported by run.py, with the doctors' seizure
// marking, the detector's score and its alarm.

const PAGE_S = 10;
const $ = (id) => document.getElementById(id);
const eeg = $("eeg");
const scoreCanvas = $("score");

let index = [];
let current = null; // { meta, data: Int16Array }
let position = 0; // seconds from the start of the excerpt, left edge of the page
let playing = false;
let rate = 1;
let lastFrame = 0;

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function fit(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, width, height };
}

function excerptLength() {
  return current.meta.samples / current.meta.fs;
}

// Seconds from marked onset for a time inside the excerpt.
function fromOnset(t) {
  return t + current.meta.offset_s - current.meta.seizure[0];
}

function drawEEG() {
  const { ctx, width, height } = fit(eeg);
  const { meta, data } = current;
  const labelW = 64;
  const plotW = width - labelW - 8;
  const nCh = meta.channels.length;
  const rowH = height / (nCh + 1);
  const x = (t) => labelW + ((t - position) / PAGE_S) * plotW;

  ctx.fillStyle = css("--panel");
  ctx.fillRect(0, 0, width, height);

  // Seizure band and second grid.
  const s0 = meta.seizure[0] - meta.offset_s;
  const s1 = meta.seizure[1] - meta.offset_s;
  ctx.fillStyle = css("--seizure");
  ctx.fillRect(Math.max(labelW, x(s0)), 0, Math.max(0, Math.min(x(s1), width) - Math.max(labelW, x(s0))), height);
  ctx.strokeStyle = css("--line");
  ctx.fillStyle = css("--muted");
  ctx.font = "11px system-ui, sans-serif";
  ctx.lineWidth = 1;
  for (let s = Math.ceil(position); s <= position + PAGE_S; s++) {
    ctx.beginPath();
    ctx.moveTo(x(s), 0);
    ctx.lineTo(x(s), height - 14);
    ctx.stroke();
    const rel = Math.round(fromOnset(s));
    ctx.fillText(`${rel > 0 ? "+" : ""}${rel}s`, x(s) + 2, height - 3);
  }

  // Traces: 200 uV per row, the usual review sensitivity.
  const uvPerPx = 200 / rowH;
  const first = Math.max(0, Math.floor(position * meta.fs));
  const last = Math.min(meta.samples, Math.ceil((position + PAGE_S) * meta.fs));
  ctx.strokeStyle = css("--trace");
  ctx.lineWidth = 0.8;
  for (let c = 0; c < nCh; c++) {
    const base = (c + 0.8) * rowH;
    ctx.fillStyle = css("--muted");
    ctx.fillText(meta.channels[c], 4, base + 4);
    ctx.beginPath();
    const row = c * meta.samples;
    for (let i = first; i < last; i++) {
      const v = (data[row + i] * meta.scale_uv) / uvPerPx;
      const px = x(i / meta.fs);
      const py = base - Math.max(-rowH * 1.5, Math.min(rowH * 1.5, v));
      if (i === first) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  // Alarms.
  ctx.strokeStyle = css("--alarm");
  ctx.lineWidth = 2;
  for (const a of meta.alarms) {
    const t = a - meta.offset_s;
    if (t < position || t > position + PAGE_S) continue;
    ctx.beginPath();
    ctx.moveTo(x(t), 0);
    ctx.lineTo(x(t), height - 14);
    ctx.stroke();
    ctx.fillStyle = css("--alarm");
    ctx.fillText("ALARM", x(t) + 4, 12);
  }
}

function drawScore() {
  const { ctx, width, height } = fit(scoreCanvas);
  const { meta } = current;
  const total = excerptLength();
  const x = (t) => (t / total) * width;
  const y = (v) => height - 6 - v * (height - 12);

  ctx.fillStyle = css("--panel");
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = css("--seizure");
  ctx.fillRect(x(meta.seizure[0] - meta.offset_s), 0, x(meta.seizure[1] - meta.seizure[0]), height);

  ctx.strokeStyle = css("--accent");
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  meta.score.forEach((v, i) => {
    const px = x(meta.score_t[i] - meta.offset_s);
    if (i === 0) ctx.moveTo(px, y(v));
    else ctx.lineTo(px, y(v));
  });
  ctx.stroke();

  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = css("--muted");
  ctx.beginPath();
  ctx.moveTo(0, y(meta.threshold));
  ctx.lineTo(width, y(meta.threshold));
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "rgba(127,127,127,0.18)";
  ctx.fillRect(x(position), 0, x(PAGE_S), height);
  ctx.fillStyle = css("--muted");
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillText("Detector score (0 to 1), whole excerpt", 6, 12);
}

function updateStatus() {
  const { meta } = current;
  const right = position + PAGE_S + meta.offset_s;
  const alarm = meta.alarms.find((a) => a <= right);
  const status = $("status");
  if (alarm !== undefined) {
    const late = alarm - meta.seizure[0];
    status.textContent = `Alarm raised ${late >= 0 ? late.toFixed(0) + " s after" : (-late).toFixed(0) + " s before"} the marked onset`;
    status.className = "status alarm";
  } else if (right >= meta.seizure[0]) {
    status.textContent = "Seizure under way, no alarm yet";
    status.className = "status";
  } else {
    status.textContent = `${meta.patient}, ${meta.file}: normal EEG so far`;
    status.className = "status";
  }
  $("scrub").value = Math.round((position / Math.max(1, excerptLength() - PAGE_S)) * 1000);
}

function draw() {
  if (!current) return;
  drawEEG();
  drawScore();
  updateStatus();
}

function frame(now) {
  const dt = Math.min(0.25, (now - lastFrame) / 1000);
  lastFrame = now;
  if (playing && current) {
    position += dt * rate;
    if (position >= excerptLength() - PAGE_S) {
      position = excerptLength() - PAGE_S;
      setPlaying(false);
    }
    draw();
  }
  requestAnimationFrame(frame);
}

function setPlaying(on) {
  playing = on;
  $("play").textContent = on ? "Pause" : "Play";
}

async function load(i) {
  const meta = index[i];
  const response = await fetch(`data/${meta.patient}.bin`);
  const data = new Int16Array(await response.arrayBuffer());
  current = { meta, data };
  position = 0;
  setPlaying(false);
  draw();
}

$("patient").addEventListener("change", (e) => load(Number(e.target.value)));
$("play").addEventListener("click", () => setPlaying(!playing));
$("jump").addEventListener("click", () => {
  position = Math.max(0, current.meta.seizure[0] - current.meta.offset_s - 3);
  draw();
});
$("scrub").addEventListener("input", (e) => {
  position = (Number(e.target.value) / 1000) * Math.max(0, excerptLength() - PAGE_S);
  draw();
});
document.querySelectorAll("[data-rate]").forEach((b) =>
  b.addEventListener("click", () => {
    rate = Number(b.dataset.rate);
    document.querySelectorAll("[data-rate]").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
  }),
);
window.addEventListener("resize", draw);

(async () => {
  index = await (await fetch("data/index.json")).json();
  const select = $("patient");
  index.forEach((m, i) => {
    const option = document.createElement("option");
    option.value = i;
    option.textContent = `${m.patient} (${m.file})`;
    select.append(option);
  });
  await load(0);
  requestAnimationFrame((t) => {
    lastFrame = t;
    frame(t);
  });
})();
