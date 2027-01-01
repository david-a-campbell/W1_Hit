// w1_hit.js  — Variation model version (Node for Max)
// Use with: [node.script w1_hit.js]

const maxApi = require("max-api");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");

// ---------------- CONFIG ----------------
const CFG = {
  pythonBin: null, // will be resolved dynamically
  scriptName: "w1_hit_infer/inference.py",

  // inference defaults
  midiDir: "MIDI",
  bars: 8,
  stepsPerBar: 16,

  sigma_floor: 0.08,
  device: "cpu",

  // note conversion
  stepBeats: 0.25,
  durBeats: 0.25,
  pitch: 36,
  velDefault: 100,

  applyToClip: 1,
  quantizeAnchor: 1,
  debug: 0,

  // log controls
  logStdout: 1,
  logStderr: 1,
  maxTailChars: 4000,
};

const SCRIPT_PATH = path.join(__dirname, CFG.scriptName);

// ---------------- STATE ----------------
let variation = 0;
let fillDepth = 0;
let temperature = 0;
let genFromMidi = true;
let nHits = 24;              // 4..128
let velLo = 40;              // 0..127
let velHi = 110;             // 0..127
// Each device owns its original source, even when several tracks run together.
let seed = null;
let currentToken = 0;
let sourceToken = 0;
let sequence = 0;
let sourceRevision = 0;
const snapshots = new Map();
let rawMode = false;
let loadingSource = false;
let editTimer = null;
let editRevision = 0;
let editProcess = null;

let lastAnchor = {
  have: false,
  pitch: CFG.pitch,
  vel: CFG.velDefault,
  beat: 0.0,
};

function getBundledPython() {
  const venvDir = path.join(__dirname, ".venv");

  const py =
    process.platform === "win32"
      ? path.join(venvDir, "Scripts", "python.exe")
      : path.join(venvDir, "bin", "python");

  return py;
}

function getFrozenRuntime() {
  return path.join(__dirname, 'runtime', 'w1-hit-inference',
    process.platform === 'win32' ? 'w1-hit-inference.exe' : 'w1-hit-inference');
}
function haveRuntime() {
  return exists(getFrozenRuntime()) || exists(getBundledPython());
}

// ---------------- UTILS ----------------
function dpost(msg) {
  if (CFG.debug) maxApi.post("[w1_hit] " + msg);
}

function exists(p) {
  try { return fs.existsSync(p); } catch { return false; }
}

function clamp(x, lo, hi, fallback) {
  const n = Number(x);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(lo, Math.min(hi, n));
}

function buildPythonArgs(sourceOnly) {
  const args = [
    SCRIPT_PATH,
    "--midi_dir", CFG.midiDir,
    "--bars", String(CFG.bars),
    "--steps_per_bar", String(CFG.stepsPerBar),
    "--edit_fraction", String(variation),
    "--n_iters", String(Math.max(1, fillDepth)),
    "--temperature_hit", String(temperature),
    "--sigma_floor", String(CFG.sigma_floor),
    "--device", CFG.device,
    "--debug", String(CFG.debug),
  ];

  if (!sourceOnly) {
    args.push("--seed_velocities", JSON.stringify(seed.vel));
    return args;
  }
  args.push("--source_only");

  if (genFromMidi) {
    args.push("--gen_from_midi");
    if (seed) args.push("--previous_velocities", JSON.stringify(seed.vel));
  } else {
    args.push(
      "--n_hits", String(nHits),
      "--vel_lo", String(velLo),
      "--vel_hi", String(velHi),
    );
  }

  return args;
}

function tailStr(s, n) {
  if (!s) return "";
  if (s.length <= n) return s;
  return s.slice(s.length - n);
}

function parseLastJson(stdout) {
  const trimmed = (stdout || "").trim();
  const lines = trimmed.split(/\r?\n/).reverse();
  for (const s of lines) {
    if (s && s[0] === "{") {
      try { return JSON.parse(s); } catch {}
    }
  }
  throw new Error("No JSON object found in stdout (maybe Python crashed before printing JSON).");
}

function wireLineLogger(stream, label) {
  let buf = "";
  stream.on("data", (chunk) => {
    buf += chunk.toString("utf8");
    let idx;
    while ((idx = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, idx).replace(/\r$/, "");
      buf = buf.slice(idx + 1);
      if (line.length) maxApi.post(`[w1_hit][py:${label}] ${line}`);
    }
  });
}

function runPython(sourceOnly) {
  return new Promise((resolve, reject) => {
    const args = buildPythonArgs(sourceOnly);

    // Big debugging header
    dpost(`CWD(node)=${process.cwd()}`);
    dpost(`__dirname=${__dirname}`);
    dpost(`SCRIPT_PATH=${SCRIPT_PATH} exists=${exists(SCRIPT_PATH)}`);

    const frozen = exists(getFrozenRuntime());
    const pythonPath = frozen ? getFrozenRuntime() : getBundledPython();
    dpost(`pythonPath=${pythonPath} exists=${exists(pythonPath)}`);

    if (!exists(pythonPath)) {
      const msg =
          "Python dependencies not installed.\n" +
          "Run the installer script in the install/ folder first.";
      reject(new Error(msg));
      return;
    }

    const p = spawn(pythonPath, frozen ? args.slice(1) : args, {
      cwd: __dirname,
      env: { ...process.env, W1_HIT_DEVICE_ROOT: __dirname },
    });

    if (!sourceOnly) editProcess = p;
    let out = "";
    let err = "";

    if (CFG.logStdout) wireLineLogger(p.stdout, "stdout");
    if (CFG.logStderr) wireLineLogger(p.stderr, "stderr");

    p.stdout.on("data", (d) => { out += d.toString("utf8"); });
    p.stderr.on("data", (d) => { err += d.toString("utf8"); });

    p.on("error", (e) => {
      // spawn failed (python path wrong, permissions, etc.)
      const msg = `spawn error: ${e && e.message ? e.message : String(e)}`;
      dpost(msg);
      reject(new Error(msg));
    });

    p.on("close", (code, signal) => {
      dpost(`python exit code=${code} signal=${signal || "none"}`);

      if (code !== 0) {
        const tail = tailStr(err || out, CFG.maxTailChars);
        reject(new Error(`Python failed (code=${code}). Tail:\n${tail}`));
        return;
      }

      try {
        const json = parseLastJson(out);
        resolve(json);
      } catch (e) {
        const tail = tailStr(out || err, CFG.maxTailChars);
        reject(new Error(`JSON parse failed: ${e.message}\nTail:\n${tail}`));
      }
    });
  });
}

function getInstallerPath() {
  return process.platform === "win32"
    ? path.join(__dirname, "install", "install_win.bat")
    : path.join(__dirname, "install", "install_mac.command");
}

let installInProgress = false;

function runInstallerIfNeeded() {
  if (haveRuntime() || installInProgress) return;
  const installer = getInstallerPath();
  if (!exists(installer)) {
    maxApi.post(`[w1_hit] Missing installer: ${installer}`);
    return;
  }

  installInProgress = true;
  maxApi.post("[w1_hit] Installing Python dependencies. Wait for completion before generating.");
  // Pass the path as an argument: Ableton's default library path contains spaces.
  const command = process.platform === "win32" ? (process.env.ComSpec || "cmd.exe") : "/bin/bash";
  const args = process.platform === "win32" ? ["/d", "/s", "/c", `"${installer}"`] : [installer];
  const child = spawn(command, args, { cwd: __dirname, windowsHide: true });
  child.stdout.on("data", (d) => maxApi.post(`[w1_hit][install] ${d.toString("utf8")}`));
  child.stderr.on("data", (d) => maxApi.post(`[w1_hit][install][err] ${d.toString("utf8")}`));
  child.on("error", (error) => {
    installInProgress = false;
    maxApi.post(`[w1_hit] Installer could not start: ${error.message}`);
  });
  child.on("close", (code) => {
    installInProgress = false;
    maxApi.post(code === 0
      ? "[w1_hit] Install complete. You can now click Next Rhythm."
      : "[w1_hit] Install failed. Run the installer manually to see the error.");
  });
}

// ---------------- NOTE CONVERSION ----------------
function toNotes(hit, vel) {
  const notes = [];

  const pitch = lastAnchor.have ? lastAnchor.pitch : CFG.pitch;
  const velDefault = lastAnchor.have ? lastAnchor.vel : CFG.velDefault;
  const anchorBeat = lastAnchor.have ? lastAnchor.beat : 0;

  for (let i = 0; i < hit.length; i++) {
    if (!hit[i]) continue;

    notes.push({
      pitch,
      start_time: anchorBeat + i * CFG.stepBeats,
      duration: CFG.durBeats,
      velocity: vel[i] || velDefault,
      mute: 0,
    });
  }
  return notes;
}

function sendRhythm(json, newSource = 0) {
  // Validate expected output shape early
  if (!json || !Array.isArray(json.hit) || !Array.isArray(json.vel)) {
    throw new Error(`Bad JSON shape: expected {hit:[...], vel:[...]}, got: ${JSON.stringify(json).slice(0, 400)}`);
  }

  const steps = CFG.bars * CFG.stepsPerBar;
  if (json.hit.length !== steps || json.vel.length !== steps ||
      json.hit.some((v) => v !== 0 && v !== 1) ||
      json.vel.some((v) => !Number.isInteger(v) || v < 0 || v > 127)) {
    throw new Error("Invalid generated notes; the clip was left unchanged.");
  }
  let notes;
  if (rawMode && genFromMidi) {
    if (!Array.isArray(json.raw) || !json.raw.length || json.raw.some(note =>
      !Number.isFinite(note.start_time) || note.start_time < 0 ||
      !Number.isFinite(note.duration) || note.duration <= 0 ||
      !Number.isInteger(note.velocity) || note.velocity < 1 || note.velocity > 127)) {
      throw new Error("Missing or invalid raw MIDI notes. The clip was left unchanged.");
    }
    notes = json.raw.map(({ start_time, duration, velocity }) => ({
      pitch: lastAnchor.pitch, start_time, duration, velocity, mute: 0,
    }));
  } else {
    notes = toNotes(json.hit, json.vel);
  }

  if (notes.length < 4) {
    throw new Error("Fewer than four hits. The clip was left unchanged.");
  }
  maxApi.outlet(["hitvel", JSON.stringify(json)]);
  maxApi.outlet(["notes", JSON.stringify(notes)]);

  if (CFG.applyToClip) {
    const token = newSource || ++sequence;
    const original = newSource ? json : seed;
    if (newSource) sourceToken = newSource;
    snapshots.set(token, {
      seed: original, sourceToken, rawMode,
      variation: newSource ? 0 : variation,
      temperature: newSource ? 0 : temperature,
      fillDepth: newSource ? 0 : fillDepth,
    });
    if (snapshots.size > 96) snapshots.delete(snapshots.keys().next().value);
    maxApi.outlet(["clipcmd", "replace_lane", token, sourceToken, Number(rawMode),
      currentToken, lastAnchor.pitch, JSON.stringify({ notes })]);
    currentToken = token;
  }
}

function reportError(error) {
  maxApi.post("[w1_hit] " + error.message);
  maxApi.outlet(["error", error.message]);
}

function cancelEdit() {
  editRevision++;
  clearTimeout(editTimer);
  if (editProcess) {
    maxApi.outlet(["busy", 0]);
    editProcess.kill();
    editProcess = null;
  }
}

function updateVariation() {
  cancelEdit();
  if (!seed || loadingSource || rawMode) return;
  if (variation === 0) {
    sendRhythm(seed);
    return;
  }

  // Coalesce dial movement and ignore results from superseded requests.
  const revision = editRevision;
  editTimer = setTimeout(async () => {
    maxApi.outlet(["busy", 1]);
    try {
      const result = await runPython(false);
      if (revision === editRevision) sendRhythm(result);
    } catch (error) {
      if (revision === editRevision) reportError(error);
    } finally {
      if (revision === editRevision) {
        editProcess = null;
        maxApi.outlet(["busy", 0]);
      }
    }
  }, 180);
}

async function nextRhythm() {
  cancelEdit();
  variation = temperature = fillDepth = 0;
  if (loadingSource) return;
  const revision = ++sourceRevision;
  const token = ++sequence;
  maxApi.outlet(["clipcmd", "begin_source", token, lastAnchor.pitch]);
  loadingSource = true;
  try {
    const source = await runPython(true);
    if (revision !== sourceRevision) return;
    sendRhythm(source, token);
    seed = source;
  } catch (error) {
    reportError(error);
  } finally {
    loadingSource = false;
  }
  if (variation > 0 && seed) updateVariation();
}

// Installation is explicit: opening a set must not install system software.
if (!haveRuntime()) {
  maxApi.post("[w1_hit] Run the installer in the install/ folder before generating.");
}

// ---------------- HANDLERS ----------------
maxApi.post("[w1_hit] variation model ready");
maxApi.outlet("ready");
maxApi.outlet(["busy", 0]);

// Live restored a known result or moved to a lane we cannot identify.
// Restore local state silently. Replaying a variation here would break redo.
maxApi.addHandler("restore_seed", (token) => {
  cancelEdit();
  sourceRevision++;
  const saved = snapshots.get(Number(token));
  seed = saved ? saved.seed : null;
  currentToken = saved ? Number(token) : 0;
  sourceToken = saved ? saved.sourceToken : 0;
  rawMode = saved ? saved.rawMode : false;
  variation = saved ? saved.variation : 0;
  temperature = saved ? saved.temperature : 0;
  fillDepth = saved ? saved.fillDepth : 0;
  maxApi.outlet(["sync_controls", Number(rawMode), variation, temperature, fillDepth]);
});

maxApi.addHandler("raw", (v) => {
  const enabled = !!Number(v);
  if (enabled === rawMode) return;
  cancelEdit();
  rawMode = enabled;
  variation = temperature = fillDepth = 0;
  if (seed && !loadingSource) {
    try {
      sendRhythm(seed);
    } catch (error) {
      reportError(error);
    }
  }
});

maxApi.addHandler("variation", (v) => {
  if (rawMode) return;
  const next = clamp(v, 0, 1, variation);
  if (next === variation) return;
  variation = next;
  updateVariation();
});

maxApi.addHandler("fill_depth", (v) => {
  if (rawMode) return;
  const next = Math.round(clamp(v, 0, 16, fillDepth));
  if (next === fillDepth) return;
  fillDepth = next;
  if (variation > 0) updateVariation();
});

maxApi.addHandler("temperature", (v) => {
  if (rawMode) return;
  const next = clamp(v, 0, 1, temperature);
  if (next === temperature) return;
  temperature = next;
  if (variation > 0) updateVariation();
});

maxApi.addHandler("anchor_pitch", (pitch, vel) => {
  const previousPitch = lastAnchor.pitch;
  lastAnchor = {
    have: true,
    pitch: clamp(pitch, 0, 127, CFG.pitch),
    vel: clamp(vel, 1, 127, CFG.velDefault),
    beat: 0,
  };
  if (previousPitch !== lastAnchor.pitch) {
    cancelEdit();
    sourceRevision++;
    seed = null;
    currentToken = sourceToken = 0;
    maxApi.outlet(["clipcmd", "select_pitch", lastAnchor.pitch]);
  }
  dpost(`anchor_pitch → pitch=${lastAnchor.pitch} vel=${lastAnchor.vel}`);
});

maxApi.addHandler("gen_from_midi", (v) => {
  // accept 0/1, false/true, etc.
  genFromMidi = !!Number(v);
  dpost("gen_from_midi → " + genFromMidi);
});

maxApi.addHandler("n_hits", (v) => {
  nHits = Math.round(clamp(v, 4, 128, nHits));
  dpost("n_hits → " + nHits);
});

maxApi.addHandler("vel_lo", (v) => {
  velLo = Math.round(clamp(v, 0, 127, velLo));
  // keep lo <= hi
  if (velLo > velHi) velLo = velHi;
  dpost("vel_lo → " + velLo);
});

maxApi.addHandler("vel_hi", (v) => {
  velHi = Math.round(clamp(v, 0, 127, velHi));
  // keep lo <= hi
  if (velHi < velLo) velHi = velLo;
  dpost("vel_hi → " + velHi);
});
	
maxApi.addHandler("install_deps", runInstallerIfNeeded);

maxApi.addHandler("bang", nextRhythm);
maxApi.addHandler("int", (n) => { if (n) return nextRhythm(); });
