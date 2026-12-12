"use strict";

const fs = require("node:fs/promises");
const http = require("node:http");
const path = require("node:path");

const STAGES = {
  starting: [1, "Starting Strata"],
  weights: [2, "Reading model weights"],
  experts: [3, "Loading model experts"],
  cache: [4, "Preparing the GPU cache"],
  ready: [4, "Strata is ready"],
};

function result(state, stage = null, elapsedSeconds = null) {
  const [step, label] = STAGES[stage] || [0, state === "unloaded"
    ? "Strata will load when you send a message"
    : "Strata loading status is unavailable"];
  return { state, stage, label, step, steps: 4, elapsedSeconds };
}

// Strata already samples host-wide memory. Only project these readings and the
// last completed generation's speed, never its model, logs or request details.
function hardwareReadings(status) {
  const ram = status?.machine?.ram;
  const gpu = status?.machine?.gpu;
  const speed = status?.last_timings?.predicted_per_second;
  function memory(used, total, scale) {
    const totalMiB = Number.isFinite(total) ? Math.round(total * scale) : 0;
    if (!Number.isSafeInteger(totalMiB) || totalMiB <= 0) return [null, null];
    const valid = Number.isFinite(used) && used >= 0 && used <= total;
    return [valid ? Math.round(used * scale) : null, totalMiB];
  }
  const [ramUsedMiB, ramTotalMiB] = memory(ram?.used_gib, ram?.total_gib, 1024);
  const [vramUsedMiB, vramTotalMiB] = memory(gpu?.used_mib, gpu?.total_mib, 1);
  return {
    ramUsedMiB, ramTotalMiB, vramUsedMiB, vramTotalMiB,
    tokensPerSecond: Number.isFinite(speed) && speed > 0 ? speed : null,
  };
}

function readStatus(port, timeoutMs) {
  return new Promise((resolve, reject) => {
    let finished = false;
    const finish = (error, value) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      if (error) reject(error);
      else resolve(value);
    };
    // A fixed loopback destination: neither the browser nor a log can select a URL.
    const req = http.get({ hostname: "127.0.0.1", port, path: "/v1/status" }, (res) => {
      let bytes = 0;
      const chunks = [];
      if (res.statusCode !== 200) {
        finish(new Error("Status unavailable"));
        res.destroy();
        return;
      }
      res.on("data", (chunk) => {
        bytes += chunk.length;
        if (bytes > 65536) {
          finish(new Error("Status too large"));
          res.destroy();
        } else chunks.push(chunk);
      });
      res.once("error", finish);
      res.once("end", () => {
        try {
          const status = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          if (status.service !== "strata" || typeof status.loaded !== "boolean")
            throw new Error("Invalid status");
          finish(null, { loaded: status.loaded, hardware: hardwareReadings(status) });
        } catch (error) {
          finish(error);
        }
      });
    });
    const timer = setTimeout(() => {
      finish(new Error("Status timed out"));
      req.destroy();
    }, timeoutMs);
    req.once("error", finish);
  });
}

async function readTail(filename, limit) {
  const file = await fs.open(filename, "r");
  try {
    const stat = await file.stat();
    if (!stat.isFile()) throw new Error("Not a log file");
    const start = Math.max(0, stat.size - limit);
    const buffer = Buffer.alloc(Math.min(stat.size, limit));
    const { bytesRead } = await file.read(buffer, 0, buffer.length, start);
    let text = buffer.subarray(0, bytesRead).toString("utf8");
    // Drop partial boundary lines, including a newly written, incomplete marker.
    if (start) text = text.slice(text.indexOf("\n") + 1);
    text = text.slice(0, text.lastIndexOf("\n") + 1);
    return { text, stat, start };
  } finally {
    await file.close();
  }
}

function createStrataStatus({
  statusPort = 8080,
  logPath = process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA,
    "Recovered Programs", "Profiles", "Strata", "engine.log") : null,
  timeoutMs = 2000,
  maxLogBytes = 65536,
  staleAfterMs = 180000,
  maxLoadMs = 900000,
  now = Date.now,
} = {}) {
  let pending;
  let completedAttempt;

  async function stageFor(loaded) {
    let tail;
    try {
      tail = logPath ? await readTail(logPath, maxLogBytes) : null;
    } catch {
      return loaded ? result("ready", "ready") : result("unavailable");
    }
    const matches = tail ? [...tail.text.matchAll(/^\[strata\] (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) engine started: .+$/gm)] : [];
    const marker = matches.at(-1);
    // Freshly read on every sample: file replacement or truncation cannot preserve
    // a previous active stage. No raw log text leaves this module.
    const attempt = marker ? [tail.stat.dev, tail.stat.ino, tail.stat.birthtimeMs,
      tail.start + marker.index, marker[0]].join(":") : null;
    if (loaded) {
      completedAttempt = attempt;
      return result("ready", "ready");
    }
    if (!marker || completedAttempt === attempt) return result("unloaded");
    const lines = tail.text.slice(marker.index + marker[0].length);
    // This is emitted after startup setup. It is only used to discard a completed
    // old attempt; it never claims readiness in place of /v1/status.loaded.
    if (/^strata serve: .*VRAM free with everything loaded\b/m.test(lines)) {
      completedAttempt = attempt;
      return result("unloaded");
    }
    if (/^(?:terminate called|fatal\b|CUDA error\b|strata (?:serve|generate): (?:fatal\b|aborting\b|engine stopped\b))/mi.test(lines))
      return result("unavailable");
    const startedAt = new Date(marker[1].replace(" ", "T")).getTime();
    const current = now();
    if (!Number.isFinite(startedAt) || startedAt > current + 5000 ||
      current - startedAt > maxLoadMs || current - tail.stat.mtimeMs > staleAfterMs)
      return result("unavailable");
    let stage = "starting";
    if (/^strata (?:generate|mtp): .*weights loaded|^strata mtp: .*draft layer loaded/m.test(lines)) stage = "weights";
    if (/^strata generate: .*(?:expert arena:|experts via mmap|loaded [\d.]+ GiB at)/m.test(lines)) stage = "experts";
    if (/^strata generate: (?:expert cache \d+ slots,|session is up)/m.test(lines)) stage = "cache";
    return result("loading", stage, Math.max(0, Math.floor((current - startedAt) / 1000)));
  }

  async function sample() {
    try {
      const { loaded, hardware } = await readStatus(statusPort, timeoutMs);
      return { status: await stageFor(loaded), hardware };
    } catch {
      return { status: result("unavailable"), hardware: hardwareReadings(null) };
    }
  }

  return async function getStrataStatus({ hardware = false } = {}) {
    // Concurrent administrators share the same bounded read; polling never loads
    // or unloads the model. A failed sample is retried on the next request.
    if (!pending) pending = sample().finally(() => { pending = null; });
    const sampleResult = await pending;
    return hardware === true ? { ...sampleResult.status, hardware: sampleResult.hardware } : sampleResult.status;
  };
}

module.exports = { createStrataStatus };
