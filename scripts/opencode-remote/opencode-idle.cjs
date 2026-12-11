"use strict";

const http = require("node:http");

const MAX_PAGES = 32;
const MAX_SESSIONS = 1000;
const MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const CONCURRENCY = 6;

const record = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const sessionID = (value) => typeof value === "string" && /^ses[A-Za-z0-9_-]{1,200}$/.test(value);
const result = (reason) => ({ idle: reason === "idle", reason });

function createOpenCodeIdleCheck({ upstreamPort = 4097, password, timeoutMs = 4000 } = {}) {
  if (!Number.isInteger(upstreamPort) || upstreamPort < 1 || upstreamPort > 65535 ||
    typeof password !== "string" || password.length < 16 ||
    !Number.isFinite(timeoutMs) || timeoutMs <= 0)
    return async () => result("unavailable");

  const authorization = "Basic " + Buffer.from("opencode:" + password).toString("base64");

  return async function checkOpenCodeIdle() {
    const controller = new AbortController();
    const deadline = Date.now() + timeoutMs;
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    function get(path) {
      if (controller.signal.aborted || Date.now() >= deadline)
        return Promise.reject(new Error("Idle check deadline exceeded"));
      return new Promise((resolve, reject) => {
        let settled = false;
        const finish = (error, value) => {
          if (settled) return;
          settled = true;
          if (error) reject(error);
          else resolve(value);
        };
        // The caller cannot choose a URL. Credentials only reach the private PC API.
        const req = http.get({
          hostname: "127.0.0.1", port: upstreamPort, path,
          headers: { Authorization: authorization, Accept: "application/json" },
          signal: controller.signal, maxHeaderSize: 16384,
        }, (res) => {
          if (res.statusCode !== 200) {
            finish(new Error("Idle check unavailable"));
            res.destroy();
            return;
          }
          let bytes = 0;
          const chunks = [];
          res.on("data", (chunk) => {
            bytes += chunk.length;
            if (bytes > MAX_RESPONSE_BYTES) {
              finish(new Error("Idle check response too large"));
              res.destroy();
            } else chunks.push(chunk);
          });
          res.once("error", (error) => finish(error));
          res.once("aborted", () => finish(new Error("Idle check response interrupted")));
          res.once("end", () => {
            try {
              finish(null, JSON.parse(Buffer.concat(chunks).toString("utf8")));
            } catch {
              finish(new Error("Invalid idle check response"));
            }
          });
        });
        req.once("error", (error) => finish(error));
      });
    }

    async function active() {
      const value = await get("/api/session/active");
      if (!record(value) || !record(value.data)) throw new Error("Invalid active sessions");
      const rows = Object.entries(value.data);
      if (rows.some(([id, status]) => !sessionID(id) || !record(status) || status.type !== "running"))
        throw new Error("Invalid active session");
      return rows.length > 0;
    }

    try {
      if (await active()) return result("busy");

      const ids = [];
      const seenIDs = new Set();
      const cursors = new Set();
      let cursor = null;
      for (let page = 0; ; page++) {
        if (page >= MAX_PAGES) throw new Error("Too many session pages");
        const value = await get(cursor === null ? "/api/session?limit=100" :
          "/api/session?cursor=" + encodeURIComponent(cursor));
        if (!record(value) || !Array.isArray(value.data) || !record(value.cursor) ||
          !(value.cursor.next === null ||
            (typeof value.cursor.next === "string" && value.cursor.next.length > 0 && value.cursor.next.length <= 8192)))
          throw new Error("Invalid session page");
        for (const row of value.data) {
          if (!record(row) || !sessionID(row.id) || seenIDs.has(row.id))
            throw new Error("Invalid or repeated session");
          seenIDs.add(row.id);
          ids.push(row.id);
          if (ids.length > MAX_SESSIONS) throw new Error("Too many sessions");
        }
        cursor = value.cursor.next;
        if (cursor === null) break;
        if (cursors.has(cursor)) throw new Error("Repeated session cursor");
        cursors.add(cursor);
      }

      let offset = 0;
      let queued = false;
      await Promise.all(Array.from({ length: Math.min(CONCURRENCY, ids.length) }, async () => {
        while (!queued && offset < ids.length) {
          const id = ids[offset++];
          const value = await get("/api/session/" + encodeURIComponent(id) + "/inbox");
          if (!record(value) || !Array.isArray(value.data)) throw new Error("Invalid session inbox");
          // All returned items are undelivered, including resume:false prompts and
          // synthetic, compaction, or move items. Never inspect or expose payloads.
          if (value.data.length) queued = true;
        }
      }));
      if (queued) return result("queued");
      if (await active()) return result("busy");
      if (controller.signal.aborted || Date.now() >= deadline) return result("unavailable");
      return result("idle");
    } catch {
      return result("unavailable");
    } finally {
      clearTimeout(timer);
      controller.abort();
    }
  };
}

// This is a bounded snapshot of one OpenCode server process. The gateway must
// gate new website work while checking, then use Strata's atomic non-waiting
// unload guard for inference admitted concurrently by local clients.
module.exports = { createOpenCodeIdleCheck };
