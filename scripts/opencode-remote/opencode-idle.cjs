"use strict";

const http = require("node:http");
const { createHash } = require("node:crypto");

const MAX_PAGES = 32;
const MAX_SESSIONS = 1000;
const MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const CONCURRENCY = 6;

const record = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const sessionID = (value) => typeof value === "string" && /^ses[A-Za-z0-9_-]{1,200}$/.test(value);
const result = (reason) => ({ idle: reason === "idle", reason });

// OpenCode 2.5.1's fork-notice plugin posts one fixed resume:false
// reminder before the first prompt. An interrupted edit can leave it there
// indefinitely. Match that exact notice on a confirmed fork only.
function passiveForkNotice(item, session) {
  return sessionID(session.fork?.sessionID) && session.fork.sessionID !== session.id &&
    item?.id === "msg_fork_notice_" + session.id && item.sessionID === session.id &&
    item.type === "synthetic" && item.delivery === "steer" && Number.isFinite(item.time?.created) &&
    Object.keys(item).length === 6 && record(item.payload) && Object.keys(item.payload).length === 2 &&
    item.payload.description === "Fork notice" && typeof item.payload.text === "string" &&
    item.payload.text.length === 1054 && createHash("sha256").update(item.payload.text).digest("hex") ===
      "6473dc137e879ad00bca75d54d1626e0c7b200d5f31d7ac34c8223dc82b1f79f";
}

function passiveUserShellNotice(item, owner) {
  // OpenCode 2.5.1 session/session.ts records ShellResult.userNotification with
  // resume:false after the command has exited. This is context for a future
  // turn, not a queued inference request. Preserve it; exempt only the exact
  // successful user-shell shape from shell/result.ts, never background job
  // notifications (jobID) or unknown synthetic inputs. No text is returned.
  if (!record(item) || item.type !== "synthetic" || item.delivery !== "steer" ||
    item.sessionID !== owner || !record(item.time) || !Number.isFinite(item.time.created) ||
    !record(item.payload)) return false;
  const payload = item.payload;
  const metadata = payload.metadata;
  if (Object.keys(payload).some((key) => !["text", "metadata"].includes(key)) ||
    typeof payload.text !== "string" || !record(metadata) ||
    Object.keys(metadata).some((key) => !["source", "shellID", "state", "truncated", "exit"].includes(key)) ||
    metadata.source !== "shell" || metadata.state !== "completed" ||
    metadata.exit !== 0 || typeof metadata.truncated !== "boolean" ||
    typeof metadata.shellID !== "string" || !/^sh_[A-Za-z0-9_-]{1,200}$/.test(metadata.shellID)) return false;
  const prefix = "The following shell command was executed by the user:\n" +
    '<background-result kind="shell" id="' + metadata.shellID + '" state="completed" command="';
  return payload.text.startsWith(prefix) && payload.text.endsWith("\n</background-result>");
}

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

    async function terminalShellNotices(items, owner) {
      if (!items.length) return true;
      if (items.length > 100 || items.some((item) => !passiveUserShellNotice(item, owner))) return false;
      const waiting = new Set(items);
      const cursors = new Set();
      let cursor = null;
      let count = 0;
      for (let page = 0; page < 8; page++) {
        // Filter on the server: no user/assistant prompt history is requested.
        const suffix = cursor === null ? "&limit=100&order=desc" : "&cursor=" + encodeURIComponent(cursor);
        const value = await get("/api/session/" + encodeURIComponent(owner) + "/message?type=shell" + suffix);
        if (!record(value) || !Array.isArray(value.data) || !record(value.cursor) ||
          !(value.cursor.next === null || (typeof value.cursor.next === "string" &&
            value.cursor.next.length > 0 && value.cursor.next.length <= 8192)))
          throw new Error("Invalid shell history");
        count += value.data.length;
        if (count > 500) throw new Error("Too much shell history");
        for (const message of value.data) {
          if (!record(message) || message.type !== "shell" || typeof message.shellID !== "string")
            throw new Error("Invalid shell history item");
          for (const item of waiting) {
            if (message.shellID !== item.payload.metadata.shellID) continue;
            // Corroborate the exact notice against the recorded successful exit;
            // a template-looking synthetic item alone cannot establish idle.
            const prefix = "The following shell command was executed by the user:\n" +
              '<background-result kind="shell" id="' + message.shellID + '" state="completed" command="' + message.command + '">\n';
            if (message.status !== "exited" || message.exit !== 0 || typeof message.command !== "string" ||
              !record(message.time) || !Number.isFinite(message.time.completed) ||
              message.time.completed > item.time.created || !item.payload.text.startsWith(prefix)) return false;
            waiting.delete(item);
          }
        }
        if (!waiting.size) return true;
        cursor = value.cursor.next;
        if (cursor === null) return false;
        if (cursors.has(cursor)) throw new Error("Repeated shell history cursor");
        cursors.add(cursor);
      }
      throw new Error("Too many shell history pages");
    }

    try {
      if (await active()) return result("busy");

      const sessions = [];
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
          sessions.push({ id: row.id, fork: row.fork });
          if (sessions.length > MAX_SESSIONS) throw new Error("Too many sessions");
        }
        cursor = value.cursor.next;
        if (cursor === null) break;
        if (cursors.has(cursor)) throw new Error("Repeated session cursor");
        cursors.add(cursor);
      }

      let offset = 0;
      let queued = false;
      await Promise.all(Array.from({ length: Math.min(CONCURRENCY, sessions.length) }, async () => {
        while (!queued && offset < sessions.length) {
          const session = sessions[offset++];
          const { id } = session;
          const value = await get("/api/session/" + encodeURIComponent(id) + "/inbox");
          if (!record(value) || !Array.isArray(value.data)) throw new Error("Invalid session inbox");
          // User prompts, background results and unknown/control items remain
          // blockers, even when parked by resume:false. These checks only
          // read passive context. They never delete or deliver it.
          if (value.data.length === 1 && passiveForkNotice(value.data[0], session)) continue;
          if (!(await terminalShellNotices(value.data, id))) queued = true;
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
