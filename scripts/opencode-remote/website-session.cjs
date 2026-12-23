"use strict";

const http = require("node:http");
const { win32 } = require("node:path");
const { randomBytes } = require("node:crypto");

const STRATA_MODEL = Object.freeze({ providerID: "strata", id: "qwen4-35b-a3b-ud-q4_k_xl" });
const MAX_RESPONSE_BYTES = 256 * 1024;
const MAX_SCOPE_SESSIONS = 256;
const MAX_LIST_SESSIONS = 1000;
const record = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const validID = (value) => typeof value === "string" && /^ses[A-Za-z0-9_-]{1,200}$/.test(value);
const messageID = (value) => typeof value === "string" && /^msg_[A-Za-z0-9_-]{1,200}$/.test(value);
const strataModel = (value) => record(value) && value.providerID === STRATA_MODEL.providerID && value.id === STRATA_MODEL.id;
const failure = () => Object.assign(new Error("Unable to open the website chat."), { code: "WEBSITE_SESSION_UNAVAILABLE" });

function newWebsiteSessionID() {
  return "ses_" + randomBytes(24).toString("hex");
}

async function createWebsiteSession({ password, upstreamPort = 4097, timeoutMs = 5000, id = newWebsiteSessionID(), input = {} } = {}) {
  if (typeof password !== "string" || password.length < 16 ||
    !Number.isInteger(upstreamPort) || upstreamPort < 1 || upstreamPort > 65535 ||
    !Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > 30000 || !validID(id) || !record(input) ||
    Object.keys(input).some((key) => !["id", "model", "location", "title", "agent", "parentID", "permissions", "metadata"].includes(key)) ||
    (input.parentID != null && !validID(input.parentID))) throw failure();
  // The gateway owns this ID. Reusing it for a transport retry is idempotent;
  // neither a browser-supplied ID nor an existing chat should be passed here.
  let body;
  try { body = JSON.stringify({ ...input, id, model: STRATA_MODEL }); }
  catch { throw failure(); }
  if (Buffer.byteLength(body) > MAX_RESPONSE_BYTES) throw failure();
  return new Promise((resolve, reject) => {
    let settled = false;
    let timer;
    let request;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (value) resolve(value);
      else reject(failure());
      request?.destroy();
    };
    request = http.request({
      hostname: "127.0.0.1", port: upstreamPort, path: "/api/session", method: "POST",
      maxHeaderSize: 16384,
      headers: {
        Authorization: "Basic " + Buffer.from("opencode:" + password).toString("base64"),
        Accept: "application/json", "Content-Type": "application/json", "Content-Length": Buffer.byteLength(body),
      },
    }, (response) => {
      if (response.statusCode !== 200) { response.destroy(); finish(); return; }
      let bytes = 0;
      const chunks = [];
      response.on("data", (chunk) => {
        bytes += chunk.length;
        if (bytes > MAX_RESPONSE_BYTES) { response.destroy(); finish(); }
        else chunks.push(chunk);
      });
      response.once("aborted", () => finish());
      response.once("error", () => finish());
      response.once("end", () => {
        try {
          const result = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          const session = result?.data;
          if (!record(session) || session.id !== id || !strataModel(session.model) ||
            (input.parentID == null ? session.parentID != null : session.parentID !== input.parentID) ||
            session.fork != null || session.revert != null ||
            !record(session.location) || typeof session.location.directory !== "string" ||
            !record(session.time) || !Number.isFinite(session.time.created) || !Number.isFinite(session.time.updated)) {
            finish();
            return;
          }
          finish(session);
        } catch { finish(); }
      });
    });
    request.once("error", () => finish());
    timer = setTimeout(() => finish(), timeoutMs);
    request.end(body);
  });
}

// This endpoint has no client-selected destination. The native server copies
// the prefix locally, including prior tool context, without rerunning any turn.
async function forkWebsiteSession({ upstreamPort, password, source, before }) {
  if (!validID(source) || !messageID(before) || !Number.isInteger(upstreamPort) ||
      upstreamPort < 1 || upstreamPort > 65535 || typeof password !== "string" || password.length < 16)
    throw failure();
  const signal = AbortSignal.timeout(15000);
  const authorization = "Basic " + Buffer.from("opencode:" + password).toString("base64");
  async function read(suffix, limit, body) {
    const reply = await fetch("http://127.0.0.1:" + upstreamPort + "/api/session/" + source + suffix, {
      method: body ? "POST" : "GET", body, signal, redirect: "error",
      headers: { authorization, "content-type": "application/json", accept: "application/json" },
    });
    if (reply.status !== 200) {
      await reply.body?.cancel();
      throw failure();
    }
    const chunks = [];
    let bytes = 0;
    for await (const chunk of reply.body) {
      bytes += chunk.length;
      if (bytes > limit) throw failure();
      chunks.push(chunk);
    }
    return JSON.parse(Buffer.concat(chunks).toString("utf8"))?.data;
  }
  // "before" must identify a submitted user turn in this exact chat. Allow
  // for base64 expansion of the chat's 10 MiB attachment limit.
  const prompt = await read("/message/" + before, 16 * 1024 * 1024);
  if (prompt?.id !== before || prompt.type !== "user") throw failure();
  return read("/fork", MAX_RESPONSE_BYTES, JSON.stringify({ before }));
}

function createWebsiteSessionScope(root) {
  const rootID = root?.id;
  const projectID = root?.projectID;
  const directoryKey = (value) => typeof value === "string" && win32.isAbsolute(value)
    ? win32.normalize(value).replace(/\\$/, "").toLowerCase() : null;
  const directory = directoryKey(root?.location?.directory);
  if (!validID(rootID) || typeof projectID !== "string" || !projectID.trim() || !directory) throw failure();
  const owned = new Set([rootID]);
  // Only top-level chats belong in the switcher. Agent sub-sessions can be
  // reachable for tool activity without ever appearing as a user's chat.
  const chats = new Set([rootID]);
  const has = (id) => validID(id) && owned.has(id);

  // Only the private server's launch response identifies this website's project.
  // A saved directory can belong to multiple records after a project is recreated.
  function filterProjects(rows) {
    if (!Array.isArray(rows)) throw failure();
    const current = rows.find((item) => record(item) && item.id === projectID);
    if (!current) return [];
    if (!Array.isArray(current.sandboxes) || typeof current.canonical !== "string") throw failure();
    if (directoryKey(current.canonical) !== directory) return [];
    return [{ ...current, sandboxes: current.sandboxes.filter((item) => directoryKey(item) === directory) }];
  }

  function filterDirectories(rows) {
    if (!Array.isArray(rows)) throw failure();
    return rows.filter((row) => record(row) && directoryKey(row.directory) === directory);
  }

  function add(id) {
    if (!validID(id) || (!owned.has(id) && owned.size >= MAX_SCOPE_SESSIONS)) throw failure();
    owned.add(id);
  }

  function trackCreated(requestBody, responseBody) {
    // A successful POST can return an existing session unchanged. The gateway
    // must generate requestBody.id itself before forwarding the create request.
    const session = responseBody?.data;
    if (!record(requestBody) || !validID(requestBody.id) ||
      !record(session) || session.id !== requestBody.id || !strataModel(requestBody.model) ||
      !strataModel(session.model) || session.fork != null) throw failure();
    const parent = requestBody.parentID;
    if (parent != null) {
      if (!has(parent) || session.parentID !== parent) throw failure();
    } else if (session.parentID != null) throw failure();
    add(session.id);
    if (parent == null) chats.add(session.id);
    return session;
  }

  function trackFork(source, before, info) {
    const fork = info?.fork;
    const original = root.metadata?.websiteChat;
    const saved = info?.metadata?.websiteChat;
    if (!chats.has(source) || !messageID(before) || !validID(info?.id) ||
        !/^ses_[0-9a-f]{12}[A-Za-z0-9]{14}$/.test(info.id) || has(info.id) ||
        info.parentID != null || info.time?.archived || info.revert != null || !strataModel(info.model) ||
        info.projectID !== projectID || directoryKey(info.location?.directory) !== directory ||
        fork?.sessionID !== source || fork.boundary?.type !== "before" || fork.boundary.messageID !== before ||
        original?.version !== 1 || saved?.version !== 1 || saved.launchID !== original.launchID ||
        saved.administrator !== original.administrator || !Array.isArray(info.permissions) || info.permissions.length !== 1 ||
        !info.permissions.some(rule => rule.action === "external_directory" && rule.resource === "*" && rule.effect === "deny"))
      throw failure();
    add(info.id);
    chats.add(info.id);
  }

  const childOfOwned = (info) => record(info) && validID(info.id) && has(info.parentID) && info.fork == null &&
    (!info.location || directoryKey(info.location.directory) === directory) &&
    (info.model == null || strataModel(info.model));

  function adoptChild(info) {
    if (!childOfOwned(info)) return false;
    add(info.id);
    return true;
  }

  function filterList(body) {
    if (!record(body) || !Array.isArray(body.data) || body.data.length > MAX_LIST_SESSIONS || !record(body.cursor) ||
      body.data.some((session) => !record(session) || !validID(session.id)) ||
      (body.cursor.previous !== undefined && body.cursor.previous !== null && typeof body.cursor.previous !== "string") ||
      (body.cursor.next !== null && typeof body.cursor.next !== "string")) throw failure();
    // List data cannot introduce independent roots. Native agent-created
    // children are admitted only by a chain reaching this launch's owned ID.
    let changed = true;
    while (changed) {
      changed = false;
      for (const session of body.data) {
        if (!owned.has(session.id) && adoptChild(session)) changed = true;
      }
    }
    return {
      data: body.data.filter((session) => has(session.id)),
      // Cursors must survive filtering so subsequent owned results are reachable.
      cursor: { previous: body.cursor.previous ?? null, next: body.cursor.next },
    };
  }

  function filterActive(body) {
    if (!record(body) || !record(body.data) || Object.keys(body.data).length > MAX_LIST_SESSIONS ||
      Object.entries(body.data).some(([id, status]) => !validID(id) || !record(status) || status.type !== "running")) throw failure();
    return { data: Object.fromEntries(Object.entries(body.data).filter(([id]) => has(id))) };
  }

  function filterRelated(body) {
    if (!record(body) || !Array.isArray(body.data) || body.data.length > MAX_LIST_SESSIONS ||
      (body.location !== undefined && !record(body.location))) throw failure();
    // Forms, permission requests, and jobs refer directly to their owning
    // chat. These lists cannot grant ownership of another chat or descendant.
    const data = body.data.filter((item) => record(item) && has(item.sessionID));
    return body.location === undefined ? { data } : { location: body.location, data };
  }

  function allowsPath(pathname) {
    if (typeof pathname !== "string" || !pathname.startsWith("/") || /[%?#\\]/.test(pathname)) return false;
    if (pathname === "/api/session" || pathname === "/api/session/active") return true;
    if (pathname.startsWith("/server/") && /\/session(?:\/|$)/.test(pathname)) {
      const native = /^\/server\/[A-Za-z0-9_=-]+\/session\/([^/]+)\/?$/.exec(pathname);
      return !!native && has(native[1]);
    }
    const session = /^\/api\/(?:experimental\/)?session\/([^/]+)(?:\/|$)/.exec(pathname) ||
      /^\/api\/experimental\/push\/(?:device\/[^/]+\/)?session\/([^/]+)(?:\/|$)/.exec(pathname);
    return session ? has(session[1]) : true;
  }

  function filterEvent(value, wrapperDepth = 0) {
    if (record(value) && value.type === undefined && wrapperDepth < 3) {
      // Accept the decoded SSE envelope as well as its already-parsed native
      // event. Keep the original wrapper shape for the gateway transport.
      const keys = Object.keys(value);
      if (keys.length === 1 && keys[0] === "data" && record(value.data))
        return filterEvent(value.data, wrapperDepth + 1) ? value : null;
      if (typeof value.event === "string" && keys.every((key) => ["id", "event", "data"].includes(key))) {
        try {
          const inner = typeof value.data === "string" ? JSON.parse(value.data) : value.data;
          return filterEvent(inner, wrapperDepth + 1) ? value : null;
        } catch { return null; }
      }
    }
    if (!record(value) || typeof value.type !== "string" || !record(value.data)) return null;
    if (value.type === "filesystem.changed" && directoryKey(value.data.location?.directory) !== directory) return null;
    // Global project and worktree updates can repopulate the native picker
    // even after the initial inventory was filtered. Ignore unscoped updates.
    if (value.type === "project.updated" || value.type.startsWith("worktree.")) {
      const data = value.data;
      const id = value.type === "project.updated" ? data.id : data.projectID;
      if (id !== projectID || (data.directory && directoryKey(data.directory) !== directory) ||
          (data.canonical && directoryKey(data.canonical) !== directory)) return null;
      if (data.sandboxes?.length) return null;
    }
    const candidate = value.type === "session.created" ? { ...value.data, id: value.data.sessionID } : null;
    const child = childOfOwned(candidate) ? candidate : null;
    if (value.type.startsWith("session.") && !validID(value.data.sessionID)) return null;
    const refs = new Set();
    const seen = new Set();
    let nodes = 0;
    const visit = (node, depth = 0) => {
      if (node === null || typeof node !== "object") return true;
      if (++nodes > 8192 || depth > 24 || seen.has(node)) return false;
      seen.add(node);
      for (const [key, child] of Object.entries(node)) {
        if (/^(?:sessionID|session_id|parentID|parentSessionID|childSessionID)$/.test(key) && child != null) {
          if (!validID(child)) return false;
          refs.add(child);
        }
        if (!visit(child, depth + 1)) return false;
      }
      return true;
    };
    if (!visit(value) || [...refs].some((id) => !has(id) && id !== child?.id)) return null;
    if (child) add(child.id);
    if (refs.size) return value;
    // The native V2 stream combines chat events and global discovery updates.
    // Preserve discovery/MCP/config changes without forwarding unscoped chat,
    // terminal output, TUI prompts, or unknown future content-bearing events.
    const global = new Set([
      "server.connected", "location.shutdown", "models-dev.refreshed", "credential.updated", "credential.switched",
      "integration.updated", "provider.updated", "model.updated", "agent.updated", "filesystem.changed", "reference.updated",
      "plugin.updated", "project.updated", "worktree.updated", "worktree.resolved", "command.updated", "config.updated",
      "skill.updated", "websearch.updated", "experimental.push.updated", "artifact.updated", "env_secret.updated",
      "installation.updated", "installation.update-available", "vcs.branch.updated", "mcp.status.changed",
      "mcp.resources.changed", "experimental.mcp.event",
    ]);
    return global.has(value.type) ? value : null;
  }

  return Object.freeze({ has, chatIDs: () => [...chats], trackCreated, trackFork, adoptChild, filterList, filterActive, filterRelated,
    projectID, filterProjects, filterDirectories, allowsPath, filterEvent });
}

module.exports = { STRATA_MODEL, newWebsiteSessionID, createWebsiteSession, forkWebsiteSession, createWebsiteSessionScope };
