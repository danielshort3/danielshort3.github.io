"use strict";

const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const { Transform } = require("node:stream");
const { StringDecoder } = require("node:string_decoder");
const { WebSocket, WebSocketServer } = require("ws");
const { createStrataStatus } = require("./strata-status.cjs");
const { createOpenCodeIdleCheck } = require("./opencode-idle.cjs");
const { createStrataUnload } = require("./strata-unload.cjs");
const { createFollowUps } = require("./website-follow-up.cjs");
const { createWebsiteSession, createWebsiteSessionScope, forkWebsiteSession, newWebsiteSessionID } = require("./website-session.cjs");
const { createWebsiteWorkspace, sameDirectory, workspaceFile } = require("./website-workspace.cjs");

const SITE = "https://www.danielshort.me";
const HOST = "daniel-pc.tail9686c5.ts.net";
const ORIGIN = "https://" + HOST;
const COOKIE = "__Host-opencode_gateway";
const EMBED_COOKIE = "__Host-opencode_embed";
const MAX_AGE = 60 * 60;
const LAUNCH = "/opencode-launch";
const EMBED = "/opencode-embed";
const EMBED_LOGOUT = EMBED + "/logout";
const MOBILE = "/website-chat";
const MODEL_STATUS = "/website-model-status";
const HARDWARE = "/website-hardware";
const WEBSITE_SESSION = "/website-session";
const WEBSITE_START = "/website-start";
const TAB_CLOSE = "/website-tab/close";
const TAB_SCRIPT = "/website-tab.js";
const LIST_FILTERS = new Map([
  ["/api/session", "filterList"],
  ["/api/session/active", "filterActive"],
  ["/api/form", "filterRelated"],
  ["/api/permission/request", "filterRelated"],
  ["/api/experimental/job", "filterRelated"],
  ["/api/project", "filterProjects"],
  ["/api/debug/location", "filterDirectories"],
  ["/api/worktree", "filterDirectories"],
]);
const MOBILE_FILES = new Map([
  [MOBILE, ["index.html", "text/html; charset=utf-8"]],
  [MOBILE + "/app.js", ["app.js", "application/javascript; charset=utf-8"]],
  [MOBILE + "/stream.js", ["stream.js", "application/javascript; charset=utf-8"]],
  [MOBILE + "/workspace.js", ["workspace.js", "application/javascript; charset=utf-8"]],
  [MOBILE + "/panel.js", ["panel.js", "application/javascript; charset=utf-8"]],
  [MOBILE + "/chats.js", ["chats.js", "application/javascript; charset=utf-8"]],
  [MOBILE + "/chats.css", ["chats.css", "text/css; charset=utf-8"]],
  [MOBILE + "/workspace.css", ["workspace.css", "text/css; charset=utf-8"]],
  [MOBILE + "/code.css", ["code.css", "text/css; charset=utf-8"]],
  [
    MOBILE + "/render.js",
    ["render.js", "application/javascript; charset=utf-8"],
  ],
  [MOBILE + "/styles.css", ["styles.css", "text/css; charset=utf-8"]],
  [MOBILE + "/Inter-Latin.woff2", ["Inter-Latin.woff2", "font/woff2"]],
]);
const LOGOUT = "/opencode-logout";
const SITE_TOOL = SITE + "/tools/opencode";
// OpenCode 2.5.1 embeds a single inline theme initializer before its module bundle.
const CSP =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval' 'sha256-8yYs9IMN4QbDLavzCrz8h5jzbwhLBSd3EzUgsJsTI3g='; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' wss://" +
  HOST +
  "; media-src 'self' data: blob:; worker-src 'self' blob:; frame-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'";

function fail(status, message) {
  const error = new Error(message);
  error.status = status;
  throw error;
}

const safeHeaders = {
  "Cache-Control": "private, no-store, max-age=0",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Cross-Origin-Resource-Policy": "same-origin",
  "Content-Security-Policy": CSP,
};

const embedHeaders = { ...safeHeaders };
delete embedHeaders["X-Frame-Options"];
embedHeaders["Content-Security-Policy"] = CSP.replace(
  "frame-ancestors 'none'",
  "frame-ancestors " + SITE,
);
// Native workspace documents can also be shown inside the authenticated chat.
// The public site remains the only permitted external ancestor.
const workspaceHeaders = {
  "Content-Security-Policy": embedHeaders["Content-Security-Policy"].replace(
    "frame-ancestors " + SITE + ";", "frame-ancestors " + SITE + " 'self';"),
};
const closedScript = `window.parent.postMessage({type:"opencode:closed",strata:document.documentElement.dataset.strata},${JSON.stringify(SITE)});`;
const closedHash = crypto
  .createHash("sha256")
  .update(closedScript)
  .digest("base64");

function response(res, status, text, headers = {}) {
  res.writeHead(status, {
    ...(res.embedded ? embedHeaders : safeHeaders),
    ...(res.modelStatusCors || {}),
    "Content-Type": "text/plain; charset=utf-8",
    ...headers,
  });
  res.end(text);
}

function requestPath(raw) {
  if (
    typeof raw !== "string" ||
    raw.length > 16384 ||
    !raw.startsWith("/") ||
    /[\\#\r\n]/.test(raw) ||
    raw.startsWith("//")
  )
    fail(400, "Invalid request path.");
  const rawPath = raw.split("?")[0];
  let decoded;
  try {
    decoded = decodeURIComponent(rawPath);
  } catch {
    fail(400, "Invalid request path.");
  }
  if (
    /%2f|%5c/i.test(rawPath) ||
    /[%\\\x00-\x1f\x7f;]/.test(decoded) ||
    decoded.includes("//") ||
    decoded.split("/").some((part) => part === ".." || part === ".")
  )
    fail(400, "Invalid request path.");
  return { url: new URL(raw, ORIGIN), pathname: decoded };
}

function nativeRestricted(target, method) {
  const p = target.pathname.toLowerCase();
  if (target.url.searchParams.has("auth_token")) return true;
  if (
    /^\/(?:auth|opencode-launch|opencode-logout|opencode-embed)(?:\/|$)/.test(p)
  )
    return true;
  if (
    /^\/api\/(?:pair|auth|server\/(?:pair|remote|password)|service|remote)(?:\/|$)/.test(
      p,
    )
  )
    return true;
  if (
    /^\/api\/experimental\/(?:secret|machine\/link|push|browser\/tunnel|space)(?:\/|$)/.test(
      p,
    )
  )
    return true;
  if (
    method !== "GET" &&
    method !== "HEAD" &&
    /^\/api\/(?:credential|config|integration|experimental\/(?:config|machine|automation))(?:\/|$)/.test(
      p,
    )
  )
    return true;
  return false;
}

// The embedded chat uses a smaller API than the standalone OpenCode client.
// In particular it does not need native file search, terminal or worktree edits.
function chatRequestAllowed(route, method) {
  if (method === "GET" && (LIST_FILTERS.has(route.replace(/\/$/, "")) ||
      ["/api/info", "/api/model", "/api/event"].includes(route))) return true;
  const action = /^\/api\/session\/ses[A-Za-z0-9_-]+(?:\/(.+))?$/.exec(route);
  if (!action) return false;
  const suffix = action[1];
  if (method === "GET") return !suffix || ["message", "diff", "permission", "form"].includes(suffix);
  if (method === "POST") return ["prompt", "model", "interrupt"].includes(suffix) ||
    /^(?:permission|form)\/[^/]+\/reply$/.test(suffix);
  return method === "DELETE" && /^form\/[^/]+$/.test(suffix);
}

function ticketClaims(ticket, secret, now) {
  const parts = /^([A-Za-z0-9_-]{1,3500})\.([A-Za-z0-9_-]{43})$/.exec(ticket);
  if (!parts) fail(403, "Invalid or expired launch.");
  const expected = crypto
    .createHmac("sha256", secret)
    .update(parts[1])
    .digest("base64url");
  if (!crypto.timingSafeEqual(Buffer.from(parts[2]), Buffer.from(expected)))
    fail(403, "Invalid or expired launch.");
  let c;
  try {
    c = JSON.parse(Buffer.from(parts[1], "base64url").toString("utf8"));
  } catch {
    fail(403, "Invalid or expired launch.");
  }
  const t = Math.floor(now / 1000);
  if (
    !c ||
    c.v !== 1 ||
    c.aud !== "home-opencode" ||
    c.iss !== SITE ||
    c.origin !== SITE ||
    typeof c.sub !== "string" ||
    !c.sub.trim() ||
    c.sub.length > 256 ||
    typeof c.jti !== "string" ||
    !/^[A-Za-z0-9_-]{22}$/.test(c.jti) ||
    !Number.isSafeInteger(c.iat) ||
    !Number.isSafeInteger(c.exp) ||
    c.iat > t + 5 ||
    c.exp <= t ||
    c.exp <= c.iat ||
    c.exp - c.iat > 60
  )
    fail(403, "Invalid or expired launch.");
  return c;
}

async function readForm(req, embedded) {
  const length = req.headers["content-length"];
  if (
    req.headers["content-type"]?.split(";")[0].toLowerCase() !==
      "application/x-www-form-urlencoded" ||
    !/^\d{1,4}$/.test(length || "") ||
    Number(length) > 4096 ||
    req.headers["content-encoding"]
  ) {
    fail(400, "Invalid launch form.");
  }
  const chunks = [];
  let bytes = 0;
  for await (const chunk of req) {
    bytes += chunk.length;
    if (bytes > 4096) fail(413, "Launch form too large.");
    chunks.push(chunk);
  }
  const fields = new URLSearchParams(Buffer.concat(chunks).toString("utf8"));
  if (
    !fields.has("ticket") ||
    (fields.size !== 1 &&
      !(embedded && fields.size === 2 && fields.get("view") === "mobile"))
  )
    fail(400, "Invalid launch form.");
  return {
    ticket: fields.get("ticket"),
    mobile: fields.get("view") === "mobile",
  };
}

function sessionForCookie(req, sessions, cookie) {
  const values = (req.headers.cookie || "")
    .split(";")
    .map((v) => v.trim())
    .filter((v) => v.startsWith(cookie + "="));
  if (values.length !== 1) return;
  const s = sessions.get(values[0].slice(cookie.length + 1));
  return s && s.cookie === cookie && s.exp > Date.now() ? s : undefined;
}

function sessionFrom(req, sessions) {
  return (
    sessionForCookie(req, sessions, EMBED_COOKIE) ||
    sessionForCookie(req, sessions, COOKIE)
  );
}

async function readChatRequest(req, limit = 262144) {
  if (req.headers["content-type"]?.split(";")[0] !== "application/json" || req.headers["content-encoding"])
    fail(400, "Use a JSON chat request.");
  let bytes = 0;
  const chunks = [];
  for await (const chunk of req) {
    bytes += chunk.length;
    if (bytes > limit) fail(413, "Chat request too large.");
    chunks.push(chunk);
  }
  let input;
  try { input = JSON.parse(Buffer.concat(chunks).toString("utf8")); }
  catch { fail(400, "Invalid chat request."); }
  if (!input || typeof input !== "object" || Array.isArray(input)) fail(400, "Invalid chat request.");
  return input;
}

function verifyHost(req) {
  if (![HOST, HOST + ":443"].includes(req.headers.host?.toLowerCase()))
    fail(403, "Unknown gateway host.");
}

function sameOriginRequest(req, homeNavigation = false) {
  const origin = req.headers.origin,
    site = req.headers["sec-fetch-site"];
  const navigating =
    homeNavigation &&
    req.method === "GET" &&
    req.headers["sec-fetch-mode"] === "navigate";
  if (navigating) return;
  if (
    (origin && origin !== ORIGIN) ||
    (site && !["same-origin", "none"].includes(site))
  )
    fail(403, "Cross-origin request denied.");
  if (!["GET", "HEAD"].includes(req.method) && origin !== ORIGIN)
    fail(403, "Same-origin request required.");
}

function revoke(session, sessions) {
  if (!session) return;
  sessions.delete(session.id);
  clearTimeout(session.timer);
  clearTimeout(session.closeTimer);
  for (const close of [...session.pending]) close();
}

function track(session, onClose) {
  if (session.pending.size >= 128) fail(429, "Too many active requests.");
  session.pending.add(onClose);
  return () => session.pending.delete(onClose);
}

function upstreamHeaders(req, basic, upstreamOrigin) {
  const headers = { authorization: basic };
  for (const [k, v] of Object.entries(req.headers)) {
    if (
      /^(?:accept|accept-encoding|accept-language|content-type|content-length|range|last-event-id|user-agent|if-range|x-opencode-directory|x-opencode-workspace)$/.test(
        k,
      )
    )
      headers[k] = v;
  }
  if (req.headers.origin) headers.origin = upstreamOrigin;
  return headers;
}

function sessionCookie(name, value, seconds) {
  const policy =
    name === EMBED_COOKIE ? "SameSite=None; Partitioned" : "SameSite=Lax";
  return (
    name +
    "=" +
    value +
    "; Path=/; Secure; HttpOnly; " +
    policy +
    "; Max-Age=" +
    seconds
  );
}

function createGateway({
  secret,
  password,
  nonceDir,
  workspaceDir = path.join(nonceDir, "workspaces"),
  mobileDir = path.join(__dirname, "mobile"),
  upstreamPort = 4097,
  sessionSeconds = MAX_AGE,
  tabCloseDelayMs = 1500,
  strataStatusOptions,
  followUpPort = 8080,
  checkOpenCodeIdle,
  unloadStrata,
  createChat,
}) {
  if (
    !secret ||
    Buffer.byteLength(secret) < 32 ||
    !password ||
    Buffer.byteLength(password) < 16
  )
    throw Error("Gateway credentials are missing or too short.");
  fs.mkdirSync(nonceDir, { recursive: true, mode: 0o700 });
  const basic =
    "Basic " + Buffer.from("opencode:" + password).toString("base64");
  const upstreamOrigin = "http://127.0.0.1:" + upstreamPort;
  const sessions = new Map();
  const getStrataStatus = createStrataStatus(strataStatusOptions);
  const checkIdle = checkOpenCodeIdle || createOpenCodeIdleCheck({ upstreamPort, password });
  const unloadIfIdle = unloadStrata || createStrataUnload();
  const followUps = createFollowUps({ upstreamPort, password, strataPort: followUpPort });
  const freshChat = createChat || ((input = {}, id) => createWebsiteSession({ password, upstreamPort, input, id }));
  async function startChat(directory, websiteChat, input = {}, id) {
    if (!directory) return freshChat(input, id);
    // Track the conversation in OpenCode's own persistent record. The signed
    // launch determines attribution, even on retries or client-created chats.
    const chat = await freshChat({
      ...input, location: { directory }, metadata: { websiteChat },
      permissions: [{ action: "external_directory", resource: "*", effect: "deny" }],
    }, id);
    if (!sameDirectory(directory, chat?.location?.directory)) fail(502, "Unable to open the new workspace.");
    const saved = chat.metadata?.websiteChat;
    if (saved?.version !== websiteChat.version || saved.launchID !== websiteChat.launchID ||
        saved.administrator !== websiteChat.administrator) fail(502, "Could not verify local chat tracking.");
    return chat;
  }
  let uncertainMutation = false;
  let lifecycleGate = Promise.resolve();
  function lifecycle(operation) {
    const previous = lifecycleGate;
    let release;
    lifecycleGate = new Promise((resolve) => { release = resolve; });
    return previous.then(operation).finally(release);
  }

  async function endSession(session) {
    if (!session || sessions.get(session.id) !== session || session.exp <= Date.now())
      return "unavailable";
    // A forwarded mutation might still be entering OpenCode's inbox even after
    // its socket closes. Do not race that admission by relying on snapshots alone.
    const mutating = session.mutations > 0;
    revoke(session, sessions);
    const anotherSession = () => [...sessions.values()].some((s) => s.exp > Date.now());
    if (anotherSession()) return "kept-in-use";
    if (mutating) return "kept-busy";
    if (uncertainMutation) return "unavailable";
    try {
      const work = await checkIdle();
      if (work?.idle !== true || work.reason !== "idle")
        return ["busy", "queued"].includes(work?.reason) ? "kept-busy" : "unavailable";
      // All launches and closes share this gate. No new website session
      // can appear between this check and the atomic Strata control operation.
      if (anotherSession()) return "kept-in-use";
      if (uncertainMutation) return "unavailable";
      let result = await unloadIfIdle();
      // Strata observes disconnected suggestion requests on its next
      // cancellation poll. Recheck all work before a bounded second try.
      if (result === "kept-busy" && followUps.recentlyActive()) {
        await new Promise(resolve => setTimeout(resolve, 600));
        const again = await checkIdle();
        if (again?.idle === true && again.reason === "idle" && !anotherSession() && !uncertainMutation)
          result = await unloadIfIdle();
      }
      return ["unloaded", "already-unloaded", "kept-busy"].includes(result) ? result : "unavailable";
    } catch {
      return "unavailable";
    }
  }
  // Cookies are shared across tabs and can already belong to a newer launch
  // when the previous document sends its pagehide notice.
  function tabScript(req, session) {
    if (session.cookie !== EMBED_COOKIE || req.method !== "GET") return "";
    const dest = req.headers["sec-fetch-dest"];
    if (dest && dest !== "iframe" && dest !== "document") return "";
    clearTimeout(session.closeTimer);
    session.closeTimer = null;
    // Bound lost notices. If tracking is incomplete, rely on Strata's idle timer.
    if (session.pages?.size >= 128) session.pages = null;
    if (!session.pages) return "";
    const page = crypto.randomBytes(16).toString("base64url");
    session.pages.add(page);
    return '<script src="' + TAB_SCRIPT + '" data-website-page="' + page + '" defer></script>';
  }

  function closePage(session, page) {
    if (!session.pages?.delete(page) || session.pages.size) return;
    followUps.cancel(session);
    // A replacement document may arrive in either order during navigation.
    // Wait outside the lifecycle gate so a reload or new launch can win.
    const timer = setTimeout(() => {
      void lifecycle(async () => {
        if (session.closeTimer !== timer || session.pages.size || session.mutations) return;
        await endSession(session);
      }).catch(() => { /* Leave release to the idle timer if a check fails. */ });
    }, tabCloseDelayMs);
    session.closeTimer = timer;
    timer.unref();
  }

  const recentNonces = () => {
    const threshold = Date.now() - 120000;
    for (const name of fs.readdirSync(nonceDir)) {
      if (!/^[A-Za-z0-9_-]{22}\.used$/.test(name)) continue;
      const f = path.join(nonceDir, name);
      try {
        if (fs.statSync(f).mtimeMs < threshold) fs.unlinkSync(f);
      } catch (e) {
        if (e.code !== "ENOENT") throw e;
      }
    }
  };
  recentNonces();
  const reap = setInterval(() => {
    try {
      recentNonces();
    } catch {
      console.error("Unable to clean expired gateway launch records.");
    }
  }, 60000);
  reap.unref();

  function openSession(claims, previous, cookie) {
    if (sessions.size >= 256 && !previous)
      fail(429, "Too many active sessions.");
    let fd;
    try {
      fd = fs.openSync(path.join(nonceDir, claims.jti + ".used"), "wx", 0o600);
    } catch (e) {
      if (e.code === "EEXIST") fail(403, "This launch was already used.");
      throw e;
    }
    fs.closeSync(fd);
    revoke(previous, sessions);
    const s = {
      id: crypto.randomBytes(32).toString("base64url"),
      exp: Date.now() + sessionSeconds * 1000,
      cookie,
      subject: claims.sub,
      pending: new Set(),
      pages: new Set(),
      mutations: 0,
      followUps: new Map(),
    };
    s.pending.add(() => followUps.cancel(s));
    s.timer = setTimeout(() => revoke(s, sessions), sessionSeconds * 1000);
    s.timer.unref();
    sessions.set(s.id, s);
    return s;
  }

  function proxy(req, res, target, session) {
    const cancel = () => {
      up?.destroy();
      res.destroy();
    };
    let up;
    const release = track(session, cancel);
    const mutating = !["GET", "HEAD"].includes(req.method);
    let mutationCompleted = false;
    if (mutating) {
      followUps.cancel();
      session.mutations++;
    }
    const listRoute = target.pathname.replace(/\/$/, "").toLowerCase();
    const filterList = req.method === "GET" && session.scope[LIST_FILTERS.get(listRoute)];
    const scopedEvents = req.method === "GET" && listRoute === "/api/event";
    const nativeDocument = req.method === "GET" && (target.pathname === "/" || target.pathname.startsWith("/server/"));
    // Reserve the incoming page before waiting for a potentially slow native
    // HTML response. A failed navigation conservatively leaves the idle timer.
    const nativeTab = nativeDocument ? tabScript(req, session) : "";
    const proxyHeaders = upstreamHeaders(req, basic, upstreamOrigin);
    if (session.directory) {
      delete proxyHeaders["x-opencode-workspace"];
      proxyHeaders["x-opencode-directory"] = encodeURIComponent(session.directory);
    }
    if (filterList || scopedEvents || nativeDocument) proxyHeaders["accept-encoding"] = "identity";
    if (filterList) {
      delete proxyHeaders.range;
      delete proxyHeaders["if-range"];
    }
    up = http.request(
      {
        hostname: "127.0.0.1",
        port: upstreamPort,
        path: target.url.pathname + target.url.search,
        method: req.method,
        headers: proxyHeaders,
      },
      (reply) => {
        reply.once("end", () => { mutationCompleted = true; });
        const headers = { ...(res.embedded ? embedHeaders : safeHeaders) };
        for (const [k, v] of Object.entries(reply.headers)) {
          if (
            /^(?:content-type|content-length|content-encoding|content-range|accept-ranges|content-disposition|etag|last-modified)$/.test(
              k,
            )
          )
            headers[k] = v;
        }
        if (reply.headers.location) {
          let loc;
          let allowed = false;
          try {
            loc = new URL(reply.headers.location, upstreamOrigin + req.url);
            allowed =
              [ORIGIN, upstreamOrigin].includes(loc.origin) &&
              !loc.username &&
              !loc.password &&
              !nativeRestricted(requestPath(loc.pathname + loc.search), "GET");
          } catch {
            /* Invalid redirects stay inside the gateway. */
          }
          if (!allowed) {
            reply.resume();
            return response(res, 502, "Upstream redirect denied.");
          }
          headers.location = loc.pathname + loc.search + loc.hash;
        }
        // A native password challenge must never prompt the user for the private backing password.
        if (reply.statusCode === 401) {
          reply.resume();
          return response(res, 502, "Private OpenCode authentication failed.");
        }
        if (reply.statusCode === 200 && nativeDocument && reply.headers["content-type"]?.startsWith("text/html")) {
          let size = 0;
          const chunks = [];
          reply.on("data", (chunk) => {
            size += chunk.length;
            if (size > 4 * 1024 * 1024) reply.destroy(new Error("Workspace document too large"));
            else chunks.push(chunk);
          });
          reply.on("error", () => {
            if (!res.headersSent && !res.destroyed) response(res, 502, "Workspace unavailable.");
          });
          reply.on("end", () => {
            const html = Buffer.concat(chunks).toString("utf8");
            if (reply.headers["content-encoding"] || !/<head(?:\s[^>]*)?>/i.test(html))
              return response(res, 502, "Workspace unavailable.");
            if (sessionFrom(req, sessions) !== session) return response(res, 401, "Website session ended.");
            const guarded = html.replace(/<head(?:\s[^>]*)?>/i, (head) =>
              head + '<script src="/website-native.js"></script>' + nativeTab);
            return response(res, 200, guarded, {
              ...(res.embedded ? workspaceHeaders : {}), "Content-Type": "text/html; charset=utf-8",
            });
          });
          return;
        }
        if (filterList && reply.statusCode !== 200) {
          reply.resume();
          return response(res, reply.statusCode >= 400 ? reply.statusCode : 502, "List unavailable.");
        }
        if (filterList) {
          let size = 0;
          const chunks = [];
          reply.on("data", (chunk) => {
            size += chunk.length;
            if (size > 2 * 1024 * 1024) reply.destroy(new Error("List too large"));
            else chunks.push(chunk);
          });
          reply.on("error", () => {
            if (!res.headersSent && !res.destroyed) response(res, 502, "List unavailable.");
            else res.destroy();
          });
          reply.on("end", () => {
            try {
              const value = JSON.parse(Buffer.concat(chunks).toString("utf8"));
              const filtered = filterList(value);
              if (sessionFrom(req, sessions) !== session) return response(res, 401, "Website session ended.");
              response(res, 200, JSON.stringify(filtered), { "Content-Type": "application/json; charset=utf-8" });
            } catch { if (!res.destroyed) response(res, 502, "List unavailable."); }
          });
          return;
        }
        if (reply.statusCode === 200 && scopedEvents) {
          if (reply.headers["content-encoding"] || !reply.headers["content-type"]?.startsWith("text/event-stream")) {
            reply.destroy();
            return response(res, 502, "Chat events unavailable.");
          }
          delete headers["content-length"];
          headers["cache-control"] = "no-store, no-transform";
          headers["x-accel-buffering"] = "no";
          res.socket?.setNoDelay(true);
          const decoder = new StringDecoder("utf8");
          let pending = "";
          const filter = new Transform({
            transform(chunk, encoding, callback) {
              try {
                pending += decoder.write(chunk);
                if (pending.length > 1024 * 1024) throw new Error("Event too large");
                let match;
                while ((match = /\r?\n\r?\n/.exec(pending))) {
                  const frame = pending.slice(0, match.index);
                  pending = pending.slice(match.index + match[0].length);
                  const data = frame.split(/\r?\n/).filter((line) => line.startsWith("data:"))
                    .map((line) => line.slice(5).trimStart()).join("\n");
                  if (!data || session.scope.filterEvent(JSON.parse(data))) this.push(frame + "\n\n");
                }
                callback();
              } catch { callback(new Error("Chat events unavailable")); }
            },
          });
          filter.on("error", () => { reply.destroy(); res.destroy(); });
          reply.on("error", () => { filter.destroy(); res.destroy(); });
          res.writeHead(reply.statusCode, headers);
          res.flushHeaders();
          reply.pipe(filter).pipe(res);
          return;
        }
        res.writeHead(reply.statusCode, headers);
        res.flushHeaders();
        reply.on("error", () => res.destroy());
        reply.pipe(res);
      },
    );
    up.on("error", () => {
      if (!res.headersSent && !res.destroyed)
        response(res, 502, "OpenCode is unavailable.");
      else res.destroy();
    });
    res.once("close", () => {
      // Aborting a transport does not prove that the private server discarded
      // the action. Keep this gateway lifetime conservative after such an abort.
      if (mutating && !mutationCompleted) uncertainMutation = true;
      if (mutating) session.mutations--;
      release();
      up.destroy();
    });
    req.once("aborted", cancel);
    req.pipe(up);
  }

  const server = http.createServer(
    { maxHeaderSize: 32768, headersTimeout: 15000, requestTimeout: 120000 },
    async (req, res) => {
      try {
        verifyHost(req);
        const target = requestPath(req.url);
        if (target.pathname === MODEL_STATUS) {
          // This one read-only resource can be polled by the parent website.
          // Attach CORS before authentication so expiry/errors remain readable.
          if (req.headers.origin === SITE) res.modelStatusCors = {
            "Access-Control-Allow-Origin": SITE,
            "Access-Control-Allow-Credentials": "true",
            Vary: "Origin",
          };
          if (req.headers.origin && ![SITE, ORIGIN].includes(req.headers.origin))
            fail(403, "Cross-origin request denied.");
          if (req.method !== "GET") fail(405, "Use GET for model status.");
          if (target.url.search || req.url !== MODEL_STATUS)
            fail(400, "Invalid model status path.");
        } else if (target.pathname.startsWith(MODEL_STATUS + "/")) {
          fail(404, "Unknown model status path.");
        }
        if (target.pathname === LAUNCH || target.pathname === EMBED) {
          const embedded = target.pathname === EMBED;
          res.embedded = embedded;
          if (
            req.method !== "POST" ||
            req.headers.origin !== SITE ||
            target.url.search ||
            (embedded &&
              req.headers["sec-fetch-dest"] &&
              req.headers["sec-fetch-dest"] !== "iframe")
          )
            fail(403, "Launch from the website administrator tool.");
          const form = await readForm(req, embedded);
          ticketClaims(form.ticket, secret, Date.now());
          const cookie = embedded ? EMBED_COOKIE : COOKIE;
          const s = await lifecycle(async () => {
            if (res.destroyed || req.socket.destroyed) fail(499, "Launch connection closed.");
            const claims = ticketClaims(form.ticket, secret, Date.now());
            if (fs.existsSync(path.join(nonceDir, claims.jti + ".used"))) fail(403, "This launch was already used.");
            const directory = embedded ? await createWebsiteWorkspace(workspaceDir) : null;
            const launchID = crypto.randomBytes(16).toString("base64url");
            const websiteChat = embedded ? {
              version: 1, launchID,
              administrator: crypto.createHmac("sha256", secret).update("website-chat-admin\0")
                .update(claims.sub).digest("hex").slice(0, 24),
            } : null;
            const chat = await startChat(directory, websiteChat);
            const scope = createWebsiteSessionScope(chat);
            if (res.destroyed || req.socket.destroyed) fail(499, "Launch connection closed.");
            const session = openSession(ticketClaims(form.ticket, secret, Date.now()),
              sessionForCookie(req, sessions, cookie), cookie);
            session.launchID = launchID;
            session.websiteChat = websiteChat;
            session.chatID = chat.id;
            session.directory = directory;
            session.scope = scope;
            session.createRequests = new Map();
            session.forkRequests = new Map();
            return session;
          });
          return response(res, 303, "", {
            Location: embedded ? MOBILE : WEBSITE_START,
            "Set-Cookie": sessionCookie(
              cookie,
              s.id,
              Math.ceil((s.exp - Date.now()) / 1000),
            ),
          });
        }
        if (target.pathname === EMBED_LOGOUT) {
          res.embedded = true;
          if (
            req.method !== "POST" ||
            req.headers.origin !== SITE ||
            target.url.search
          )
            fail(
              403,
              "End the embedded session from the website administrator tool.",
            );
          const ending = sessionForCookie(req, sessions, EMBED_COOKIE);
          const closed = ending ? await lifecycle(async () => ({
            clear: sessions.get(ending.id) === ending && ending.exp > Date.now(),
            strata: await endSession(ending),
          })) : { clear: false, strata: "unavailable" };
          const strata = closed.strata;
          return response(
            res,
            200,
            '<!doctype html><html data-strata="' + strata + '"><title>OpenCode</title><p>OpenCode session ended.</p><script>' +
              closedScript +
              "</script>",
            {
              "Content-Type": "text/html; charset=utf-8",
              "Content-Security-Policy":
                "default-src 'none'; frame-ancestors " +
                SITE +
                "; script-src 'sha256-" +
                closedHash +
                "'; base-uri 'none'; form-action 'none'",
              ...(closed.clear ? { "Set-Cookie": sessionCookie(EMBED_COOKIE, "", 0) } : {}),
            },
          );
        }
        const session = sessionFrom(req, sessions);
        res.embedded = session?.cookie === EMBED_COOKIE;
        if (!session) {
          if (req.method === "GET" && target.pathname === "/")
            return response(
              res,
              401,
              '<!doctype html><meta name="viewport" content="width=device-width"><title>OpenCode</title><p>Sign in to your website and open <a href="' +
                SITE_TOOL +
                '">OpenCode</a>.</p>',
              { "Content-Type": "text/html; charset=utf-8" },
            );
          fail(401, "OpenCode administrator session required.");
        }
        if (target.pathname === MODEL_STATUS) {
          if (req.headers.origin !== SITE) sameOriginRequest(req);
          const status = await getStrataStatus();
          // The session may have ended while the loopback status request waited.
          if (sessionFrom(req, sessions) !== session)
            fail(401, "OpenCode administrator session required.");
          return response(res, 200, JSON.stringify(status), {
            "Content-Type": "application/json; charset=utf-8",
            Vary: "Origin",
          });
        }
        sameOriginRequest(
          req,
          target.pathname === "/" ||
            target.pathname === MOBILE ||
            target.pathname === WEBSITE_START ||
            target.pathname === LOGOUT,
        );
        if (target.pathname === HARDWARE || target.pathname.startsWith(HARDWARE + "/")) {
          if (req.url !== HARDWARE) fail(400, "Invalid hardware status path.");
          if (req.method !== "GET") fail(405, "Use GET for hardware status.");
          const status = await getStrataStatus({ hardware: true });
          if (sessionFrom(req, sessions) !== session) fail(401, "Website session ended.");
          return response(res, 200, JSON.stringify(status), { "Content-Type": "application/json; charset=utf-8" });
        }
        if (target.pathname === TAB_CLOSE || target.pathname === TAB_SCRIPT) {
          if (!res.embedded || req.url !== target.pathname) fail(403, "Embedded website page required.");
          if (target.pathname === TAB_SCRIPT) {
            if (req.method !== "GET") fail(405, "Use GET for the tab script.");
            return response(res, 200, fs.readFileSync(path.join(__dirname, "website-tab.js")), {
              "Content-Type": "application/javascript; charset=utf-8",
            });
          }
          if (req.method !== "POST") fail(405, "Use POST to close a tab.");
          const page = req.headers["x-opencode-page"];
          if (!/^[A-Za-z0-9_-]{22}$/.test(page || "")) fail(400, "Invalid page identifier.");
          closePage(session, page);
          // A late Set-Cookie response could clear a new login.
          return response(res, 204, "");
        }
        if (target.pathname === WEBSITE_SESSION) {
          if (req.method !== "GET" || target.url.search) fail(400, "Invalid website session request.");
          return response(res, 200, JSON.stringify({
            launchID: session.launchID, sessionID: session.chatID, projectID: session.scope.projectID,
            chatIDs: session.scope.chatIDs(),
          }), {
            "Content-Type": "application/json; charset=utf-8",
          });
        }
        if (target.pathname === WEBSITE_START || target.pathname === WEBSITE_START + ".js" || target.pathname === "/website-native.js") {
          if (!["GET", "HEAD"].includes(req.method)) fail(405, "Use GET to open the workspace.");
          const script = target.pathname.endsWith(".js");
          const chosen = target.url.searchParams.get("sessionID");
          if (target.url.search && (script || target.url.searchParams.size !== 1 || !session.scope.has(chosen)))
            fail(403, "Open a chat from this website session.");
          const content = script ? fs.readFileSync(path.join(__dirname,
            target.pathname === "/website-native.js" ? "fresh-workspace-guard.js" : "fresh-workspace.js")) :
            '<!doctype html><meta name="viewport" content="width=device-width"><title>OpenCode</title>' +
            tabScript(req, session) + '<p data-website-start-status role="status">Starting a fresh Strata chat…</p><script defer src="/website-start.js"></script>';
          return response(res, 200, req.method === "HEAD" ? undefined : content, {
            ...(!script && res.embedded ? workspaceHeaders : {}),
            "Content-Type": script ? "application/javascript; charset=utf-8" : "text/html; charset=utf-8",
          });
        }
        if (!session.scope.allowsPath(target.pathname)) fail(404, "Chat unavailable in this website session.");
        const followUp = /^\/api\/session\/(ses[A-Za-z0-9_-]{1,200})\/follow-up$/.exec(target.pathname);
        if (followUp) {
          const chat = followUp[1];
          if (!res.embedded || !session.scope.chatIDs().includes(chat)) fail(404, "Chat unavailable.");
          if (req.method !== "POST" || req.url !== target.pathname) fail(400, "Invalid follow-up request.");
          const input = await readChatRequest(req, 512);
          if (typeof input.replyID !== "string" || !/^msg_[A-Za-z0-9_-]{1,200}$/.test(input.replyID) ||
              Object.keys(input).length !== 1) fail(400, "Invalid follow-up request.");
          if (sessionFrom(req, sessions) !== session) fail(401, "Website session ended.");
          const busy = [...sessions.values()].some(s => s.mutations > 0);
          const suggestion = busy ? "" : await followUps.request(session, chat, input.replyID);
          if (sessionFrom(req, sessions) !== session) fail(401, "Website session ended.");
          return response(res, 200, JSON.stringify({ suggestion }), { "Content-Type": "application/json; charset=utf-8" });
        }
        const forkRoute = /^\/api\/session\/(ses[A-Za-z0-9_-]{1,200})\/fork$/.exec(target.pathname);
        if (res.embedded && req.method === "POST" && forkRoute) {
          const source = forkRoute[1];
          if (req.url !== target.pathname || !session.scope.chatIDs().includes(source)) fail(404, "Chat unavailable.");
          const input = await readChatRequest(req, 1024);
          const { requestID, before } = input;
          if (Object.keys(input).length !== 2 || typeof requestID !== "string" || !/^ses_[a-f0-9]{32}$/.test(requestID) ||
              typeof before !== "string" || !/^msg_[A-Za-z0-9_-]{1,200}$/.test(before)) fail(400, "Invalid edit request.");
          if (sessionFrom(req, sessions) !== session) fail(401, "Website session ended.");
          // A retry may arrive before the original response or after it was
          // lost. Reuse the native operation and never accept a browser-supplied destination ID.
          let entry = session.forkRequests.get(requestID);
          if (entry && (entry.source !== source || entry.before !== before)) fail(409, "Edit request already used.");
          if (!entry) {
            if (session.createRequests.size + session.forkRequests.size >= 128) fail(429, "Too many chats.");
            session.mutations++;
            const operation = forkWebsiteSession({ upstreamPort, password, source, before }).then(info => {
              if (sessionFrom(req, sessions) !== session) fail(401, "Website session ended.");
              session.scope.trackFork(source, before, info);
              return info;
            }).catch(() => {
              session.forkRequests.delete(requestID);
              fail(502, "Could not create a branch from this prompt.");
            }).finally(() => { session.mutations--; });
            entry = { source, before, operation };
            session.forkRequests.set(requestID, entry);
          }
          const data = await entry.operation;
          if (sessionFrom(req, sessions) !== session) fail(401, "Website session ended.");
          return response(res, 200, JSON.stringify({ data }), { "Content-Type": "application/json; charset=utf-8" });
        }
        if (req.method === "GET" && /^\/api\/worktree\/?$/i.test(target.pathname)) {
          const projects = target.url.searchParams.getAll("projectID");
          if (projects.length !== 1 || projects[0] !== session.scope.projectID)
            return response(res, 200, "[]", { "Content-Type": "application/json; charset=utf-8" });
        }
        if (req.method === "POST" && target.pathname === "/api/session") {
          const launchID = session.launchID;
          const input = await readChatRequest(req);
          if (sessionFrom(req, sessions) !== session || session.launchID !== launchID) fail(401, "Website session ended.");
          if (input.parentID != null && !session.scope.has(input.parentID)) fail(403, "Parent chat unavailable.");
          if (input.model && input.model.providerID !== "strata") fail(403, "Only Strata is enabled.");
          if (input.id != null && (typeof input.id !== "string" || !/^ses[A-Za-z0-9_-]{1,200}$/.test(input.id)))
            fail(400, "Invalid chat identifier.");
          if (session.createRequests.size + session.forkRequests.size >= 128 && !session.createRequests.has(input.id))
            fail(429, "Too many chats.");
          const key = input.id || crypto.randomBytes(16).toString("hex");
          let id = session.createRequests.get(key);
          if (!id) { id = newWebsiteSessionID(); session.createRequests.set(key, id); }
          session.mutations++;
          try {
            const info = await startChat(session.directory, session.websiteChat, input, id);
            if (sessionFrom(req, sessions) !== session || session.launchID !== launchID) fail(401, "Website session ended.");
            session.scope.trackCreated({ ...input, id, model: info.model }, { data: info });
            return response(res, 200, JSON.stringify({ data: info }), { "Content-Type": "application/json; charset=utf-8" });
          } finally { session.mutations--; }
        }
        if (
          target.pathname === MOBILE ||
          target.pathname.startsWith(MOBILE + "/")
        ) {
          const asset = MOBILE_FILES.get(target.pathname);
          if (!asset) fail(404, "Unknown chat asset.");
          if (!["GET", "HEAD"].includes(req.method))
            fail(405, "Use GET to load the chat.");
          let content;
          try {
            content = fs.readFileSync(path.join(mobileDir, asset[0]));
          } catch {
            fail(503, "The mobile chat is unavailable.");
          }
          if (target.pathname === MOBILE && res.embedded && req.method === "GET") {
            content = Buffer.from(content.toString("utf8").replace("<head>", () => "<head>" + tabScript(req, session)));
          }
          return response(
            res,
            200,
            req.method === "HEAD" ? undefined : content,
            {
              "Content-Type": asset[1],
              "Content-Length": content.byteLength,
            },
          );
        }
        if (target.pathname === LOGOUT) {
          if (req.method === "GET")
            return response(
              res,
              200,
              '<!doctype html><meta name="viewport" content="width=device-width"><title>End OpenCode session</title><form method="post"><button>End OpenCode session</button></form>',
              {
                "Content-Type": "text/html; charset=utf-8",
                "Referrer-Policy": "same-origin",
              },
            );
          if (req.method !== "POST") fail(405, "Use POST to end the session.");
          const closed = await lifecycle(async () => ({
            clear: sessions.get(session.id) === session && session.exp > Date.now(),
            strata: await endSession(session),
          }));
          const strata = closed.strata;
          return response(
            res,
            200,
            '<!doctype html><html data-strata="' + strata + '"><meta name="viewport" content="width=device-width"><title>Signed out of OpenCode</title><p>Your OpenCode session has ended.</p><a href="' +
              SITE_TOOL +
              '">Return to the website</a>',
            {
              ...(closed.clear ? { "Set-Cookie": sessionCookie(session.cookie, "", 0) } : {}),
              "Content-Type": "text/html; charset=utf-8",
            },
          );
        }
        // The native client registers this worker unconditionally. Keep it inert so
        // it cannot cache a signed-in response or intercept requests after logout.
        if (req.method === "GET" && target.pathname === "/sw.js") {
          return response(res, 200, "// Online-only administrator session.\n", {
            "Content-Type": "application/javascript; charset=utf-8",
          });
        }
        if (
          nativeRestricted(target, req.method) ||
          req.headers["service-worker"] ||
          req.headers["sec-fetch-dest"] === "serviceworker"
        )
          fail(403, "Unavailable in a website session.");
        if (
          !["GET", "HEAD", "POST", "PATCH", "PUT", "DELETE"].includes(
            req.method,
          )
        )
          fail(405, "Unsupported method.");
        if (res.embedded && /^\/api(?:\/|$)/i.test(target.pathname)) {
          if (req.method === "GET" && target.pathname.startsWith("/api/fs/")) {
            const result = await workspaceFile(session.directory, target);
            if (sessionFrom(req, sessions) !== session) fail(401, "Website session ended.");
            return response(res, 200, result.body, { "Content-Type": result.type + "; charset=utf-8" });
          }
          if (!chatRequestAllowed(target.pathname, req.method)) fail(403, "Unavailable in website chat.");
          const query = target.url.searchParams;
          if (target.pathname === "/api/model") {
            target.url.search = "";
            target.url.searchParams.set("location[directory]", session.directory);
          } else if ([...query.keys()].some(key => /^(?:location|directory|workspace)/i.test(key))) {
            fail(400, "The website selects the workspace.");
          }
        }
        proxy(req, res, target, session);
      } catch (e) {
        if (!res.headersSent && !res.destroyed)
          response(
            res,
            e.status || 500,
            e.status ? e.message : "Gateway request failed.",
          );
        else res.destroy();
      }
    },
  );
  const wsServer = new WebSocketServer({
    noServer: true,
    perMessageDeflate: false,
    maxPayload: 16 * 1024 * 1024,
    handleProtocols: (_offered, req) => req.selectedProtocol || false,
  });
  server.on("upgrade", (req, socket, head) => {
    let upstream, release, client;
    try {
      verifyHost(req);
      const target = requestPath(req.url);
      const session = sessionFrom(req, sessions);
      if (!session) fail(401, "Unauthorized");
      sameOriginRequest(req);
      if (session.cookie === EMBED_COOKIE) fail(403, "Unavailable in website chat.");
      if (
        req.method !== "GET" ||
        req.headers.origin !== ORIGIN ||
        nativeRestricted(target, "GET") ||
        !/^\/api\//.test(target.pathname)
      )
        fail(403, "Forbidden");
      if (!session.scope.allowsPath(target.pathname)) fail(404, "Chat unavailable");
      const protocols = (req.headers["sec-websocket-protocol"] || "")
        .split(",")
        .map((v) => v.trim())
        .filter(Boolean);
      const cancel = () => {
        upstream?.terminate();
        client?.terminate();
        socket.destroy();
      };
      release = track(session, cancel);
      socket.once("error", cancel);
      socket.once("close", () => {
        release();
        upstream?.terminate();
      });
      upstream = new WebSocket(
        "ws://127.0.0.1:" +
          upstreamPort +
          target.url.pathname +
          target.url.search,
        protocols,
        {
          headers: { authorization: basic },
          origin: upstreamOrigin,
          perMessageDeflate: false,
          followRedirects: false,
          handshakeTimeout: 8000,
          maxPayload: 16 * 1024 * 1024,
        },
      );
      upstream.on("error", cancel);
      upstream.once("close", () => {
        client?.terminate();
        socket.destroy();
      });
      upstream.once("open", () => {
        if (socket.destroyed || !sessions.has(session.id)) return cancel();
        req.selectedProtocol = upstream.protocol;
        try {
          wsServer.handleUpgrade(req, socket, head, (down) => {
            client = down;
            function forward(from, to) {
              from.on("message", (data, isBinary) => {
                from.pause();
                if (to.readyState !== WebSocket.OPEN) return cancel();
                // Terminal input can start work that outlives its socket, and
                // other WebSocket protocols have no common admission receipt.
                if (from === client) uncertainMutation = true;
                to.send(data, { binary: isBinary }, (err) =>
                  err ? cancel() : from.resume(),
                );
              });
            }
            forward(client, upstream);
            forward(upstream, client);
            client.on("error", cancel);
            client.once("close", () => upstream.terminate());
          });
        } catch {
          cancel();
        }
      });
    } catch (e) {
      release?.();
      upstream?.terminate();
      socket.end(
        "HTTP/1.1 " +
          (e.status || 400) +
          " Request rejected\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
      );
    }
  });
  server.on("close", () => {
    clearInterval(reap);
    for (const s of [...sessions.values()]) revoke(s, sessions);
    wsServer.close();
  });
  return server;
}

module.exports = { createGateway };
if (require.main === module) {
  const dir = path.join(
    process.env.LOCALAPPDATA,
    "OpenCode Remote",
    "private",
    "redeemed",
  );
  createGateway({
    secret: process.env.OPENCODE_LAUNCH_SECRET,
    password: process.env.OPENCODE_PASSWORD,
    nonceDir: dir,
    workspaceDir: path.join(process.env.LOCALAPPDATA, "OpenCode Remote", "workspaces"),
  }).listen(4096, "127.0.0.1");
}
