"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const { once } = require("node:events");
const { tmpdir } = require("node:os");
const fs = require("node:fs");
const path = require("node:path");
const http = require("node:http");
const { randomBytes, createHmac } = require("node:crypto");
const { WebSocketServer, WebSocket } = require("ws");
const { createGateway } = require("./gateway.cjs");
const { createStrataStatus } = require("./strata-status.cjs");
const { newWebsiteSessionID } = require("./website-session.cjs");

const workspace = { projectID: "project_current", location: { directory: "C:\\fixture" } };
const host = "daniel-pc.tail9686c5.ts.net";
const site = "https://www.danielshort.me";
const origin = "https://" + host;
const secret = randomBytes(32).toString("base64url");
const password = randomBytes(32).toString("base64url");
function signed(changes = {}) {
  const now = Math.floor(Date.now() / 1000);
  const payload = {
    v: 1,
    iss: site,
    origin: site,
    aud: "home-opencode",
    sub: "gateway-test",
    iat: now,
    exp: now + 60,
    jti: randomBytes(16).toString("base64url"),
    ...changes,
  };
  const body = Buffer.from(JSON.stringify(payload)).toString("base64url");
  return (
    body + "." + createHmac("sha256", secret).update(body).digest("base64url")
  );
}
async function listen(server) {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return server.address().port;
}
async function harness(t, sessionSeconds = 3600, options = {}) {
  const dir = fs.mkdtempSync(path.join(tmpdir(), "opencode-gateway-test-"));
  const mobileDir = path.join(dir, "mobile");
  fs.mkdirSync(mobileDir);
  fs.writeFileSync(path.join(mobileDir, "index.html"),
    '<!doctype html><html><head><script defer src="/website-chat/app.js"></script></head><body>fixture index.html</body></html>');
  for (const filename of [
    "app.js",
    "stream.js",
    "render.js",
    "workspace.js",
    "panel.js",
    "chats.js",
    "chats.css",
    "workspace.css",
    "code.css",
    "styles.css",
    "Inter-Latin.woff2",
  ])
    fs.writeFileSync(path.join(mobileDir, filename), "fixture " + filename);
  const upstream = http.createServer((req, res) => {
    if (req.url.endsWith("/interrupt")) return;
    if (req.url === "/api/event" || req.url.endsWith("/model") && req.method === "POST") {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.write('data: {"type":"server.heartbeat","data":{}}\n\n');
      return;
    }
    if (req.url === "/api/session" && req.method === "GET") {
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ data: [], cursor: { previous: null, next: null } }));
      return;
    }
    if (req.url === "/outside") {
      res.writeHead(302, { Location: "https://elsewhere.example/path" });
      res.end();
      return;
    }
    if (req.url === "/redirect") {
      res.writeHead(302, { Location: "/home" });
      res.end();
      return;
    }
    res.writeHead(200, {
      "Set-Cookie": "native=private",
      "Access-Control-Allow-Origin": "*",
      "X-Secrets": "private",
    });
    res.end(JSON.stringify(req.headers));
  });
  const wss = new WebSocketServer({ server: upstream });
  wss.on("connection", (ws) =>
    ws.on("message", (data, binary) => ws.send(data, { binary })),
  );
  const upstreamPort = await listen(upstream);
  const make = () =>
    createGateway({
      secret,
      password,
      nonceDir: dir,
      mobileDir,
      upstreamPort,
      sessionSeconds,
      checkOpenCodeIdle: async () => ({ idle: true, reason: "idle" }),
      unloadStrata: async () => "already-unloaded",
      createChat: async (input = {}, id = newWebsiteSessionID()) => ({
        ...workspace, ...input, id, model: { providerID: "strata", id: "qwen4-35b-a3b-ud-q4_k_xl" },
      }),
      ...options,
    });
  const gateway = make(),
    port = await listen(gateway);
  t.after(async () => {
    for (const c of wss.clients) c.terminate();
    await Promise.all([
      new Promise((r) => gateway.close(r)),
      new Promise((r) => upstream.close(r)),
    ]);
    wss.close();
    assert.equal(path.dirname(path.resolve(dir)), path.resolve(tmpdir()));
    assert.ok(path.basename(dir).startsWith("opencode-gateway-test-"));
    fs.rmSync(dir, { recursive: true, force: true });
  });
  function request(url, opts = {}, p = port) {
    return new Promise((resolve, reject) => {
      const req = http.request(
        {
          hostname: "127.0.0.1",
          port: p,
          path: url,
          method: opts.method || "GET",
          headers: { host, ...opts.headers },
        },
        (res) => {
          const chunks = [];
          res.on("data", (c) => chunks.push(c));
          res.on("end", () =>
            resolve({
              code: res.statusCode,
              h: res.headers,
              text: Buffer.concat(chunks).toString(),
            }),
          );
        },
      );
      req.on("error", reject);
      req.end(opts.body);
    });
  }
  function login(
    token = signed(),
    source = site,
    p = port,
    route = "/opencode-launch",
    headers = {},
  ) {
    const body = "ticket=" + token;
    return request(
      route,
      {
        method: "POST",
        headers: {
          ...headers,
          Origin: source,
          "content-type": "application/x-www-form-urlencoded",
          "content-length": Buffer.byteLength(body),
        },
        body,
      },
      p,
    );
  }
  return { port, make, login, request, gateway, upstream };
}

async function strataHarness(t) {
  const dir = fs.mkdtempSync(path.join(tmpdir(), "strata-status-test-"));
  const logPath = path.join(dir, "engine.log");
  const state = { loaded: false, code: 200, requests: 0, hang: false, body: null };
  const server = http.createServer((req, res) => {
    state.requests++;
    assert.equal(req.url, "/v1/status");
    assert.equal(req.method, "GET");
    if (state.hang) return;
    res.writeHead(state.code);
    res.end(state.body === null ? JSON.stringify({ service: "strata", loaded: state.loaded,
      machine: { secret: "private telemetry" }, prompt: "private prompt" }) : state.body);
  });
  const statusPort = await listen(server);
  t.after(async () => {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
    assert.equal(path.dirname(path.resolve(dir)), path.resolve(tmpdir()));
    assert.ok(path.basename(dir).startsWith("strata-status-test-"));
    fs.rmSync(dir, { recursive: true, force: true });
  });
  let clock = new Date("2026-12-10T12:00:30").getTime();
  const stamp = "2026-12-10 12:00:00";
  const marker = `[strata] ${stamp} engine started: C:\\private\\model.exe --secret-private\n`;
  function log(text, age = 0) {
    fs.writeFileSync(logPath, text);
    const modified = new Date(clock - age);
    fs.utimesSync(logPath, modified, modified);
  }
  log("");
  const options = { statusPort, logPath, timeoutMs: 80, now: () => clock };
  return { state, options, marker, log, setTime: (value) => { clock = value; },
    advance: (ms) => { clock += ms; }, read: createStrataStatus(options) };
}

test("model status has a single authenticated, exact-origin, read-only CORS exception", async (t) => {
  const strata = await strataHarness(t);
  strata.state.loaded = true;
  const h = await harness(t, 3600, { strataStatusOptions: strata.options });
  const endpoint = "/website-model-status";
  const anonymous = await h.request(endpoint, { headers: { origin: site } });
  assert.equal(anonymous.code, 401);
  assert.equal(anonymous.h["access-control-allow-origin"], site);
  assert.equal(anonymous.h["access-control-allow-credentials"], "true");
  assert.equal(anonymous.h.vary, "Origin");
  assert.equal(strata.state.requests, 0);
  const login = await h.login(signed(), site, h.port, "/opencode-embed");
  const cookie = login.h["set-cookie"][0].split(";")[0];
  const headers = { cookie, origin: site, "sec-fetch-site": "cross-site" };
  const good = await h.request(endpoint, { headers });
  assert.equal(good.code, 200);
  assert.equal(good.h["access-control-allow-origin"], site);
  assert.equal(good.h["access-control-allow-credentials"], "true");
  assert.equal(good.h.vary, "Origin");
  assert.match(good.h["cache-control"], /private, no-store/);
  assert.deepEqual(JSON.parse(good.text), { state: "ready", stage: "ready",
    label: "Strata is ready", step: 4, steps: 4, elapsedSeconds: null });
  assert.doesNotMatch(good.text, /private|prompt|model\.exe|telemetry|127\.0\.0\.1/);
  for (const source of ["https://danielshort.me", site + ".evil.example", "null", site + "/"])
    assert.equal((await h.request(endpoint, { headers: { cookie, origin: source } })).code, 403);
  for (const method of ["POST", "HEAD", "OPTIONS", "PUT"])
    assert.equal((await h.request(endpoint, { method, headers })).code, 405);
  for (const url of [endpoint + "?url=http://elsewhere.example", "/%77ebsite-model-status"])
    assert.equal((await h.request(url, { headers })).code, 400);
  assert.equal((await h.request(endpoint + "/v1/status", { headers })).code, 404);
  assert.equal((await h.request("/api/info", { headers })).code, 403);
  assert.equal(strata.state.requests, 1);
  const sameOrigin = await h.request(endpoint, { headers: { cookie, origin } });
  assert.equal(sameOrigin.code, 200);
  assert.equal(sameOrigin.h["access-control-allow-origin"], undefined);
  assert.equal((await h.request(endpoint, { headers: { cookie,
    "sec-fetch-site": "cross-site" } })).code, 403);
  strata.state.code = 503;
  const unavailable = await h.request(endpoint, { headers });
  assert.equal(JSON.parse(unavailable.text).state, "unavailable");
  assert.equal(unavailable.h["access-control-allow-origin"], site);
  await h.request("/opencode-embed/logout", { method: "POST", headers });
  assert.equal((await h.request(endpoint, { headers })).code, 401);
});

test("hardware readings are authenticated, same-origin only and limited to aggregate numbers", async (t) => {
  const strata = await strataHarness(t);
  strata.state.body = JSON.stringify({
    service: "strata", loaded: true, model: "private-model", prompt: "private prompt",
    machine: {
      ram: { used_gib: 12.5, total_gib: 64 },
      gpu: { name: "private GPU", used_mib: 4567, total_mib: 8192, temp_c: 37 },
    },
    last_timings: { predicted_per_second: 48.3, prompt_n: 452 },
  });
  const h = await harness(t, 3600, { strataStatusOptions: strata.options });
  const endpoint = "/website-hardware";
  async function check(code, headers, method = "GET", path = endpoint) {
    const res = await h.request(path, { method, headers });
    assert.equal(res.code, code);
    assert.equal(res.h["access-control-allow-origin"], undefined);
    assert.equal(res.h["access-control-allow-credentials"], undefined);
    return res;
  }
  await check(401, { origin: site });
  const login = await h.login(signed(), site, h.port, "/opencode-embed");
  const cookie = login.h["set-cookie"][0].split(";")[0];
  const headers = { cookie, origin, "sec-fetch-site": "same-origin" };
  await check(403, { cookie, origin: site });
  await check(403, { cookie, origin: "https://other.example" });
  await check(403, { cookie, "sec-fetch-site": "cross-site" });
  for (const method of ["HEAD", "OPTIONS", "POST", "PUT", "DELETE"])
    await check(405, headers, method);
  for (const path of [endpoint + "?raw=1", "/%77ebsite-hardware", endpoint + "/v1/status"])
    await check(400, headers, "GET", path);
  assert.equal(strata.state.requests, 0, "rejected requests do not contact Strata");
  const good = await check(200, headers);
  assert.match(good.h["content-type"], /^application\/json/);
  assert.match(good.h["cache-control"], /private, no-store/);
  assert.deepEqual(JSON.parse(good.text), {
    state: "ready", stage: "ready", label: "Strata is ready", step: 4, steps: 4, elapsedSeconds: null,
    hardware: { ramUsedMiB: 12800, ramTotalMiB: 65536, vramUsedMiB: 4567, vramTotalMiB: 8192, tokensPerSecond: 48.3 },
  });
  strata.state.body = JSON.stringify({ service: "strata", loaded: false, machine: { gpu: null },
    last_timings: { predicted_per_second: "private" } });
  assert.deepEqual(JSON.parse((await check(200, { cookie })).text).hardware, {
    ramUsedMiB: null, ramTotalMiB: null, vramUsedMiB: null, vramTotalMiB: null, tokensPerSecond: null,
  });
  await h.request("/opencode-embed/logout", { method: "POST", headers: { cookie, origin: site } });
  await check(401, headers);
  assert.equal(strata.state.requests, 2);
});

test("Strata reports observed loading stages, never prompt progress or fabricated percentages", async (t) => {
  const s = await strataHarness(t);
  assert.equal((await s.read()).state, "unloaded");
  const stages = [
    ["", "starting", 1],
    ["strata generate: 132 MiB of weights loaded from private model\n", "weights", 2],
    ["strata generate: expert arena: cudaHostRegister PORTABLE ok\n", "experts", 3],
    ["strata generate: expert cache 5368 slots, 10.44 GiB of VRAM; policy is\n", "cache", 4],
    ["strata generate: session is up (engine 0.1.75.1)\n", "cache", 4],
  ];
  for (const [line, stage, step] of stages) {
    s.log(s.marker + line + "PP 60 100\nprivate prompt should never leave this file\n");
    const value = await s.read();
    assert.equal(value.state, "loading");
    assert.equal(value.stage, stage);
    assert.equal(value.step, step);
    assert.equal(value.steps, 4);
    assert.equal(value.elapsedSeconds, 30);
    assert.deepEqual(Object.keys(value).sort(), ["elapsedSeconds", "label", "stage", "state", "step", "steps"]);
    assert.doesNotMatch(JSON.stringify(value), /private|percent|PP|model\.exe/);
  }
  s.state.loaded = true;
  assert.equal((await s.read()).state, "ready");
  s.state.loaded = false;
  assert.equal((await s.read()).state, "unloaded", "observed readiness terminates this log attempt");
  s.log(s.marker + "strata serve: 1024 MiB of VRAM free with everything loaded\n");
  assert.equal((await createStrataStatus(s.options)()).state, "unloaded", "completed startup is not stale loading after gateway restart");
});

test("Strata handles fresh restarts, replaced or truncated logs, terminal failures, and stale starts", async (t) => {
  const s = await strataHarness(t);
  s.log(s.marker + "strata serve: 1024 MiB of VRAM free with everything loaded\n" +
    s.marker.replace("12:00:00", "12:00:20"));
  assert.equal((await s.read()).elapsedSeconds, 10, "only the latest start is active");
  s.log("strata generate: expert cache 5368 slots, private old stage\n");
  assert.equal((await s.read()).state, "unloaded", "truncation clears the previous attempt");
  fs.unlinkSync(s.options.logPath);
  s.log(s.marker + "strata generate: expert arena: allocating\n");
  assert.equal((await s.read()).stage, "experts", "replacement reads fresh evidence");
  s.log(s.marker + "strata generate: fatal loading private model path\n");
  assert.equal((await s.read()).state, "unavailable");
  s.log(s.marker, 180001);
  assert.equal((await s.read()).state, "unavailable", "no log growth expires loading");
  s.log(s.marker);
  s.advance(900001);
  s.log(s.marker);
  assert.equal((await s.read()).state, "unavailable", "new unrelated writes do not extend an old attempt forever");
});

test("Strata status bounds reads and timeout and tolerates unavailable or malformed services", async (t) => {
  const s = await strataHarness(t);
  s.log(s.marker + "x".repeat(4096) + "\nstrata generate: session is up\n");
  assert.equal((await createStrataStatus({ ...s.options, maxLogBytes: 256 })()).state, "unloaded",
    "a start outside the bounded tail cannot authorize a stage");
  for (const body of ["invalid JSON", JSON.stringify({ service: "other", loaded: true }),
    JSON.stringify({ service: "strata", loaded: "yes" }), "x".repeat(65537)]) {
    s.state.body = body;
    assert.equal((await s.read()).state, "unavailable");
  }
  s.state.body = null;
  s.state.hang = true;
  const started = Date.now();
  assert.equal((await s.read()).state, "unavailable");
  assert.ok(Date.now() - started < 1000);
  s.state.hang = false;
  s.state.loaded = true;
  fs.unlinkSync(s.options.logPath);
  assert.equal((await s.read()).state, "ready", "API readiness is authoritative even if a log is unavailable");
  s.state.loaded = false;
  assert.equal((await s.read()).state, "unavailable");
});

test("every gateway surface requires an administrator session; launch proofs expire and survive replay after restart", async (t) => {
  const h = await harness(t);
  for (const p of ["/", "/_assets/app.js", "/api/info", "/api/event"])
    assert.equal((await h.request(p)).code, 401);
  assert.equal(
    (await h.request("/", { headers: { host: "other.example" } })).code,
    403,
  );
  const now = Math.floor(Date.now() / 1000);
  for (const claim of [
    { iss: "https://other.example" },
    { aud: "other" },
    { origin: "https://other.example" },
    { iat: now - 65, exp: now - 5 },
    { exp: now + 200 },
    { jti: "missing" },
  ])
    assert.equal((await h.login(signed(claim))).code, 403);
  assert.equal((await h.login(signed(), "https://other.example")).code, 403);
  const token = signed(),
    first = await h.login(token);
  assert.equal(first.code, 303);
  assert.match(
    first.h["set-cookie"][0],
    /^__Host-opencode_gateway=.*Secure; HttpOnly; SameSite=Lax/,
  );
  assert.equal((await h.login(token)).code, 403);
  const restarted = h.make(),
    p = await listen(restarted);
  try {
    assert.equal((await h.login(token, site, p)).code, 403);
  } finally {
    await new Promise((r) => restarted.close(r));
  }
});

test("proxy replaces credentials, restricts management and origins, and contains redirects", async (t) => {
  const h = await harness(t),
    a = await h.login();
  const cookie = a.h["set-cookie"][0].split(";")[0];
  const good = await h.request("/api/info", {
    headers: {
      cookie,
      authorization: "client-bearer",
      "x-forwarded-host": "outside",
    },
  });
  const headers = JSON.parse(good.text);
  assert.equal(good.code, 200);
  assert.equal(
    headers.authorization,
    "Basic " + Buffer.from("opencode:" + password).toString("base64"),
  );
  assert.equal(headers.cookie, undefined);
  assert.equal(headers["x-forwarded-host"], undefined);
  assert.equal(good.h["set-cookie"], undefined);
  assert.equal(good.h["access-control-allow-origin"], undefined);
  assert.equal(good.h["x-secrets"], undefined);
  for (const p of [
    "/api/pair",
    "/auth/connect/123",
    "/api/experimental/machine/link",
    "/api/info?auth_token=token",
  ])
    assert.equal((await h.request(p, { headers: { cookie } })).code, 403);
  assert.equal(
    (
      await h.request("/api/session", {
        method: "POST",
        headers: { cookie, origin: "https://other.example" },
      })
    ).code,
    403,
  );
  assert.equal(
    (
      await h.request("/api/info", {
        headers: { cookie, "sec-fetch-site": "same-site" },
      })
    ).code,
    403,
  );
  assert.equal(
    (
      await h.request("/api/session", {
        method: "POST",
        headers: { cookie, origin, "content-type": "application/json" }, body: "{}",
      })
    ).code,
    200,
  );
  assert.equal(
    (await h.request("/outside", { headers: { cookie } })).code,
    502,
  );
  assert.equal(
    (await h.request("/redirect", { headers: { cookie } })).h.location,
    "/home",
  );
});

test("logout closes SSE and websocket connections and revokes the cookie", async (t) => {
  const h = await harness(t),
    a = await h.login();
  const cookie = a.h["set-cookie"][0].split(";")[0];
  const stream = await new Promise((resolve, reject) => {
    const r = http.get(
      {
        hostname: "127.0.0.1",
        port: h.port,
        path: "/api/event",
        headers: { host, cookie },
      },
      resolve,
    );
    r.on("error", reject);
  });
  const streamClose = new Promise((r) => stream.once("close", r));
  stream.on("error", () => {});
  stream.resume();
  const ws = new WebSocket("ws://127.0.0.1:" + h.port + "/api/pty/id/connect", {
    headers: { host, cookie },
    origin,
  });
  await once(ws, "open");
  const echo = once(ws, "message");
  ws.send("ping");
  const [msg, binary] = await echo;
  assert.equal(msg.toString(), "ping");
  assert.equal(binary, false);
  const closed = once(ws, "close");
  assert.equal(
    (
      await h.request("/opencode-logout", {
        method: "POST",
        headers: { cookie, origin },
      })
    ).code,
    200,
  );
  await Promise.all([closed, streamClose]);
  assert.equal(
    (await h.request("/api/info", { headers: { cookie } })).code,
    401,
  );
});

test("only the last authenticated session's explicit close can unload Strata", async (t) => {
  let checks = 0, unloads = 0;
  const h = await harness(t, 3600, {
    checkOpenCodeIdle: async () => { checks++; return { idle: true, reason: "idle" }; },
    unloadStrata: async () => { unloads++; return "unloaded"; },
  });
  const close = (cookie, source = site) => h.request("/opencode-embed/logout", {
    method: "POST", headers: { cookie, origin: source },
  });
  assert.match((await close("")).text, /data-strata="unavailable"/);
  assert.equal(checks, 0);
  const a = await h.login(signed({ sub: "admin-a" }), site, h.port, "/opencode-embed");
  const b = await h.login(signed({ sub: "admin-b" }));
  const cookieA = a.h["set-cookie"][0].split(";")[0];
  const cookieB = b.h["set-cookie"][0].split(";")[0];
  assert.equal((await close(cookieA, "https://untrusted.example")).code, 403);
  assert.equal(unloads, 0);
  assert.match((await close(cookieA)).text, /data-strata="kept-in-use"/);
  assert.equal(checks, 0);
  assert.equal((await h.request("/api/info", { headers: { cookie: cookieA } })).code, 401);
  assert.equal((await h.request("/api/info", { headers: { cookie: cookieB } })).code, 200);
  assert.equal((await h.request("/opencode-logout", { headers: { cookie: cookieB } })).code, 200);
  assert.equal(checks, 0, "the confirmation page itself never unloads");
  const ended = await h.request("/opencode-logout", { method: "POST", headers: { cookie: cookieB, origin } });
  assert.match(ended.text, /data-strata="unloaded"/);
  assert.equal(checks, 1);
  assert.equal(unloads, 1);
  await close(cookieA);
  assert.equal(unloads, 1, "a replayed or stale logout cannot unload");
});

test("busy, queued, uncertain, and failed checks end access without unloading", async (t) => {
  for (const reason of ["busy", "queued", "unavailable", "malformed", "throws"]) {
    await t.test(reason, async (t) => {
      let unloads = 0;
      const h = await harness(t, 3600, {
        checkOpenCodeIdle: async () => {
          if (reason === "throws") throw new Error("private backend detail");
          return reason === "malformed" ? { idle: "yes" } : { idle: false, reason };
        },
        unloadStrata: async () => { unloads++; return "unloaded"; },
      });
      const a = await h.login(signed(), site, h.port, "/opencode-embed");
      const cookie = a.h["set-cookie"][0].split(";")[0];
      const ended = await h.request("/opencode-embed/logout", { method: "POST", headers: { cookie, origin: site } });
      assert.equal(ended.code, 200);
      assert.match(ended.text, ["busy", "queued"].includes(reason) ? /data-strata="kept-busy"/ : /data-strata="unavailable"/);
      assert.equal(unloads, 0);
      assert.doesNotMatch(ended.text, /private backend detail/);
      assert.equal((await h.request("/api/info", { headers: { cookie } })).code, 401);
    });
  }
});

test("a new administrator launch waits through the final idle check and atomic unload", async (t) => {
  let checked, proceed, unloading, finishUnload;
  const entered = new Promise((resolve) => { checked = resolve; });
  const checkGate = new Promise((resolve) => { proceed = resolve; });
  const unloadingStarted = new Promise((resolve) => { unloading = resolve; });
  const unloadGate = new Promise((resolve) => { finishUnload = resolve; });
  const h = await harness(t, 3600, {
    checkOpenCodeIdle: async () => { checked(); await checkGate; return { idle: true, reason: "idle" }; },
    unloadStrata: async () => { unloading(); await unloadGate; return "unloaded"; },
  });
  const a = await h.login(signed(), site, h.port, "/opencode-embed");
  const cookie = a.h["set-cookie"][0].split(";")[0];
  const ending = h.request("/opencode-embed/logout", { method: "POST", headers: { cookie, origin: site } });
  await entered;
  let launched = false;
  const launch = h.login(signed({ sub: "new-admin" })).then((response) => { launched = true; return response; });
  await new Promise((resolve) => setTimeout(resolve, 30));
  assert.equal(launched, false);
  proceed();
  await unloadingStarted;
  await new Promise((resolve) => setTimeout(resolve, 30));
  assert.equal(launched, false);
  finishUnload();
  assert.match((await ending).text, /data-strata="unloaded"/);
  const b = await launch;
  assert.equal(b.code, 303);
  assert.equal((await h.request("/api/info", { headers: { cookie: b.h["set-cookie"][0].split(";")[0] } })).code, 200);
});

test("a mutation still entering OpenCode prevents release even if the client is closing", async (t) => {
  let checks = 0;
  const h = await harness(t, 3600, {
    checkOpenCodeIdle: async () => { checks++; return { idle: true, reason: "idle" }; },
    unloadStrata: async () => { throw new Error("must not unload"); },
  });
  const a = await h.login(signed(), site, h.port, "/opencode-embed");
  const cookie = a.h["set-cookie"][0].split(";")[0];
  const { sessionID } = JSON.parse((await h.request("/website-session", { headers: { cookie } })).text);
  const stream = await new Promise((resolve, reject) => {
    const req = http.request({ hostname: "127.0.0.1", port: h.port, path: "/api/session/" + sessionID + "/model", method: "POST",
      headers: { host, cookie, origin } }, resolve);
    req.on("error", reject);
    req.end();
  });
  stream.on("error", () => {});
  stream.resume();
  const ended = await h.request("/opencode-embed/logout", { method: "POST", headers: { cookie, origin: site } });
  assert.match(ended.text, /data-strata="kept-busy"/);
  assert.equal(checks, 0);
});

test("an aborted mutation remains uncertain after its administrator session is revoked or expires", async (t) => {
  for (const removal of ["revocation", "expiry"]) {
    await t.test(removal, async (t) => {
      let checks = 0, unloads = 0;
      const h = await harness(t, removal === "expiry" ? 0.35 : 3600, {
        checkOpenCodeIdle: async () => { checks++; return { idle: true, reason: "idle" }; },
        unloadStrata: async () => { unloads++; return "unloaded"; },
      });
      const a = await h.login(signed(), site, h.port, "/opencode-embed");
      const cookie = a.h["set-cookie"][0].split(";")[0];
      const { sessionID } = JSON.parse((await h.request("/website-session", { headers: { cookie } })).text);
      let admitted, transportClosed;
      const upstreamReceived = new Promise((resolve) => { admitted = resolve; });
      const upstreamClosed = new Promise((resolve) => { transportClosed = resolve; });
      h.upstream.once("request", (_req, res) => {
        res.once("close", transportClosed);
        admitted();
      });
      const req = http.request({ hostname: "127.0.0.1", port: h.port, path: "/api/session/" + sessionID + "/interrupt", method: "POST",
        headers: { host, cookie, origin } });
      req.on("error", () => {});
      req.end("pending fixture");
      await upstreamReceived;
      req.destroy();
      await upstreamClosed;

      const close = (value) => h.request("/opencode-embed/logout", {
        method: "POST", headers: { cookie: value, origin: site },
      });
      if (removal === "revocation") {
        assert.match((await close(cookie)).text, /data-strata="unavailable"/);
      } else {
        await new Promise((resolve) => setTimeout(resolve, 400));
      }
      assert.equal((await h.request("/api/info", { headers: { cookie } })).code, 401);
      const next = await h.login(signed({ sub: "next-admin" }), site, h.port, "/opencode-embed");
      assert.equal(next.code, 303);
      assert.match((await close(next.h["set-cookie"][0].split(";")[0])).text, /data-strata="unavailable"/);
      assert.equal(checks, 0, "an idle snapshot cannot clear uncertain admission from an earlier session");
      assert.equal(unloads, 0);
    });
  }
});

test("a normally completed mutation permits memory release on the last administrator close", async (t) => {
  let checks = 0, unloads = 0;
  const h = await harness(t, 3600, {
    checkOpenCodeIdle: async () => { checks++; return { idle: true, reason: "idle" }; },
    unloadStrata: async () => { unloads++; return "unloaded"; },
  });
  const a = await h.login(signed(), site, h.port, "/opencode-embed");
  const cookie = a.h["set-cookie"][0].split(";")[0];
  const { sessionID } = JSON.parse((await h.request("/website-session", { headers: { cookie } })).text);
  const mutation = await h.request("/api/session/" + sessionID + "/prompt", {
    method: "POST", headers: { cookie, origin }, body: "completed fixture",
  });
  assert.equal(mutation.code, 200);
  const ended = await h.request("/opencode-embed/logout", { method: "POST", headers: { cookie, origin: site } });
  assert.match(ended.text, /data-strata="unloaded"/);
  assert.equal(checks, 1);
  assert.equal(unloads, 1);
});

test("website launches get fresh file roots, including simultaneous logins and repeat runs", async (t) => {
  const created = [];
  const h = await harness(t, 3600, {
    createChat: async (input, id = newWebsiteSessionID()) => {
      created.push(input);
      return { ...workspace, ...input, id, model: { providerID: "strata", id: "qwen4-35b-a3b-ud-q4_k_xl" } };
    },
  });
  async function open(headers = {}) {
    const login = await h.login(signed(), site, h.port, "/opencode-embed", headers);
    assert.equal(login.code, 303);
    const cookie = login.h["set-cookie"][0].split(";")[0];
    return { cookie, directory: created.at(-1).location.directory,
      get: (url) => h.request(url, { headers: { cookie } }) };
  }
  const first = await open();
  const list = "/api/fs/list";
  assert.deepEqual(JSON.parse((await first.get(list)).text).data, []);
  assert.deepEqual(created[0].permissions, [{ action: "external_directory", resource: "*", effect: "deny" }]);
  const docs = path.join(first.directory, "docs");
  fs.mkdirSync(docs);
  const file = path.join(docs, "my note.txt");
  fs.writeFileSync(file, "Content from this run");
  assert.deepEqual(JSON.parse((await first.get(list + "?path=docs")).text).data, [{ path: "my note.txt", type: "file" }]);
  assert.equal((await first.get("/api/fs/read/docs/my%20note.txt")).text, "Content from this run");
  const another = await open();
  assert.notEqual(another.directory, first.directory);
  assert.deepEqual(JSON.parse((await another.get(list)).text).data, []);
  assert.equal((await another.get("/api/fs/read/docs/my%20note.txt")).code, 404);
  const model = await h.request("/api/model?location%5Bdirectory%5D=other", {
    headers: { cookie: first.cookie, "x-opencode-directory": "other", "x-opencode-workspace": "other" },
  });
  assert.equal(decodeURIComponent(JSON.parse(model.text)["x-opencode-directory"]), first.directory);
  assert.equal(JSON.parse(model.text)["x-opencode-workspace"], undefined);
  const chat = await h.request("/api/session", {
    method: "POST", headers: { cookie: first.cookie, origin, "content-type": "application/json" },
    body: JSON.stringify({ location: { directory: another.directory }, permissions: [] }),
  });
  assert.equal(chat.code, 200);
  assert.equal(created.at(-1).location.directory, first.directory, "new chats use the same launch folder");
  assert.deepEqual(created.at(-1).permissions, created[0].permissions);
  const shortcut = path.join(another.directory, "link");
  fs.symlinkSync(docs, shortcut, process.platform === "win32" ? "junction" : "dir");
  assert.deepEqual(JSON.parse((await another.get(list)).text).data, []);
  for (const route of [
    list + "?path=link", "/api/fs/read/link/my%20note.txt", list + "?path=..",
    list + "?path=" + encodeURIComponent(docs), list + "?location%5Bdirectory%5D=" + encodeURIComponent(first.directory),
    list + "?path=docs%5C..", list + "?path=docs&path=other", "/api/fs/find", "/api/experimental/fs/write",
    "/api/pty", "/api/fs/read/nul", "/api/fs/read/docs/note.txt:stream",
  ]) {
    const result = await another.get(route);
    assert.ok([400, 403, 404].includes(result.code), route);
    assert.doesNotMatch(result.text, /Content from this run|my note/);
  }
  const next = await open({ cookie: first.cookie });
  assert.notEqual(next.directory, first.directory);
  assert.deepEqual(JSON.parse((await next.get(list)).text).data, []);
  assert.equal((await first.get(list)).code, 401);
  assert.equal(fs.readFileSync(file, "utf8"), "Content from this run", "the old files are preserved");
});

test("website chats carry server-owned tracking in the local transcript, separately per administrator and launch", async (t) => {
  const created = [];
  const h = await harness(t, 3600, {
    createChat: async (input, id = newWebsiteSessionID()) => {
      created.push(input.metadata);
      return { ...workspace, ...input, id, model: { providerID: "strata", id: "qwen4-35b-a3b-ud-q4_k_xl" } };
    },
  });
  async function open(sub) {
    const login = await h.login(signed({ sub }), site, h.port, "/opencode-embed");
    assert.equal(login.code, 303);
    const cookie = login.h["set-cookie"][0].split(";")[0];
    const launch = JSON.parse((await h.request("/website-session", { headers: { cookie } })).text);
    const { websiteChat } = created.at(-1);
    assert.equal(websiteChat.launchID, launch.launchID);
    assert.match(websiteChat.administrator, /^[0-9a-f]{24}$/);
    assert.equal(websiteChat.version, 1);
    assert(!JSON.stringify(created.at(-1)).includes(sub));
    return { cookie, websiteChat };
  }
  const a = await open("website-user-a");
  const b = await open("website-user-b");
  const next = await open("website-user-a");
  assert.notEqual(a.websiteChat.administrator, b.websiteChat.administrator);
  assert.equal(a.websiteChat.administrator, next.websiteChat.administrator);
  assert.notEqual(a.websiteChat.launchID, next.websiteChat.launchID);
  const chat = await h.request("/api/session", {
    method: "POST", headers: { cookie: a.cookie, origin, "content-type": "application/json" },
    body: JSON.stringify({ metadata: { websiteChat: b.websiteChat, extra: "untrusted" } }),
  });
  assert.equal(chat.code, 200);
  assert.deepEqual(created.at(-1), { websiteChat: a.websiteChat });
  const standalone = await h.login();
  assert.equal(standalone.code, 303);
  assert.equal(created.at(-1), undefined);
});

test("a website launch must verify the backing chat retained its tracking metadata", async (t) => {
  const h = await harness(t, 3600, { createChat: async input => ({
    ...workspace, location: input.location, id: newWebsiteSessionID(),
  }) });
  const login = await h.login(signed(), site, h.port, "/opencode-embed");
  assert.equal(login.code, 502);
  assert.equal(login.h["set-cookie"], undefined);
});

test("a backend that ignores the selected workspace cannot expose its default folder", async (t) => {
  const h = await harness(t, 3600, { createChat: async () => ({ ...workspace, id: newWebsiteSessionID() }) });
  const login = await h.login(signed(), site, h.port, "/opencode-embed");
  assert.equal(login.code, 502);
  assert.equal(login.h["set-cookie"], undefined);
  assert.doesNotMatch(login.text, /fixture/);
});

test("embedded project discovery and live events stay in the newly launched workspace", async (t) => {
  let location;
  const h = await harness(t, 3600, {
    createChat: async (input) => {
      location = input.location;
      return { ...workspace, ...input, id: newWebsiteSessionID() };
    },
  });
  const login = await h.login(signed(), site, h.port, "/opencode-embed");
  const current = { id: workspace.projectID, canonical: location.directory, sandboxes: [] };
  const older = { ...current, id: "old", name: "Old project" };
  const other = { ...current, id: "other", canonical: "D:\\elsewhere" };
  let worktrees = 0;
  h.upstream.removeAllListeners("request");
  h.upstream.on("request", (req, res) => {
    if (req.url === "/api/event") {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      for (const data of [older, other, current])
        res.write("data: " + JSON.stringify({ type: "project.updated", data }) + "\n\n");
      return res.end();
    }
    res.setHeader("Content-Type", "application/json");
    if (req.url.startsWith("/api/project")) {
      assert.equal(req.headers.range, undefined);
      if (req.url.endsWith("?partial")) res.statusCode = 206;
      return res.end(JSON.stringify([older, other, current]));
    }
    if (req.url.startsWith("/api/worktree")) worktrees++;
    res.end(JSON.stringify([location, { directory: other.canonical }]));
  });
  const headers = { cookie: login.h["set-cookie"][0].split(";")[0] };
  const get = (url) => h.request(url, { headers });
  assert.equal(JSON.parse((await get("/website-session")).text).projectID, current.id);
  assert.deepEqual(JSON.parse((await get("/api/project")).text), [current]);
  const ranged = await h.request("/api/project/?all=true", { headers: { ...headers, range: "bytes=0-99" } });
  assert.deepEqual(JSON.parse(ranged.text), [current]);
  const partial = await get("/api/project?partial");
  assert.equal(partial.code, 502);
  assert.doesNotMatch(partial.text, /elsewhere|Old project/);
  assert.deepEqual(JSON.parse((await get("/api/debug/location")).text), [location]);
  assert.deepEqual(JSON.parse((await get("/api/worktree?projectID=other")).text), []);
  assert.deepEqual(JSON.parse((await get("/api/worktree?projectID=project_current&projectID=other")).text), []);
  assert.equal(worktrees, 0);
  assert.deepEqual(JSON.parse((await get("/api/worktree?projectID=project_current")).text), [location]);
  assert.equal(worktrees, 1);
  const events = await get("/api/event");
  assert.match(events.text, /project_current/);
  assert.doesNotMatch(events.text, /elsewhere|Old project/);
});

test("each website launch starts a separate Strata chat and hides older chats and events", async (t) => {
  const model = { providerID: "strata", id: "qwen4-35b-a3b-ud-q4_k_xl" };
  const records = [{ id: "ses_older", title: "Previous private conversation", model }];
  const h = await harness(t, 3600, {
    createChat: async (input = {}, id = newWebsiteSessionID()) => {
      const previous = records.find((item) => item.id === id);
      if (previous) return previous;
      const info = { ...workspace, ...input, id, model };
      records.push(info);
      return info;
    },
  });
  h.upstream.removeAllListeners("request");
  h.upstream.on("request", (req, res) => {
    if (req.url === "/api/event") {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      for (const event of [
        { type: "server.connected", data: {} },
        { type: "message.updated", data: { sessionID: "ses_older", text: "old transcript" } },
        { type: "message.updated", data: { sessionID: records.at(-1).id, text: "current transcript" } },
      ]) res.write("data: " + JSON.stringify(event) + "\n\n");
      return res.end();
    }
    const data = req.url === "/api/session/active" ?
      { data: Object.fromEntries(records.map((item) => [item.id, { type: "running" }])) } :
      req.url === "/api/session" ? { data: records, cursor: { previous: null, next: null } } :
      { data: records.find((item) => req.url === "/api/session/" + item.id) };
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify(data));
  });
  assert.equal((await h.request("/website-session")).code, 401);
  const first = await h.login(signed(), site, h.port, "/opencode-embed");
  assert.equal(first.h.location, "/website-chat");
  const cookie = first.h["set-cookie"][0].split(";")[0];
  const headers = { cookie };
  const a = JSON.parse((await h.request("/website-session", { headers })).text);
  assert.notEqual(a.launchID, cookie.split("=")[1], "launch marker is not an authentication token");
  assert.deepEqual(a.chatIDs, [a.sessionID]);
  assert.deepEqual(JSON.parse((await h.request("/api/session", { headers })).text).data.map((x) => x.id), [a.sessionID]);
  assert.equal((await h.request("/api/session/ses_older/message", { headers })).code, 404);
  assert.equal((await h.request("/api/session/ses_older/prompt", { method: "POST", headers: { ...headers, origin } })).code, 404);
  assert.equal((await h.request("/website-start?sessionID=ses_older", { headers })).code, 403);
  assert.equal((await h.request("/website-session", { headers: { ...headers, origin: site } })).code, 403);
  assert.match((await h.request("/website-start", { headers })).text, /website-start\.js/);
  assert.equal((await h.request("/website-start.js", { headers })).code, 200);
  const active = JSON.parse((await h.request("/api/session/active", { headers })).text);
  assert.deepEqual(Object.keys(active.data), [a.sessionID]);
  const events = await h.request("/api/event", { headers });
  assert.equal(events.h["x-accel-buffering"], "no");
  assert.match(events.h["cache-control"], /no-transform/);
  assert.match(events.text, /current transcript/);
  assert.doesNotMatch(events.text, /old transcript|ses_older/);
  const renewed = await h.login(signed(), site, h.port, "/opencode-embed", headers);
  assert.equal(renewed.code, 303);
  assert.equal((await h.request("/website-session", { headers })).code, 401);
  headers.cookie = renewed.h["set-cookie"][0].split(";")[0];
  const b = JSON.parse((await h.request("/website-session", { headers })).text);
  assert.notEqual(a.launchID, b.launchID);
  assert.notEqual(a.sessionID, b.sessionID);
  assert.deepEqual(b.chatIDs, [b.sessionID], "a new launch cannot list old chats");
  assert.equal((await h.request("/api/session/" + a.sessionID, { headers })).code, 404);
  assert.equal(records.length, 3, "prior records are preserved");
  const post = (body) => h.request("/api/session", {
    method: "POST", headers: { ...headers, origin, "content-type": "application/json" }, body: JSON.stringify(body),
  });
  assert.equal((await post({ model: { providerID: "openai", id: "gpt-test" } })).code, 403);
  assert.equal((await post({ parentID: a.sessionID })).code, 403);
  const created = JSON.parse((await post({ id: "ses_older" })).text).data;
  assert.notEqual(created.id, "ses_older", "caller IDs cannot adopt older records");
  assert.deepEqual(created.model, model);
  const retry = JSON.parse((await post({ id: "ses_older" })).text).data;
  assert.equal(retry.id, created.id, "creation retries remain idempotent");
  assert.equal((await post({ parentID: created.id })).code, 200);
  assert.deepEqual(JSON.parse((await h.request("/website-session", { headers })).text).chatIDs,
    [b.sessionID, created.id], "include each root once, excluding older logins and child agents");
  assert.equal((await h.request("/api/session/" + created.id, { headers })).code, 200);
});

test("native HTML runs the fresh-login guard before application scripts", async (t) => {
  const h = await harness(t);
  h.upstream.removeAllListeners("request");
  h.upstream.on("request", (req, res) => {
    assert.equal(req.headers["accept-encoding"], "identity");
    const html = '<!doctype html><html><head><script type="module" src="/app.js"></script></head><body>Workspace</body></html>';
    res.writeHead(200, { "Content-Type": "text/html", "Content-Length": Buffer.byteLength(html), ETag: '"old"' });
    res.end(html);
  });
  const login = await h.login();
  const cookie = login.h["set-cookie"][0].split(";")[0];
  const page = await h.request("/", { headers: { cookie } });
  assert.equal(page.code, 200);
  assert(page.text.indexOf('/website-native.js') < page.text.indexOf('type="module"'));
  assert.equal(page.h.etag, undefined);
  assert.equal(page.h["content-length"], undefined);
  assert.equal((await h.request("/website-native.js", { headers: { cookie } })).code, 200);
});

test("only embedded workspace documents allow the authenticated chat as a nested frame ancestor", async (t) => {
  const h = await harness(t);
  h.upstream.removeAllListeners("request");
  h.upstream.on("request", (_req, res) => {
    res.writeHead(200, { "Content-Type": "text/html" });
    res.end("<!doctype html><html><head></head><body>Native workspace</body></html>");
  });
  const embedded = await h.login(signed(), site, h.port, "/opencode-embed");
  const headers = { cookie: embedded.h["set-cookie"][0].split(";")[0], "sec-fetch-site": "same-origin",
    "sec-fetch-mode": "navigate", "sec-fetch-dest": "iframe" };
  const { sessionID } = JSON.parse((await h.request("/website-session", { headers })).text);
  const directives = (res) => res.h["content-security-policy"].split(";").map((part) => part.trim());
  const ancestors = (res) => directives(res).filter((part) => part.startsWith("frame-ancestors "));
  const chat = await h.request("/website-chat", { headers });
  assert.equal(chat.code, 200);
  assert.deepEqual(ancestors(chat), ["frame-ancestors " + site]);
  assert.ok(directives(chat).includes("frame-src 'self' blob:"));
  for (const path of ["/website-start?sessionID=" + sessionID, "/server/local/session/" + sessionID]) {
    const page = await h.request(path, { headers });
    assert.equal(page.code, 200);
    assert.equal(page.h["x-frame-options"], undefined);
    assert.deepEqual(ancestors(page), ["frame-ancestors " + site + " 'self'"]);
  }
  const standalone = await h.login();
  for (const path of ["/website-start", "/"]) {
    const page = await h.request(path, { headers: { cookie: standalone.h["set-cookie"][0].split(";")[0] } });
    assert.equal(page.code, 200);
    assert.equal(page.h["x-frame-options"], "DENY");
    assert.deepEqual(ancestors(page), ["frame-ancestors 'none'"]);
  }
});

test("a logout from an earlier launch cannot clear or revoke its replacement", async (t) => {
  let starts = 0, release, entered;
  const waiting = new Promise((resolve) => { entered = resolve; });
  const gate = new Promise((resolve) => { release = resolve; });
  const h = await harness(t, 3600, { createChat: async (input) => {
    if (++starts === 2) { entered(); await gate; }
    return { ...workspace, ...input, id: newWebsiteSessionID(), model: { providerID: "strata", id: "qwen4-35b-a3b-ud-q4_k_xl" } };
  } });
  const first = await h.login(signed(), site, h.port, "/opencode-embed");
  const oldCookie = first.h["set-cookie"][0].split(";")[0];
  const token = signed();
  const replacement = h.login(token, site, h.port, "/opencode-embed", { cookie: oldCookie });
  await waiting;
  const staleClose = h.request("/opencode-embed/logout", { method: "POST", headers: { cookie: oldCookie, origin: site } });
  await new Promise((resolve) => setTimeout(resolve, 20));
  release();
  const next = await replacement;
  const closed = await staleClose;
  assert.equal(closed.h["set-cookie"], undefined);
  const cookie = next.h["set-cookie"][0].split(";")[0];
  assert.equal((await h.request("/website-session", { headers: { cookie } })).code, 200);
  assert.equal((await h.login(token, site, h.port, "/opencode-embed", { cookie })).code, 403);
  assert.equal(starts, 2, "replayed tickets are refused before creating backend records");
});

test("a launch disconnected while waiting for unload creates no orphan session and consumes no ticket", async (t) => {
  let entered, finishUnload, unloads = 0;
  const unloading = new Promise((resolve) => { entered = resolve; });
  const unloadGate = new Promise((resolve) => { finishUnload = resolve; });
  const h = await harness(t, 3600, {
    unloadStrata: async () => { unloads++; entered(); await unloadGate; return "unloaded"; },
  });
  const a = await h.login(signed(), site, h.port, "/opencode-embed");
  const cookie = a.h["set-cookie"][0].split(";")[0];
  const ending = h.request("/opencode-embed/logout", { method: "POST", headers: { cookie, origin: site } });
  await unloading;
  const token = signed({ sub: "disconnected-admin" });
  const body = "ticket=" + token;
  let received, disconnected;
  const queued = new Promise((resolve) => { received = resolve; });
  const serverDisconnected = new Promise((resolve) => { disconnected = resolve; });
  h.gateway.once("request", (request) => {
    request.socket.once("close", disconnected);
    request.once("end", () => setImmediate(received));
  });
  const req = http.request({ hostname: "127.0.0.1", port: h.port, path: "/opencode-launch", method: "POST",
    headers: { host, origin: site, "content-type": "application/x-www-form-urlencoded", "content-length": Buffer.byteLength(body) } });
  req.on("error", () => {});
  req.end(body);
  try {
    await queued;
    req.destroy();
    await serverDisconnected;
  } finally {
    req.destroy();
    finishUnload();
  }
  assert.match((await ending).text, /data-strata="unloaded"/);
  const retry = await h.login(token);
  assert.equal(retry.code, 303, "a disconnected launch must not consume the one-time ticket");
  const ended = await h.request("/opencode-logout", {
    method: "POST", headers: { cookie: retry.h["set-cookie"][0].split(";")[0], origin },
  });
  assert.match(ended.text, /data-strata="unloaded"/, "an orphan administrator would incorrectly keep the model in use");
  assert.equal(unloads, 2);
});

test("WebSocket client input prevents release after disconnect while an output-only socket permits it", async (t) => {
  for (const sendInput of [false, true]) {
    await t.test(sendInput ? "client input" : "output only", async (t) => {
      let checks = 0, unloads = 0;
      const h = await harness(t, 3600, {
        checkOpenCodeIdle: async () => { checks++; return { idle: true, reason: "idle" }; },
        unloadStrata: async () => { unloads++; return "unloaded"; },
      });
      const a = await h.login();
      const cookie = a.h["set-cookie"][0].split(";")[0];
      const ws = new WebSocket("ws://127.0.0.1:" + h.port + "/api/pty/id/connect", {
        headers: { host, cookie }, origin,
      });
      await once(ws, "open");
      if (sendInput) {
        const echoed = once(ws, "message");
        ws.send("terminal fixture");
        await echoed;
      }
      const closed = once(ws, "close");
      ws.close();
      await closed;
      const ended = await h.request("/opencode-logout", { method: "POST", headers: { cookie, origin } });
      assert.match(ended.text, sendInput ? /data-strata="unavailable"/ : /data-strata="unloaded"/);
      assert.equal(checks, sendInput ? 0 : 1);
      assert.equal(unloads, sendInput ? 0 : 1);
      if (sendInput) {
        const next = await h.login(signed({ sub: "next-admin" }));
        const nextEnd = await h.request("/opencode-logout", {
          method: "POST", headers: { cookie: next.h["set-cookie"][0].split(";")[0], origin },
        });
        assert.match(nextEnd.text, /data-strata="unavailable"/);
        assert.equal(unloads, 0, "socket and session closure do not prove terminal commands have stopped");
      }
    });
  }
});

test("atomic unload outcomes are whitelisted and logout never leaks errors", async (t) => {
  for (const outcome of ["unloaded", "already-unloaded", "kept-busy", "unavailable", "<private-path>", null]) {
    await t.test(String(outcome), async (t) => {
      const h = await harness(t, 3600, { unloadStrata: async () => outcome });
      const a = await h.login(signed(), site, h.port, "/opencode-embed");
      const cookie = a.h["set-cookie"][0].split(";")[0];
      const ended = await h.request("/opencode-embed/logout", { method: "POST", headers: { cookie, origin: site } });
      const expected = ["unloaded", "already-unloaded", "kept-busy"].includes(outcome) ? outcome : "unavailable";
      assert.ok(ended.text.includes('data-strata="' + expected + '"'));
      assert.doesNotMatch(ended.text, /private-path/);
    });
  }
});

test("website frames use an independent partitioned session and the same administrator controls", async (t) => {
  const h = await harness(t);
  const embeddedLaunch = (token = signed(), source = site, dest = "iframe") =>
    h.login(token, source, h.port, "/opencode-embed", {
      "sec-fetch-dest": dest,
    });
  const token = signed();
  assert.equal((await embeddedLaunch(token, "https://example.test")).code, 403);
  assert.equal((await embeddedLaunch(token, site, "document")).code, 403);
  assert.equal((await embeddedLaunch(signed({ exp: 1 }))).code, 403);
  const embedded = await embeddedLaunch(token);
  assert.equal(embedded.code, 303);
  assert.equal(embedded.h.location, "/website-chat");
  assert.equal((await h.login(token)).code, 403);
  const embedCookie = embedded.h["set-cookie"][0];
  assert.match(
    embedCookie,
    /^__Host-opencode_embed=[a-zA-Z0-9_-]+; Path=\/; Secure; HttpOnly; SameSite=None; Partitioned; Max-Age=3600$/,
  );
  const embeddedHeaders = { cookie: embedCookie.split(";")[0] };
  const secondTabTicket = signed();
  const secondTab = await h.login(
    secondTabTicket,
    site,
    h.port,
    "/opencode-embed",
    {
      ...embeddedHeaders,
      "sec-fetch-dest": "iframe",
    },
  );
  assert.notEqual(
    secondTab.h["set-cookie"][0].split(";")[0],
    embeddedHeaders.cookie,
  );
  embeddedHeaders.cookie = secondTab.h["set-cookie"][0].split(";")[0];
  assert.equal((await embeddedLaunch(secondTabTicket)).code, 403);
  const standalone = await h.login();
  const standaloneHeaders = {
    cookie: standalone.h["set-cookie"][0].split(";")[0],
  };
  const frame = await h.request("/", {
    headers: {
      ...embeddedHeaders,
      "sec-fetch-mode": "navigate",
      "sec-fetch-site": "cross-site",
    },
  });
  assert.equal(frame.code, 200);
  assert.ok(
    frame.h["content-security-policy"].includes(
      "frame-ancestors " + site + ";",
    ),
  );
  assert.equal(frame.h["x-frame-options"], undefined);
  const ordinary = await h.request("/", { headers: standaloneHeaders });
  assert.equal(ordinary.h["x-frame-options"], "DENY");
  assert.ok(
    ordinary.h["content-security-policy"].includes("frame-ancestors 'none';"),
  );
  assert.equal(
    (await h.request("/api/info", { headers: embeddedHeaders })).code,
    200,
  );
  assert.equal(
    (await h.request("/api/pair", { headers: embeddedHeaders })).code,
    403,
  );
  assert.equal(
    (
      await h.request("/api/session", {
        method: "POST",
        headers: { ...embeddedHeaders, origin: site },
      })
    ).code,
    403,
  );
  const close = (source, headers) =>
    h.request("/opencode-embed/logout", {
      method: "POST",
      headers: { ...headers, origin: source },
    });
  assert.equal(
    (await close("https://example.test", embeddedHeaders)).code,
    403,
  );
  assert.equal(
    (await h.request("/api/info", { headers: embeddedHeaders })).code,
    200,
  );
  const closed = await close(site, embeddedHeaders);
  assert.equal(closed.code, 200);
  assert.ok(
    closed.h["set-cookie"][0].endsWith("SameSite=None; Partitioned; Max-Age=0"),
  );
  assert.ok(
    closed.text.includes(
      'postMessage({type:"opencode:closed",strata:document.documentElement.dataset.strata},"' + site + '")',
    ),
  );
  assert.equal(
    (await h.request("/api/info", { headers: embeddedHeaders })).code,
    401,
  );
  assert.equal(
    (await h.request("/api/info", { headers: standaloneHeaders })).code,
    200,
  );
  const old = await embeddedLaunch();
  const oldHeaders = { cookie: old.h["set-cookie"][0].split(";")[0] };
  const otherAdmin = await h.login(
    signed({ sub: "another-admin" }),
    site,
    h.port,
    "/opencode-embed",
    oldHeaders,
  );
  assert.equal(otherAdmin.code, 303);
  assert.notEqual(
    otherAdmin.h["set-cookie"][0].split(";")[0],
    oldHeaders.cookie,
  );
  assert.equal(
    (await h.request("/api/info", { headers: oldHeaders })).code,
    401,
  );
});

test("mobile launches and assets require the same session and strict view selection", async (t) => {
  const h = await harness(t);
  const launch = (extra, route = "/opencode-embed") => {
    const body = "ticket=" + signed() + extra;
    return h.request(route, {
      method: "POST",
      headers: {
        origin: site,
        "content-type": "application/x-www-form-urlencoded",
        "content-length": Buffer.byteLength(body),
        "sec-fetch-dest": "iframe",
      },
      body,
    });
  };
  for (const extra of [
    "&view=other",
    "&view=",
    "&view=mobile&extra=true",
    "&view=mobile&view=mobile",
    "&ticket=duplicate",
  ])
    assert.equal((await launch(extra)).code, 400);
  assert.equal((await launch("&view=mobile", "/opencode-launch")).code, 400);
  const mobile = await launch("&view=mobile");
  assert.equal(mobile.code, 303);
  assert.equal(mobile.h.location, "/website-chat");
  const cookie = mobile.h["set-cookie"][0].split(";")[0];
  const assets = [
    ["/website-chat", "text/html"],
    ["/website-chat/app.js", "application/javascript"],
    ["/website-chat/stream.js", "application/javascript"],
    ["/website-chat/render.js", "application/javascript"],
    ["/website-chat/panel.js", "application/javascript"],
    ["/website-chat/chats.js", "application/javascript"],
    ["/website-chat/chats.css", "text/css"],
    ["/website-chat/workspace.js", "application/javascript"],
    ["/website-chat/code.css", "text/css"],
    ["/website-chat/workspace.css", "text/css"],
    ["/website-chat/styles.css", "text/css"],
    ["/website-chat/Inter-Latin.woff2", "font/woff2"],
  ];
  for (const [url, contentType] of assets) {
    assert.equal((await h.request(url)).code, 401);
    const asset = await h.request(url, { headers: { cookie } });
    assert.equal(asset.code, 200);
    assert.ok(asset.h["content-type"].startsWith(contentType));
    if (url === "/website-chat") assert.match(asset.text, /<body>fixture index\.html<\/body>/);
    else assert.match(asset.text, /^fixture /);
    assert.equal(asset.h["x-frame-options"], undefined);
    assert.match(
      asset.h["content-security-policy"],
      /frame-ancestors https:\/\/www\.danielshort\.me;/,
    );
    assert.equal(
      (
        await h.request(url, {
          headers: {
            cookie,
            origin: "https://outside.example",
            "sec-fetch-site": "cross-site",
          },
        })
      ).code,
      403,
    );
  }
  assert.equal(
    (
      await h.request("/website-chat", {
        headers: {
          cookie,
          "sec-fetch-mode": "navigate",
          "sec-fetch-site": "cross-site",
        },
      })
    ).code,
    200,
  );
  const head = await h.request("/website-chat/app.js", {
    method: "HEAD",
    headers: { cookie },
  });
  assert.equal(head.code, 200);
  assert.equal(head.text, "");
  assert.ok(Number(head.h["content-length"]) > 0);
  assert.equal(
    (await h.request("/website-chat/hidden.js", { headers: { cookie } })).code,
    404,
  );
  assert.equal(
    (
      await h.request("/website-chat/%2e%2e/gateway.cjs", {
        headers: { cookie },
      })
    ).code,
    400,
  );
  assert.equal(
    (
      await h.request("/website-chat/styles.css", {
        method: "POST",
        headers: { cookie, origin },
      })
    ).code,
    405,
  );
  assert.equal((await h.request("/", { headers: { cookie } })).code, 200);
});

async function tabHarness(t) {
  const delay = 100;
  const work = { reason: "idle", checks: 0, unloads: 0 };
  const h = await harness(t, 3600, {
    tabCloseDelayMs: delay,
    checkOpenCodeIdle: async () => {
      work.checks++;
      return { idle: work.reason === "idle", reason: work.reason };
    },
    unloadStrata: async () => { work.unloads++; return "unloaded"; },
  });
  async function launch(sub = "admin", cookie) {
    const result = await h.login(signed({ sub }), site, h.port, "/opencode-embed", cookie ? { cookie } : {});
    assert.equal(result.code, 303);
    return result.h["set-cookie"][0].split(";")[0];
  }
  const get = (cookie, url = "/website-session") => h.request(url, { headers: { cookie } });
  async function page(cookie, url = "/website-chat") {
    const result = await h.request(url, {
      headers: { cookie, "sec-fetch-dest": "iframe", "sec-fetch-mode": "navigate" },
    });
    assert.equal(result.code, 200);
    const matches = [...result.text.matchAll(/<script src="\/website-tab\.js" data-website-page="([\w-]{22})" defer><\/script>/g)];
    assert.equal(matches.length, 1, "each embedded document gets exactly one page marker");
    assert.match(result.h["cache-control"], /no-store/);
    if (url === "/website-chat") assert.equal(Number(result.h["content-length"]), Buffer.byteLength(result.text));
    if (url.startsWith("/server/")) {
      assert.match(result.text, /website-native\.js.*website-tab\.js.*app\.js/);
    }
    return matches[0][1];
  }
  async function leave(cookie, marker) {
    const result = await h.request("/website-tab/close", {
      method: "POST", headers: { cookie, origin, "x-opencode-page": marker },
    });
    assert.equal(result.code, 204);
    assert.equal(result.h["set-cookie"], undefined, "a delayed close must never clear a newer cookie");
  }
  const settle = () => new Promise((resolve) => setTimeout(resolve, delay + 30));
  return { ...h, work, launch, get, page, leave, settle };
}

test("tab close releases Strata once only after the last embedded document leaves", async (t) => {
  const h = await tabHarness(t);
  const cookie = await h.launch();
  const first = await h.page(cookie);
  const second = await h.page(cookie);
  assert.notEqual(first, second);
  const script = await h.get(cookie, "/website-tab.js");
  assert.equal(script.code, 200);
  assert.match(script.h["content-type"], /^application\/javascript/);
  assert.match(script.text, /\/website-tab\/close/);
  assert.equal((await h.request("/website-chat", { method: "HEAD", headers: { cookie } })).code, 200);
  const probe = await h.request("/website-chat", { headers: { cookie, "sec-fetch-dest": "empty" } });
  assert.doesNotMatch(probe.text, /website-tab\.js/);
  await h.leave(cookie, first);
  await h.leave(cookie, first);
  await h.settle();
  assert.equal((await h.get(cookie)).code, 200);
  assert.equal(h.work.checks, 0);
  await h.leave(cookie, second);
  await h.leave(cookie, second);
  await h.settle();
  assert.equal((await h.get(cookie)).code, 401);
  assert.equal(h.work.checks, 1);
  assert.equal(h.work.unloads, 1);
});

test("tab close requires the exact route, embedded cookie, same origin and matching page", async (t) => {
  const h = await tabHarness(t);
  const cookie = await h.launch();
  const marker = await h.page(cookie);
  const standalone = (await h.login()).h["set-cookie"][0].split(";")[0];
  assert.doesNotMatch((await h.get(standalone, "/website-chat")).text, /website-tab\.js/);
  assert.equal((await h.request("/website-tab.js")).code, 401);
  assert.equal((await h.get(standalone, "/website-tab.js")).code, 403);
  const endpoint = "/website-tab/close";
  const headers = { cookie, origin, "x-opencode-page": marker };
  const post = (values, url = endpoint) => h.request(url, { method: "POST", headers: values });
  assert.equal((await h.request(endpoint, { headers })).code, 405);
  assert.equal((await post({ ...headers, cookie: "" })).code, 401);
  assert.equal((await post({ ...headers, cookie: standalone })).code, 403);
  assert.equal((await post({ cookie, "x-opencode-page": marker })).code, 403);
  assert.equal((await post({ ...headers, origin: site })).code, 403);
  assert.equal((await post({ ...headers, "sec-fetch-site": "cross-site" })).code, 403);
  assert.equal((await post(headers, endpoint + "?page=" + marker)).code, 403);
  assert.equal((await post({ cookie, origin })).code, 400);
  assert.equal((await post({ ...headers, "x-opencode-page": "invalid" })).code, 400);
  await h.leave(cookie, randomBytes(16).toString("base64url"));
  await h.settle();
  assert.equal((await h.get(cookie)).code, 200);
  assert.equal(h.work.checks, 0);
});

test("tab close from an old launch cannot revoke a new login sharing its browser cookie", async (t) => {
  const h = await tabHarness(t);
  const old = await h.launch();
  const previous = await h.page(old);
  await h.leave(old, previous);
  const current = await h.launch("admin", old);
  const marker = await h.page(current);
  await h.leave(current, previous);
  assert.equal((await h.request("/website-tab/close", {
    method: "POST", headers: { cookie: old, origin, "x-opencode-page": marker },
  })).code, 401);
  await h.settle();
  assert.equal((await h.get(current)).code, 200);
  assert.equal(h.work.checks, 0);
  await h.leave(current, marker);
  await h.settle();
  assert.equal(h.work.unloads, 1);
});

test("tab close allows a delayed mobile reload and Full workspace navigation in either order", async (t) => {
  const h = await tabHarness(t);
  h.upstream.removeAllListeners("request");
  h.upstream.on("request", async (_req, res) => {
    await h.settle(); // Native HTML may take longer than the previous page's grace period.
    res.writeHead(200, { "Content-Type": "text/html" });
    res.end('<html><head lang="en"><script src="/app.js"></script></head></html>');
  });
  const cookie = await h.launch();
  const { sessionID } = JSON.parse((await h.get(cookie)).text);
  const mobile = await h.page(cookie);
  await h.leave(cookie, mobile);
  await new Promise((resolve) => setTimeout(resolve, 15));
  const reloaded = await h.page(cookie);
  await h.settle();
  assert.equal(h.work.checks, 0);
  const start = await h.page(cookie, "/website-start?sessionID=" + sessionID);
  await h.leave(cookie, reloaded);
  await h.settle();
  assert.equal(h.work.checks, 0);
  await h.leave(cookie, start);
  const desktop = await h.page(cookie, "/server/local/session/" + sessionID);
  await h.settle();
  assert.equal((await h.get(cookie)).code, 200);
  assert.equal(h.work.checks, 0);
  await h.leave(cookie, desktop);
  await h.settle();
  assert.equal((await h.get(cookie)).code, 401);
  assert.equal(h.work.unloads, 1);
});

test("tab close respects other administrators and the running and queued work checks", async (t) => {
  const h = await tabHarness(t);
  const cookie = await h.launch();
  const other = await h.launch("other-admin");
  await h.leave(cookie, await h.page(cookie));
  await h.settle();
  assert.equal((await h.get(cookie)).code, 401);
  assert.equal((await h.get(other)).code, 200);
  assert.equal(h.work.checks, 0);
  for (const reason of ["queued", "busy"]) {
    h.work.reason = reason;
    const active = reason === "queued" ? other : await h.launch();
    await h.leave(active, await h.page(active));
    await h.settle();
    assert.equal((await h.get(active)).code, 401);
    assert.equal(h.work.unloads, 0);
  }
  assert.equal(h.work.checks, 2);
});

test("tab close and explicit logout cannot release a model twice", async (t) => {
  const h = await tabHarness(t);
  const cookie = await h.launch();
  const marker = await h.page(cookie);
  await h.leave(cookie, marker);
  const explicit = await h.request("/opencode-embed/logout", {
    method: "POST", headers: { cookie, origin: site },
  });
  assert.match(explicit.text, /data-strata="unloaded"/);
  await h.settle();
  assert.equal((await h.request("/website-tab/close", {
    method: "POST", headers: { cookie, origin, "x-opencode-page": marker },
  })).code, 401);
  assert.equal(h.work.checks, 1);
  assert.equal(h.work.unloads, 1);
});

test("tab close leaves a mutation entering OpenCode undisturbed", async (t) => {
  const h = await tabHarness(t);
  const cookie = await h.launch();
  const marker = await h.page(cookie);
  const { sessionID } = JSON.parse((await h.request("/website-session", { headers: { cookie } })).text);
  const admitted = once(h.upstream, "request");
  const pending = h.request("/api/session/" + sessionID + "/interrupt", {
    method: "POST", headers: { cookie, origin }, body: "pending fixture",
  }).catch((error) => error);
  const [, response] = await admitted;
  try {
    await h.leave(cookie, marker);
    await h.settle();
    assert.equal(response.destroyed, false);
    assert.equal(h.work.checks, 0);
    assert.equal(h.work.unloads, 0);
  } finally {
    response.end("admitted");
  }
  assert.equal((await pending).text, "admitted");
});

test("a fresh admin launch replaces embedded access and a used ticket cannot create another chat", async (t) => {
  const h = await harness(t, 0.8);
  const launch = (ticket, cookie) =>
    h.login(
      ticket,
      site,
      h.port,
      "/opencode-embed",
      cookie
        ? { cookie, "sec-fetch-dest": "iframe" }
        : { "sec-fetch-dest": "iframe" },
    );
  const issued = await launch(signed());
  let cookie = issued.h["set-cookie"][0].split(";")[0];
  const read = () => h.request("/api/info", { headers: { cookie } });
  await new Promise((resolve) => setTimeout(resolve, 460));
  const ticket = signed();
  const renewed = await launch(ticket, cookie);
  assert.equal(renewed.code, 303);
  assert.notEqual(renewed.h["set-cookie"][0].split(";")[0], cookie);
  assert.equal((await read()).code, 401);
  cookie = renewed.h["set-cookie"][0].split(";")[0];
  await new Promise((resolve) => setTimeout(resolve, 460));
  assert.equal((await read()).code, 200);
  assert.equal((await launch(ticket, cookie)).code, 403);
  await new Promise((resolve) => setTimeout(resolve, 460));
  assert.equal((await read()).code, 401);
});

test("an expired session cannot reopen a request", async (t) => {
  const h = await harness(t, 0.1),
    a = await h.login();
  const cookie = a.h["set-cookie"][0].split(";")[0];
  await new Promise((r) => setTimeout(r, 140));
  assert.equal(
    (await h.request("/api/info", { headers: { cookie } })).code,
    401,
  );
});
