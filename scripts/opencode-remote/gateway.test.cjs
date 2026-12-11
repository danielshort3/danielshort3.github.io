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
async function harness(t, sessionSeconds = 3600) {
  const dir = fs.mkdtempSync(path.join(tmpdir(), "opencode-gateway-test-"));
  const mobileDir = path.join(dir, "mobile");
  fs.mkdirSync(mobileDir);
  for (const filename of [
    "index.html",
    "app.js",
    "render.js",
    "styles.css",
    "Inter-Latin.woff2",
  ])
    fs.writeFileSync(path.join(mobileDir, filename), "fixture " + filename);
  const upstream = http.createServer((req, res) => {
    if (req.url === "/api/event") {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.write("data: ready\n\n");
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
  return { port, make, login, request };
}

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
        headers: { cookie, origin },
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
  assert.equal(embedded.h.location, "/");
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
  assert.equal(
    secondTab.h["set-cookie"][0].split(";")[0],
    embeddedHeaders.cookie,
  );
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
      'postMessage({type:"opencode:closed"},"' + site + '")',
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
    ["/website-chat/render.js", "application/javascript"],
    ["/website-chat/styles.css", "text/css"],
    ["/website-chat/Inter-Latin.woff2", "font/woff2"],
  ];
  for (const [url, contentType] of assets) {
    assert.equal((await h.request(url)).code, 401);
    const asset = await h.request(url, { headers: { cookie } });
    assert.equal(asset.code, 200);
    assert.ok(asset.h["content-type"].startsWith(contentType));
    assert.match(asset.text, /^fixture /);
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

test("only a fresh admin launch renews the shared embedded session", async (t) => {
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
  const cookie = issued.h["set-cookie"][0].split(";")[0];
  const read = () => h.request("/api/info", { headers: { cookie } });
  await new Promise((resolve) => setTimeout(resolve, 460));
  const ticket = signed();
  const renewed = await launch(ticket, cookie);
  assert.equal(renewed.code, 303);
  assert.equal(renewed.h["set-cookie"][0].split(";")[0], cookie);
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
