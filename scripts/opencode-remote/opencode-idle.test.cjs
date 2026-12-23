"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const http = require("node:http");
const { once } = require("node:events");
const { createOpenCodeIdleCheck } = require("./opencode-idle.cjs");

const password = "idle-check-fixture-password";
const idle = { idle: true, reason: "idle" };
const unavailable = { idle: false, reason: "unavailable" };
const page = (ids = [], next = null) => ({ data: ids.map((id) => ({ id })), cursor: { previous: null, next } });
const passiveNotice = () => ({
  id: "msg_passive",
  sessionID: "ses_work",
  type: "synthetic",
  delivery: "steer",
  time: { created: 3000 },
  payload: {
    text: 'The following shell command was executed by the user:\n<background-result kind="shell" id="sh_fixture" state="completed" command="fixture">\nPRIVATE_FIXTURE_OUTPUT\n</background-result>',
    metadata: { source: "shell", shellID: "sh_fixture", state: "completed", truncated: false, exit: 0 },
  },
});
const terminalShell = () => ({ type: "shell", shellID: "sh_fixture", command: "fixture", status: "exited", exit: 0,
  time: { created: 1000, completed: 2000 } });
const shellPage = (data = [terminalShell()], next = null) => ({ data, cursor: { previous: null, next } });

async function fixture(t, handler, timeoutMs = 1000) {
  const requests = [];
  const server = http.createServer((req, res) => {
    assert.equal(req.method, "GET");
    assert.equal(req.headers.authorization, "Basic " + Buffer.from("opencode:" + password).toString("base64"));
    requests.push(req.url);
    const reply = handler(req.url, requests);
    if (reply === undefined) return;
    const { status = 200, raw, body = reply, delay = 0, interrupt = false } = reply;
    const respond = () => {
      if (res.destroyed) return;
      res.writeHead(status, { "Content-Type": "application/json" });
      if (interrupt) {
        res.write('{"data":');
        setImmediate(() => res.destroy());
        return;
      }
      res.end(raw === undefined ? JSON.stringify(body) : raw);
    };
    if (delay) setTimeout(respond, delay);
    else respond();
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => { server.closeAllConnections(); server.close(); });
  return { requests, check: createOpenCodeIdleCheck({ upstreamPort: server.address().port, password, timeoutMs }) };
}

test("idle check reads all pages and all inboxes, then rechecks the active map", async (t) => {
  const f = await fixture(t, (url) => {
    if (url === "/api/session/active") return { data: {} };
    if (url === "/api/session?limit=100") return page(["ses_first"], "next/page?opaque=1");
    if (url === "/api/session?cursor=next%2Fpage%3Fopaque%3D1") return page(["ses_second"]);
    if (/\/inbox$/.test(url)) return { data: [] };
    throw new Error("Unexpected fixture route");
  });
  assert.deepEqual(await f.check(), idle);
  assert.equal(f.requests[0], "/api/session/active");
  assert.equal(f.requests.at(-1), "/api/session/active");
  assert(f.requests.includes("/api/session/ses_first/inbox"));
  assert(f.requests.includes("/api/session/ses_second/inbox"));
  assert(!f.requests.some((url) => /archived|parentID|directory|project=/.test(url)));
});

test("running agents block unloading without inspecting sessions or messages", async (t) => {
  const f = await fixture(t, () => ({ data: { ses_work: { type: "running" } } }));
  assert.deepEqual(await f.check(), { idle: false, reason: "busy" });
  assert.deepEqual(f.requests, ["/api/session/active"]);
});

test("each undelivered inbox kind blocks unloading even if no agent runs", async (t) => {
  for (const type of ["user", "synthetic", "compaction", "move"]) {
    await t.test(type, async (t) => {
      const f = await fixture(t, (url) => {
        if (url === "/api/session/active") return { data: {} };
        if (url === "/api/session?limit=100") return page(["ses_work"], "second");
        if (url === "/api/session?cursor=second") return page(["ses_waiting"]);
        return { data: url.includes("ses_waiting") ? [{ type, delivery: "queue", payload: { text: "PRIVATE_FIXTURE_CONTENT" } }] : [] };
      });
      const result = await f.check();
      assert.deepEqual(result, { idle: false, reason: "queued" });
      assert(!JSON.stringify(result).includes("PRIVATE_FIXTURE_CONTENT"));
      assert(!JSON.stringify(result).includes("ses_waiting"));
    });
  }
});

test("a branch with a modified fork notice or queued prompt still blocks release", async (t) => {
  const item = {
    id: "msg_fork_notice_ses_work", sessionID: "ses_work", type: "synthetic", delivery: "steer",
    time: { created: 3000 }, payload: { description: "Fork notice", text: "<fork-notice>".padEnd(1054, "x") },
  };
  const f = await fixture(t, (url) => {
    if (url === "/api/session/active") return { data: {} };
    if (url === "/api/session?limit=100") return {
      ...page([]), data: [{ id: "ses_work", fork: { sessionID: "ses_source" } }],
    };
    return { data: items };
  });
  let items = [item];
  assert.deepEqual(await f.check(), { idle: false, reason: "queued" });
  items = [item, { type: "user", delivery: "queue" }];
  assert.deepEqual(await f.check(), { idle: false, reason: "queued" });
});

test("a verified passive user-shell completion permits release without deleting or delivering its context", async (t) => {
  for (const truncated of [false, true]) {
    await t.test(truncated ? "truncated output" : "full output", async (t) => {
      const item = passiveNotice();
      item.payload.metadata.truncated = truncated;
      const f = await fixture(t, (url) => {
        if (url === "/api/session/active") return { data: {} };
        if (url === "/api/session?limit=100") return page(["ses_work"]);
        if (url === "/api/session/ses_work/inbox") return { data: [item] };
        if (url === "/api/session/ses_work/message?type=shell&limit=100&order=desc") return shellPage();
        throw new Error("Unexpected fixture route");
      });
      assert.deepEqual(await f.check(), idle);
      assert.equal(f.requests.filter((url) => url === "/api/session/active").length, 2);
      assert.equal(item.payload.text.includes("PRIVATE_FIXTURE_OUTPUT"), true);
    });
  }
});

test("unknown or actionable lookalikes never qualify as passive shell context", async (t) => {
  const variants = [
    ["user prompt", (item) => { item.type = "user"; }],
    ["queued delivery", (item) => { item.delivery = "queue"; }],
    ["another session", (item) => { item.sessionID = "ses_other"; }],
    ["job notification", (item) => { item.payload.metadata.jobID = "job_fixture"; }],
    ["unrecognized metadata", (item) => { item.payload.metadata.resume = true; }],
    ["unknown payload", (item) => { item.payload.description = "additional context"; }],
    ["different source", (item) => { item.payload.metadata.source = "subagent"; }],
    ["running state", (item) => { item.payload.metadata.state = "running"; }],
    ["failed exit", (item) => { item.payload.metadata.exit = 1; }],
    ["missing exit", (item) => { delete item.payload.metadata.exit; }],
    ["missing output flag", (item) => { delete item.payload.metadata.truncated; }],
    ["missing metadata", (item) => { delete item.payload.metadata; }],
    ["invalid shell ID", (item) => { item.payload.metadata.shellID = "../shell"; }],
    ["different shell ID", (item) => { item.payload.metadata.shellID = "sh_other"; }],
    ["unknown synthetic text", (item) => { item.payload.text = "PRIVATE_FIXTURE_PROMPT"; }],
    ["missing wrapper end", (item) => { item.payload.text = item.payload.text.replace(/\n<\/background-result>$/, ""); }],
    ["extra trailing instruction", (item) => { item.payload.text += "\nPRIVATE_FIXTURE_PROMPT"; }],
  ];
  for (const [name, change] of variants) {
    await t.test(name, async (t) => {
      const item = passiveNotice();
      change(item);
      const f = await fixture(t, (url) => {
        if (url === "/api/session/active") return { data: {} };
        if (url === "/api/session?limit=100") return page(["ses_work"]);
        return { data: [item] };
      });
      const result = await f.check();
      assert.deepEqual(result, { idle: false, reason: "queued" });
      assert.doesNotMatch(JSON.stringify(result), /PRIVATE_FIXTURE|ses_work|sh_fixture/);
    });
  }
});

test("passive context cannot hide a queued request or an agent that starts during checking", async (t) => {
  for (const running of [false, true]) {
    await t.test(running ? "agent starts" : "request waits", async (t) => {
      let samples = 0;
      const f = await fixture(t, (url) => {
        if (url === "/api/session/active") return { data: ++samples > 1 ? { ses_work: { type: "running" } } : {} };
        if (url === "/api/session?limit=100") return page(["ses_work"]);
        if (url.includes("/message?type=shell")) return shellPage();
        return { data: [passiveNotice(), ...(running ? [] : [{ type: "user", delivery: "queue" }])] };
      });
      assert.deepEqual(await f.check(), { idle: false, reason: running ? "busy" : "queued" });
    });
  }
});

test("passive notices require bounded corroboration against the matching terminal shell record", async (t) => {
  const cases = [
    ["missing record", shellPage([]), "queued"],
    ["still running", shellPage([{ ...terminalShell(), status: "running" }]), "queued"],
    ["failed exit", shellPage([{ ...terminalShell(), exit: 1 }]), "queued"],
    ["different command", shellPage([{ ...terminalShell(), command: "different" }]), "queued"],
    ["no completion time", shellPage([{ ...terminalShell(), time: { created: 1000 } }]), "queued"],
    ["completed after notice", shellPage([{ ...terminalShell(), time: { completed: 4000 } }]), "queued"],
    ["malformed history", { data: {} }, "unavailable"],
    ["cursor loop", shellPage([], "again"), "unavailable"],
  ];
  for (const [name, history, reason] of cases) {
    await t.test(name, async (t) => {
      const f = await fixture(t, (url) => {
        if (url === "/api/session/active") return { data: {} };
        if (url === "/api/session?limit=100") return page(["ses_work"]);
        if (url.includes("/message?type=shell")) return history;
        return { data: [passiveNotice()] };
      });
      assert.deepEqual(await f.check(), { idle: false, reason });
    });
  }
  await t.test("later page", async (t) => {
    const f = await fixture(t, (url) => {
      if (url === "/api/session/active") return { data: {} };
      if (url === "/api/session?limit=100") return page(["ses_work"]);
      if (url.includes("/message?type=shell")) return url.includes("cursor=") ? shellPage() : shellPage([], "older");
      return { data: [passiveNotice()] };
    });
    assert.deepEqual(await f.check(), idle);
    assert(f.requests.includes("/api/session/ses_work/message?type=shell&cursor=older"));
  });
  await t.test("page cap", async (t) => {
    let pages = 0;
    const f = await fixture(t, (url) => {
      if (url === "/api/session/active") return { data: {} };
      if (url === "/api/session?limit=100") return page(["ses_work"]);
      if (url.includes("/message?type=shell")) return shellPage([], String(++pages));
      return { data: [passiveNotice()] };
    });
    assert.deepEqual(await f.check(), unavailable);
    assert.equal(pages, 8);
  });
});

test("an agent that starts while inboxes are read is caught by the final recheck", async (t) => {
  let samples = 0;
  const f = await fixture(t, (url) => {
    if (url === "/api/session/active") return { data: ++samples === 1 ? {} : { ses_started: { type: "running" } } };
    if (url === "/api/session?limit=100") return page(["ses_work"]);
    return { data: [] };
  });
  assert.deepEqual(await f.check(), { idle: false, reason: "busy" });
  assert.equal(samples, 2);
});

test("unknown, malformed, rejected and interrupted responses fail closed", async (t) => {
  const cases = [
    ["unauthorized", "active", { status: 401, body: {} }],
    ["upstream failure", "inbox", { status: 503, body: {} }],
    ["invalid JSON", "active", { raw: "not JSON" }],
    ["interrupted body", "active", { interrupt: true }],
    ["missing active map", "active", {}],
    ["array active map", "active", { data: [] }],
    ["unknown active status", "active", { data: { ses_unknown: { type: "idle" } } }],
    ["missing page cursor", "page", { data: [] }],
    ["invalid next cursor", "page", { data: [], cursor: { next: false } }],
    ["invalid session identifier", "page", page(["../private"])],
    ["inbox is not an array", "inbox", { data: {} }],
    ["oversized response", "inbox", { raw: JSON.stringify({ data: [], extra: "x".repeat(2 * 1024 * 1024) }) }],
  ];
  for (const [name, at, value] of cases) {
    await t.test(name, async (t) => {
      const f = await fixture(t, (url) => {
        const route = url === "/api/session/active" ? "active" : /\/inbox$/.test(url) ? "inbox" : "page";
        if (route === at) return value;
        return route === "active" ? { data: {} } : route === "page" ? page(["ses_work"]) : { data: [] };
      });
      assert.deepEqual(await f.check(), unavailable);
    });
  }
});

test("repeated cursors and repeated session IDs fail closed", async (t) => {
  for (const kind of ["cursor", "id"]) {
    await t.test(kind, async (t) => {
      const f = await fixture(t, (url) => {
        if (url === "/api/session/active") return { data: {} };
        if (url === "/api/session?limit=100") return page(["ses_first"], "again");
        return page([kind === "id" ? "ses_first" : "ses_second"], kind === "cursor" ? "again" : null);
      });
      assert.deepEqual(await f.check(), unavailable);
    });
  }
});

test("one total deadline bounds a stalled or slowly advancing check", async (t) => {
  for (const stalled of [true, false]) {
    await t.test(stalled ? "stalled" : "multiple slow pages", async (t) => {
      let cursor = 0;
      const f = await fixture(t, (url) => {
        if (stalled) return undefined;
        return { body: url === "/api/session/active" ? { data: {} } : page([], String(++cursor)), delay: 40 };
      }, 90);
      const began = Date.now();
      assert.deepEqual(await f.check(), unavailable);
      assert(Date.now() - began < 500, "does not give each page a fresh deadline");
    });
  }
});

test("inbox reads use bounded concurrency and finite session/page caps", async (t) => {
  await t.test("concurrency", async (t) => {
    let inFlight = 0;
    let peak = 0;
    const f = await fixture(t, (url) => {
      if (url === "/api/session/active") return { data: {} };
      if (url === "/api/session?limit=100") return page(Array.from({ length: 20 }, (_, n) => "ses_" + n));
      inFlight++;
      peak = Math.max(peak, inFlight);
      setTimeout(() => { inFlight--; }, 30);
      return { body: { data: [] }, delay: 35 };
    });
    assert.deepEqual(await f.check(), idle);
    assert(peak > 1 && peak <= 6);
  });
  await t.test("sessions", async (t) => {
    const f = await fixture(t, (url) => url === "/api/session/active" ? { data: {} } :
      page(Array.from({ length: 1001 }, (_, n) => "ses_" + n)));
    assert.deepEqual(await f.check(), unavailable);
    assert(!f.requests.some((url) => /\/inbox$/.test(url)));
  });
  await t.test("pages", async (t) => {
    let next = 0;
    const f = await fixture(t, (url) => url === "/api/session/active" ? { data: {} } : page([], String(++next)));
    assert.deepEqual(await f.check(), unavailable);
    assert.equal(next, 32);
  });
});

test("missing credentials or invalid options cannot yield idle", async () => {
  for (const options of [{}, { password: "short" }, { password, upstreamPort: 0 }, { password, timeoutMs: 0 }])
    assert.deepEqual(await createOpenCodeIdleCheck(options)(), unavailable);
});
