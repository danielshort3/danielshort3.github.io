"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const http = require("node:http");
const { once } = require("node:events");
const { STRATA_MODEL, newWebsiteSessionID, createWebsiteSession, createWebsiteSessionScope } = require("./website-session.cjs");

const password = "website-session-fixture-password";
const session = (id = "ses_new", changes = {}) => ({
  id, projectID: "project_current", model: { ...STRATA_MODEL }, location: { directory: "C:\\fixture" },
  time: { created: 1000, updated: 1000 }, ...changes,
});
const page = (data, next = null) => ({ data, cursor: { previous: null, next } });
const genericError = (error) => {
  assert.equal(error.code, "WEBSITE_SESSION_UNAVAILABLE");
  assert.equal(error.message, "Unable to open the website chat.");
  assert.doesNotMatch(error.message, /fixture-password|private-content|authorization|127\.0\.0\.1/i);
  return true;
};

test("only the launch project survives discovery, including when its folder has duplicate records", () => {
  const root = session();
  const scope = createWebsiteSessionScope(root);
  const active = { id: root.projectID, canonical: root.location.directory, sandboxes: ["D:\\other"] };
  const stale = { ...active, id: "old", name: "Old project" };
  assert.deepEqual(scope.filterProjects([stale, active]), [{ ...active, sandboxes: [] }]);
  assert.deepEqual(active.sandboxes, ["D:\\other"]);
  assert.deepEqual(scope.filterProjects([stale]), []);
  assert.deepEqual(scope.filterDirectories([{ directory: "c:/Fixture/" }, { directory: "C:\\fixture-copy" }]),
    [{ directory: "c:/Fixture/" }]);
  assert.throws(() => scope.filterProjects({ data: [active] }), genericError);
  assert.throws(() => scope.filterProjects([{ ...active, sandboxes: null }]), genericError);
  assert.throws(() => scope.filterDirectories(null), genericError);
  assert.throws(() => createWebsiteSessionScope({ ...root, projectID: "" }), genericError);
  assert.throws(() => createWebsiteSessionScope({ ...root, location: {} }), genericError);
});

test("project updates cannot restore unrelated records or worktrees to the picker", () => {
  const root = session();
  const scope = createWebsiteSessionScope(root);
  const current = { type: "project.updated", data: { id: root.projectID, canonical: root.location.directory } };
  const worktree = { type: "worktree.updated", data: { projectID: root.projectID } };
  assert.equal(scope.filterEvent(current), current);
  assert.equal(scope.filterEvent(worktree), worktree);
  for (const update of [
    { ...current, data: {} },
    { ...current, data: { ...current.data, id: "old" } },
    { ...current, data: { ...current.data, sandboxes: ["D:\\other"] } },
    { ...worktree, data: { projectID: "other" } },
    { type: "worktree.resolved", data: { ...worktree.data, directory: "D:\\other" } },
  ]) {
    assert.equal(scope.filterEvent(update), null);
    assert.equal(scope.filterEvent({ event: "message", data: JSON.stringify(update) }), null);
  }
});

async function fixture(t, respond) {
  const requests = [];
  const server = http.createServer((request, response) => {
    const chunks = [];
    request.on("data", (chunk) => chunks.push(chunk));
    request.once("end", () => {
      assert.equal(request.method, "POST");
      assert.equal(request.url, "/api/session");
      assert.equal(request.headers.authorization, "Basic " + Buffer.from("opencode:" + password).toString("base64"));
      assert.equal(request.headers["content-type"], "application/json");
      const body = JSON.parse(Buffer.concat(chunks).toString());
      requests.push(body);
      respond(body, response);
    });
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => { server.closeAllConnections(); server.close(); });
  return { requests, options: { password, upstreamPort: server.address().port, timeoutMs: 1000 } };
}

test("fresh chat creation uses the private endpoint and only an explicit fresh ID and Strata model", async (t) => {
  const f = await fixture(t, (body, res) => res.end(JSON.stringify({ data: session(body.id) })));
  const first = await createWebsiteSession(f.options);
  const second = await createWebsiteSession(f.options);
  assert.notEqual(first.id, second.id);
  assert.match(first.id, /^ses_[a-f0-9]{48}$/);
  for (const body of f.requests) assert.deepEqual(Object.keys(body).sort(), ["id", "model"]);
  assert.deepEqual(f.requests[0].model, STRATA_MODEL);
  assert.equal(Object.isFrozen(STRATA_MODEL), true);
});

test("a retry retains the caller's minted ID and does not start inference", async (t) => {
  const id = newWebsiteSessionID();
  let stored;
  const f = await fixture(t, (body, res) => {
    stored ||= session(body.id);
    res.end(JSON.stringify({ data: stored }));
  });
  assert.deepEqual(await createWebsiteSession({ ...f.options, id }), await createWebsiteSession({ ...f.options, id }));
  assert.equal(f.requests.length, 2);
  assert.equal(f.requests.every((body) => body.id === id), true);
});

test("owned chat creation retains supported location and settings while overriding model and ID", async (t) => {
  const f = await fixture(t, (body, res) => res.end(JSON.stringify({ data: session(body.id, { parentID: body.parentID }) })));
  const input = { id: "ses_browser", model: { providerID: "openai", id: "other" }, parentID: "ses_parent",
    location: { directory: "C:\\selected-project" }, title: "Fixture", agent: "build", permissions: [], metadata: { fixture: true } };
  const created = await createWebsiteSession({ ...f.options, id: "ses_minted", input });
  assert.equal(created.id, "ses_minted");
  assert.deepEqual(f.requests[0], { ...input, id: "ses_minted", model: STRATA_MODEL });
  assert.equal(input.id, "ses_browser", "the caller's parsed input is not mutated");
});

test("creation failures are bounded and never expose upstream details or credentials", async (t) => {
  const cases = [
    ["unauthorized", (_body, res) => { res.writeHead(401); res.end("private-content"); }],
    ["redirect", (_body, res) => { res.writeHead(302, { Location: "http://outside.invalid" }); res.end(); }],
    ["invalid JSON", (_body, res) => res.end("private-content")],
    ["wrong ID", (_body, res) => res.end(JSON.stringify({ data: session("ses_other") }))],
    ["wrong model", (body, res) => res.end(JSON.stringify({ data: session(body.id, { model: { providerID: "openai", id: "other" } }) }))],
    ["unexpected parent", (body, res) => res.end(JSON.stringify({ data: session(body.id, { parentID: "ses_old" }) }))],
    ["forked history", (body, res) => res.end(JSON.stringify({ data: session(body.id, { fork: { sessionID: "ses_old" } }) }))],
    ["missing location", (body, res) => res.end(JSON.stringify({ data: session(body.id, { location: null }) }))],
    ["oversized body", (_body, res) => res.end("x".repeat(256 * 1024 + 1))],
    ["aborted response", (_body, res) => { res.write("{"); setImmediate(() => res.destroy()); }],
    ["stalled response", () => {}],
  ];
  for (const [name, respond] of cases) {
    await t.test(name, async (t) => {
      const f = await fixture(t, respond);
      const began = Date.now();
      await assert.rejects(createWebsiteSession({ ...f.options, timeoutMs: 90 }), genericError);
      assert(Date.now() - began < 1000);
    });
  }
});

test("invalid private options or unsupported create fields fail before making requests", async () => {
  for (const options of [{}, { password: "short" }, { password, upstreamPort: 0 }, { password, timeoutMs: 0 },
    { password, timeoutMs: 30001 }, { password, id: "../old" }, { password, input: { parentID: "old" } },
    { password, input: { fork: "ses_old" } }, { password, input: { title: "x".repeat(256 * 1024) } }]) {
    await assert.rejects(createWebsiteSession(options), genericError);
  }
});

test("a launch lists only its root and owned descendants without deleting older chat history", () => {
  const scope = createWebsiteSessionScope(session("ses_root"));
  const old = session("ses_old", { title: "PRIVATE_OLD_CHAT" });
  const unrelatedChild = session("ses_old_child", { parentID: "ses_old" });
  const child = session("ses_child", { parentID: "ses_root" });
  const grandchild = session("ses_grandchild", { parentID: "ses_child", model: undefined });
  const rows = [old, grandchild, unrelatedChild, child, session("ses_root")];
  const filtered = scope.filterList(page(rows, "opaque-next-page"));
  assert.deepEqual(filtered.data.map((row) => row.id), ["ses_grandchild", "ses_child", "ses_root"]);
  assert.equal(filtered.cursor.next, "opaque-next-page");
  assert.equal(rows.length, 5);
  assert.equal(old.title, "PRIVATE_OLD_CHAT");
  assert.equal(scope.has("ses_old"), false);
  assert.equal(scope.has("ses_old_child"), false);
  assert.equal(scope.has("ses_grandchild"), true);
  assert.deepEqual(scope.filterList({ data: [session("ses_root")], cursor: { next: null } }).cursor,
    { previous: null, next: null });
  assert.throws(() => scope.filterList({ data: [], cursor: { previous: null } }), genericError);
  assert.deepEqual(scope.filterActive({ data: { ses_old: { type: "running" }, ses_child: { type: "running" } } }),
    { data: { ses_child: { type: "running" } } });
});

test("created chat tracking requires the minted ID, Strata and an owned parent, including retries", () => {
  const scope = createWebsiteSessionScope(session("ses_root"));
  const request = { id: "ses_new", model: STRATA_MODEL };
  const response = { data: session("ses_new") };
  assert.equal(scope.trackCreated(request, response), response.data);
  assert.equal(scope.trackCreated(request, response), response.data);
  assert.equal(scope.has("ses_new"), true);
  assert.throws(() => scope.trackCreated({ ...request, id: "ses_unmatched" }, response), genericError);
  assert.throws(() => scope.trackCreated({ ...request, model: { providerID: "other", id: "other" } }, response), genericError);
  assert.throws(() => scope.trackCreated({ id: "ses_child", model: STRATA_MODEL, parentID: "ses_old" },
    { data: session("ses_child", { parentID: "ses_old" }) }), genericError);
  assert.equal(scope.has("ses_child"), false);
  scope.trackCreated({ id: "ses_child", model: STRATA_MODEL, parentID: "ses_root" },
    { data: session("ses_child", { parentID: "ses_root" }) });
  assert.equal(scope.has("ses_child"), true);
});

test("related pending forms, permissions, and jobs retain only already-owned chats", () => {
  const scope = createWebsiteSessionScope(session("ses_root"));
  scope.adoptChild(session("ses_child", { parentID: "ses_root" }));
  const current = { id: "form_current", sessionID: "ses_root", questions: [] };
  const child = { id: "job_child", sessionID: "ses_child", status: "running" };
  const old = { id: "request_old", sessionID: "ses_old", permission: "PRIVATE_OLD_PERMISSION" };
  const unadopted = { id: "job_unadopted", sessionID: "ses_unadopted", parentID: "ses_root" };
  const rows = [current, old, child, unadopted, {}, null, [], { sessionID: "old" }, { sessionID: 42 }];
  const location = { directory: "C:\\fixture", workspaceID: "workspace_fixture" };
  assert.deepEqual(scope.filterRelated({ location, data: rows }), { location, data: [current, child] });
  assert.deepEqual(scope.filterRelated({ data: rows }), { data: [current, child] });
  assert.deepEqual(scope.filterRelated({ data: [old] }), { data: [] });
  assert.equal(scope.filterRelated({ location, data: rows }).location, location);
  assert.equal(rows.length, 9);
  assert.equal(old.permission, "PRIVATE_OLD_PERMISSION");
  assert.equal(scope.has("ses_old"), false);
  assert.equal(scope.has("ses_unadopted"), false);
});

test("related lists fail closed on malformed wrappers and enforce the shared row bound", () => {
  const scope = createWebsiteSessionScope(session("ses_root"));
  for (const body of [null, [], {}, { data: {} }, { data: [], location: null }, { data: [], location: [] },
    { data: Array.from({ length: 1001 }, () => ({ sessionID: "ses_root" })) }]) {
    assert.throws(() => scope.filterRelated(body), genericError);
  }
  assert.equal(scope.filterRelated({ data: Array.from({ length: 1000 }, () => ({ sessionID: "ses_root" })) }).data.length, 1000);
  assert.deepEqual(scope.filterRelated({ data: [], unexpected: "PRIVATE_OLD_CONTENT" }), { data: [] });
});

test("direct chat paths deny old reads and prompts while allowing this launch and its children", () => {
  const scope = createWebsiteSessionScope(session("ses_root"));
  assert.equal(scope.adoptChild(session("ses_child", { parentID: "ses_root" })), true);
  for (const path of ["/api/session/ses_old", "/api/session/ses_old/prompt", "/api/session/ses_old/message",
    "/api/experimental/session/ses_old/export", "/api/experimental/push/session/ses_old",
    "/api/experimental/push/device/fixture/session/ses_old", "/api/session/ses%5froot", "/api/session/ses_root?other=yes",
    "/api/experimental/session/import", "/api/experimental/session/stats", "/server/Zml4dHVyZQ/session/ses_old",
    "/server/Zml4dHVyZQ/session/", "/server/Zml4dHVyZQ/session/ses_root/extra", "/server/a/b/session/ses_root"])
    assert.equal(scope.allowsPath(path), false, path);
  for (const path of ["/api/session", "/api/session/active", "/api/session/ses_root", "/api/session/ses_child/prompt",
    "/api/experimental/session/ses_root/context/raw", "/server/Zml4dHVyZQ/session/ses_root",
    "/server/Zml4dHVyZQ/session/ses_child/", "/api/config", "/api/mcp"]) assert.equal(scope.allowsPath(path), true, path);
});

test("live chat events are scoped, child adoption is verified, and global discovery updates remain", () => {
  const scope = createWebsiteSessionScope(session("ses_root"));
  const owned = { type: "session.text.delta", data: { sessionID: "ses_root", text: "current reply" } };
  const old = { type: "session.text.delta", data: { sessionID: "ses_old", text: "PRIVATE_OLD_CHAT" } };
  assert.equal(scope.filterEvent(owned), owned);
  assert.equal(scope.filterEvent(old), null);
  const dataWrapper = { data: owned };
  const sseWrapper = { id: "event-fixture", event: "message", data: JSON.stringify(owned) };
  assert.equal(scope.filterEvent(dataWrapper), dataWrapper);
  assert.equal(scope.filterEvent(sseWrapper), sseWrapper);
  assert.equal(scope.filterEvent({ data: old }), null);
  assert.equal(scope.filterEvent({ event: "message", data: JSON.stringify(old) }), null);
  assert.equal(scope.filterEvent({ event: "message", data: "invalid JSON" }), null);
  const child = { type: "session.created", data: { sessionID: "ses_child", parentID: "ses_root", model: STRATA_MODEL } };
  assert.equal(scope.filterEvent(child), child);
  assert.equal(scope.has("ses_child"), true);
  assert.equal(scope.filterEvent({ type: "session.created", data: { sessionID: "ses_unowned", parentID: "ses_old" } }), null);
  assert.equal(scope.has("ses_unowned"), false);
  const nested = { type: "form.created", data: { form: { sessionID: "ses_old" } } };
  assert.equal(scope.filterEvent(nested), null);
  const invalidChild = { type: "session.created", data: { sessionID: "ses_invalid", parentID: "ses_root",
    extra: { sessionID: "ses_old" } } };
  assert.equal(scope.filterEvent(invalidChild), null);
  assert.equal(scope.has("ses_invalid"), false);
  for (const type of ["mcp.status.changed", "mcp.resources.changed", "experimental.mcp.event", "config.updated",
    "provider.updated", "model.updated", "server.connected"]) {
    const event = { type, data: {} };
    assert.equal(scope.filterEvent(event), event);
  }
  for (const event of [{ type: "session.text.delta", data: { text: "unscoped" } },
    { type: "tui.prompt.append", data: { text: "PRIVATE_OLD_CHAT" } }, { type: "future.content", data: {} },
    { type: "session.created", data: { sessionID: "ses_new_root" } }]) assert.equal(scope.filterEvent(event), null);
});

test("scope rejects malformed input and bounds child adoption and event traversal", () => {
  assert.throws(() => createWebsiteSessionScope("old"), genericError);
  const scope = createWebsiteSessionScope(session("ses_root"));
  assert.throws(() => scope.filterList({ data: [] }), genericError);
  assert.throws(() => scope.filterActive({ data: [] }), genericError);
  assert.equal(scope.adoptChild(session("ses_bad", { parentID: "ses_root", model: { providerID: "other", id: "other" } })), false);
  assert.equal(scope.adoptChild(session("ses_bad", { parentID: "ses_root", fork: { sessionID: "ses_old" } })), false);
  assert.throws(() => scope.filterList(page(Array.from({ length: 1001 }, (_, i) => session("ses_" + i)))), genericError);
  for (let i = 0; i < 255; i++) assert.equal(scope.adoptChild(session("ses_" + i, { parentID: "ses_root" })), true);
  assert.throws(() => scope.adoptChild(session("ses_overflow", { parentID: "ses_root" })), genericError);
  const cyclic = { type: "config.updated", data: {} };
  cyclic.data.circular = cyclic;
  assert.equal(scope.filterEvent(cyclic), null);
  const deep = { type: "config.updated", data: {} };
  let current = deep.data;
  for (let i = 0; i < 30; i++) current = current.child = {};
  assert.equal(scope.filterEvent(deep), null);
});
