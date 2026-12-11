"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const http = require("node:http");
const { once } = require("node:events");
const { createStrataUnload } = require("./strata-unload.cjs");

test("Strata release uses only the guarded loopback operation and verifies its result", async (t) => {
  for (const row of [
    [200, { status: "unloaded", loaded: false, guard: "website-idle-v1" }, "unloaded"],
    [200, { status: "not loaded", loaded: false, guard: "website-idle-v1" }, "already-unloaded"],
    [409, { error: { code: "model_busy" } }, "kept-busy"],
    [200, { status: "unloaded", loaded: true, guard: "website-idle-v1" }, "unavailable"],
    [200, { status: "unloaded", loaded: false }, "unavailable"],
    [200, { status: "unloaded", loaded: false, guard: "future-version" }, "unavailable"],
    [404, { error: "Not installed" }, "unavailable"],
    [401, { error: "Unauthorized" }, "unavailable"],
    [503, { error: "Private engine details" }, "unavailable"],
    [302, {}, "unavailable"],
    [200, null, "unavailable"],
  ]) {
    await t.test(JSON.stringify(row), async (t) => {
      let calls = 0;
      const server = http.createServer((req, res) => {
        calls++;
        assert.equal(req.url, "/v1/unload-if-idle");
        assert.equal(req.method, "POST");
        assert.equal(req.headers["content-type"], "application/json");
        assert.equal(req.headers.authorization, undefined);
        assert.equal(req.headers.origin, undefined);
        let body = "";
        req.on("data", (data) => { body += data; });
        req.on("end", () => {
          assert.equal(body, "{}");
          res.writeHead(row[0], { "Content-Type": "application/json" });
          res.end(JSON.stringify(row[1]));
        });
      });
      server.listen(0, "127.0.0.1");
      await once(server, "listening");
      t.after(() => new Promise((resolve) => server.close(resolve)));
      assert.equal(await createStrataUnload({ port: server.address().port })(), row[2]);
      assert.equal(calls, 1, "no retries or fallback to the unsafe stock route");
    });
  }
});

test("release timeouts, invalid JSON, oversized or interrupted replies are uncertain", async (t) => {
  for (const mode of ["hang", "json", "large", "interrupt"]) {
    await t.test(mode, async (t) => {
      const server = http.createServer((req, res) => {
        if (mode === "hang") return;
        if (mode === "json") return res.end("not json");
        if (mode === "large") return res.end(" ".repeat(32769));
        res.writeHead(200, { "Content-Length": "200" });
        res.write('{"status":');
        setImmediate(() => res.destroy());
      });
      server.listen(0, "127.0.0.1");
      await once(server, "listening");
      t.after(() => new Promise((resolve) => server.close(resolve)));
      assert.equal(await createStrataUnload({ port: server.address().port, timeoutMs: 80 })(), "unavailable");
    });
  }
});
