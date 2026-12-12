"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const { once } = require("node:events");
const http = require("node:http");
const { createStrataStatus } = require("./strata-status.cjs");

async function fixture(t) {
  const state = { body: { service: "strata", loaded: false }, requests: 0 };
  const server = http.createServer((req, res) => {
    assert.equal(req.method, "GET");
    assert.equal(req.url, "/v1/status");
    state.requests++;
    res.end(JSON.stringify(state.body));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise((resolve) => server.close(resolve)));
  state.read = createStrataStatus({ statusPort: server.address().port, logPath: null });
  return state;
}

const unknown = {
  ramUsedMiB: null, ramTotalMiB: null, vramUsedMiB: null, vramTotalMiB: null, tokensPerSecond: null,
};

test("optional host readings share the status request and expose only aggregate numbers", async (t) => {
  const s = await fixture(t);
  s.body.machine = {
    ram: { used_gib: 32.2, total_gib: 125.6 },
    gpu: { name: "private", used_mib: 2341, total_mib: 32607, temp_c: 36 },
    private: "private",
  };
  s.body.last_timings = { predicted_per_second: 55.3, prompt_n: 1234, prompt: "private" };
  s.body.model = "private";
  const [ordinary, detailed, notOptedIn] = await Promise.all([
    s.read(), s.read({ hardware: true }), s.read({ hardware: "yes" }),
  ]);
  assert.equal(s.requests, 1);
  assert.equal(ordinary.state, "unloaded");
  assert.equal(Object.hasOwn(ordinary, "hardware"), false);
  assert.deepEqual(notOptedIn, ordinary);
  assert.deepEqual(detailed, { ...ordinary, hardware: {
    ramUsedMiB: 32973, ramTotalMiB: 128614, vramUsedMiB: 2341, vramTotalMiB: 32607, tokensPerSecond: 55.3,
  } });
  assert.doesNotMatch(JSON.stringify(detailed), /private|prompt|temp_c/);
});

test("unavailable and malformed readings never produce misleading zeroes or stale details", async (t) => {
  const s = await fixture(t);
  const read = () => s.read({ hardware: true });
  assert.deepEqual((await read()).hardware, unknown);
  s.body.loaded = true;
  s.body.machine = {
    ram: { used_gib: 0, total_gib: 32 },
    gpu: { used_mib: 12345, total_mib: 1024 },
  };
  s.body.last_timings = { predicted_per_second: 0 };
  const partial = await read();
  assert.equal(partial.state, "ready");
  assert.deepEqual(partial.hardware, { ...unknown, ramUsedMiB: 0, ramTotalMiB: 32768, vramTotalMiB: 1024 });
  s.body.machine = {
    ram: { used_gib: -1, total_gib: Number.MAX_VALUE },
    gpu: { used_mib: 0, total_mib: "private" },
  };
  s.body.last_timings = { predicted_per_second: "private" };
  assert.deepEqual((await read()).hardware, unknown);
  s.body = { service: "other", loaded: true, last_timings: { predicted_per_second: 123 } };
  const unavailable = await read();
  assert.equal(unavailable.state, "unavailable");
  assert.deepEqual(unavailable.hardware, unknown);
});
