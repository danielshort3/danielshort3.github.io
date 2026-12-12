"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { runInNewContext } = require("node:vm");

function setup(reduced = false) {
  const window = {};
  const frames = new Map();
  let now = 0;
  let next = 0;
  runInNewContext(fs.readFileSync(path.join(__dirname, "mobile/stream.js"), "utf8"), {
    window, matchMedia: () => ({ matches: reduced }), performance: { now: () => now },
    requestAnimationFrame(callback) { frames.set(++next, callback); return next; },
    cancelAnimationFrame(id) { frames.delete(id); },
  });
  const updates = [];
  const stream = window.createReplyStream({ paint: (id, text) => updates.push({ id, text }) });
  function emit(type, values = {}, messages = []) {
    return stream.event("session.text." + type, {
      assistantMessageID: "msg_answer", ordinal: 1, ...values,
    }, messages);
  }
  function advance() {
    now += 16;
    for (const [id, callback] of [...frames]) {
      frames.delete(id);
      callback(now);
    }
  }
  return { stream, updates, emit, advance, frames };
}

test("bursts paint progressively without splitting surrogate pairs or losing the corrected final answer", () => {
  const { emit, advance, frames, updates } = setup();
  emit("started");
  emit("delta", { delta: "ab😀cd" });
  emit("delta", { delta: "efgh" });
  assert.equal(frames.size, 1);
  advance();
  assert.equal(updates[0].text, "ab😀");
  emit("ended", { text: "ab😀cdefg!" });
  for (let i = 0; i < 20 && frames.size; i++) advance();
  assert.equal(updates.at(-1).text, "ab😀cdefg!");
  assert.equal(frames.size, 0);
  assert.equal(emit("delta", { delta: "late" }), false);
});

test("a switch cancels pending frames and a missing start falls back to the saved transcript", () => {
  const { emit, stream, advance, updates } = setup();
  emit("started");
  emit("delta", { delta: "old answer" });
  stream.reset();
  advance();
  assert.deepEqual(updates, []);
  assert.equal(emit("delta", { delta: "unknown prefix" }), false);
  assert.equal(stream.current(), null);
  assert.equal(emit("started", {}, [{ type: "assistant", id: "msg_answer", time: { completed: 12 } }]), false);
  assert.equal(emit("started", { ordinal: -1 }), false);
});

test("reduced motion displays full updates with visible parts in order", () => {
  const { emit, advance, updates } = setup(true);
  emit("started", { ordinal: 2 }, [{ id: "msg_answer", type: "assistant", content: [
    { type: "text", text: "First" }, { type: "reasoning", text: "private" },
  ] }]);
  assert.equal(emit("delta", { ordinal: 1, delta: "wrong part" }), false);
  assert.equal(emit("delta", { ordinal: 2, assistantMessageID: "msg_other", delta: "wrong message" }), false);
  emit("delta", { ordinal: 2, delta: "Second" });
  advance();
  assert.equal(updates[0].text, "First\n\nSecond");
  emit("ended", { ordinal: 2, text: "Second" });
  emit("started", { ordinal: 3 });
  emit("delta", { ordinal: 3, delta: "Third" });
  advance();
  assert.equal(updates[1].text, "First\n\nSecond\n\nThird");
});
