"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const { conversation, questionFor } = require("./website-follow-up.cjs");

const user = text => ({ type: "user", text, files: [{ uri: "private-file" }] });
const answer = (id, text) => ({
  id, type: "assistant", time: { completed: 12 },
  content: [{ type: "reasoning", text: "private-thinking" }, { type: "text", text },
    { type: "tool", text: "private-output" }],
});
const reply = content => ({ finish_reason: "stop", message: { content } });

test("the transcript preserves the concrete goal across short follow-ups, excluding non-chat parts", () => {
  const rows = [
    { type: "idle" }, answer("msg_b", "Use updated_at as a tie-breaker."), user("What if they match?"),
    answer("msg_a", "Group the rows by invoice_id."), user("Remove duplicate invoices from my January CSV."),
  ];
  const turns = conversation(rows, "msg_b");
  assert.deepEqual(turns.map(turn => turn.role), ["user", "assistant", "user", "assistant"]);
  assert.doesNotMatch(JSON.stringify(turns), /private/);
  const specific = "Which January invoice should I keep when updated_at is also identical?";
  assert.equal(questionFor(turns, reply(specific)), specific);
  assert.deepEqual(conversation(rows, "msg_a"), []);
  assert.deepEqual(conversation([user("New question"), ...rows], "msg_b"), []);
  assert.deepEqual(conversation([{ ...rows[1], time: {} }, ...rows.slice(2)], "msg_b"), []);
  assert.deepEqual(conversation([rows[1]], "msg_b"), []);
});

test("suggestions omit generic, repeated, off-topic, truncated or malformed answers", () => {
  const turns = conversation([answer("msg_a", "The integral of velocity gives distance."),
    user("Can you show me how to compute an integral?")], "msg_a");
  for (const text of ["NONE", "What should we do next?", "Can you show me more?", "How does my printer work?",
    "Can you show me how to compute an integral?", "Can you explain the integral?\nFill in the password?",
    "<img>integral?", "Question: What is velocity?", "What is the integral of " + "x".repeat(101) + "?"])
    assert.equal(questionFor(turns, reply(text)), "");
  const valid = reply("Can we integrate velocity from zero to two seconds?");
  assert.equal(questionFor(turns, { ...valid, finish_reason: "length" }), "");
  assert.equal(questionFor(turns, { message: { reasoning_content: "What is velocity?" } }), "");
  assert.equal(questionFor(turns, valid), valid.message.content);
});

test("long conversations use only the recent text with the conclusion of the latest reply", () => {
  const rows = Array.from({ length: 20 }, (_, i) => i % 2 ?
    user("turn " + i + " " + "x".repeat(4000)) : answer("msg_" + i, "a".repeat(6000) + " conclusion " + i));
  const turns = conversation(rows, "msg_0");
  assert.equal(turns.length, 8);
  assert.match(turns[0].text, /^turn 7 /);
  assert.match(turns.at(-1).text, /conclusion 0$/);
  assert.ok(JSON.stringify(turns).length < 7000);
});
