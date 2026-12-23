"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.join(__dirname, "../..");
const ctx = vm.createContext({
  window: { createModalAccessibility() {} },
  document: {
    getElementById() {}, querySelector() {}, querySelectorAll() { return []; }, createComment() {}
  },
  localStorage: { getItem() { return ctx.save; } },
  console
});

for (const file of ["big", "constants", "symbols", "content", "app"]) {
  const source = fs.readFileSync(path.join(root, "js/games/probability-engine", file + ".js"), "utf8");
  vm.runInContext(source.replace("\ninitialize();", `
    window.game = {
      loadGame, createInitialState, buildSavePayload, getUpgradeCost, getMachineCost,
      getPackCost, canPurchase, needsRecovery, proposedDeck, createDeckTest, runDeckBatch,
      evaluateGrid, machineCanSpin, buyMachine, buyUpgrade, openSymbolPack
    };
  `), ctx);
}

const game = ctx.window.game;
const { Big, SYMBOLS, DECK_TEST_SAMPLES } = ctx.window.ProbabilityEngine;
assert.equal(DECK_TEST_SAMPLES, 10000);
for (const id of Object.keys(SYMBOLS)) {
  const bytes = fs.readFileSync(path.join(root, "img/games/probability-engine/symbols", id + ".webp"));
  assert.equal(bytes.toString("ascii", 8, 12), "WEBP");
}
const state = game.createInitialState();
assert.equal(game.canPurchase(state, game.getUpgradeCost("autoRate", state)), false);
game.buyUpgrade(state, "autoRate");
assert.equal(state.wallet.toNumber(), 120);
assert.equal(state.upgrades.autoRate, 0);
assert.equal(game.machineCanSpin(state, 0), true);
state.wallet = Big.from(125);
assert.equal(game.canPurchase(state, game.getUpgradeCost("autoRate", state)), true);
state.wallet = game.getMachineCost(1);
game.buyMachine(state, 1);
assert.equal(state.machines[1].owned, false);
state.wallet = game.getPackCost(state);
game.openSymbolPack(state);
assert.equal(state.packPurchases, 0);
state.wallet = Big.zero();
ctx.save = JSON.stringify(game.buildSavePayload(state));
const stranded = game.loadGame();
assert.equal(game.needsRecovery(stranded), true);
stranded.machines[0].spinning = true;
assert.equal(game.needsRecovery(stranded), false);
stranded.machines[0].spinning = false;
stranded.offline.pendingGain = Big.from(9);
assert.equal(game.needsRecovery(stranded), false);

const fresh = game.createInitialState();
const machine = fresh.machines[0];
assert.equal(game.proposedDeck(fresh, "sheep", ""), null);
assert.equal(game.proposedDeck(fresh, "", "diamond"), null);
assert.equal(game.proposedDeck(fresh, "coin", "sheep").length, 10);
const links = [];
const result = game.evaluateGrid(fresh, machine, ["wolf", "sheep", "coin", "coal", "gear",
  "coin", "farmer", "sprout", "coin"], false, () => 0, links);
assert.equal(result.synergies.total, 3);
assert.deepEqual(links.map((pair) => [...pair]), [[0, 1], [6, 7], [3, 4]]);
const candidate = game.proposedDeck(fresh, "", "sheep");
const snapshot = () => JSON.stringify({ ...game.buildSavePayload(fresh), timestamp: null });
const before = snapshot();
vm.runInContext("Math.random = () => { throw Error('Test Deck consumed live randomness'); };", ctx);
function simulate(deck) {
  const test = game.createDeckTest(fresh, deck);
  while (test.count < DECK_TEST_SAMPLES) game.runDeckBatch(test);
  assert.equal(test.count, 10000);
  return test;
}
const first = simulate(candidate);
const second = simulate(candidate);
assert.equal(snapshot(), before);
assert.deepEqual(first.current, second.current);
assert.deepEqual(first.proposed, second.proposed);
assert(first.proposed.hits > 0 && first.proposed.hits < 10000);
assert(first.proposed.frequencies.get("Wolf devoured Sheep") > first.current.frequencies.get("Wolf devoured Sheep"));
assert(first.proposed.net > first.current.net);
assert(first.proposed.squares > first.proposed.net ** 2 / first.count);

fresh.skillTree.grid4 = true;
fresh.skillTree.symbolLocking = true;
machine.grid = Array(16).fill("gear");
machine.lockedCols = [true, false, false, false];
machine.jackpotReady = true;
const paired = game.createDeckTest(fresh, machine.deck);
machine.grid.fill("coal");
assert.equal(paired.current.grid[0], "gear");
assert.equal(paired.current.lockedCols[0], true);
assert.equal(paired.cost, 8.5);
game.runDeckBatch(paired);
assert.deepEqual(paired.current, paired.proposed);
assert.equal(paired.batchMeans[0], 0);
console.log("Probability Engine reserves, recovery, symbol links and paired deck tests passed.");
