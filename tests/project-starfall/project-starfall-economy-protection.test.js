'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const { getCanvasMenuGroups } = require('../../js/games/project-starfall/ui/hud.js');
const { createCharacterRecord } = require('../../js/games/project-starfall/ui/character-record.js');
const { createUpgradeUiHelpers } = require('../../js/games/project-starfall/ui/upgrades.js');
const { getMonsterCoinReward } = require('../../js/games/project-starfall/engine/combat-formulas.js');

function game(classId = 'fighter') {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass(classId));
  return engine;
}

function reload(engine) {
  const next = game();
  assert(next.restore(JSON.parse(JSON.stringify(engine.serialize()))));
  return next;
}

function withRoll(value, fn) {
  const random = Math.random;
  try {
    Math.random = () => value;
    return fn();
  } finally {
    Math.random = random;
  }
}

function testDeveloperAccess() {
  const engine = game();
  assert(!engine.canUseAdminTools());
  assert(!engine.restoreAdminConsoleItem());
  assert(!engine.setAdminRate('dropRate', 100));
  assert(!engine.executeAdminCommand('set player currency 123456').ok);
  assert(!engine.adminGrantItem({ kind: 'equipment', id: 'iron_sword', count: 1 }));
  const record = createCharacterRecord('slot_1', engine.serialize(), { getConsumableItem: () => true });
  assert(!record.payload.state.consumables.admin_worldwright_console);
  const dev = createProjectStarfallEngine(null, data, { developerTools: true });
  assert(dev.chooseClass('mage') && dev.state.playtest.assisted);
  assert(dev.canUseAdminTools());
  assert(dev.executeAdminCommand('set player currency 123456').ok);
  assert(dev.setAdminRate('xpRate', 100) && dev.setAdminRate('dropRate', 200));
  const payload = dev.serialize();
  payload.state.developerTools = true;
  assert(engine.restore(payload));
  assert(!engine.canUseAdminTools() && !engine.state.consumables.admin_worldwright_console);
  assert.equal(engine.getAdminRate('xpRate'), 1);
  assert.equal(engine.getAdminRate('dropRate'), 1);
  assert.equal(engine.state.player.currency, 123456);
  assert.equal(engine.state.equipment.weapon.uid, payload.state.equipment.weapon.uid);
  assert.notEqual(dev.saveKey, engine.saveKey);
  const rosterKey = (instance) => ProjectStarfallUi.prototype.getRosterStorageKey.call({ engine: instance });
  assert.equal(rosterKey(engine), data.CHARACTER_ROSTER_KEY);
  assert.notEqual(rosterKey(dev), rosterKey(engine));
  const showAdmin = (developerTools) => getCanvasMenuGroups({}, { page: 'more', developerTools })
    .some((group) => group.items.some((item) => item.panel === 'admin'));
  assert(!showAdmin(false) && showAdmin(true));
  const boot = fs.readFileSync(require.resolve('../../js/games/project-starfall/project-starfall-main.js'), 'utf8');
  for (const [href, allowed] of [
    ['http://localhost:8080/?dev=1', true], ['http://127.0.0.1/?dev=1', true],
    ['http://localhost/', false], ['https://example.com/?dev=1', false],
    ['https://localhost.example.com/?dev=1', false]
  ]) {
    const context = {
      URL, location: { href }, document: { querySelector: () => ({}), getElementById: () => ({}) },
      createProjectStarfallUi: () => {},
      createProjectStarfallEngine(canvas, source, options) {
        assert.equal(options.developerTools, allowed, href);
        throw new Error('launch verified');
      }
    };
    assert.throws(() => vm.runInNewContext(boot, context), /launch verified/);
  }
}

function testVendors() {
  const engine = game();
  const player = engine.state.player;
  player.level = 120;
  player.currency = 1000000;
  for (const item of data.SHOP_ITEMS) {
    const value = engine.getItemSellValue({ ...item, upgrade: 20, baseCost: 1000000 });
    assert(value >= 0 && value <= item.cost, item.id + ' should never exceed its list price');
  }
  for (const shop of data.SHOP_VENDOR_CATALOGS) {
    player.activeShopVendorId = shop.id;
    engine.state.mapId = shop.townId;
    engine.state.session.selectedPanel = 'shop';
    for (const entry of shop.entries.filter((item) => item.kind === 'equipment')) {
      const gear = data.SHOP_ITEMS.find((item) => item.id === entry.itemId);
      const advanced = data.ADVANCED_CLASSES[gear.classId];
      player.classId = data.BASE_CLASSES[gear.classId] ? gear.classId : advanced && advanced.baseClassId || 'fighter';
      player.advancedClassId = advanced ? gear.classId : '';
      const start = player.currency;
      assert(engine.buyShopVendorEntry(gear.id), gear.id);
      const purchased = engine.state.inventory.at(-1);
      assert.equal(purchased.id, gear.id);
      assert.equal(start - player.currency, gear.cost);
      const sale = engine.sellShopInventoryItem(purchased.uid);
      assert.equal(sale.count, 1);
      assert.equal(sale.coins, Math.round(gear.cost * 0.25));
      assert(player.currency <= start, shop.name + ' should never pay players to buy and resell ' + gear.id);
    }
  }
  assert.equal(getMonsterCoinReward(6, false), 8);
  assert.equal(getMonsterCoinReward(32, false), 21);
  assert.equal(getMonsterCoinReward(100, true), 70);
}

function testUpgrades() {
  const ui = createUpgradeUiHelpers({ data });
  const aides = ['upgradeCatalyst', 'wardingScroll', 'refinementCore'];
  let engine = game();
  let gear = engine.state.equipment.weapon;
  engine.state.materials.upgradeDust = 500;
  for (const id of aides) engine.state.materials[id] = 5;
  for (let level = 0; level < data.MAX_GEAR_UPGRADE; level += 1) {
    const item = { ...gear, upgrade: level };
    const standard = ui.getUpgradePreview(item, []);
    assert.equal(standard.outcomes.reduce((sum, outcome) => sum + outcome.chance, 0), 100);
    assert(!standard.outcomes.some((outcome) => outcome.id === 'destroy'));
    assert.equal(standard.failLevel, level);
    assert.equal(standard.guaranteed, level < 5);
    const risky = ui.getUpgradePreview(item, [], { highRisk: true });
    assert.equal(risky.highRisk, level >= 11);
    if (risky.highRisk) {
      assert.equal(risky.outcomes[0].chance, standard.outcomes[0].chance + 15);
      assert.equal(risky.successLevels, Math.min(2, data.MAX_GEAR_UPGRADE - level));
      assert(risky.failLevel >= risky.floor);
    }
  }
  for (let rank = 0; rank < 5; rank += 1) {
    assert(engine.upgradeItem(gear.uid, { aideIds: aides.slice(0, 2), skipCooldown: true }));
    assert.equal(gear.upgrade, rank + 1);
  }
  assert.equal(engine.state.materials.upgradeCatalyst, 5);
  assert.equal(engine.state.materials.wardingScroll, 5);
  gear.upgrade = 16;
  for (let misses = 1; misses <= 5; misses += 1) {
    assert(engine.upgradeItem(gear.uid, { skipCooldown: true }));
    assert.equal(gear.upgradeFailures, misses);
    assert.equal(gear.upgrade, 16);
    assert(engine.findItem(gear.uid));
  }
  engine = reload(engine);
  gear = engine.state.equipment.weapon;
  const plan = ui.getUpgradePreview(gear, []);
  assert.equal(plan.outcomes[0].chance, 100);
  assert.equal(plan.failures, 5);
  assert(engine.upgradeItem(gear.uid, { skipCooldown: true }));
  assert.equal(gear.upgrade, 17);
  assert.equal(ui.getUpgradePreview(gear, []).failures, 0);
  gear.upgrade = 15;
  const dust = engine.state.materials.upgradeDust;
  assert(engine.upgradeItem(gear.uid, { highRisk: true, aideIds: ['wardingScroll'], skipCooldown: true }));
  assert.equal(gear.upgrade, 15, 'protected failure cannot break the checkpoint');
  assert.equal(engine.state.materials.upgradeDust, dust - 3);
  assert.equal(engine.state.materials.wardingScroll, 4);
  withRoll(0, () => assert(engine.upgradeItem(gear.uid, { highRisk: true, aideIds: ['refinementCore'], skipCooldown: true })));
  assert.equal(gear.upgrade, 18);
  assert(engine.upgradeItem(gear.uid, { highRisk: true, skipCooldown: true }));
  assert.equal(engine.findItem(gear.uid), null);
}

function testBossTargets() {
  for (const [index, source] of data.BOSS_EQUIPMENT_SOURCES.entries()) {
    const id = source.bossId;
    let engine = game(['fighter', 'archer', 'mage'][index % 3]);
    const clear = () => engine.generateMonsterLootDrops({ id }, engine.state.player).items;
    const target = () => engine.getBossGearTarget(id);
    const limit = source.rarity === 'Epic' ? 12 : 20;
    const piece = target().choices.at(-1);
    assert.equal(target().limit, limit);
    assert(!engine.setBossGearTarget(id, 'missing'));
    assert(engine.setBossGearTarget(id, piece.id));
    assert.equal(engine.state.targetFarm.enemyId, id);
    clear();
    assert.equal(target().clears, 0, 'underlevel clears do not advance the target');
    engine.state.player.level = source.level;
    assert(target().choices.every((item) => engine.canUseItem(item)));
    const first = withRoll(0, clear);
    assert(first.some((item) => item.setId === source.setId && item.id !== piece.id));
    assert.equal(target().clears, 1, 'unrelated set drops preserve target progress');
    for (let n = 1; n < limit - 1; n += 1) assert(!clear().some((item) => item.id === piece.id));
    assert.equal(target().clears, limit - 1);
    engine = reload(engine);
    assert(target().guaranteed && target().piece.id === piece.id);
    assert.equal(engine.getBossDropPreview({ bossId: id }).dropChance, 1);
    const item = clear().find((candidate) => candidate.id === piece.id);
    assert(item && engine.canUseItem(item));
    assert(!engine.shouldAutoSellLootItem({}, item));
    assert.equal(target().clears, 0);
    engine.state.inventory.push(item);
    assert(!target().choices.some((choice) => choice.id === piece.id));
    assert(!engine.setBossGearTarget(id, piece.id));
  }
  const legacy = game();
  legacy.state.player.level = 120;
  delete legacy.state.bossGearTargets;
  legacy.state.bossSetMissesByBossId.brambleking = 30;
  const oldSave = reload(legacy);
  assert(oldSave.getBossGearTarget('brambleking').guaranteed, 'legacy pity carries into the first guarantee');
}

testDeveloperAccess();
testVendors();
withRoll(0.99999, testUpgrades);
withRoll(0.99999, testBossTargets);
console.log('Starfall vendor resale, upgrade safeguards, and boss target guarantees passed.');
