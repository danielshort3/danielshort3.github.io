'use strict';

const assert = require('assert');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');

const equipmentCatalog = [].concat(
  data.SHOP_ITEMS || [],
  data.RANDOM_EQUIPMENT_ITEMS || [],
  data.BOSS_EQUIPMENT_ITEMS || []
);
const equipmentById = new Map(equipmentCatalog.map((item) => [item.id, item]));
const expectedStarterWeaponByClass = {
  fighter: 'training_sword',
  mage: 'training_wand',
  archer: 'training_bow'
};
const expectedTrainingDropWeaponByClass = {
  fighter: 'adventurer_cutlass',
  mage: 'birch_wand',
  archer: 'simple_bow'
};

const cutlass = equipmentById.get('adventurer_cutlass');
const balancedFocus = equipmentById.get('balanced_focus');
assert(cutlass && cutlass.classId === 'fighter', 'Adventurer Cutlass should be a fighter weapon');
assert(balancedFocus && balancedFocus.classId === 'mage', 'Balanced Focus should be a mage weapon');
assert.strictEqual(data.DROP_ECONOMY.equipmentLevelLeeway, 8,
  'specific monster equipment should use the shared eight-level progression window');

function createEnemyFixture(enemyId, level) {
  const enemyData = data.ENEMIES.find((enemy) => enemy.id === enemyId);
  assert(enemyData, `${enemyId} should exist for early loot gating tests`);
  return {
    id: enemyData.id,
    name: enemyData.name,
    data: enemyData,
    level
  };
}

function getEquipmentRows(engine, enemy) {
  const info = engine.getMonsterGuideDropInfo(enemy);
  const table = info.tables.find((candidate) => candidate.id === 'equipment');
  return table ? table.entries : [];
}

Object.entries(expectedStarterWeaponByClass).forEach(([classId, starterWeaponId]) => {
  const engine = createProjectStarfallEngine(null, data);
  assert.strictEqual(engine.chooseClass(classId), true, `${classId} should be selectable`);
  assert.strictEqual(engine.state.equipment.weapon.id, starterWeaponId,
    `${classId} should auto-equip its own starter weapon`);

  const trainingRows = getEquipmentRows(engine, createEnemyFixture('slimelet', 6));
  const trainingWeapons = trainingRows
    .map((row) => equipmentById.get(row.itemId))
    .filter((item) => item && item.slot === 'weapon')
    .map((item) => item.id);
  assert.deepStrictEqual(trainingWeapons, [expectedTrainingDropWeaponByClass[classId]],
    `${classId} starter monsters should offer one class-compatible weapon`);

  [2, 9].forEach((level) => {
    const riftRows = getEquipmentRows(engine, createEnemyFixture('riftLantern', level));
    riftRows.forEach((row) => {
      const item = equipmentById.get(row.itemId);
      assert(item, `Rift Lantern drop ${row.itemId} should resolve to an equipment definition`);
      assert(item.level <= level + data.DROP_ECONOMY.equipmentLevelLeeway,
        `level ${level} Rift Lantern should not offer level ${item.level} ${item.name}`);
      if (item.slot === 'weapon') {
        assert.strictEqual(item.classId, classId,
          `level ${level} Rift Lantern should not offer an off-class weapon to ${classId}`);
      }
    });
  });

  if (classId !== 'fighter') {
    const equippedBefore = engine.state.equipment.weapon.uid;
    engine.state.inventory.push(Object.assign({}, cutlass, {
      uid: `test_cutlass_${classId}`,
      stats: Object.assign({}, cutlass.stats),
      baseStats: Object.assign({}, cutlass.stats)
    }));
    assert.strictEqual(engine.equipItem(`test_cutlass_${classId}`, { noEmit: true }), false,
      `${classId} should reject an explicitly granted Adventurer Cutlass`);
    assert.strictEqual(engine.state.equipment.weapon.uid, equippedBefore,
      `${classId} should keep its ranged starter weapon after rejecting the cutlass`);
  }
});

Object.keys(expectedStarterWeaponByClass).forEach((classId) => {
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass(classId);
  data.ENEMIES.filter((enemy) => enemy.dropPool && enemy.dropPool.equipment.length).forEach((enemyData) => {
    const levels = Array.from(new Set(enemyData.levelRange || [1]));
    levels.forEach((level) => {
      const rows = getEquipmentRows(engine, createEnemyFixture(enemyData.id, level));
      rows.forEach((row) => {
        const item = equipmentById.get(row.itemId);
        assert(item.level <= level + data.DROP_ECONOMY.equipmentLevelLeeway,
          `${enemyData.name} level ${level} should not offer level ${item.level} ${item.name}`);
        if (item.slot === 'weapon') {
          assert.strictEqual(item.classId, classId,
            `${enemyData.name} should not offer ${item.classId} weapon ${item.name} to ${classId}`);
        }
      });
    });
  });
});

const guideEngine = createProjectStarfallEngine(null, data);
guideEngine.chooseClass('mage');
const maxLevelRiftRows = getEquipmentRows(guideEngine, createEnemyFixture('riftLantern', 9));
assert.deepStrictEqual(maxLevelRiftRows.map((row) => row.itemId), ['wanderer_charm'],
  'the complete Rift Lantern level band should expose only its level-appropriate focus accessory');
assert(!maxLevelRiftRows.some((row) => ['balanced_focus', 'starglass_staff', 'channeler_gloves'].includes(row.itemId)),
  'Rift Lanterns should never leak level 18-28 focus gear into the opening field');

const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const { getMonsterGuidePage, getMonsterGuideMark } = require('../../js/games/project-starfall/ui/monster-guide.js');
const { createTargetFarmDefeatPlan } = require('../../js/games/project-starfall/engine/target-farm.js');

function checkResearch() {
  const engine = createProjectStarfallEngine(null, data);
  engine.chooseClass('fighter');
  const ui = Object.create(ProjectStarfallUi.prototype);
  const state = engine.state;
  const progress = engine.getMonsterGuideState();
  const research = (id, kills) => {
    const entry = progress.entriesByMonsterId[id];
    entry.kills = progress.killsByEnemyId[id] = kills;
    entry.sighted = true;
    return engine.getMonsterGuideEntry(data.ENEMIES.find(enemy => enemy.id === id), progress);
  };
  const lookup = (query, monsters) => {
    ui.monsterGuideSearchQuery = query;
    return ui.getFilteredMonsterGuideEntries(monsters).map(m => m.id);
  };
  const hidden = research('cloudcallAcolyte', 0);
  assert.deepStrictEqual(lookup('Prism Shard', [hidden]), [hidden.id]);
  assert.deepStrictEqual(lookup('Cloudcall Acolyte', [hidden]), []);
  assert.deepStrictEqual(getMonsterGuidePage(hidden, 'prism shard').rows, []);
  assert(engine.setTargetFarmTarget(hidden.id));
  assert.strictEqual(engine.getTargetFarmSnapshot().enemyName, ui.getMonsterGuideDisplayName(hidden));
  engine.recordMonsterGuideDefeat(data.ENEMIES.find(m => m.id === hidden.id));
  assert.strictEqual(engine.getTargetFarmSnapshot().enemyName, hidden.name);
  for (const [id, count] of [['brambleking', 5], ['rustRatchet', 25]]) {
    assert.strictEqual(getMonsterGuidePage(research(id, count - 1), '').rows.length, 0);
    const revealed = getMonsterGuidePage(research(id, count), '');
    assert.strictEqual(revealed.rows.length, 8);
    assert(revealed.rows.every(entry => !entry.row.oddsUnlocked));
  }
  const catalog = data.ENEMIES.map(enemy => research(enemy.id, 600));
  const bossGear = lookup('Boss gear', catalog);
  assert(bossGear.includes('emberjawGolem') && !bossGear.includes('rimewarden'));
  assert.deepStrictEqual(lookup('Rimewarden Sigil', catalog), ['rimewarden']);
  const ratchet = catalog.find(m => m.id === 'rustRatchet');
  for (const size of [1, 8, 9]) {
    const limited = { ...ratchet, dropInfo: { visibleRows: ratchet.dropInfo.visibleRows.slice(0, size) } };
    const first = getMonsterGuidePage(limited, '');
    assert.strictEqual(first.pages, Math.ceil(size / 8));
    const last = getMonsterGuidePage(limited, '', { key: first.key, page: 20 });
    assert.strictEqual(last.rows.length, (size - 1) % 8 + 1);
  }
  const targets = ['upgrade dust', 'upgrade catalyst', 'rootstep greaves'];
  for (const monster of catalog) {
    const all = monster.dropInfo.visibleRows;
    const first = getMonsterGuidePage(monster, '');
    const ids = [];
    for (let page = 0; page < first.pages; page++) {
      const view = getMonsterGuidePage(monster, '', { key: first.key, page });
      ids.push(...view.rows.map(entry => entry.row.id));
    }
    assert.deepStrictEqual(ids, all.map(row => row.id));
    for (const query of targets) {
      const match = all.find(r => r.label.toLowerCase() === query);
      if (!match) continue;
      assert(getMonsterGuidePage(monster, query).rows.some(entry => entry.match && entry.row.id === match.id));
    }
  }
  const now = Date.now() / 1000;
  const enemy = createEnemyFixture('rustRatchet', 26);
  for (const boost of [1, 2]) for (const streak of [0, 50]) {
    Object.assign(state.targetFarm, { enemyId: enemy.id, streak, lastDefeatAt: now, bonusUntil: now + 900 });
    state.player.buffs.dropCoupon20 = boost === 2 ? now + 3600 : 0;
    const odds = engine.getMonsterGuideOdds(enemy.id);
    const batch = engine.generateMonsterLootDrops(enemy, state.player);
    for (const table of batch.tableRolls) assert.strictEqual(odds.chances[table.tableId], table.chance);
    const expected = boost * (streak ? 1.22 : 1);
    assert.strictEqual(odds.chances.coins, 0.024 * expected);
    const view = getMonsterGuidePage(ratchet, 'upgrade dust', null, odds);
    assert.strictEqual(view.page, 1);
    assert(view.summary.includes('1.05 base'));
    const dust = view.rows.find(row => row.match);
    assert.strictEqual(dust.amount, '×3–4');
    if (boost === 2 && streak) assert.strictEqual(dust.odds, '0.24% → 0.5856%');
    assert.strictEqual(engine.getMonsterGuideOdds('emberjawGolem').set.adjusted, 0.1);
    assert.strictEqual(engine.getMonsterGuideOdds('rimewarden').set, null);
  }
  const farm = { enemyId: enemy.id, streak: 15, lastDefeatAt: 100, bonusUntil: 1000 };
  for (const time of [159, 160, 161, 999, 1000]) {
    const label = getMonsterGuideMark(enemy, farm, time);
    const repeat = createTargetFarmDefeatPlan(enemy, farm, { data, nowSeconds: time });
    const other = createTargetFarmDefeatPlan({ id: 'slimelet' }, farm, { data, nowSeconds: time });
    assert.strictEqual(label.active, time < 1000);
    assert.strictEqual(label.atRisk, time > 160);
    assert.strictEqual(other.state.streak, label.atRisk ? 0 : 15);
    assert.strictEqual(repeat.state.streak, 16);
  }
}

checkResearch();
console.log('Project Starfall early loot gating and Monster Guide tests passed.');
