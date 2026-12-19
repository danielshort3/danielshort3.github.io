'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const monsterGuide = require('../../js/games/project-starfall/engine/monster-guide.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const engine = createProjectStarfallEngine(null, data);

// Check the guide against the actual encounter groups, independently of the
// catalog's enemy lists. Rotation weights should never duplicate a habitat.
const maps = data.MAPS.filter(map => !map.safeZone && !map.adminOnly);
const fieldEnemies = data.ENEMIES.filter(enemy => !enemy.guide.excludedFromCollection);
for (const { id, guide } of fieldEnemies) {
  const homes = maps.filter(map => map.spawnGroups.some(group =>
    group.enemyWeights.some(entry => entry.enemyId === id && entry.weight > 0)));
  assert(homes.length, id + ' must be obtainable for monster collection');
  assert.deepEqual(guide.biomeTags, homes.map(map => map.name), id + ' should list each playable habitat once');
  assert.deepEqual(engine.getMonsterGuideMaps(id).map(map => map.name), guide.biomeTags);
  assert(guide.lore.includes(homes[0].name), id + ' lore should point to its first habitat');
  assert(guide.regionTags.length, id + ' is missing a region');
  assert(!guide.weaknesses.some(tag => guide.resistances.includes(tag)), id + ' has contradictory combat advice');
}

const getMaps = monsterGuide.getMonsterGuideMaps;
try {
  monsterGuide.getMonsterGuideMaps = null;
  assert.deepEqual(engine.getMonsterGuideMaps('banditCutter').map(map => map.id), ['banditRidgeCamp'],
    'The fallback guide should omit the animation lab too');
} finally {
  monsterGuide.getMonsterGuideMaps = getMaps;
}

const guideFor = id => data.ENEMIES.find(enemy => enemy.id === id).guide;
for (const [id, identity] of [['glassback', 'meadow boar'], ['riftLantern', 'lantern moth'], ['faultSkitter', 'ladybird']]) {
  const guide = guideFor(id);
  assert.deepEqual(guide.regionTags, ['Greenroot']);
  assert.deepEqual(guide.biomeTags, ['Starfall Verge']);
  assert(guide.lore.includes(identity));
}

assert.deepEqual(guideFor('slimelet').biomeTags, ['Thornpath Thicket']);
assert.deepEqual(guideFor('banditCutter').biomeTags, ['Bandit Ridge Camp']);
assert.deepEqual(guideFor('glowcapHealer').regionTags, ['Greenroot', 'Rustcoil']);
assert.deepEqual(guideFor('lavaTick').regionTags, ['Cinder', 'Ashglass Pass']);
assert.deepEqual(guideFor('orebackBeetle').regionTags, ['Rustcoil']);
assert.deepEqual(guideFor('shardling').regionTags, ['Frostfen']);
assert.deepEqual(guideFor('cloudcallAcolyte').regionTags, ['Stormbreak']);
assert.deepEqual(guideFor('astralArchivist').regionTags, ['Astral']);
assert.deepEqual(guideFor('eclipseSovereign').regionTags, ['Eclipse']);
assert.deepEqual(guideFor('riftAberration').regionTags, ['Endless Rift']);
assert(!guideFor('frostlingScout').resistances.includes('Fire'), 'Dashes do not imply ash affinity');
assert(!guideFor('quarryColossus').behaviorTags.includes('Flying'), 'Falling rocks do not imply flight');
assert(!guideFor('galeHarrier').weaknesses.includes('Lightning'), 'Advice to resist lightning is defensive');
assert(guideFor('ashCrawler').weaknesses.includes('Cold'));
assert(guideFor('icebloomOracle').weaknesses.includes('Fire'));
console.log('Starfall monster guide habitats verified for ' + fieldEnemies.length + ' enemies across ' + maps.length + ' maps.');
