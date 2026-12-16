'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const widgets = require('../../js/games/project-starfall/ui/resource-widgets.js');

const now = 1800000000;
const originalNow = Date.now;

function createClass(classId) {
  const engine = createProjectStarfallEngine(null, data);
  const advanced = data.ADVANCED_CLASSES[classId];
  engine.chooseClass(advanced?.baseClass || classId);
  const player = engine.state.player;
  player.advancedClassId = advanced ? classId : '';
  player.resource = 40;
  player.level = 50;
  player.shield = 37;
  Object.assign(player.classMechanics, {
    fighterComboUid: 'one', fighterComboStacks: 3, fighterComboExpiresAt: now + 2,
    guardianImpact: 119, duelistTempo: 5, duelistTempoExpiresAt: now + 2.3, duelistTargetUid: 'one'
  });
  for (const skill of data.SKILLS) {
    if ([player.classId, player.advancedClassId].includes(skill.owner)) engine.state.skills[skill.id] = 1;
  }
  player.activeSkillObjects = [
    { type: 'trap', armedAt: now - 1, expiresAt: now + 7, charges: 2 },
    { type: 'trap', armedAt: now + 1, expiresAt: now + 6, charges: 3 },
    { type: 'trap', armedAt: now - 2, expiresAt: now + 4, charges: 0 },
    { type: 'trap', armedAt: now - 2, expiresAt: now, charges: 1 }
  ];
  const foe = { hp: 65, maxHp: 100, x: 100, y: 600, w: 46, h: 36 };
  engine.enemies = [
    { ...foe, uid: 'one', marked: 3, runeLinked: 1, packMarked: 2 },
    { ...foe, uid: 'two', weakPoint: 2, burning: 1 },
    { ...foe, uid: 'three', marked: 1, burning: 2 },
    { ...foe, uid: 'four', runeLinked: 1 },
    { ...foe, uid: 'dead', hp: 0, marked: 1, weakPoint: 1, burning: 1, runeLinked: 1, packMarked: 1 }
  ];
  return engine;
}

function checkRenderers(snapshot, widget) {
  const html = ProjectStarfallUi.prototype.renderResourceWidget.call({}, snapshot);
  assert(html.includes(widget.label) && html.includes(widget.detail));
  assert(html.includes(`width:${widget.ratio * 100}%`));
  for (const w of [154, 194, 195, 214]) {
    const meta = widgets.getCanvasResourceWidgetMetadata(widget, 4, 10, w, 18);
    const text = [];
    const context = {
      save() {}, restore() {},
      fillRect(x, y, width, height) {
        assert(x >= 4 && y >= 10 && x + width <= 4 + w && y + height <= 28);
      },
      fillText(value, x, y, width) {
        const left = x - (this.textAlign === 'right' ? width : this.textAlign === 'center' ? width / 2 : 0);
        assert(width > 0 && left >= 4 && left + width <= 4 + w);
        assert(!text.length || text[text.length - 1].right <= left, 'HUD text stays in separate columns');
        assert(y > 10 && y < meta.track.y);
        text.push({ value, right: left + width });
      }
    };
    ProjectStarfallUi.prototype.drawCanvasResourceWidget.call({ snapshot, drawRoundRect() {} }, context, 4, 10, w, 18);
    assert.deepEqual(text.map(item => item.value), [meta.labelText.value, meta.statusText.value, meta.valueText.value]);
    assert.equal(meta.progress.w, meta.track.w * widget.ratio);
    assert.equal(!!meta.threshold, widget.threshold > 0 && widget.threshold < widget.max);
  }
}

try {
  Date.now = () => now * 1000;
  assert.equal(widgets.getResourceWidgetData({}), null);
  const expected = {
    fighter: 'Combo ×3', mage: '2 marked', archer: '2 marked', guardian: 'Shield 37',
    duelist: '×5 · 3s', fireMage: '2 burning', runeMage: '3 primed', stormMage: 'Arc +1',
    sniper: '1 weak point', trapper: '1/2 armed', beastArcher: '2 marked'
  };
  for (const [id, definition] of Object.entries({ ...data.BASE_CLASSES, ...data.ADVANCED_CLASSES })) {
    const engine = createClass(id);
    const snapshot = engine.getHudSnapshot();
    const widget = widgets.getResourceWidgetData(snapshot);
    const player = snapshot.state.player;
    assert.equal(snapshot.enemies.length, 0);
    assert.equal(snapshot.markedEnemyCount, 3);
    assert.equal(widget.label, definition.resourceName);
    assert.equal(widget.value, 40, id + ' reads the actual resource, independent of any status count');
    if (id !== 'berserker') assert.equal(widget.status, expected[id], id);
    assert(widgets.getSkillPathHints(id)[0].summary.length <= 86);
    checkRenderers(snapshot, widget);
    const later = widgets.getResourceWidgetData(snapshot, { nowSeconds: now + 4 });
    if (id === 'fighter' || id === 'duelist') assert.equal(later.active, false);
    if (id === 'trapper') {
      assert.equal(later.status, '2 armed');
      assert.equal(widgets.getResourceWidgetData(snapshot, { nowSeconds: now + 7 }).status, '0 armed');
      player.activeSkillObjects = Array.from({ length: 7 }, () => player.activeSkillObjects[0]);
      assert.equal(widgets.getResourceWidgetData(snapshot).status, '7 armed', 'no fictional four-trap limit');
    }
    if (id === 'guardian') {
      player.shield = 0;
      assert.equal(widgets.getResourceWidgetData(snapshot).status, 'Shield 0');
      assert.equal(widget.threshold, 45);
    }
    if (id === 'berserker') {
      player.hp = snapshot.stats.maxHp * 0.30;
      const low = widgets.getResourceWidgetData(snapshot);
      assert(low.danger && low.status === '30% HP');
    }
    if (id === 'beastArcher') {
      engine.enemies.forEach(enemy => { enemy.marked = 0; });
      assert.equal(widgets.getResourceWidgetData(engine.getHudSnapshot()).status, 'Pack ×1');
    }
    if (id === 'stormMage') {
      player.resource = 39.99;
      const below = widgets.getResourceWidgetData(snapshot);
      assert(!below.funded && !below.active);
      assert(widgets.getCanvasResourceWidgetMetadata(below, 0, 0, 154, 18).valueText.value.startsWith('39/'));
      player.resource = 40;
      delete snapshot.state.skills.mage_energy_release;
      assert.equal(widgets.getResourceWidgetData(snapshot).active, false, 'an unlearned release never promises an extra arc');
    }
    if (id === 'sniper') {
      const overlay = engine.getOverlaySnapshot({});
      assert.deepEqual(overlay.resourceTargets, snapshot.resourceTargets);
      engine.enemies[1].hp = 35;
      delete overlay.resourceTargets;
      engine.refreshOverlaySnapshotDynamicFields(overlay, {});
      assert.equal(widgets.getResourceWidgetData(overlay).status, 'Weak ≤35%');
      engine.enemies[1].hp = 0;
      assert.equal(widgets.getResourceWidgetData(engine.getHudSnapshot()).status, '0 weak points', 'ordinary marks are not weak points');
    }
  }
} finally {
  Date.now = originalNow;
}

console.log('Starfall resource cues, target summaries and HUD bounds passed for all 12 classes.');
