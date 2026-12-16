'use strict';

const assert = require('node:assert/strict');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { getSkillBar, updateSkillBar } = require('../../js/games/project-starfall/ui/skill-state.js');
const { normalizeKeybinds } = require('../../js/games/project-starfall/ui/keybindings.js');

const active = data.SKILLS.filter((skill) => skill.category !== 'passive');
const action = (skill) => ({ id: 'skill:' + skill.id, label: skill.name, skillId: skill.id });
const getSkill = (entry) => active.find((skill) => skill.id === entry?.skillId);
const heroes = [...Object.keys(data.BASE_CLASSES), ...Object.keys(data.ADVANCED_CLASSES)];
const signatures = new Set();
for (const id of heroes) {
  const branch = data.ADVANCED_CLASSES[id];
  const player = { classId: branch?.baseClass || id, advancedClassId: branch ? id : '' };
  const skills = active.filter((skill) => [player.classId, player.advancedClassId].includes(skill.owner));
  const actions = skills.map(action);
  const bindings = normalizeKeybinds({});
  const bar = getSkillBar(actions, bindings, player);
  const [first, movement, setup, payoff] = bar.suggested.map(getSkill);
  assert.ok(first && movement && setup && payoff && bar.comboLearned, id);
  assert.equal(first.owner, id);
  assert.ok(branch ? first.primaryTraining : !first.prerequisites.length, id);
  signatures.add(first.id);
  assert.equal(movement.owner, id);
  assert.equal(movement.category, 'mobility');
  assert.equal(payoff.category, 'attack');
  assert.equal(new Set(bar.suggested).size, 4);
  const next = updateSkillBar(bar, bindings);
  assert.deepEqual(normalizeKeybinds(next), next, 'round trip ' + id);
  assert.deepEqual(getSkillBar(actions, next, player).slots.map((slot) => slot.action), bar.suggested);
  const starter = getSkillBar([action(first)], bindings, player);
  assert.deepEqual(starter.suggested.filter(Boolean), [action(first)]);
  assert.equal(starter.comboLearned, false);
  assert.deepEqual(bindings, normalizeKeybinds({}), 'preview never changes bindings');
}
assert.equal(signatures.size, heroes.length);

const player = { classId: 'fighter', advancedClassId: 'guardian' };
const base = ['fighter_heavy_strike', 'fighter_dash_slash', 'fighter_guard', 'fighter_ground_slam'];
const learned = active.filter((skill) => [...base, 'guardian_shield_bash'].includes(skill.id)).map(action);
const full = Object.fromEntries(base.map((id, index) => ['skill:' + id, ['Digit' + (index + 1)]]));
const guard = getSkillBar(learned, full, player);
assert.deepEqual(guard.suggested.map((entry) => entry.skillId), ['guardian_shield_bash', ...base.slice(1)]);
const equipped = updateSkillBar(guard, full);
assert.deepEqual(equipped['skill:fighter_heavy_strike'], []);
assert.deepEqual(equipped['skill:guardian_shield_bash'], ['Digit1']);
const swap = updateSkillBar(guard, full, 'fighter_guard', 0);
assert.deepEqual(swap['skill:fighter_guard'], ['Digit1']);
assert.deepEqual(swap['skill:fighter_heavy_strike'], ['Digit3']);
assert.equal(updateSkillBar(guard, full, 'guardian_verdict', 2), null);
assert.equal(updateSkillBar(guard, full, 'fighter_guard', -1), null);

const custom = { attack: ['KeyJ', 'ShiftLeft'], 'item:potion': ['Digit1'], 'skill:fighter_guard': ['KeyQ'], 'skill:legacy': ['Digit4'] };
const protectedBar = getSkillBar(learned, custom, player);
assert.equal(protectedBar.suggested[1].skillId, 'guardian_shield_bash');
assert.equal(updateSkillBar(protectedBar, custom, 'guardian_shield_bash', 0), null);
assert.equal(updateSkillBar(protectedBar, custom, 'fighter_guard', 2), null);
const result = updateSkillBar(protectedBar, custom);
for (const [id, keys] of Object.entries(custom)) assert.deepEqual(result[id], keys);
const pair = getSkillBar(learned.filter((entry) => ['fighter_heavy_strike', 'fighter_dash_slash'].includes(entry.skillId)),
  { attack: ['Digit1'] }, { classId: 'fighter' });
assert.deepEqual(pair.suggested.filter(Boolean).map((entry) => entry.skillId), base.slice(0, 2));
assert.equal(new Set(Object.values(result).flat()).size, Object.values(result).flat().length);
console.log('Skill bar checks passed for all ' + heroes.length + ' classes.');
