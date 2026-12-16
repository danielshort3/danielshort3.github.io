'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const sharp = require('sharp');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { getEquipmentAttachment, ACTION_TRACKS, SIGNATURE_ACTION_SHEET, AERIAL_ACTION_SHEET } =
  require('../../js/games/project-starfall/engine/equipment-attachments.js');
const { startRound } = require('../../js/games/project-starfall/ui/practice.js');
const masters = path.resolve(__dirname, '../../asset-sources/project-starfall/overhaul-v1/players');
const ledger = require(path.join(masters, 'class-actions.json'));
const supplemental = require(path.join(masters, 'supplemental-actions.json'));
const root = path.resolve(__dirname, '../..');

function digest(file) {
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

function checkRestCell(pixels, width, row, frame, idle) {
  const bytes = 160 * 4;
  for (let y = 0; y < 160; y++) {
    const offset = (row * 160 + y) * width * 4 + frame * bytes;
    assert(pixels.subarray(offset, offset + bytes).equals(idle.subarray(y * bytes, (y + 1) * bytes)),
      'grounded action must meet the shared idle drawing at ' + [row, frame, y]);
  }
}

function checkCastGrip(pixels, width, row) {
  const grip = ledger.actions[row].grip;
  const hand = ({ frame, x, y }) => {
    const socket = getEquipmentAttachment('basic', frame, 'mage').mainHand;
    assert.deepEqual([socket.x, socket.y], [x, y]);
    const patch = [];
    for (let dy = -12; dy <= 12; dy++) {
      const start = ((160 * row + y + dy) * width + 160 * frame + x - 9) * 4;
      patch.push(pixels.subarray(start, start + 25 * 4));
    }
    return Buffer.concat(patch);
  };
  const closed = hand(grip.source);
  assert.deepEqual(grip.targets.map(key => key.frame), [2, 3, 5]);
  for (const key of grip.targets) assert(hand(key).equals(closed), 'open wand hand on frame ' + key.frame);
}

function checkBladeMotion() {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass('fighter'));
  const player = engine.state.player;
  engine.getAsset = () => ({});
  const sampleAngle = () => {
    const snapshot = engine.getPlayerRenderSnapshot();
    const blade = snapshot.equipmentLayers.find(layer => layer.atlasPart?.partId === 'weapon').atlasPart;
    const angle = blade.orientationAngle + blade.rotation * 180 / Math.PI;
    return blade.trailing ? -180 - angle : angle;
  };
  for (const track of ['fighter', 'air_fighter', 'guardian_shield_bash', 'berserker_blood_cleave', 'duelist_quick_cut']) {
    const skill = data.SKILLS.find(entry => entry.id === track);
    const contact = skill ? 1 / 6 : 0.09;
    const strike = getEquipmentAttachment(skill ? 'skill' : 'basic', skill ? 4 : 3, track);
    player.advancedClassId = skill?.owner;
    player.grounded = track !== 'air_fighter';
    for (const moving of [false, true]) {
      const duration = skill ? 0.55 : moving ? 0.38 * 0.55 : 0.38;
      for (const fps of [30, 60, 120, 240]) {
        engine.poseTime = 20;
        engine.setActorAnimation(player, skill ? 'skill' : 'basic', duration,
          { force: true, lock: true, loop: false, skillId: skill?.id });
        let previous = -195;
        for (let i = 0; i <= Math.ceil(duration * fps); i++) {
          const elapsed = Math.min(duration - 1e-6, i / fps);
          engine.poseTime = 20 + elapsed + 1e-7;
          if (moving && elapsed > contact + (duration - contact) * 0.4) {
            engine.locomotionPoses.set(player, { state: 'run', frame: 3, showMovement: true });
          }
          const angle = sampleAngle();
          if (i === Math.ceil(contact * fps)) assert(Math.abs(angle - strike.weapon.angle) < 0.001, track + ' contact');
          assert(Math.abs(angle - previous) < 2600 / fps + 6, track + ' discontinuity at ' + [fps, elapsed, previous, angle]);
          previous = angle;
        }
        assert(Math.abs(previous - (moving ? -200 : -195)) < 0.001, track + ' carry');
        engine.locomotionPoses.delete(player);
      }
    }
  }
}

async function checkSupplementalActions(idle) {
  const engine = createProjectStarfallEngine(null, data);
  const owners = [];
  assert.equal(digest(path.join(root, supplemental.source)), supplemental.sourceSha256);
  for (const source of supplemental.keys) assert.equal(digest(path.join(masters, source.file)), source.sha256);
  assert.deepEqual(supplemental.sheets.map(sheet => sheet.output), [SIGNATURE_ACTION_SHEET, AERIAL_ACTION_SHEET]);
  for (const sheet of supplemental.sheets) {
    const air = sheet.output === AERIAL_ACTION_SHEET;
    const file = path.join(root, sheet.output);
    assert.equal(digest(file), sheet.sha256);
    const { data: pixels, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    assert.deepEqual([info.width, info.height], [1280, 1600]);
    if (air) assert.deepEqual(sheet.rows, ['air_fighter', 'air_archer']);
    for (const [row, id] of sheet.rows.entries()) {
      const { family, frames } = ACTION_TRACKS[id];
      const skill = data.SKILLS.find(entry => entry.id === id);
      const hero = air ? family : skill.owner;
      const state = air ? 'basic' : 'skill';
      assert.equal(frames.length, 8);
      assert.equal(ACTION_TRACKS[id].row, row);
      if (!air) {
        assert(skill.primaryTraining);
        owners.push(hero);
      }
      startRound(engine, hero, 'target', active => ({ suggested: active }));
      const player = engine.state.player;
      engine.getAsset = () => info;
      if (air) {
        player.grounded = false;
        engine.setActorAnimation(player, 'basic', engine.getAnimationDuration(engine.getPlayerAnimation().states.basic),
          { force: true, lock: true, loop: false });
      } else {
        assert(engine.useSkill(id), id);
      }
      const source = engine.getRendererAnimationFrameForIndex(engine.getPlayerAnimation(), state, 0);
      for (let i = 0; i < 8; i++) {
        const frame = engine.getClassActionFrame(hero, state, { ...source, frameIndex: i }, player);
        assert.deepEqual([frame.sheet, frame.actionTrack, frame.actionFamily, frame.row, frame.frameIndex],
          [sheet.output, id, family, row, i]);
        const rig = getEquipmentAttachment(state, i, id);
        if (!air && (i === 0 || i === 7)) checkRestCell(pixels, info.width, row, i, idle);
        const alpha = (x, y) => pixels[((row * 160 + y) * info.width + i * 160 + x) * 4 + 3];
        for (const anchor of [rig.head, rig.torso, rig.mainHand, rig.offHand, ...rig.feet]) {
          assert(alpha(anchor.x, anchor.y) > 95, id + ' detached anchor at ' + [i, anchor.x, anchor.y]);
        }
        for (let j = 0; j < 160; j++) {
          assert(Math.max(alpha(j, 0), alpha(j, 159), alpha(0, j), alpha(159, j)) < 8, id + ' clipped at ' + i);
        }
        const [weapon] = engine.getEquipmentRenderLayers(engine.state.equipment, state, player, frame);
        assert.deepEqual(weapon.atlasPart.socket, { x: rig.mainHand.x, y: rig.mainHand.y });
        if (family === 'archer') {
          assert.equal(weapon.atlasPart.frame.row, id === 'trapper_snare_trap' ? 0 : [0, 0, 1, 1, 2, 2, 0, 0][i]);
          if (weapon.atlasPart.frame.row === 1) {
            const angle = weapon.atlasPart.orientationAngle * Math.PI / 180;
            const dx = rig.mainHand.x - rig.offHand.x - Math.cos(angle) * 63;
            const dy = rig.mainHand.y - rig.offHand.y - Math.sin(angle) * 63;
            assert(Math.hypot(dx, dy) < 1, id + ' fingers must meet the string');
          }
        }
      }
      if ((air && family === 'archer') || ['projectile', 'chain'].includes(skill?.targeting?.mode)) {
        assert.deepEqual(frames[4].mainHand, getEquipmentAttachment('basic', 4, family).mainHand, id + ' release');
      }
      const event = air ? (family === 'fighter' ? 0.09 : 0.13) : 1 / 6;
      const contact = air && family === 'fighter' ? 3 : 4;
      for (const facing of [-1, 1]) {
        player.facing = facing;
        for (const fps of [30, 60, 120, 240]) {
          const tick = Math.ceil(event * fps);
          engine.getPoseTime = () => player.animationStartedAt + (tick - 1) / fps;
          assert(engine.getPlayerRenderSnapshot().animationFrame.frameIndex < contact);
          engine.getPoseTime = () => player.animationStartedAt + tick / fps + 1e-6;
          const snapshot = engine.getPlayerRenderSnapshot();
          assert.equal(snapshot.facing, facing);
          assert.equal(snapshot.animationFrame.actionTrack, id);
          assert.equal(snapshot.animationFrame.frameIndex, contact, id + ' at ' + fps);
        }
      }
      delete engine.getPoseTime;
      engine.getAsset = path => path === data.CLASS_ACTION_SHEET ? info : null;
      assert.equal(engine.getClassActionFrame(hero, state, source, player).sheet, data.CLASS_ACTION_SHEET);
      engine.getAsset = () => info;
      player.grounded = true;
      engine.setActorAnimation(player, 'basic', 0.35, { force: true, lock: true, loop: false });
      assert.equal(engine.getClassActionFrame(hero, 'basic', source, player).sheet, data.CLASS_ACTION_SHEET);
    }
  }
  assert.deepEqual(owners.sort(), Object.keys(data.ADVANCED_CLASSES).sort());
}

async function main() {
  const idle = await sharp(path.join(root, path.dirname(ledger.output), 'generic-player-sheet.png'))
    .extract({ left: 0, top: 0, width: 160, height: 160 }).ensureAlpha().raw().toBuffer();
  await checkSupplementalActions(idle);
  checkBladeMotion();
  assert.equal(data.CLASS_ACTION_SHEET, ledger.output);
  const file = path.join(root, ledger.output);
  assert.equal(digest(file), ledger.sha256);
  for (const source of ledger.sources) assert.equal(digest(path.join(masters, source.file)), source.sha256);
  const { data: pixels, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  assert.deepEqual([info.width, info.height], [1280, 1600]);

  const engine = createProjectStarfallEngine(null, data);
  for (const [row, { family }] of ledger.actions.entries()) {
    if (family === 'mage') checkCastGrip(pixels, info.width, row);
    assert(engine.chooseClass(family));
    const player = engine.state.player;
    const animation = engine.getPlayerAnimation();
    const source = engine.getRendererAnimationFrameForIndex(animation, 'basic', 2);
    engine.getAsset = () => null;
    assert.equal(engine.getClassActionFrame(family, 'basic', source), source, 'shared pose during load failure');
    engine.getAsset = () => info;
    assert.equal(engine.getClassActionFrame(family, 'run', source), source, 'movement stays shared');
    for (const advanced of Object.values(data.ADVANCED_CLASSES).filter(entry => entry.baseClass === family)) {
      assert.equal(engine.getClassActionFrame(advanced.id, 'basic', source).actionFamily, family);
    }
    for (let i = 0; i < 8; i += 1) {
      const frame = engine.getClassActionFrame(family, 'basic', { ...source, frameIndex: i });
      assert.deepEqual([frame.sheet, frame.row, frame.frameIndex], [data.CLASS_ACTION_SHEET, row, i]);
      const rig = getEquipmentAttachment('basic', i, frame.actionFamily);
      if (i === 0 || i === 7) checkRestCell(pixels, info.width, row, i, idle);
      for (const anchor of [rig.head, rig.torso, rig.mainHand, rig.offHand, ...rig.feet]) {
        const x = i * 160 + anchor.x;
        const y = row * 160 + anchor.y;
        assert(pixels[(info.width * y + x) * 4 + 3] > 95, family + ' frame ' + i + ' detached at ' + [anchor.x, anchor.y]);
      }
      const [weapon] = engine.getEquipmentRenderLayers(engine.state.equipment, 'basic', player, frame);
      assert.deepEqual(weapon.atlasPart.socket, { x: rig.mainHand.x, y: rig.mainHand.y });
      if (family === 'archer') assert.equal(weapon.atlasPart.frame.row, [0, 0, 1, 1, 2, 2, 0, 0][i]);
    }
    for (const state of ['basic', 'skill']) {
      const event = state === 'skill' ? 1 / 6 : family === 'fighter' ? 0.09 : 0.13;
      const contact = family === 'fighter' ? 3 : 4;
      const duration = engine.getAnimationDuration(animation.states[state]);
      let now = 20;
      engine.getPoseTime = () => now;
      Object.assign(player, { animationState: state, animationStartedAt: now, animationDuration: duration });
      for (const facing of [-1, 1]) {
        player.facing = facing;
        for (const fps of [30, 60, 120, 240]) {
          const tick = Math.ceil(event * fps);
          now = 20 + (tick - 1) / fps;
          assert(engine.getPlayerRenderSnapshot().animationFrame.frameIndex < contact);
          now = 20 + tick / fps + 1e-6;
          const snapshot = engine.getPlayerRenderSnapshot();
          assert.equal(snapshot.animationFrame.actionFamily, family);
          assert.equal(snapshot.animationFrame.frameIndex, contact, [family, state, fps].join(' '));
          assert.equal(snapshot.facing, facing);
          assert.equal(player.animationDuration, duration);
        }
      }
    }
  }
  console.log('Starfall checked all class grips, boots and contact frames in both directions at 30/60/120/240 Hz.');
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
