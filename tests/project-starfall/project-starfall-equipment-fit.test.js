'use strict';

const assert = require('assert');
const path = require('path');
const sharp = require('sharp');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { getEquipmentAttachment, resolveEquipmentAtlasParts } = require('../../js/games/project-starfall/engine/equipment-attachments.js');
const { poseAttachments } = require('../../build/process-project-starfall-overhaul-players.js');
const { ProjectStarfallEngine, createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { createRenderer } = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');

const load = file => sharp(path.resolve(__dirname, '../..', file)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
const visible = (image, x, y) => image.data[(y * image.info.width + x) * 4 + 3] > 80;

// Check real artwork independently of the exported landmarks. Compare the
// interior hair patch in the same horizontal position through both loops.
function checkMovement(body) {
  const patch = (row, i, x, y, w, h) => {
    const lines = [];
    for (let dy = 0; dy < h; dy++) {
      const start = ((row * 160 + y + dy) * body.info.width + i * 160 + x) * 4;
      lines.push(body.data.subarray(start, start + w * 4));
    }
    return Buffer.concat(lines);
  };
  const hair = (row, i, dy) => patch(row, i, 65, 21 + dy, 44, 29);
  const boots = i => patch(0, i, 48, 125, 72, 27);
  const idle = data.GENERIC_PLAYER_ANIMATION_ASSET.states.idle;
  const profile = hair(0, 0, 0);
  const feet = boots(0);
  const idleShift = [0, -1, -1, -2, -2, -2, -1, -1];
  const runShift = [0, 1, -1, -3, 0, 1, -1, -3];
  assert.equal(idle.holds.reduce((a, b) => a + b, 0) / idle.fps, 3.5);
  assert.equal(idle.holds[6] / idle.fps, 0.125);
  for (let i = 0; i < 8; i++) {
    assert(boots(i).equals(feet), 'idle boots moved on ' + i);
    assert(hair(0, i, idleShift[i]).equals(profile), 'idle head drift on ' + i);
    assert(hair(1, i, runShift[i]).equals(hair(1, 0, 0)), 'run head drift on ' + i);
    const eye = patch(0, i, 90, 56 + idleShift[i], 7, 7);
    assert.equal(eye.equals(patch(0, 0, 90, 56, 7, 7)), i !== 6, 'blink on the wrong key');
  }
  for (const [i, foot] of [[0, 0], [4, 1]]) {
    const step = k => getEquipmentAttachment('run', k).feet[foot].x;
    assert(Math.abs((step(i) - step(i + 1)) * 74 / 140 - 16.5) < 0.25, 'planted boot slides');
  }
}

function checkCarry() {
  const pixi = createRenderer({});
  pixi.getFrameTexture = () => ({});
  const box = { x: 60, y: 10, w: 40, h: 140 };
  const point = ({ x, y }) => ({ x, y });
  const part = (id, state, frame) => resolveEquipmentAtlasParts(data.EQUIPMENT_VISUALS[id], state, frame)[0];
  for (const state of ['idle', 'run', 'jump', 'fall']) {
    for (let i = 0; i < 8; i++) {
      const grip = getEquipmentAttachment(state, i);
      const blade = part('training_sword', state, i);
      assert(grip.mainHand.x < grip.torso.x && grip.offHand.x > grip.torso.x);
      assert.deepStrictEqual(blade.socket, point(grip.mainHand));
      assert.deepStrictEqual(part('iron_axe', state, i).socket, blade.socket);
      for (const id of ['guardian_tower_shield', 'training_bow', 'training_wand']) {
        assert.deepStrictEqual(part(id, state, i).socket, point(grip.offHand));
      }
      assert(blade.trailing && blade.order < 0, 'carried sword must remain under the gripping hand');
      const next = part('training_sword', state === 'jump' && i === 7 ? 'fall' : state, (i + 1) % 8);
      if (state !== 'fall' || i < 7) {
        assert(Math.hypot(blade.socket.x - next.socket.x, blade.socket.y - next.socket.y) <= 12, 'grip jumped');
        assert(Math.abs(blade.angle - next.angle) <= 5, 'blade snapped');
      }
      for (const facing of [-1, 1]) {
        // A flipped actor changes the position of the grip. The trailing
        // blade is reflected again around that grip, in both renderers.
        const x = 80 + facing * (blade.socket.x - 80);
        const y = blade.socket.y;
        let tx = 0, ty = 0, sx = 1;
        const ctx = {
          save() {}, restore() {}, translate(dx, dy) { tx += sx * dx; ty += dy; },
          scale(x) { sx *= x; }, rotate(a) { assert.equal(a, blade.rotation); },
          drawImage(image, fx, fy, fw, fh, dx, dy) {
            assert.deepStrictEqual([tx, ty, sx, dx, dy], [x, y, -facing, -blade.pivot.x, -blade.pivot.y]);
          }
        };
        assert(ProjectStarfallEngine.prototype.drawEquipmentAtlasPart.call({ getAsset: () => ({}) },
          ctx, blade, box.x, box.y, box.w, box.h, facing));
        pixi.drawTexture = (layer, texture, px, py, w, h, options) => {
          assert.deepStrictEqual([px, py, options.flipX, options.rotation], [x, y, facing > 0, -facing * blade.rotation]);
          return true;
        };
        const actor = { facing, equipmentLayers: [{ atlasPart: blade, order: blade.order }] };
        assert.equal(pixi.renderActorAtlasLayers(actor, box, 1, true), 1);
      }
    }
  }
}

function checkCasterLayers() {
  const engine = createProjectStarfallEngine(null, data);
  const pixi = createRenderer({});
  pixi.getFrameTexture = frame => frame;
  const box = { x: 60, y: 10, w: 40, h: 140 };
  const tracks = ['mage', 'fire_mage_fireball', 'rune_mage_rune_mark', 'storm_mage_chain_bolt'];
  for (const track of tracks) {
    const state = track === 'mage' ? 'basic' : 'skill';
    for (const id of ['training_wand', 'apprentice_staff']) {
      const equipment = { weapon: { id }, gloves: { id: 'trailwoven_gloves' } };
      for (let i = 0; i < 8; i++) {
        const hand = getEquipmentAttachment(state, i, track).mainHand;
        const frame = { actionFamily: 'mage', actionTrack: track, frameIndex: i };
        const layers = engine.getEquipmentRenderLayers(equipment, state, {}, frame);
        const weapon = layers.find(layer => layer.atlasPart.partId === 'weapon');
        const glove = layers.find(layer => layer.atlasPart.partId === 'gloves-main');
        assert(weapon.order < 0 && glove.order >= 0, id + ' must pass behind the fingers');
        assert.deepStrictEqual(weapon.atlasPart.socket, glove.atlasPart.socket);
        for (const facing of [-1, 1]) {
          const actor = { facing, registration: { originX: 80, groundY: 150, authoredBodyHeight: 140 }, equipmentLayers: layers };
          pixi.drawTexture = (layer, texture, x, y, w, h, options) => {
            assert.strictEqual(texture, weapon.atlasPart.frame);
            assert.deepStrictEqual([x, y, options.flipX], [80 + facing * (hand.x - 80), hand.y, facing < 0]);
            return true;
          };
          assert.equal(pixi.renderActorAtlasLayers(actor, box, 1, true), 1);
        }
      }
    }
  }
}

function checkAccessories() {
  const shopVisual = id => data.EQUIPMENT_VISUALS[data.SHOP_ITEMS.find(item => item.id === id).visualId];
  assert.equal(shopVisual('duelist_parry_medal').kind, 'amulet');
  assert.equal(shopVisual('deadeye_scope').kind, 'scope');
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass('fighter'));
  Object.assign(engine.state.player, { level: 35, advancedClassId: 'duelist' });
  const medal = data.SHOP_ITEMS.find(item => item.id === 'duelist_parry_medal');
  engine.state.equipment.offhand = { ...medal, uid: 'test-medal', visualId: 'deadeye_scope' };
  assert(engine.restore({ state: engine.state }));
  assert.equal(engine.getEquipmentVisual(engine.state.equipment.offhand).kind, 'amulet');
  assert.equal(engine.state.equipment.offhand.uid, 'test-medal');
  const ring = shopVisual('plain_ring');
  const focus = shopVisual('rune_etched_focus');
  for (const track of ['mage', 'rune_mage_rune_mark', 'storm_mage_chain_bolt', 'archer', 'sniper_aimed_shot']) {
    for (let i = 0; i < 8; i++) {
      const rig = getEquipmentAttachment('skill', i, track);
      const [band] = resolveEquipmentAtlasParts(ring, 'skill', i, track);
      assert.deepStrictEqual(band.socket, { x: rig.offHand.x, y: rig.offHand.y });
      if (track === 'archer' || track === 'sniper_aimed_shot') continue;
      const [gem] = resolveEquipmentAtlasParts(focus, 'skill', i, track);
      const { x, y } = gem.socket;
      assert(Math.hypot(x - rig.offHand.x, y - rig.offHand.y) < 16, track + ' focus jumped hands');
      assert(Math.abs(x - rig.head.x - 10) > 21 || Math.abs(y - rig.head.y - 20) > 18, track + ' covered eyes');
      if (i === 0 || i === 7) {
        for (const item of [ring, focus]) {
          assert.deepStrictEqual(resolveEquipmentAtlasParts(item, 'skill', i, track)[0].socket,
            resolveEquipmentAtlasParts(item, 'idle', 0)[0].socket, track + ' accessory moved at rest');
        }
      }
    }
  }
}

async function main() {
  const body = await load(data.GENERIC_PLAYER_ANIMATION_ASSET.sheet);
  checkMovement(body);
  checkCarry();
  checkCasterLayers();
  checkAccessories();
  const gear = ['traveler_boots', 'trailwoven_gloves', 'stitched_vest', 'fieldguard_helm', 'training_sword',
    'training_bow', 'iron_axe', 'apprentice_staff', 'rune_etched_focus', 'trap_kit', 'guardian_tower_shield'];
  const atlases = new Map();
  for (const id of gear) atlases.set(id, await load(data.EQUIPMENT_VISUALS[id].atlas.sheet));
  let pieces = 0;
  for (const [row, state] of data.PLAYER_ANIMATION_ROWS.entries()) {
    for (let pose = 0; pose < 8; pose += 1) {
      const rig = getEquipmentAttachment(state, pose);
      const source = poseAttachments(state, pose);
      const label = `${state} pose ${pose + 1}`;
      for (const [anchor, coordinates] of [[rig.head, source.head], [rig.mainHand, source.main],
        [rig.offHand, source.off], [rig.torso, source.torso], [rig.feet[0], source.feet[0]], [rig.feet[1], source.feet[1]]]) {
        assert.deepStrictEqual([anchor.x, anchor.y], coordinates.slice(0, 2), `${label}: stale socket export`);
      }
      let sole = 0;
      for (const id of gear) {
        const visual = data.EQUIPMENT_VISUALS[id];
        for (const part of resolveEquipmentAtlasParts(visual, state, pose)) {
          const { frame, socket, scaleX, scaleY, pivot } = part;
          let overlap = 0;
          let bottom = 0;
          const atlas = atlases.get(id);
          // Map visible atlas pixels into the actor's space using the same
          // socket and pivot as the renderer. Mirroring preserves overlap.
          for (let y = 0; y < frame.frameHeight; y += 1) {
            for (let x = 0; x < frame.frameWidth; x += 1) {
              if (!visible(atlas, x + frame.frameIndex * frame.frameWidth, y + frame.row * frame.frameHeight)) continue;
              const u = (x - pivot.x) * scaleX, v = (y - pivot.y) * scaleY;
              const px = Math.round(socket.x + (part.trailing ? -1 : 1) * (u * Math.cos(part.rotation) - v * Math.sin(part.rotation)));
              const py = Math.round(socket.y + u * Math.sin(part.rotation) + v * Math.cos(part.rotation));
              bottom = Math.max(bottom, py);
              if (px >= 0 && px < 160 && py >= 0 && py < 160 && visible(body, px + pose * 160, py + row * 160)) overlap += 1;
              if (visual.kind === 'boots') sole = Math.max(sole, py);
            }
          }
          if (part.mode !== 'dropped') assert(overlap > 0, `${label}: floating ${id} ${part.partId}`);
          if (state === 'defeat') assert(bottom <= 151, `${label}: ${id} below the ground at ${bottom}`);
          if (part.mode === 'stowed') {
            assert.equal(part.order > 0, state === 'climb', label + ': gear should be on the back');
            if (visual.kind === 'bow') assert.equal(frame.row, 2, label + ': stowed bow must be empty');
          }
          if (part.trailing) {
            assert(visible(body, socket.x + pose * 160, socket.y + row * 160) && overlap > 60, label + ': detached sword grip');
          }
          pieces += 1;
        }
      }
      if (state === 'idle' || state === 'run') {
        const flight = state === 'run' ? [0, 0, 2, 5, 0, 0, 2, 5][pose] : 0;
        assert(Math.abs(sole + flight - 149) <= 2, `${label}: misplaced sole at ${sole}`);
      }
    }
  }
  console.log(`Starfall equipment fit passed for ${pieces} composed parts in 80 poses.`);
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
