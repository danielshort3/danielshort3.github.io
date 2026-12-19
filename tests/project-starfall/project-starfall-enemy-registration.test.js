'use strict';

const assert = require('assert');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const sharp = require('sharp');

const ROOT = path.resolve(__dirname, '../..');
const SOURCE_ROOT = path.join(ROOT, 'asset-sources/project-starfall/overhaul-v1/enemies');
const SIZE = 160;
const MAX_HORIZONTAL_DRIFT = 2;

// Reviewed image regions, not registration metadata or silhouette centers.
// Match stable anatomy; independently animated feet, weapons and tail tips are
// excluded. Vertical translation is a free fit so breathing and squash survive.
const CASES = Object.freeze({
  'ash-crawler': { region: [45, 84, 66, 46], landmark: 'carapace and shoulder', stride: 2 },
  'astral-archivist': { region: [61, 58, 50, 44], landmark: 'face and hood', stride: 2 },
  'bandit-cutter': { region: [64, 88, 44, 43], landmark: 'hood and torso', stride: 2 },
  'bandit-thrower': { region: [63, 78, 44, 51], landmark: 'hood and waist', stride: 2 },
  'brambleking': { region: [80, 90, 30, 31], landmark: 'face and trunk chest', stride: 1 },
  'briar-stag': { region: [66, 59, 58, 64], landmark: 'neck and torso', stride: 2 },
  'bristle-boar': { region: [47, 89, 69, 45], landmark: 'shoulder and mane', stride: 2 },
  'cinder-spitter': { region: [45, 77, 81, 50], landmark: 'head and torso', stride: 2 },
  'clockbug': { region: [51, 50, 77, 70], landmark: 'clock dial and body', stride: 2 },
  'clockwork-titan': { region: [95, 83, 32, 37], landmark: 'chest clock', stride: 1 },
  'cloudcall-acolyte': { region: [59, 67, 54, 55], landmark: 'mask and hair', stride: 2 },
  'coil-sentry': { region: [46, 94, 74, 50], landmark: 'rigid base', stride: 2 },
  'cracked-mimic': { region: [46, 73, 75, 53], landmark: 'lock and rigid chest body', stride: 2 },
  'dew-slime': { region: [86, 106, 47, 29], landmark: 'eyes and face', stride: 1 },
  'dust-imp': { region: [65, 73, 66, 54], landmark: 'face and chest', stride: 2 },
  'eclipse-duelist': { region: [56, 90, 49, 45], landmark: 'mask and chest', stride: 2 },
  'eclipse-sovereign': { region: [52, 47, 62, 55], landmark: 'crown, face and upper torso', stride: 2 },
  'ember-wisp': { region: [60, 64, 65, 54], landmark: 'face and fire core', stride: 2 },
  'emberjaw-golem': { region: [56, 83, 58, 49], landmark: 'face and chest grille', stride: 2 },
  'fault-skitter': { region: [29, 75, 39, 40], landmark: 'spotted shell above the feet and behind the leaf collar', stride: 1 },
  'frostling-scout': { region: [52, 84, 57, 48], landmark: 'hood and face', stride: 2 },
  'gale-harrier': { region: [68, 56, 55, 49], landmark: 'head and eye', stride: 2 },
  'glacier-sentinel': { region: [51, 85, 60, 53], landmark: 'visor and chest', stride: 2 },
  'glassback': { region: [84, 95, 46, 38], landmark: 'cheek and snout', stride: 1 },
  'glowcap-healer': { region: [47, 128, 66, 22], moveRegion: [54, 96, 66, 43], landmark: 'feet and base of the stem', stride: 1 },
  'icebloom-oracle': { region: [57, 72, 53, 49], landmark: 'face and flower center', stride: 2 },
  'index-scribe': { region: [85, 79, 38, 32], landmark: 'face and glasses', stride: 1 },
  'lava-tick': { region: [42, 75, 48, 34], landmark: 'dorsal carapace interior', stride: 1 },
  'lumen-sentinel': { region: [53, 68, 56, 52], landmark: 'helmet and visor', stride: 2 },
  'mossback': { region: [51, 82, 65, 49], landmark: 'shell and shoulder', stride: 2 },
  'oreback-beetle': { region: [47, 78, 57, 48], landmark: 'shell and neck', stride: 2 },
  'quarry-colossus': { region: [61, 83, 53, 51], moveRegion: [60, 68, 45, 35], landmark: 'head and chest', stride: 2 },
  'rift-aberration': { region: [66, 63, 45, 37], landmark: 'central eye and rim', stride: 2 },
  'rift-lantern': { region: [73, 55, 40, 30], landmark: 'face and eyes', stride: 1 },
  'rimeback-brute': { region: [61, 72, 60, 57], landmark: 'shoulder and muzzle', stride: 2 },
  'rimewarden': { region: [73, 77, 31, 29], landmark: 'face and upper chest', stride: 1 },
  'rust-ratchet': { region: [56, 99, 35, 36], landmark: 'rear axle and screw', stride: 1 },
  'scrap-warden': { region: [51, 73, 55, 52], landmark: 'helmet and chest', stride: 2 },
  'shardling': { region: [64, 79, 65, 60], landmark: 'face and inner crystal', stride: 2 },
  'slimelet': { region: [40, 99, 98, 50], landmark: 'face and lower body', stride: 2 },
  'snowglare-wisp': { region: [80, 68, 52, 46], landmark: 'face and ice core', stride: 2 },
  'stormbound-archer': { region: [64, 58, 48, 58], landmark: 'mask and hood', stride: 2 },
  'stormbreak-roc': { region: [77, 83, 35, 29], landmark: 'breastplate and central jewel', stride: 1 },
  'thorn-sprout': { region: [60, 87, 60, 48], landmark: 'face and shoulders', stride: 2 },
  'thunder-ram': { region: [58, 98, 55, 43], landmark: 'head and shoulder', stride: 2 },
  'vine-snapper': { region: [62, 92, 68, 50], landmark: 'head and stem', stride: 2 },
  'void-mote': { region: [106, 59, 38, 57], landmark: 'front contour of the face', stride: 1 }
});

const sha256 = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
const span = values => Math.max(...values) - Math.min(...values);

async function readAtlas(file) {
  const { data, info } = await sharp(file).raw().toBuffer({ resolveWithObject: true });
  assert.strictEqual(info.width, SIZE * 6, `${file}: six 160px columns required`);
  assert.strictEqual(info.height, SIZE * 8, `${file}: eight 160px rows required`);
  assert.strictEqual(info.channels, 4, `${file}: RGBA required`);
  return Array.from({ length: 8 }, (_, row) => Array.from({ length: 6 }, (_, column) => {
    const pixels = Buffer.alloc(SIZE * SIZE * 4);
    for (let y = 0; y < SIZE; y += 1) {
      const start = ((row * SIZE + y) * info.width + column * SIZE) * 4;
      data.copy(pixels, y * SIZE * 4, start, start + SIZE * 4);
    }
    return pixels;
  }));
}

const readIdleFrames = async file => (await readAtlas(file))[0];

function checkPoseOrder(id, config, report, atlas) {
  assert.strictEqual(report.frames.length, 48, id + ': all eight rows required');
  assert.deepStrictEqual(report.rowPoseOrder || {}, config.rowPoseOrder || {}, id + ': stale sequence');
  for (const [row, frames] of atlas.entries()) {
    const poses = report.frames.filter(frame => frame.row === row).sort((a, b) => a.outputColumn - b.outputColumn);
    const action = poses[0].action;
    const order = config.rowPoseOrder?.[action] || [0, 1, 2, 3, 4, 5];
    assert.deepStrictEqual(poses.map(frame => frame.column), order, id + '/' + action + ': invalid pose order');
    const hashes = frames.map(sha256);
    const holds = config.intentionalHolds?.[action]?.frames || [];
    for (const [column, hash] of hashes.entries()) {
      const first = hashes.indexOf(hash);
      if (holds.includes(column)) assert.strictEqual(first, holds[0], id + '/' + action + ': hold interrupted');
      else assert.strictEqual(first, column, id + '/' + action + ': undeclared repeated pose');
    }
    for (const pose of poses) {
      const settled = row >= 3 && row <= 6 && pose.outputColumn === 5;
      const anchor = config.frames?.[pose.index]?.anchor;
      if (row <= 1 || settled) assert(anchor, id + '/' + action + ': missing reviewed landmark');
      if (!anchor) continue;
      assert.strictEqual(pose.anchorSource, 'explicit-pose-landmark', id + ': missing action anchor');
      assert.deepStrictEqual(pose.anchor, anchor, id + ': stale action anchor');
    }
  }
  // Preserve the broader all-action contract on already fully registered sets.
  if (['index-scribe', 'snowglare-wisp', 'eclipse-sovereign', 'slimelet', 'ember-wisp', 'lava-tick'].includes(id)) {
    for (const pose of report.frames) {
      if (pose.row === 7 && config.supplementalRows?.defeat) continue;
      assert.strictEqual(pose.anchorSource, 'explicit-pose-landmark', id + ': missing action anchor');
    }
  }
  if (id === 'bandit-cutter') {
    // A raised blade crosses this otherwise dark patch above the rear shoulder.
    // An alternating rest/raise sequence caused a rapid flash during windup.
    const raised = atlas[2].map(pixels => {
      let bright = 0;
      for (let y = 62; y < 103; y += 1) {
        for (let x = 40; x < 87; x += 1) {
          const i = (y * SIZE + x) * 4;
          if (pixels[i + 3] > 100 && Math.min(pixels[i], pixels[i + 1], pixels[i + 2]) > 150) bright += 1;
        }
      }
      return bright >= 40;
    });
    assert.deepStrictEqual(raised, [false, false, false, true, true, true], 'Bandit Cutter needs one uninterrupted lift');
    assert.deepStrictEqual(config.rowPoseOrder.projectile, [0, 2, 4, 1, 3, 5], 'Bandit Cutter returns to guard once');
  }
}

// At the top of a slime hop the body has no stationary landmark. Follow the
// contact patch on the ground during takeoff and landing instead of the eyes.
function slimeContactX(frame) {
  let count = 0;
  let sum = 0;
  for (let y = 142; y <= 150; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      if (frame[(y * SIZE + x) * 4 + 3] <= 100) continue;
      count += 1;
      sum += x;
    }
  }
  assert(count >= 500, 'Expected a grounded slime pose');
  return sum / count;
}

function checkMovementAndRecovery(id, atlas, specification) {
  const [idle, movement] = atlas;
  if (id === 'slimelet' || id === 'dew-slime') {
    const grounded = id === 'slimelet' ? [0, 1, 5] : [0, 1, 4, 5];
    const contacts = grounded.map(index => slimeContactX(movement[index]));
    assert(span(contacts) <= MAX_HORIZONTAL_DRIFT, id + ': grounded contact drift ' + span(contacts).toFixed(2));
  } else {
    // Ember Wisp surges and streams backward, with a matching entry and exit.
    const poses = id === 'ember-wisp' ? [movement[0], movement[5]] : movement;
    const region = specification.moveRegion || specification.region;
    assertRegistration(measureRegistration(poses, { ...specification, region }), id + ' movement');
  }

  if (id === 'rust-ratchet') {
    // The body pitches forward while the axle stays planted through the bite.
    assertRegistration(measureRegistration([idle[0], ...atlas[2], ...atlas[3]], specification), 'Rust Ratchet axle');
  }
  if (id === 'glowcap-healer') {
    // The last windup pose takes a step. Check the planted poses only.
    const planted = [idle[0], ...atlas[2].slice(0, 5), ...[3, 4, 5, 6].map(row => atlas[row][0])];
    assertRegistration(measureRegistration(planted, specification), 'Glowcap Healer stance');
  }

  // Compare settled drawings with neutral idle. Leave run pitch, flinches,
  // casting leans and attack extensions free to travel between these poses.
  const settled = [idle[0], ...[3, 4, 5, 6].map(row => atlas[row][5])];
  if (['index-scribe', 'snowglare-wisp', 'eclipse-sovereign'].includes(id)) settled.push(movement[0]);
  assertRegistration(measureRegistration(settled, specification), id + ' return to idle');
}

function regionSamples(reference, specification) {
  const [left, top, width, height] = specification.region;
  const result = [];
  for (let y = top; y < top + height; y += specification.stride) {
    for (let x = left; x < left + width; x += specification.stride) {
      const index = (y * SIZE + x) * 4;
      const alpha = reference[index + 3] / 255;
      result.push({ x, y, alpha, colors: [0, 1, 2].map(channel => reference[index + channel] / 255 * alpha) });
    }
  }
  assert(result.filter(sample => sample.alpha > 0.5).length > 100, 'Landmark region must contain a substantial visible body patch');
  return result;
}

function pixelError(samples, target, dx, dy) {
  let error = 0;
  for (const sample of samples) {
    const x = sample.x + dx;
    const y = sample.y + dy;
    const index = x >= 0 && y >= 0 && x < SIZE && y < SIZE ? (y * SIZE + x) * 4 : -1;
    const alpha = index >= 0 ? target[index + 3] / 255 : 0;
    error += 0.5 * (alpha - sample.alpha) ** 2;
    for (let channel = 0; channel < 3; channel += 1) {
      const color = index >= 0 ? target[index + channel] / 255 * alpha : 0;
      error += (color - sample.colors[channel]) ** 2;
    }
  }
  return error / samples.length / 3.5;
}

function fitTranslation(samples, target) {
  let best = { dx: 0, dy: 0, error: pixelError(samples, target, 0, 0) };
  // Broad enough to detect the original Sovereign 24px error and negative controls.
  for (let dy = -18; dy <= 18; dy += 2) {
    for (let dx = -40; dx <= 40; dx += 2) {
      const error = pixelError(samples, target, dx, dy);
      if (error < best.error) best = { dx, dy, error };
    }
  }
  const coarse = { ...best };
  for (let dy = coarse.dy - 1; dy <= coarse.dy + 1; dy += 1) {
    for (let dx = coarse.dx - 1; dx <= coarse.dx + 1; dx += 1) {
      const error = pixelError(samples, target, dx, dy);
      if (error < best.error) best = { dx, dy, error };
    }
  }
  return best;
}

function measureRegistration(frames, specification) {
  const samples = regionSamples(frames[0], specification);
  const fits = frames.map(frame => frame === frames[0] ? { dx: 0, dy: 0, error: 0 } : fitTranslation(samples, frame));
  return { fits, horizontalSpan: span(fits.map(fit => fit.dx)), horizontalLoopDelta: Math.abs(fits[fits.length - 1].dx) };
}

function assertRegistration(measurement, label) {
  assert(measurement.horizontalSpan <= MAX_HORIZONTAL_DRIFT,
    `${label}: stable body drifts ${measurement.horizontalSpan}px horizontally (limit ${MAX_HORIZONTAL_DRIFT}px), offsets [${measurement.fits.map(fit => fit.dx)}]`);
  assert(measurement.horizontalLoopDelta <= MAX_HORIZONTAL_DRIFT,
    `${label}: last-to-first body jump ${measurement.horizontalLoopDelta}px exceeds ${MAX_HORIZONTAL_DRIFT}px`);
}

function translateFrame(frame, dx, dy = 0) {
  const output = Buffer.alloc(frame.length);
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const tx = x + dx;
      const ty = y + dy;
      if (tx < 0 || ty < 0 || tx >= SIZE || ty >= SIZE) continue;
      frame.copy(output, (ty * SIZE + tx) * 4, (y * SIZE + x) * 4, (y * SIZE + x) * 4 + 4);
    }
  }
  return output;
}

function lavaCrownCenter(frame) {
  let top = -1;
  for (let y = 0; y < SIZE; y += 1) {
    let count = 0;
    for (let x = 25; x <= 107; x += 1) if (frame[(y * SIZE + x) * 4 + 3] > 128) count += 1;
    if (count >= 6) { top = y; break; }
  }
  assert(top >= 0 && top + 4 < SIZE, 'Lava Tick dorsal crown must be visible');
  let totalX = 0;
  let count = 0;
  for (let y = top; y <= top + 4; y += 1) {
    for (let x = 25; x <= 107; x += 1) {
      if (frame[(y * SIZE + x) * 4 + 3] <= 128) continue;
      totalX += x;
      count += 1;
    }
  }
  return totalX / count;
}

function assertLavaCrown(frames) {
  const centers = frames.map(lavaCrownCenter);
  assert(span(centers) <= MAX_HORIZONTAL_DRIFT, `Lava Tick crown drifts ${span(centers).toFixed(2)}px`);
  assert(Math.abs(centers[5] - centers[0]) <= MAX_HORIZONTAL_DRIFT, 'Lava Tick crown jumps at loop closure');
}

function checkRuntimeTransitions() {
  const data = require('../../js/games/project-starfall/project-starfall-data.js');
  const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
  const engine = createProjectStarfallEngine(null, data);
  for (const definition of data.ENEMIES) {
    const enemy = engine.createEnemy(definition, engine.runtime.spawnPoints[0]);
    const animation = engine.getEnemyAnimation(enemy);
    const actions = [['attack', 3, 0.34], ['projectile', 4, 0.45], ['hit', 6, 0.32]];
    if (definition.behavior === 'healer') actions.push(['buff', 5, 0.65]);
    if (definition.behavior === 'boss') actions.push(['buff', 5, 0.5], ['buff', 5, 0.72]);
    const check = (row, column, label) => {
      engine.updateEnemyAnimationState(enemy, engine.poseTime);
      const snapshot = engine.getEnemyRenderSnapshot(enemy, null);
      const frame = snapshot.animationFrame;
      assert.strictEqual(frame.sheet, animation.sheet, label);
      assert.strictEqual(frame.row, row, label);
      if (column != null) assert.strictEqual(frame.frameIndex, column, label);
      assert.deepStrictEqual(snapshot.registration, animation.registration, label);
    };
    for (const hz of [30, 60, 120]) {
      for (const [action, row, duration] of actions) {
        const label = `${definition.id} at ${hz} Hz, ${action}`;
        Object.assign(enemy, { vx: 45, telegraph: 0, actionLockUntil: 0, animationPhaseOffset: 0 });
        engine.poseTime = 100;
        check(1, null, label + ' movement');
        enemy.vx = 0;
        if (action === 'attack' || action === 'projectile') {
          enemy.telegraph = 0.42;
          engine.setActorAnimation(enemy, 'telegraph', enemy.telegraph, { force: true, lock: true });
          check(2, 0, label + ' preparation');
          engine.poseTime += enemy.telegraph - 1 / hz;
          enemy.telegraph = 1 / hz;
          check(2, 5, label + ' commit');
          engine.poseTime += enemy.telegraph;
          enemy.telegraph = 0;
        }
        engine.setActorAnimation(enemy, action, duration, { force: true, lock: true });
        check(row, 0, label + ' first pose');
        if (action === 'buff' && definition.behavior === 'healer') {
          // The heal pulse still belongs to the 350ms reveal, independent of boss timing.
          engine.poseTime = enemy.animationStartedAt + 0.35 - 1e-6;
          check(row, 3, label + ' before the heal');
          engine.poseTime += 2e-6;
          check(row, 4, label + ' heal');
        }
        engine.poseTime = enemy.animationStartedAt + duration - 1 / hz;
        check(row, 5, label + ' settled pose');
        engine.poseTime += 1 / hz + 1e-6;
        check(definition.behavior === 'flyer' ? 1 : 0, null, label + ' recovery');
      }
    }
  }
}

async function main() {
  checkRuntimeTransitions();
  const inventory = JSON.parse(fs.readFileSync(path.join(SOURCE_ROOT, 'inventory.json'), 'utf8'));
  const originals = inventory.items.filter(item => !item.aliasOf).map(item => item.fileId).sort();
  assert.deepStrictEqual(Object.keys(CASES).sort(), originals, 'Every original identity needs a reviewed region');
  for (const [id, specification] of Object.entries(CASES)) {
    const folder = path.join(SOURCE_ROOT, id);
    const config = JSON.parse(fs.readFileSync(path.join(folder, 'source.json'), 'utf8'));
    const report = JSON.parse(fs.readFileSync(path.join(folder, 'import-report.json'), 'utf8'));
    const file = path.join(ROOT, config.import.output);
    const atlas = await readAtlas(file);
    const frames = atlas[0];
    const published = inventory.items.find(item => item.fileId === id);
    assert.strictEqual(sha256(fs.readFileSync(path.join(ROOT, config.import.output))), published.replacement.sheetSha256,
      `${id}: production atlas disagrees with the imported inventory`);
    assert.strictEqual(config.registrationReview.status, 'reviewed-horizontal', `${id}: reviewed anchor provenance required`);
    assert.deepStrictEqual(report.registrationReview, config.registrationReview, `${id}: import report review is stale`);
    assert.strictEqual(report.sharedScale, config.sharedScale, `${id}: reviewed shared identity scale must remain fixed`);
    assert.strictEqual(sha256(fs.readFileSync(path.join(folder, config.source))), config.sourceSha256, `${id}: authored source checksum changed`);
    checkPoseOrder(id, config, report, atlas);
    for (const alias of config.import.aliases || []) {
      const target = inventory.items.find(item => item.fileId === alias);
      assert.strictEqual(target.aliasOf, id, alias + ': alias provenance');
      assert.strictEqual(sha256(fs.readFileSync(path.join(ROOT, target.replacement.sheet))), published.replacement.sheetSha256,
        alias + ': compatibility sheet must match the original');
    }
    const measurement = measureRegistration(frames, specification);
    assertRegistration(measurement, `${id} ${specification.landmark}`);
    checkMovementAndRecovery(id, atlas, specification);

    // A moved final pose must fail both steady registration and loop closure.
    // Controls use the actual image data, without old atlas/output dependencies.
    const control = Array.from({ length: 6 }, () => frames[0]);
    control[5] = translateFrame(frames[0], 8);
    const drift = measureRegistration(control, specification);
    assert(drift.horizontalSpan >= 7 && drift.horizontalLoopDelta >= 7, `${id}: +8px drift negative control was not detected`);
    assert.throws(() => assertRegistration(drift, `${id} negative control`), /drifts/);

    // A vertical breathing shift is not a horizontal registration regression.
    const verticalControl = Array.from({ length: 6 }, () => frames[0]);
    verticalControl[3] = translateFrame(frames[0], 0, -4);
    assertRegistration(measureRegistration(verticalControl, specification), `${id} vertical-motion control`);
    if (id === 'lava-tick') {
      assertLavaCrown(frames);
      assert.throws(() => assertLavaCrown(control), /drifts/);
    }
    console.log(`${id}: stable ${specification.landmark}, X span ${measurement.horizontalSpan}px, loop ${measurement.horizontalLoopDelta}px; drift control detected`);
  }
  console.log(`Project Starfall enemy registration passed for ${originals.length} idle loops, movement loops and settled recoveries.`);
}

module.exports = { CASES, readIdleFrames, measureRegistration, assertRegistration, lavaCrownCenter, assertLavaCrown };
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
