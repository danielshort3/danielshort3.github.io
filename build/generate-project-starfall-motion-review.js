#!/usr/bin/env node
'use strict';

// Run node build/generate-project-starfall-motion-review.js, then open
// output/starfall-motion-review/index.html locally. The first run needs the
// pre-pass img/ tree in <OS temp>/starfall-motion-before or --before=<root>.
// Use --enemies-only while the supplemental player sheets are in progress.
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const sharp = require('sharp');
const Data = require('../js/games/project-starfall/project-starfall-data.js');
const inventory = require('../asset-sources/project-starfall/overhaul-v1/enemies/inventory.json');
const Visuals = require('../js/games/project-starfall/engine/visuals.js');
const Rig = require('../js/games/project-starfall/engine/equipment-attachments.js');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'output/starfall-motion-review');
const BEFORE = process.argv.find((s) => s.startsWith('--before='))?.slice(9) || path.join(os.tmpdir(), 'starfall-motion-before');
const baselinePath = path.join(OUT, 'before-baseline.json');
const baseline = fs.existsSync(baselinePath) ? JSON.parse(fs.readFileSync(baselinePath, 'utf8')) : {};
fs.mkdirSync(path.join(OUT, 'before'), { recursive: true });

function sheetUrl(file, columns, rows, previous = false) {
  const target = path.join(OUT, 'before', path.basename(file));
  const source = path.join(previous ? BEFORE : ROOT, file);
  const bytes = fs.readFileSync(previous && baseline[file] && !fs.existsSync(source) ? target : source);
  if (bytes.toString('ascii', 1, 4) !== 'PNG' || bytes.readUInt32BE(16) !== 160 * columns || bytes.readUInt32BE(20) !== 160 * rows) {
    throw new Error(`Unexpected sheet dimensions for ${file}`);
  }
  const hash = crypto.createHash('sha256').update(bytes).digest('hex');
  if (previous) {
    if (baseline[file] && baseline[file] !== hash) throw new Error(`Motion baseline changed for ${file}`);
    baseline[file] = hash;
    fs.writeFileSync(target, bytes);
  }
  const url = path.relative(OUT, previous ? target : source).split(path.sep).join('/');
  return `${url}?v=${hash.slice(0, 12)}`;
}

const sum = (numbers) => numbers.reduce((a, b) => a + b, 0);
const frames = (state) => state.sequence || Array.from({ length: state.frames }, (_, i) => i);
const holds = (state) => frames(state).map((frame) => 1000 * (state.holds?.[frame] || 1) / state.fps);
const title = (id) => id.charAt(0).toUpperCase() + id.slice(1);

function enemyAction(enemy, id, state) {
  const boss = enemy.behavior === 'boss';
  const charger = enemy.behavior === 'charger';
  const durations = { attack: boss ? 500 : charger ? 950 : 340, projectile: 450, hit: 320, defeat: 720 };
  if (boss) durations.buff = 720;
  const sequence = [...frames(state)];
  const rows = sequence.map(() => state.row);
  const labels = sequence.map((_, i) => `${title(id)} · ${i + 1} / ${sequence.length}`);
  let holdsMs = holds(state);
  let label = title(id);
  let note = 'Both sides use the same playback timing and scale.';
  if (id === 'telegraph') {
    const ranged = ['thrower', 'turret', 'ranged'].includes(enemy.behavior);
    const total = enemy.id === 'riftLantern' ? 520 : boss ? 1000 : charger ? 750 : ranged ? 540 : 420;
    const final = boss ? 300 : 200;
    holdsMs = sequence.map((_, i) => i === sequence.length - 1 ? final : (total - final) / (sequence.length - 1));
    note = `Sample ${total} ms windup. The final pose holds for ${final} ms before contact.`;
  } else if (durations[id]) {
    const ratio = durations[id] / sum(holdsMs);
    holdsMs = holdsMs.map((hold) => hold * ratio);
  } else if (state.loop && state.loopDelay) {
    holdsMs[holdsMs.length - 1] += state.loopDelay * 1000;
  }
  if (['attack', 'projectile', 'buff', 'hit'].includes(id)) {
    label += ' → idle';
    note = `The ${id} lasts ${Math.round(sum(holdsMs))} ms. The last step shows 200 ms of idle.`;
    if (boss && id === 'buff') note = 'Phase change at 720 ms, then 200 ms of idle. Short boss actions use the same poses over 500 ms.';
    rows.push(enemy.animation.states.idle.row);
    sequence.push(frames(enemy.animation.states.idle)[0]);
    labels.push('Return to idle');
    holdsMs.push(200);
  }
  return {
    label, note, sequence, rows, labels, holdsMs, durationMs: sum(holdsMs),
    registrations: sequence.map(() => enemy.animation.registration)
  };
}

// A sheet can change while an individual action stays identical. Compare
// decoded cells, excluding the extra idle preview at the end of a clip.
async function markChanges(animation, actions, previousSheet) {
  const { sheet, frameWidth, frameHeight, states } = animation;
  const pixels = (file) => sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const [before, after] = await Promise.all([
    pixels(path.join(OUT, 'before', path.basename(previousSheet))), pixels(path.join(ROOT, sheet))
  ]);
  const stride = after.info.width * after.info.channels;
  const span = frameWidth * after.info.channels;
  function changed(row, frame) {
    const start = row * frameHeight * stride + frame * span;
    for (let y = 0; y < frameHeight; y++) {
      const offset = start + y * stride;
      if (before.data.compare(after.data, offset, offset + span, offset, offset + span)) return true;
    }
    return false;
  }
  for (const [id, state] of Object.entries(states)) {
    const poses = frames(state).filter((frame) => changed(state.row, frame)).map((frame) => frame + 1);
    const summary = poses.length === state.frames ? 'All poses changed.' : poses.length
      ? `Updated ${poses.length === 1 ? 'pose' : 'poses'} ${poses.join(', ')}.` : 'These poses are unchanged.';
    actions[id].note = summary + ' ' + actions[id].note;
  }
}

async function enemyActor({ fileId, previousFileId }) {
  const enemy = Data.ENEMIES.find((e) => Data.ENEMY_ANIMATION_FILE_IDS[e.id] === fileId);
  const { sheet, frameWidth, frameHeight, states } = enemy.animation;
  const actions = Object.fromEntries(Object.entries(states).map(([id, state]) => [id, enemyAction(enemy, id, state)]));
  const clip = { frameWidth, frameHeight, actions, height: Visuals.getEnemySpriteRenderProfile(enemy).size };
  // Older baselines have only the shared donor sheet. Use its original pivot and body height too.
  const prior = previousFileId && !baseline[sheet] && !fs.existsSync(path.join(BEFORE, sheet))
    ? inventory.items.find((item) => item.fileId === previousFileId).replacement
    : enemy.animation;
  const previous = sheetUrl(prior.sheet, 6, 8, true);
  const current = sheetUrl(sheet, 6, 8);
  await markChanges(enemy.animation, actions, prior.sheet);
  const beforeActions = Object.fromEntries(Object.entries(actions).map(([id, action]) =>
    [id, { ...action, registrations: action.sequence.map(() => prior.registration) }]));
  return {
    id: fileId, group: 'Enemies', name: enemy.name,
    before: { ...clip, actions: beforeActions, image: previous },
    after: { ...clip, image: current }
  };
}

function playerActors() {
  const families = ['fighter', 'archer', 'mage'];
  const familyImage = sheetUrl(Data.CLASS_ACTION_SHEET, 8, 10);
  const signatureImage = sheetUrl(Rig.SIGNATURE_ACTION_SHEET, 8, 10);
  const aerialImage = sheetUrl(Rig.AERIAL_ACTION_SHEET, 8, 10);

  return Object.entries(Rig.ACTION_TRACKS).map(([trackId, { row, family }]) => {
    const aerial = trackId.startsWith('air_');
    const skill = aerial ? null : Data.SKILLS.find((s) => s.id === trackId);
    const character = aerial ? Data.BASE_CLASSES[family] : Data.ADVANCED_CLASSES[skill.owner];
    const key = aerial ? 'basic' : 'skill';
    const label = aerial ? 'Aerial attack' : skill.name;
    const state = Data.GENERIC_PLAYER_ANIMATION_ASSET.states[key];
    const sequence = frames(state);
    const previous = !aerial && family === 'fighter' ? [0, 1, 2, 2, 3, 4, 5, 7] : sequence;
    const contact = aerial && family === 'fighter' ? 3 : 4;
    // The engine adjusts only the recovery after the fourth timing slot.
    const durationMs = !aerial ? 550 : family === 'fighter' ? 380 : 480;
    const holdsMs = holds(state);
    const recovery = (durationMs - sum(holdsMs.slice(0, 4))) / sum(holdsMs.slice(4));
    for (let i = 4; i < holdsMs.length; i++) holdsMs[i] *= recovery;
    function clip(image, sourceRow, poses) {
      const action = {
        row: sourceRow, label, sequence: poses, holdsMs, durationMs,
        note: `Previous ${title(family)} pose beside the new ${label} animation. Contact is at step ${contact + 1}. Equipment and effects are hidden.`,
        labels: poses.map((frame, i) => `${i === contact ? 'Contact' : 'Step ' + (i + 1)} · pose ${frame + 1}`),
        registrations: poses.map((frame) => Rig.getPlayerSpriteRegistration(key, frame))
      };
      return { image, frameWidth: 160, frameHeight: 160, height: 74, actions: { [key]: action } };
    }
    return {
      id: character.id, group: aerial ? 'Aerial attacks' : 'Signature attacks', name: character.name,
      before: clip(familyImage, families.indexOf(family), previous),
      after: clip(aerial ? aerialImage : signatureImage, row, sequence)
    };
  });
}

async function build() {
  const enemies = [];
  for (const item of inventory.items) {
    if (item.aliasOf) continue;
    if (!fs.existsSync(path.join(ROOT, 'asset-sources/project-starfall/overhaul-v1/enemies', item.fileId, 'source.json'))) {
      throw new Error(`Missing enemy source for ${item.fileId}`);
    }
    enemies.push(await enemyActor(item));
  }
  enemies.sort((a, b) => a.name.localeCompare(b.name));
  const players = process.argv.includes('--enemies-only') ? [] : playerActors();
  const data = {
    actors: [...players, ...enemies],
    defaultActor: 'clockwork-titan', defaultAction: 'attack', showAnchor: true,
    motion: { summary: `Compare ${enemies.length} enemy sheets${players.length ? ' and ' + players.length + ' class attacks' : ''} in sync. Pause or drag the timeline to inspect a pose.` },
    storageKey: 'starfall.motion.review.v1', backgrounds: [], scenerySheets: [], iconSheets: [],
    counts: { enemyIds: enemies.length, playerActions: players.length, scenery: 0, icons: 0 }
  };
  const template = fs.readFileSync(path.join(__dirname, 'templates/starfall-overhaul-review.template.html'), 'utf8');
  const html = template.replaceAll('Starfall art review', 'Starfall motion review')
    .replace('__REVIEW_DATA__', JSON.stringify(data).replace(/</g, '\\u003c'));
  fs.writeFileSync(baselinePath, JSON.stringify(baseline, null, 2) + '\n');
  fs.writeFileSync(path.join(OUT, 'review-data.json'), JSON.stringify(data, null, 2) + '\n');
  fs.writeFileSync(path.join(OUT, 'index.html'), html);
  console.log(`Generated ${OUT} with ${enemies.length} enemy sheets and ${players.length} player actions.`);
}

build().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
