#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const sharp = require('sharp');
const { readActors, packCell, writeAtlas, sha256 } = require('./lib/starfall-overhaul-images');
const { movementFrames, movementPose, restCell } = require('./lib/starfall-action-sheets');
const ROOT = path.resolve(__dirname, '..');
const SOURCE = path.join(ROOT, 'asset-sources/project-starfall/overhaul-v1/players');
const ROWS = ['idle', 'run', 'jump', 'fall', 'climb', 'basic', 'skill', 'party', 'hit', 'defeat'];
const SOURCES = {
  basic: ['player-strike-study.png', 0, 0.35, true],
  skill: ['player-skill-party.png', 0, 0.47],
  party: ['player-skill-party.png', 8, 0.47],
  hit: ['player-hit-defeat.png', 0, 0.445],
  defeat: ['player-hit-defeat.png', 8, 0.445]
};
// Reviewed in the packed 160px cells. Each pose records the helmet centre,
// gripping hand, other hand, two boot centres and torso. The torso and boots
// may include a rotation. Use the visible limb, not its silhouette bounds:
// extended fingers, hair and trailing feet change those bounds substantially.
const LANDMARKS = {
  basic: [
    [[86,34], [108,92], [75,101], [100,138], [59,138], [83,90]],
    [[91,36], [112,89], [67,102], [104,137], [51,138], [83,91,16]],
    [[93,37], [112,90], [72,91], [103,137], [47,138], [84,91,16]],
    [[84,37], [124,84], [98,84], [95,137], [34,137,15], [75,93,16]],
    [[85,37], [128,84], [101,85], [99,137], [40,137,15], [77,93,16]],
    [[90,39], [108,93], [79,95], [104,138], [50,138], [82,93,16]],
    [[85,38], [105,93], [79,96], [101,137], [59,138], [82,92]],
    [[84,38], [106,93], [75,103], [100,137], [59,138], [82,92]]
  ],
  skill: [
    [[89,39], [114,103], [47,110], [109,138], [52,138], [84,93]],
    [[88,40], [109,99], [34,74], [102,138], [47,138], [80,94,16]],
    [[85,39], [104,92], [90,92], [102,138], [47,138], [81,94,16]],
    [[83,40], [101,95], [84,95], [97,137], [37,137,15], [76,95,16]],
    [[85,38], [138,82], [38,103], [104,138], [41,137,15], [77,93,16]],
    [[67,39], [115,88], [37,100], [85,138], [21,137,15], [62,94,16]],
    [[83,39], [104,96], [93,96], [98,138], [43,138], [78,94,16]],
    [[88,39], [111,103], [47,111], [107,138], [50,138], [83,93]]
  ],
  party: [
    [[88,39], [113,108], [49,115], [108,138], [53,138], [83,94]],
    [[78,38], [100,109], [85,109], [97,138], [45,138], [75,94]],
    [[80,39], [104,92], [90,94], [96,137], [48,138], [76,93]],
    [[83,39], [105,93], [91,94], [102,138], [53,138], [80,94]],
    [[68,38], [122,84], [101,89], [90,138], [34,138], [66,93,16]],
    [[66,37], [117,85], [91,90], [88,138], [36,138], [65,93,16]],
    [[74,39], [111,104], [87,106], [94,138], [44,138], [71,94]],
    [[88,39], [112,105], [50,113], [108,138], [54,138], [83,94]]
  ],
  hit: [
    [[82,35], [112,91], [58,102], [103,137], [49,138], [79,90]],
    [[68,29], [110,88], [73,97], [101,137], [66,138], [77,88,-18]],
    [[74,44], [110,102], [62,92], [110,137], [71,138], [80,100,-18]],
    [[93,43], [116,105], [47,102], [107,138], [50,138], [83,94,16]],
    [[92,42], [109,89], [84,96], [109,137], [56,138], [82,96,16]],
    [[91,46], [99,92], [77,114], [96,137], [48,138], [78,100,16]],
    [[86,34], [112,94], [60,102], [105,137], [60,138], [83,90]],
    [[85,36], [114,92], [62,101], [105,137], [52,138], [81,91]]
  ],
  defeat: [
    [[93,44], [110,119], [58,108], [108,138], [57,138], [83,96,16]],
    [[91,45], [100,122], [73,120], [96,137], [52,138], [81,97,16]],
    [[93,57], [100,118], [69,131], [93,138], [48,137,15], [79,104,16]],
    [[88,69], [110,140], [83,141], [59,137,15], [46,137,15], [75,116,42]],
    [[93,85], [106,140], [83,141], [55,137,15], [43,137,15], [72,122,42]],
    [[111,106,72], [115,142], [80,135], [44,137,20], [25,137,20], [69,128,72]],
    [[117,117,90], [100,140], [80,136], [45,137,20], [28,137,20], [67,132,90]],
    [[122,120,90], [105,141], [90,137], [43,137,20], [25,137,20], [67,133,90]]
  ]
};

function poseAttachments(row, index) {
  if (!LANDMARKS[row]) {
    const [torso, head, main, off, feet, options] = movementPose(row, index).sockets;
    return { torso, head, main, off, feet, options };
  }
  const [head, main, off, near, far, body] = LANDMARKS[row][index];
  const torso = [body[0], body[1], 30, 34, body[2] || 0];
  const prone = row === 'defeat' && index >= 5;
  const stowed = row === 'party';
  const angle = row === 'basic' ? [-62, -34, -7, 8, 25, 25, 8, 8][index] : 8;
  const weapon = stowed ? [body[0] - 18, body[1] - 27, 78] : [...main, prone ? -7 : angle];
  const options = { weapon, weaponMode: prone ? 'dropped' : stowed ? 'stowed' : 'held' };
  // The earlier reaction studies were measured far hand first. Carry the
  // same hand identity through recoil and kneeling until the item drops.
  if (row === 'hit' || row === 'party' || row === 'defeat') {
    if (row === 'defeat') {
      const tilt = [16, 16, 42, 72, 90, 90, 90, 90][index];
      options.shield = [prone ? 86 : main[0], Math.min(126, main[1]), tilt];
    }
    if (!prone && !stowed) {
      options.weapon = [...off, row === 'defeat' ? [14, 11, 6, 2, -5][index] : 11];
      options.ranged = [...main, row === 'defeat' ? -7 : 8];
      options.bowAngle = row === 'defeat' ? 42 : 25;
    }
    return { torso, head, main: off, off: main, feet: [near, far], options };
  }
  return { torso, head, main, off, feet: [near, far], options };
}
function goldCenter(source, bounds) {
  let sumX = 0, sumY = 0, count = 0;
  for (let y = Math.floor(bounds.top + bounds.height * 0.46); y < bounds.top + bounds.height * 0.83; y += 1) {
    for (let x = bounds.left; x < bounds.left + bounds.width; x += 1) {
      const i = (y * source.info.width + x) * 4;
      const [r, g, b, a] = source.data.subarray(i, i + 4);
      if (a < 128 || r < 150 || g < 110 || g - b < 45 || r / Math.max(1, b) < 2.1 || g / r < 0.67) continue;
      sumX += x; sumY += y; count += 1;
    }
  }
  return count > 2 ? { x: sumX / count, y: sumY / count, count } : null;
}

// The unarmed cast study opens the forward palm on three keys. Carry the
// painted release fist across them, joining inside the leather cuff. The
// off hand still opens to cast. Only the grip patch is replaced, including
// its transparent margin so no stray fingers remain outside the hand.
async function applyCastGrip(frames, offset, grip) {
  const width = 30;
  const height = 28;
  const { source, targets } = grip;
  const patch = await sharp(frames[offset + source.frame].png)
    .extract({ left: source.x - 13, top: source.y - 14, width, height }).ensureAlpha().raw().toBuffer();
  for (const { frame, x, y } of targets) {
    const cell = frames[offset + frame];
    const { data, info } = await sharp(cell.png).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    for (let row = 0; row < height; row++) {
      const start = row * width * 4;
      patch.copy(data, ((y - 14 + row) * info.width + x - 13) * 4, start, start + width * 4);
    }
    cell.png = await sharp(data, { raw: info }).png().toBuffer();
  }
}

// The optional class action overlay keeps the 8 x 10 player texture contract.
// Each row uses the planted stance midpoint measured in the source drawings.
// Other cells stay transparent. Movement and reactions use the shared actor.
async function writeClassActions() {
  const definitions = [
    { family: 'fighter', file: 'player-fighter-action.png', rows: 2, offset: 0, scale: 0.358,
      roots: [218, 663, 1104, 1542, 210, 655, 1099, 1553] },
    { family: 'archer', file: 'player-ranged-action.png', rows: 4, offset: 0, scale: 0.55,
      roots: [161, 476, 789, 1102, 161, 476, 789, 1102] },
    { family: 'mage', file: 'player-ranged-action.png', rows: 4, offset: 8, scale: 0.55,
      grip: {
        source: { frame: 4, x: 127, y: 86 },
        targets: [{ frame: 2, x: 119, y: 88 }, { frame: 3, x: 120, y: 84 }, { frame: 5, x: 123, y: 86 }]
      },
      roots: [161, 476, 789, 1102, 161, 476, 789, 1102] }
  ];
  const sources = new Map();
  const frames = [];
  const output = 'img/project-starfall/animations/players/class-actions-v1.png';
  for (const def of definitions) {
    if (!sources.has(def.file)) {
      sources.set(def.file, await readActors(path.join(SOURCE, def.file), 4, def.rows));
    }
    const source = sources.get(def.file);
    for (const [index, rootX] of def.roots.entries()) {
      frames.push(await packCell(source, source.cells[index + def.offset], {
        scale: def.scale, rootX, baseline: 150
      }));
    }
  }
  // Share the first and final planted pose with movement, including the
  // head, hands and boots.
  const rest = await restCell(frames[8]);
  for (const row of definitions.keys()) {
    if (definitions[row].grip) await applyCastGrip(frames, row * 8, definitions[row].grip);
    frames[row * 8] = rest;
    frames[row * 8 + 7] = rest;
  }
  const target = path.join(ROOT, output);
  await writeAtlas(frames, target, 8, 10);
  const ledger = {
    output, sha256: sha256(target), originX: 80, groundY: 150, frameSize: 160,
    sources: [...sources.keys(), 'movement-poses.js'].map(file => ({ file, sha256: sha256(path.join(SOURCE, file)) })),
    actions: definitions
  };
  fs.writeFileSync(path.join(SOURCE, 'class-actions.json'), JSON.stringify(ledger, null, 2) + '\n');
}

async function main({ movementOnly = false } = {}) {
  if (!movementOnly) await writeClassActions();
  const cache = new Map(), frames = [], metadata = {};
  // A single approved back profile keeps the ladder facing stable. The
  // character's limbs and climbing reach are keyed independently of it.
  const rear = await readActors(path.join(SOURCE, 'player-idle-climb.png'), 4, 4);
  const back = await packCell(rear, rear.cells[8], { scale: 0.50, baseline: 150 });
  const movement = await movementFrames(back.png);
  const keys = path.join(SOURCE, 'movement-poses.js');
  for (const row of ROWS) {
    if (movement[row]) {
      frames.push(...movement[row]);
      metadata[row] = movement[row].map((_, index) => ({
        source: path.relative(ROOT, keys).replace(/\\/g, '/'),
        state: row, frame: index,
        registration: { originX: 80, groundY: 150, authoredBodyHeight: 140 }
      }));
      continue;
    }
    const [name, start, scale, protectedStudy] = SOURCES[row];
    const file = path.join(SOURCE, name);
    if (!cache.has(file)) cache.set(file, await readActors(file, 4, protectedStudy ? 2 : 4));
    const source = cache.get(file);
    metadata[row] = [];
    for (let index = 0; index < 8; index += 1) {
      const cell = source.cells[start + index];
      const buckle = goldCenter(source, cell.bounds);
      // The buckle fixes horizontal registration through reaching poses.
      // Prone poses use authored silhouette landmarks instead.
      let rootX = buckle ? buckle.x - 6 / scale : cell.bounds.left + cell.bounds.width * 0.50;
      if (row === 'defeat' && index >= 5) rootX = cell.bounds.left + cell.bounds.width * 0.5;
      const packed = await packCell(source, cell, { scale, rootX, baseline: 150 });
      frames.push(packed);
      metadata[row].push({ source: path.relative(ROOT, file).replace(/\\/g, '/'), sourceRect: cell.bounds, transform: packed.transform, buckle, registration: { originX: 80, groundY: 150, authoredBodyHeight: 140 } });
    }
  }
  const output = path.join(ROOT, 'img/project-starfall/animations/players/generic-player-sheet.png');
  await writeAtlas(frames, output, 8, 10);
  const portrait = path.join(ROOT, 'img/project-starfall/characters/generic-player.png');
  await sharp(frames[0].png).resize(320, 320).png().toFile(portrait);
  const foxOutput = path.join(ROOT, 'img/project-starfall/animations/pets/starfall-fox-sheet.png');
  const foxFile = path.join(SOURCE, 'starfall-fox.png');
  if (!movementOnly) {
    const fox = await readActors(foxFile, 6, 6);
    const foxFrames = [];
    for (const cell of fox.cells) foxFrames.push(await packCell(fox, cell, { scale: 0.61, rootX: cell.bounds.left + cell.bounds.width * 0.6, baseline: 148 }));
    await writeAtlas(foxFrames, foxOutput, 6, 6);
  }
  fs.writeFileSync(path.join(SOURCE, 'registration.json'), `${JSON.stringify(metadata, null, 2)}\n`);
  writeSockets();
  const record = file => ({ path: path.relative(ROOT, file).replace(/\\/g, '/'), sha256: sha256(file) });
  const ledger = {
    source: 'Keyed movement with fixed illustrated profiles. Original run, jump and strike studies preserved.',
    layout: 'player 8x10 cells160; pet6x6 cells160',
    outputs: [output, portrait, foxOutput].map(record),
    sources: [rear.file, path.join(SOURCE, 'player-run-study.png'), path.join(SOURCE, 'player-jump-fall.png'),
      ...cache.keys(), foxFile, keys, path.join(SOURCE, 'player-ranged-action.png')].map(record)
  };
  fs.writeFileSync(path.join(SOURCE, 'ledger.json'), `${JSON.stringify(ledger, null, 2)}\n`);
  console.log(movementOnly ? 'Exported player movement, portrait and sockets.' : 'Exported player, portrait, sockets and fox.');
}

function writeSockets() {
  const attachments = {};
  for (const row of ROWS) {
    attachments[row] = Array.from({ length: 8 }, (_, index) => poseAttachments(row, index));
  }
  const attachmentPath = path.join(ROOT, 'js/games/project-starfall/engine/equipment-attachments.js');
  let attachmentCode = fs.readFileSync(attachmentPath, 'utf8');
  const generated = '// BEGIN ILLUSTRATED PLAYER SOCKETS\nconst OVERHAUL_ATTACHMENTS = Object.freeze({\n' + ROWS.map((row) => `  ${row}: Object.freeze([\n` + attachments[row].map((pose) => `    A(${[pose.torso, pose.head, pose.main, pose.off, pose.feet, pose.options].map(JSON.stringify).join(', ')})`).join(',\n') + '\n  ])').join(',\n') + '\n});\n// END ILLUSTRATED PLAYER SOCKETS';
  if (attachmentCode.includes('// BEGIN ILLUSTRATED PLAYER SOCKETS')) attachmentCode = attachmentCode.replace(/\/\/ BEGIN ILLUSTRATED PLAYER SOCKETS[\s\S]*?\/\/ END ILLUSTRATED PLAYER SOCKETS/, generated);
  else attachmentCode = attachmentCode.replace('function getEquipmentAttachment(row, frame) {', `${generated}\n\nfunction getEquipmentAttachment(row, frame) {`);
  fs.writeFileSync(attachmentPath, attachmentCode);
}
if (require.main === module) {
  if (process.argv.includes('--sockets-only')) writeSockets();
  else if (process.argv.includes('--supplemental-actions')) require('./lib/starfall-action-sheets').writeSupplementalActions()
    .catch((error) => { console.error(error); process.exitCode = 1; });
  else (process.argv.includes('--class-actions') ? writeClassActions() : main({ movementOnly: process.argv.includes('--movement-only') }))
    .catch((error) => { console.error(error); process.exitCode = 1; });
}
module.exports = { main, goldCenter, poseAttachments };
