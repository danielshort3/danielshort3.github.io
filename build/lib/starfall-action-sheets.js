'use strict';

// Build supplementary actions from the same fixed-size head, a jointed
// costume and the equipment rig's keyframes. No per-frame box fitting.
const fs = require('node:fs');
const path = require('node:path');
const sharp = require('sharp');
const { readActors, packCell, writeAtlas, sha256 } = require('./starfall-overhaul-images');
const root = path.resolve(__dirname, '../..');
const masters = 'asset-sources/project-starfall/overhaul-v1/players';
const { signatures, aerial, legs } = require(path.join(root, masters, 'action-poses.js'));
const movement = require(path.join(root, masters, 'movement-poses.js'));
const folder = 'img/project-starfall/animations/players';
const profileSource = `${masters}/player-ranged-action.png`;
const ink = '#290f09';

// Forward kinematics for the spine, two-segment limbs to the authored
// hands and boots. The grip centres never depend on visible equipment.
function pose(row, frame, air) {
  if (row.keys[frame] === 'rest') {
    const body = movementPose('idle', 0);
    const [torso, head, near, far, feet, options] = body.sockets;
    if (row.family === 'fighter') return body;
    const angle = row.family === 'archer' ? options.bowAngle : options.ranged[2];
    return { ...body, sockets: [torso, head, far, near, feet, { weapon: [...far, angle] }] };
  }
  const [x, y, lean, mx, my, ox, oy, angle, gesture] = row.keys[frame];
  const rad = lean * Math.PI / 180;
  const along = (u, v) => [Math.round(x + u * Math.cos(rad) - v * Math.sin(rad)),
    Math.round(y + u * Math.sin(rad) + v * Math.cos(rad))];
  const neck = along(0, -28);
  const head = [Math.round(neck[0] + 3 + lean * .28), neck[1] - 36, Math.round(lean * .32)];
  const torso = [...along(0, -15), 30, 34, lean];
  // Step out to the authored stance, then bring the boots back in.
  const [left, right] = (row.stance || []).map((ankle, i) => frame === 1 || frame === 6
    ? Math.round((ankle + movement.idle[0].legs[i][2]) / 2) : ankle);
  const crouch = Math.max(0, y - 104);
  const [kx, ky, ax, ay, roll, fx, fy, bx, by, tilt] = air ? legs[frame] : [
    (x + left) / 2 - 5 - crouch * .34, 121 + crouch * .35, left, 138, 0,
    (x + right) / 2 + 5 + crouch * .48, 121 + crouch * .2, right, 138, 0
  ];
  const feet = [[ax, ay, roll], [bx, by, tilt]];
  const main = [mx, my];
  const off = [ox, oy];
  const melee = row.family === 'fighter';
  const far = [along(9, -21), melee ? off : main, melee ? gesture : null];
  const near = [along(-9, -21), melee ? main : off, melee ? null : gesture];
  return { x, y, lean, far, near, gesture, head, knees: [[kx, ky], [fx, fy]], feet,
    sockets: [torso, head, main, off, feet, { weapon: [mx, my, angle] }] };
}

const gradients = {
  linen: ['#bb8e76', '#edd0b7', '#fff9ed', '#fff0e1'],
  leather: ['#27100b', '#583021', '#864d32', '#492519'],
  cuff: ['#442416', '#8a5134', '#a05d3b', '#572a1b'],
  trouser: ['#160f12', '#302020', '#402724', '#20171a'],
  skin: ['#854122', '#db874c', '#ffcc91', '#ffe0b8']
};

function defs(face, rear) {
  const outline = rear
    ? 'M32 16H104V43L100 51L97 58L96 70L84 78L63 84H32Z'
    : 'M40 5H125V79H80L77 75L64 76H40Z';
  const profile = rear ? 'x="32" y="16" width="72" height="68"' : 'x="40" y="5" width="85" height="74"';
  return `<defs>
    ${Object.entries(gradients).map(([id, colors]) => `<linearGradient id="${id}" x1="0" y1=".65" x2="1" y2=".35">
      ${colors.map((color, i) => `<stop offset="${i / 3}" stop-color="${color}"/>`).join('')}
    </linearGradient>`).join('')}
    <clipPath id="hair"><path d="${outline}"/></clipPath>
    <g id="head" clip-path="url(#hair)"><image ${profile} xlink:href="data:image/png;base64,${face}"/></g>
    <g id="boot">
      <path fill="url(#leather)" d="M-9 -11L8 -11L9 0 Q18 3 17 9 Q16 12 -9 11 Q-12 9 -9 -11Z"/>
      <path fill="url(#cuff)" d="M-10 -13 Q0 -10 9 -13L10 -6 Q2 -3 -11 -5Z"/>
      <path fill="none" stroke="#c17b50" stroke-width=".9" d="M-6 -11Q2 -9 7 -11M5 1Q12 1 14 5"/>
      <path fill="#321b13" d="M-10 8 Q2 10 17 8 L16 11 L-10 11Z"/>
    </g>
  </defs>`;
}

function segment(a, b, width, color) {
  const line = `x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}"`;
  return `<line ${line} stroke-width="${width + 3.4}"/><line ${line} stroke="${color}" stroke-width="${width}"/>
    <line ${line} stroke="#ffd0a6" stroke-opacity=".11" stroke-width="${width * .45}"/>`;
}

function leg(p, i) {
  const [x, y, angle] = p.feet[i];
  const k = p.knees[i];
  const hip = [p.x + (i ? 8 : -8), p.y + 6];
  return `${segment(hip, k, 17, '#331f1d')}${segment(k, [x, y - 2], 14, '#3c251f')}
    <use xlink:href="#boot" transform="translate(${x} ${y}) rotate(${angle})${p.rear && !i ? ' scale(-1 1)' : ''}"/>`;
}

function shirt({ x, y, lean, rise = 0, rear }) {
  if (rear) return `<g transform="translate(${x} ${y})">
    <path fill="url(#trouser)" d="M-16 -4H16L15 8Q0 12 -15 8Z"/>
    <path fill="url(#linen)" d="M-17 3L-16 -23Q-6 -37 15 -26L17 3Q1 7 -17 3Z"/>
    <path fill="url(#leather)" d="M-16 -8 Q-2 -4 16 -8L16 0 Q0 4 -16 0Z M-14 -24L10 -7L15 -10L-10 -28Z"/>
  </g>`;
  return `<g transform="translate(${x} ${y}) rotate(${lean})">
    <path fill="url(#trouser)" d="M-14 -2H13L16 10 Q1 13 -16 10Z"/>
    <g transform="scale(1 ${1 + rise / 32})">
    <path fill="url(#linen)" d="M-16 4L-14 -5Q-22 -34 0 -31 Q16 -31 13 -9 L15 4Q1 7 -16 4Z"/>
    <path fill="#b48563" stroke="none" d="M-13 -19L-11 -7 L4 -8L-7 -13 L-9 -23Z"/>
    <path fill="url(#skin)" d="M-9 -33L8 -32L6 -20L2 -17L-6 -25Z"/>
    <path fill="none" stroke="#5e301d" stroke-width="4" d="M-9 -28L3 -17L10 -26 M3 -17V-3"/>
    </g>
    <path fill="url(#leather)" d="M-16 -7 Q-4 -4 14 -7L15 1 Q2 4 -16 1Z"/>
    <rect x="0" y="-6" width="9" height="8" rx="1.4" stroke="#7a430e" fill="#ffd262"/>
    <path stroke="#ffeda6" stroke-width=".8" fill="#683718" d="M2 -4H7V0H2Z"/>
  </g>`;
}

function limb([start, end, gesture, elbow], near) {
  const [sx, sy] = start;
  const [x, y] = end;
  const dx = x - sx;
  const dy = y - sy;
  const distance = Math.max(1, Math.hypot(dx, dy));
  const bend = Math.min(14, Math.sqrt(Math.max(0, 19 * 19 - distance * distance / 4)));
  const sign = near ? (dy < 0 && dx > 0 ? 1 : -1) : 1;
  const ex = elbow ? elbow[0] : (x + sx) / 2 + sign * dy * bend / distance;
  const ey = elbow ? elbow[1] : (y + sy) / 2 - sign * dx * bend / distance;
  const angle = (a, b) => Math.atan2(b, a) * 180 / Math.PI;
  const arm = angle(ex - sx, ey - sy);
  const grip = angle(x - ex, y - ey);
  const fingers = gesture === 'point' ? '<path d="M3 -4L16 -4Q19 -2 16 0L4 1"/>'
    : gesture === 'open' ? '<path d="M-5 -3L-7 -10 Q-4 -12 -1 -6L5 -12Q8 -12 6 -5L12 -8Q16 -6 9 -2L14 0Q16 3 8 3L10 7Q9 10 2 5Z"/>' : '';
  return `${segment(start, [ex, ey], 13, '#ecaa72')}${segment([ex, ey], end, 12, '#fac289')}
    <g transform="translate(${sx} ${sy}) rotate(${arm})">
      <path fill="url(#linen)" d="M-7 -4Q-4 -13 12 -8L13 8Q-5 13 -7 4Z"/>
      <path fill="none" stroke="#af7855" d="M10 -7Q8 0 10 7"/>
    </g>
    <g transform="translate(${x} ${y}) rotate(${grip})">
      <path fill="url(#leather)" d="M-15 -8Q-9 -10 -3 -8V8Q-9 10 -15 8Z"/>
      <path fill="none" stroke="#aa704b" stroke-width=".9" d="M-13 -6L-5 -6"/>
    </g>
    <g transform="translate(${x} ${y}) scale(${gesture === 'open' && dx < 0 ? -1 : 1} 1)" fill="url(#skin)">
      ${fingers}
      <path d="M-7 -3Q-4 -9 3 -6 Q9 -4 7 3 Q5 9 -3 6 Q-9 5 -7 -3Z"/>
      <path d="M0 -4 Q4 -4 5 0 M4 4 L3 2 M0 5 L0 3" fill="none" stroke="#b86b3b" stroke-width="1"/>
    </g>`;
}

function draw(p, face) {
  const [hx, hy, tilt] = p.head;
  const blink = p.blink ? `<path stroke="none" fill="#ffd2a3" d="M87 55Q90 51 97.5 55L98 66H87Z M102.5 56L106 54L106 65H102Z"/>
    <path d="M89 60Q93 62 97 60 M103 60L106 60" fill="none" stroke="#41231e" stroke-width="1.5"/>` : '';
  const head = `<g transform="translate(${hx} ${hy}) rotate(${tilt}) translate(${p.rear ? '-70 -47' : '-83 -40'})">
    <use xlink:href="#head"/>${blink}
  </g>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
    width="640" height="640" viewBox="0 0 160 160" stroke="${ink}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round">
    ${defs(face, p.rear)}${leg(p, 1)}${leg(p, 0)}${limb(p.far, false)}${p.rear ? limb(p.near, true) : ''}${shirt(p)}
    ${head}${p.rear ? '' : limb(p.near, true)}
  </svg>`;
}

function movementPose(state, frame) {
  const key = movement[state][frame];
  const { belt: [x, y, lean], head, near, far, blade, legs, rear, blink, rise = 0 } = key;
  const knees = legs.map(([kx, ky]) => [kx, ky]);
  const feet = legs.map(([, , ax, ay, tilt]) => [ax, ay, tilt]);
  const torso = [x + Math.round(lean / 4), y - 15 - Math.round(rise / 2), 30, 34, lean];
  // Keep the arm on its own side of the torso even when the forearm
  // crosses shoulder height. On a ladder the bent elbows point outward.
  const arm = (hand, side) => {
    const shoulder = [x + Math.round(lean / 3) + side * 10, y - 21 - rise];
    const elbow = rear
      ? [x + side * 31, (shoulder[1] + hand[1]) / 2 + 6]
      : [(hand[0] + shoulder[0]) / 2 - 7, (shoulder[1] + hand[1]) / 2 + 7];
    return [shoulder, hand, null, elbow];
  };
  const options = rear
    ? { weapon: [64, y - 42, 78], weaponMode: 'stowed', shield: [80, y - 15, 0] }
    : { weapon: [...near, blade], weaponMode: 'held', ranged: [...far, state === 'idle' ? 8 : -7], bowAngle: 25 };
  return {
    x, y, lean, head, near: arm(near, -1), far: arm(far, 1), knees, feet, rear, blink, rise,
    sockets: [torso, head, near, far, feet, options]
  };
}

async function profile(cell) {
  // Pack the original archer study directly. Using the exported rest cell
  // would resample this profile on every subsequent build.
  if (!cell) {
    const master = await readActors(path.join(root, profileSource), 4, 4);
    cell = await packCell(master, master.cells[0], { scale: 0.55, rootX: 161, baseline: 150 });
  }
  const packed = await sharp({ create: { width: 160, height: 160, channels: 4, background: '#00000000' } })
    .composite([{ input: cell.png }]).png().toBuffer();
  return (await sharp(packed).extract({ left: 40, top: 5, width: 85, height: 74 })
    .png().toBuffer()).toString('base64');
}

async function restCell(archerStudy) {
  return sharp(Buffer.from(draw(movementPose('idle', 0), await profile(archerStudy)))).resize(160, 160).png().toBuffer();
}

async function movementFrames(back) {
  const front = await profile();
  const rear = (await sharp(back).extract({ left: 32, top: 16, width: 72, height: 68 })
    .png().toBuffer()).toString('base64');
  const result = {};
  for (const [state, keys] of Object.entries(movement)) {
    if (keys.length !== 8) throw new Error(`Expected eight movement poses for ${state}`);
    result[state] = [];
    for (const index of keys.keys()) {
      const p = movementPose(state, index);
      const png = await sharp(Buffer.from(draw(p, p.rear ? rear : front))).resize(160, 160).png().toBuffer();
      result[state].push({ png });
    }
  }
  return result;
}

async function writeSupplementalActions() {
  const face = await profile();
  const ledger = {
    source: profileSource, sourceSha256: sha256(path.join(root, profileSource)),
    keys: ['action-poses.js', 'movement-poses.js'].map(file => ({ file, sha256: sha256(path.join(root, masters, file)) })),
    cell: 160, originX: 80, groundY: 150, sheets: []
  };
  const sockets = [];
  for (const [name, rows] of [['signature', signatures], ['aerial', aerial]]) {
    const output = `${folder}/${name}-actions-v1.png`;
    const frames = [];
    for (const [id, row] of rows.entries()) {
      const key = row.skill || `air_${row.family}`;
      const poses = row.keys.map((_, index) => pose(row, index, name === 'aerial'));
      if (poses.length !== 8) throw new Error(`Missing key for ${key}`);
      sockets.push(`  ${key}: actionTrack('${row.family}', ${id}, ${!!row.relaxedBow}, [\n${poses.map(p => `    A(...${JSON.stringify(p.sockets)})`).join(',\n')}\n  ])`);
      for (const p of poses) frames.push(await sharp(Buffer.from(draw(p, face))).resize(160, 160).png().toBuffer());
    }
    const file = path.join(root, output);
    await writeAtlas(frames, file, 8, 10);
    ledger.sheets.push({ output, sha256: sha256(file), rows: rows.map(row => row.skill || `air_${row.family}`) });
  }
  const file = path.join(root, 'js/games/project-starfall/engine/equipment-attachments.js');
  const src = fs.readFileSync(file, 'utf8');
  const region = /\/\/ BEGIN SUPPLEMENTAL ACTIONS[\s\S]*?\/\/ END SUPPLEMENTAL ACTIONS/;
  if (!region.test(src)) throw new Error('Missing supplemental attachment section');
  fs.writeFileSync(file, src.replace(region, `// BEGIN SUPPLEMENTAL ACTIONS\nconst ACTION_TRACKS = Object.freeze({\n${sockets.join(',\n')}\n});\n// END SUPPLEMENTAL ACTIONS`));
  fs.writeFileSync(path.join(root, masters, 'supplemental-actions.json'), JSON.stringify(ledger, null, 2) + '\n');
}

module.exports = { writeSupplementalActions, movementFrames, movementPose, restCell };
