'use strict';

// Illustration masters for Starfall Verge. These draw articulated poses at 2x;
// the normal enemy importer handles packing, portraits and validation.
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const sharp = require('sharp');

const root = path.join(__dirname, '../asset-sources/project-starfall/overhaul-v1/enemies');
const ink = '#291929';
const gradients = {
  coat: ['ffe390', 'd88035', '914325', '502432'],
  fur: ['b05831', '864227', '4b2530', '341a2a'],
  cream: ['fffde2', 'ffedac', 'e99a59'],
  amber: ['ffffae', 'ffc31c', 'ee7513', 'a72e13'],
  leaf: ['e2fa49', '89c71e', '3b831f', '16502a'],
  shell: ['ffad4a', 'ff5530', 'c51d25', '730f2e'],
  velvet: ['5a5366', '383047', '221a2e', '151223'],
  wing: ['fffef5', 'fff7ba', 'ffc84a', 'f58323'],
  light: ['ffffff', 'fff887', 'ffbb14', 'ed5f13'],
  glass: ['fefefe', 'a3ffe6', '43d3b7', '116979']
};
const defs = Object.entries(gradients).map(([id, colors]) =>
  `<radialGradient id="${id}" cx=".33" cy=".13" r=".89">${colors.map((color, i) =>
    `<stop offset="${i / (colors.length - 1)}" stop-color="#${color}"/>`).join('')}</radialGradient>`).join('');

function paint(color) {
  return gradients[color] ? `url(#${color})` : color;
}

function line(d, fill, width = 3, stroke = ink) {
  return `<path d="${d}" fill="${paint(fill)}" stroke-width="${width}" stroke="${width ? stroke : 'none'}"/>`;
}

function oval(x, y, rx, ry, color, width = 0, stroke = ink) {
  return `<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${paint(color)}" stroke="${width ? stroke : 'none'}" stroke-width="${width}"/>`;
}

function group(transform, art) {
  return `<g transform="${transform}">${art}</g>`;
}

function spark(x, y, r, color = '#fffbd2') {
  return group(`translate(${x} ${y}) scale(${r / 10})`, line('M0 -11 Q2 -2 9 0 Q2 2 0 11 Q-2 2 -9 0 Q-2 -2 0 -11Z', color, 0));
}

function eye(x, y, shut, fierce, size = 1) {
  const art = shut ? line('M-6 2 Q-1 -4 6 1', 'none', 3.4)
    : oval(0, 0, 6.6, 9, '#201621', 1.7, '#170f1e') + oval(0, 4.5, 4.1, 3.3, '#ad5023') +
      oval(-2, -3.7, 3.4, 3.6, '#fffff5') + oval(2.5, 4.5, 1.6, 1.5, '#ffe169') +
      (fierce ? line('M-9 -12 L7 -5', 'none', 4.2) : '');
  return group(`translate(${x} ${y}) scale(${size})`, art);
}

function leaf(x, y, angle, size = 1) {
  return group(`translate(${x} ${y}) rotate(${angle}) scale(${size})`,
    line('M0 0 Q-17 -3 -23 -24 Q7 -20 0 0Z', 'leaf', 2.6) +
    line('M0 0 L-15 -16 Q-5 -11 0 0', '#28612d', 0) +
    line('M-18 -21 Q-7 -19 -4 -14 L-14 -17Z', '#eeff95', 0));
}

// Key poses, each in six chronological columns. Motion stays relative to
// the floor or the moth's hover pivot. Feet are solved independently below.
function pose(row, i) {
  const cycle = i * Math.PI / 3;
  const [dx, dy, pitch, gesture] = [
    [[0, 0, 0, 0, 0, 0], [0, -1.3, -2.5, -1.4, 0, 1], [0, 0, 0, 0, 0, 0], [0, -4, -7, -3, 2, 5]],
    [[0, 0, 0, 0, 0, 0], [1, -4, -1, 2, -3, 0], [0, 0, 0, 0, 0, 0], [8, -6, -10, 5, -4, 0]],
    [[0, -2, -4, -6, -7, -8], [1, 3, 6, 8, 9, 10], [2, 4, 6, 8, 9, 10], [4, 10, 19, 29, 36, 40]],
    [[-7, -3, 4, 7, 3, 0], [9, 6, 1, -3, 2, 0], [9, 8, 4, -5, -3, 0], [37, 28, 22, 15, -12, -3]],
    [[-1, -4, -5, 6, 2, 0], [0, -3, -6, -2, 3, 0], [-3, -9, -13, 3, 5, 0], [-4, -10, -16, 15, 7, 2]],
    [[0, 0, 0, 0, 0, 0], [3, 7, 0, -7, -3, 0], [2, 5, -3, -10, -6, 0], [6, 15, -5, -20, -12, -2]],
    [[-4, -9, -7, -4, -1, 0], [-2, -6, -2, 5, 3, 0], [-6, -15, -10, 2, 4, 0], [-9, -18, -2, 13, 7, 1]],
    [[-2, -5, -4, -2, 1, 2], [-4, -7, 1, 7, 11, 15], [-4, -12, -5, 6, 9, 11], [-6, -15, 6, 19, 32, 46]]
  ][row].map(track => track[i]);
  return {
    row, i, dx, dy, pitch, gesture, cycle,
    shut: row === 7 || (row === 6 && i < 4) || (row === 0 && i === 4),
    fierce: row === 2 || (row === 3 && i < 4)
  };
}

// Glassback has two pairs of hooves, mobile ears and overlapping resin plates.
function glassback(p) {
  const { dx, dy, pitch, gesture, cycle, row, i } = p;
  const step = (fore, near) => {
    const phase = cycle + (fore !== near ? Math.PI : 0);
    const stride = row === 1 ? 11 : row === 3 ? 8 : 0;
    const x = (fore ? 94 : 47) + (near ? -5 : 11);
    const knee = x + dx + Math.cos(phase) * stride;
    const y = 149 - Math.max(0, Math.sin(phase)) * stride * 0.84 - (row === 7 ? i : 0);
    return line(`M${x + dx - 11} ${115 + dy} Q${knee - 12} ${y - 15} ${knee - 7} ${y - 1} Q${knee + 1} ${y + 1} ${knee + 10} ${y - 1} L${knee + 8} ${y - 9} L${x + dx + 11} ${116 + dy}Z`, near ? 'fur' : '#422332') +
      line(`M${knee - 8} ${y - 8} l6 2 5 -3 5 1 3 7 Q${knee} ${y + 1} ${knee - 7} ${y - 1}Z`, 'velvet', 2);
  };
  const plate = (x, y, angle, scale) => group(`translate(${x} ${y}) rotate(${angle}) scale(${scale})`,
    line('M-16 3 Q-21 -15 -13 -27 L-1 -35 Q7 -36 16 -22 Q22 -10 15 5Z', 'amber') +
    line('M-17 -6 L-13 -26 L-2 -33 L-7 -17Z', '#fff899', 0) +
    line('M-8 -16 L-2 -33 L13 -23 L10 -14Z', '#ffde44', 0) +
    line('M-10 1 L-6 -16 L11 -14 L5 -3Z', '#e7800c', 0) +
    line('M-16 -8 L-7 -17 L11 -14 L15 -21', 'none', 1.6, '#fffab4') +
    spark(-7, -18, 5));
  const tail = group(`rotate(${gesture * 0.7 + Math.sin(cycle) * 9} 36 105)`,
    line('M36 110 Q15 108 17 91 Q20 80 28 86 Q33 95 22 94', 'none', 8) +
    line('M36 110 Q15 108 17 91 Q20 80 28 86 Q33 95 22 94', 'none', 3.5, '#ef9445'));
  const body = line('M28 126 Q20 108 32 94 Q45 76 77 81 C104 80 118 109 107 133 Q90 149 52 139 Q35 136 28 126Z', 'coat') +
    line('M29 113 Q39 128 64 125 L56 119 Q86 126 92 109 L106 133 Q77 149 41 134 Q31 129 29 113Z', '#833d2e', 0) +
    line('M29 108 Q24 87 47 74 Q74 58 98 86 L93 100 L73 115 L76 106 L55 117 L58 109 Q44 115 29 108Z', 'fur', 2.5) +
    plate(47, 103, -43 - gesture / 3, 0.78) + plate(60, 88, -28 - gesture / 3, 0.94) +
    plate(82, 84, -9 - gesture / 2, 1.04) + plate(65, 105, -16 - gesture / 3, 0.83) +
    leaf(88, 81, 1 - gesture, 0.95) + leaf(88, 81, 49 - gesture, 0.94);
  const face = group(`rotate(${pitch * 0.6} 97 109)`,
    line('M110 92 Q119 65 131 70 Q130 94 120 101Z', 'fur') +
    line('M78 110 Q76 86 98 81 C122 75 132 94 131 108 Q140 129 119 136 Q94 145 81 130 L75 133 L77 124 L69 125Z', 'coat') +
    line('M81 115 Q92 112 108 121 Q120 107 132 112 L130 127 Q117 140 95 135 L82 127Z', 'cream', 0) +
    line('M103 84 Q107 89 101 94 Q115 93 115 84Z', '#ffe294', 0) +
    group(`rotate(${-gesture - Math.sin(cycle) * 5} 90 92)`,
      line('M80 100 Q65 89 66 67 Q83 65 97 86 Q98 93 92 97Z', 'fur') +
      line('M81 94 Q72 87 72 74 Q88 81 90 90 L84 86Z', '#ffac77', 0)) +
    eye(100, 106, p.shut, p.fierce) + eye(124, 102, p.shut, p.fierce, 0.72) +
    oval(93, 116, 5, 2, '#e88859') +
    line('M106 128 Q98 130 97 119 Q104 123 110 120Z', '#fffbd2', 2) +
    group('rotate(-9 124 119)', oval(124, 119, 17, 12, '#f38c62', 2.8) +
      oval(126, 116, 13.5, 7.8, '#ffb481') + oval(121, 118, 2.6, 4.6, '#57212b') +
      oval(132, 118, 2.2, 4.2, '#57212b') + oval(121, 111, 4, 1.45, '#fff1be')));
  const sink = row === 7 ? i * 1.85 : Math.max(0, dy - 5) * 0.75;
  const torso = group(`translate(${dx} ${dy - sink}) rotate(${pitch * 0.45} 76 111)`, tail + body + face);
  return step(false, false) + step(true, false) + step(false, true) + step(true, true) + torso;
}

function feeler(x, y, angle, length, color) {
  const stem = `M0 0 Q-4 -${length * 0.86} -16 -${length}`;
  return group(`translate(${x} ${y}) rotate(${angle})`,
    line(stem, 'none', 5) + line(stem, 'none', 1.5, '#9e6746') +
    oval(-16, -length, 6.5, 7.5, color, 2.5) + oval(-18, -length - 3, 2, 2, '#ffffbe'));
}

// The two alternating tripods keep three points of contact under the shell.
function skitter(p) {
  const { dx, dy, pitch, gesture, cycle, row, i } = p;
  const legs = near => [-1, 0, 1].map(j => {
    const phase = cycle + ((j === 0) !== near ? Math.PI : 0);
    const stride = row === 1 ? 10 : row === 3 ? 7 : 0;
    const knee = 66 + j * 30 + dx + (near ? -5 : 9) + Math.cos(phase) * stride;
    const y = 145 - Math.max(0, Math.sin(phase)) * stride - (row === 7 ? i : 0);
    const x = knee + j * 10;
    const leg = `M${66 + j * 21 + dx} ${120 + dy} Q${knee} ${116 + dy} ${knee} ${130 + dy} L${x} ${y}`;
    return line(leg, 'none', 9) + line(leg, 'none', 4, near ? '#995039' : '#492e34') +
      oval(x + 1, y, 8, 4.5, 'velvet', 2);
  }).join('');
  const shell = oval(66, 115, 49, 21, 'velvet', 3) +
    line('M14 111 C14 75 40 60 67 64 Q102 65 105 114 Q99 130 56 129 Q15 128 14 111Z', 'shell', 3.5) +
    line('M15 108 Q23 126 64 123 L94 115 Q70 135 28 122 Q17 119 15 108Z', '#ffb63a', 0) +
    line('M19 90 Q35 61 63 68 Q40 74 25 98Z', '#ffd897', 0) +
    oval(39, 103, 10, 10.5, 'velvet') + oval(65, 84, 9, 7, 'velvet') +
    oval(66, 111, 6, 6.7, 'velvet') + oval(42, 79, 7, 3.8, '#ffebcd') +
    spark(33, 85, 6, '#fffcea');
  const collar = leaf(88, 117, -32 - gesture, 0.97) + leaf(84, 104, 6 - gesture, 1.18) +
    leaf(88, 100, 48 - gesture, 1.15) + leaf(95, 121, -66 - gesture * 0.3, 0.78);
  const head = group(`rotate(${pitch * 0.54} 105 106)`,
    feeler(98, 91, 9 - gesture + 9 * Math.sin(cycle), 29, 'amber') +
    feeler(115, 90, 58 + gesture + 8 * Math.cos(cycle), 25, 'amber') +
    line('M86 117 Q80 104 90 91 C103 74 130 82 134 100 Q146 127 120 132 Q92 138 86 117Z', 'velvet') +
    line('M90 101 Q99 81 119 87 Q101 89 90 101Z', '#898293', 0) +
    oval(113, 113, 23, 16, 'cream') + eye(105, 109, p.shut, p.fierce, 0.92) +
    eye(127, 108, p.shut, p.fierce, 0.74) + oval(98, 118, 4, 2, '#eb8961') +
    line('M112 119 Q116 122 121 118 Q119 126 112 119Z', ink, 1.3) +
    group(`rotate(${p.fierce ? 15 : 0} 111 126)`, line('M104 126 Q107 136 119 129 Q114 142 102 136 Q96 132 104 126Z', 'amber', 2.1)));
  const arch = group(`translate(${dx} ${Math.min(6, dy)}) rotate(${pitch * 0.37} 74 115)`, shell + collar + head);
  return legs(false) + legs(true) + arch;
}

// Lantern wings hinge at the thorax. The paired upper wings lead the stroke,
// then the trailing scallops fold in and spread for the next beat.
function lantern(p) {
  const { row, i, dx, dy, pitch, cycle, gesture } = p;
  const flap = [
    [0, 11, 23, 14, -2, -9], [-5, 19, 44, 29, 4, -9],
    [4, 12, 24, 33, 39, 43], [39, 30, -3, -9, 8, 4],
    [9, 24, 41, -7, 16, -2], [5, -8, 23, 42, 18, 1],
    [8, -10, 4, 29, 13, -4], [21, 9, 0, -11, -24, -37]
  ][row][i];
  const wing = (near, tilt) => group(near ? `translate(74 79) rotate(${-tilt})`
    : `translate(92 76) scale(-0.86 0.9) rotate(${-tilt - 4})`,
  group(`rotate(${tilt * 0.48})`, line('M2 0 Q-36 -7 -52 21 Q-51 33 -42 33 Q-41 45 -32 42 L-35 55 Q-13 52 3 5Z', 'wing') +
    line('M-43 18 Q-33 13 -9 8 L-38 30Z', '#ffb01b', 0) +
    oval(-33, 24, 6, 8, 'glass', 2.5, '#914330')) +
    line('M2 5 C-21 15 -52 -3 -57 -36 Q-59 -52 -44 -47 Q-7 -39 2 -5Z', 'wing', 3.4) +
    line('M-55 -34 Q-43 0 -6 4 Q-51 -1 -55 -34Z', '#b9591b', 0) +
    line('M-53 -42 Q-30 -43 -9 -17 Q-33 -33 -53 -42Z', '#fffffa', 0) +
    line('M-51 -30 Q-24 -18 -9 -4 Q-37 -11 -51 -30Z', '#ffad22', 0) +
    oval(-39, -25, 9, 10, '#cc651a', 2.2, '#913a25') +
    oval(-39, -26, 6, 7.5, 'glass') + spark(-39, -27, 5) + oval(-25, -11, 4, 3, '#fffbd7'));
  const core = group(`rotate(${gesture * 0.6} 80 84)`,
    line('M79 76 Q43 86 59 114 Q68 126 76 133 Q103 125 103 103 Q103 85 79 76Z', 'amber', 3.8) +
    oval(78, 104, 18, 21, 'light', 2.2, '#df6d12') +
    line('M65 107 Q67 119 79 121 Q97 105 84 90 Q94 103 78 115Z', '#fff887', 0) +
    spark(76, 104, p.fierce ? 16 : 11, '#fff') +
    line('M67 123 Q77 127 89 121 L76 134Z', 'velvet', 2.5));
  const head = feeler(85, 55, -6 - gesture * 0.6 + 6 * Math.sin(cycle), 23, 'leaf') +
    feeler(99, 55, 62 + gesture * 0.6 + 6 * Math.cos(cycle), 22, 'leaf') +
    line('M63 80 Q49 79 53 68 L60 67 C58 49 72 41 83 43 L79 37 Q99 34 109 50 Q122 58 117 74 L122 74 Q117 93 97 92 L87 97 Q68 95 63 80Z', 'cream') +
    line('M72 74 Q66 65 77 56 Q90 61 99 53 Q112 51 115 68 Q114 85 92 85 Q76 86 72 74Z', 'velvet', 2.5) +
    [85, 106].map(x => p.shut ? line(`M${x - 4} 70 l4 -3 4 2`, 'none', 3, '#ffe873') :
      oval(x, 69, x === 85 ? 4.8 : 3.9, 7.2, 'light') + oval(x - 1, 66, 2, 2, '#fff')).join('') +
    spark(92, 51, 7, '#ffc217') + oval(77, 91, 6, 8, 'cream', 2) + oval(103, 89, 5, 7, 'cream', 2);
  const fall = row === 7 ? i * 0.65 : 0;
  return group(`translate(${dx * 0.6} ${dy + fall}) rotate(${pitch * 0.52} 85 78)`,
    wing(false, flap) + core + wing(true, flap) + head);
}

async function draw(fileId, illustrate) {
  const floating = fileId === 'rift-lantern';
  const folder = path.join(root, fileId);
  const file = path.join(folder, 'source.json');
  const frames = {};
  const cells = [];
  for (let row = 0; row < 8; row += 1) {
    for (let i = 0; i < 6; i += 1) {
      const left = i * 190 + 15;
      const top = row * 190 + 15;
      frames[cells.length] = { anchor: { x: (left + 80) * 2, y: (top + (floating ? 80 : 150)) * 2 } };
      cells.push(group(`translate(${left} ${top})`, illustrate(pose(row, i))));
    }
  }
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="2280" height="3040" viewBox="0 0 1140 1520"
    stroke-linecap="round" stroke-linejoin="round"><defs>${defs}</defs>${cells.join('')}</svg>`;
  const bytes = await sharp(Buffer.from(svg)).png().toBuffer();
  const sourceSha256 = crypto.createHash('sha256').update(bytes).digest('hex');
  const previous = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : {};
  const config = {
    schema: 'starfall-enemy-source-v1', fileId, source: 'source.png', sourceSha256,
    generator: 'build/illustrate-project-starfall-verge.js',
    requestedGrid: { columns: 6, rows: 8 },
    actualDimensions: { width: 2280, height: 3040, hasAlpha: true },
    floating, sharedScale: 0.46, frames,
    visualReview: previous.sourceSha256 === sourceSha256 ? previous.visualReview : { status: 'pending' },
    registrationReview: previous.sourceSha256 === sourceSha256 ? previous.registrationReview : undefined,
    import: {
      output: `img/project-starfall/animations/enemies/${fileId}-sheet.png`,
      portrait: `img/project-starfall/enemies/${fileId}.png`, portraitFrame: 0
    }
  };
  fs.mkdirSync(folder, { recursive: true });
  fs.writeFileSync(path.join(folder, config.source), bytes);
  fs.writeFileSync(file, JSON.stringify(config, null, 2) + '\n');
}

// Pass --items <file.png> to draw the two-cell master for the items-verge
// batch. The shared icon importer owns the individual 64px exports.
function drawMaterials(file) {
  const chip = group('rotate(23 80 80)',
    line('M37 72 L57 37 L89 27 L119 51 L124 94 L99 127 L58 132 L35 110Z', 'amber', 5) +
    line('M38 73 L59 39 L87 31 L72 57 L54 88 L41 106Z', '#fff78b', 0) +
    line('M75 56 L89 31 L116 52 L106 67Z', '#ffdb2d', 0) +
    line('M38 109 L55 90 L82 106 L99 125 L59 129Z', '#ffae0c', 0) +
    line('M85 106 L108 69 L121 94 L99 125Z', '#d2520b', 0) +
    line('M39 109 L54 88 L73 56 L106 68 L84 106 L54 88 M89 30 L73 56 L57 40 M106 68 L118 52 M84 106 L99 126', 'none', 2.6, '#fffbd0') +
    spark(82, 80, 16) + spark(56, 57, 9, '#fff') + oval(96, 53, 4, 4, '#fffef7'));
  const core = group('translate(160 0)',
    line('M79 41 Q33 44 34 85 Q33 116 78 135 Q125 117 125 85 Q124 43 79 41Z', 'amber', 5) +
    oval(79, 85, 35, 36, 'light', 3, '#a2470a') +
    line('M50 94 Q60 111 73 112 Q95 114 109 96 Q96 120 77 117 Q59 115 50 94Z', '#fffebc', 0) +
    spark(80, 84, 24, '#fff') + oval(58, 69, 6, 4, '#fffef4') +
    leaf(79, 53, -34, 1.43) + leaf(82, 53, 121, 1.44) + leaf(81, 56, 47, 1.1) +
    line('M64 122 Q80 126 96 122 L83 138 L75 138Z', 'coat', 3.6));
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="320" viewBox="0 0 320 160"
    stroke-linecap="round" stroke-linejoin="round"><defs>${defs}</defs>${chip}${core}</svg>`;
  return sharp(Buffer.from(svg)).png().toFile(file);
}

async function main() {
  if (process.argv[2] === '--items') {
    if (!process.argv[3]) throw new Error('Specify a PNG output file for the icon master.');
    await drawMaterials(process.argv[3]);
    return;
  }
  await Promise.all([draw('glassback', glassback), draw('fault-skitter', skitter), draw('rift-lantern', lantern)]);
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
