'use strict';

// Native movement tracks in the 160 px player cells. The belt stays on
// x=80. The near arm carries a blade and the far arm supports a shield,
// staff or bow. All drawings and equipment use these same joints.
const standing = [[64, 122, 64, 138, 0], [99, 122, 97, 138, 0]];

function key(y, lean, hx, hy, nx, ny, fx, fy, blade, legs, details) {
  return {
    belt: [80, y, lean],
    head: [hx, hy, 0],
    near: [nx, ny],
    far: [fx, fy],
    blade,
    legs,
    ...details
  };
}

// Keep the legs and buckle planted. The ribs, shoulders and head rise
// together over one breath. Column six briefly closes just the eyes.
const idle = [0, 0.5, 1, 1.5, 2, 1.5, 1, 0.5].map((rise, index) =>
  key(104, 0, 83, 40 - Math.round(rise), 62, 112 - Math.round(rise / 2), 103, 112 - Math.round(rise / 2), 15, standing,
    { rise, blink: index === 6 }));

// A pose advances 16.5 world units, or 31.2 texels at the 74/140 player
// scale. Each planted boot goes backwards by that distance at contact.
// The opposite knee folds under the hip, then extends before landing.
const stance = [
  [98, 118, 108, 138, 0],
  [87, 121, 77, 138, 0],
  [68, 117, 46, 134, 5],
  [59, 114, 39, 119, 30],
  [63, 120, 40, 122, 30],
  [83, 122, 62, 129, 15],
  [99, 113, 90, 120, -7],
  [103, 113, 110, 132, -7]
];
const stride = (i) => [stance[i], stance[(i + 4) % 8]];
const run = [
  key(105, 16, 89, 40, 44, 94, 119, 91, 12, stride(0)),
  key(106, 16, 89, 41, 49, 101, 115, 96, 15, stride(1)),
  key(103, 16, 89, 39, 56, 104, 109, 99, 18, stride(2)),
  key(101, 16, 89, 37, 64, 104, 104, 101, 20, stride(3)),
  key(105, 16, 89, 40, 69, 106, 102, 105, 18, stride(4)),
  key(106, 16, 89, 41, 64, 108, 106, 106, 15, stride(5)),
  key(103, 16, 89, 39, 56, 100, 113, 98, 12, stride(6)),
  key(101, 16, 89, 37, 48, 94, 119, 89, 10, stride(7))
];

// Keep the arms clear of the face through takeoff. At the apex the same
// pose leads into descent. No foot is planted until actual floor contact.
const apex = key(102, 4, 85, 38, 45, 90, 121, 88, 8,
  [[64, 115, 47, 121, 30], [100, 105, 110, 124, -15]]);
const jump = [
  key(108, 9, 86, 45, 57, 111, 107, 107, 15, standing),
  key(105, 8, 86, 41, 54, 108, 111, 100, 17, [[65, 121, 61, 137, 5], [102, 115, 98, 133, 0]]),
  key(102, 7, 86, 38, 50, 103, 114, 93, 20, [[65, 120, 58, 134, 10], [102, 109, 99, 128, -7]]),
  key(100, 6, 86, 36, 47, 97, 115, 85, 19, [[64, 119, 55, 131, 15], [101, 105, 98, 123, -15]]),
  key(100, 5, 85, 36, 45, 93, 116, 80, 16, [[63, 118, 52, 128, 20], [100, 102, 98, 121, -15]]),
  key(101, 4, 85, 37, 44, 91, 118, 81, 13, [[63, 117, 50, 125, 20], [100, 102, 101, 121, -15]]),
  key(102, 4, 85, 38, 44, 90, 120, 84, 10, [[63, 116, 48, 123, 30], [100, 103, 106, 122, -15]]),
  apex
];

const fall = [
  apex,
  key(103, 5, 85, 39, 45, 89, 122, 91, 6, [[63, 116, 48, 123, 20], [100, 108, 112, 126, -15]]),
  key(104, 6, 86, 40, 45, 87, 122, 93, 5, [[63, 119, 51, 128, 15], [101, 111, 112, 130, -15]]),
  key(105, 8, 87, 41, 46, 89, 121, 94, 7, [[64, 121, 55, 131, 10], [101, 115, 109, 133, -7]]),
  key(106, 9, 87, 43, 47, 94, 118, 96, 10, [[65, 122, 60, 134, 5], [102, 118, 104, 136, 0]]),
  key(110, 10, 87, 47, 50, 101, 114, 101, 12, [[60, 121, 64, 138, 0], [104, 121, 97, 138, 0]]),
  key(114, 12, 88, 52, 54, 110, 110, 108, 14, [[58, 123, 64, 138, 0], [107, 122, 97, 138, 0]]),
  key(108, 6, 85, 45, 59, 112, 106, 111, 15, standing)
];

// Back view. Reach with the opposite hand and foot. Retracing the
// sequence on descent and halting on a rung use the same paired poses.
const reach = [[40, 39], [38, 54], [35, 70], [31, 85], [29, 97], [36, 81], [42, 61], [42, 44]];
const step = [[19, 119], [18, 124], [16, 130], [15, 135], [14, 138], [16, 130], [20, 120], [21, 115]];
const climb = reach.map(([lx, ly], i) => {
  const j = (i + 4) % 8;
  const [rx, ry] = reach[j];
  const [left, yl] = step[j];
  const [right, yr] = step[i];
  const dip = [0, 1, 2, 1][i % 4];
  return key(104 + dip, 0, 80, 40 + dip, 80 - lx, ly, 80 + rx, ry, 78,
    [[80 - left - 6, yl - 14, 80 - left, yl, 0], [80 + right + 6, yr - 14, 80 + right, yr, 0]],
    { rear: true });
});

module.exports = { idle, run, jump, fall, climb };
