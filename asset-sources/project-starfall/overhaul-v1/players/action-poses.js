'use strict';

// Illustrated-v1 actor layer. Each key is [belt x, belt y, forward lean,
// gripping hand x/y, free hand x/y, equipment angle, free-hand gesture].
// One coordinate space for artwork and sockets. Equipment, skill colors,
// impact symbols, trails and shadows belong to their separate runtime layers.
// Column 4 is the offensive skill release (166.7 ms). Keep projectile
// anchors at the family grip. The airborne basic slash contacts on column 3.
// Grounded actions start and finish on the first shared idle pose.
const release = [127, 86];
const cast = [128, 83];

// The 8° full-draw bow has 63 px between the gripping hand and the nock.
const drawBow = (x, y, lean, mx, my) => [x, y, lean, mx, my, mx - 62, my - 9, 8];

const signatures = [
  // Brace behind the off hand, compress, then drive it out ahead of the blade.
  { skill: 'guardian_shield_bash', family: 'fighter', stance: [51, 109], keys: [
    'rest',
    [78, 107, 4, 55, 101, 107, 93, 25],
    [74, 111, 1, 50, 98, 104, 84, 42],
    [73, 113, 6, 49, 102, 101, 87, 42],
    [88, 108, 18, 63, 109, 139, 88, 25],
    [90, 109, 20, 67, 112, 136, 91, 25],
    [84, 107, 11, 61, 107, 115, 95, 8],
    'rest'
  ] },
  // Wind up above the back shoulder, then follow through low.
  { skill: 'berserker_blood_cleave', family: 'fighter', stance: [47, 109], keys: [
    'rest',
    [77, 108, 1, 43, 90, 88, 111, -7],
    [74, 110, -8, 32, 60, 72, 113, -34],
    [76, 106, -7, 58, 37, 97, 103, -62],
    [88, 106, 23, 126, 102, 63, 92, -7],
    [92, 112, 32, 124, 130, 68, 92, 8],
    [86, 112, 24, 87, 123, 116, 105, 8],
    'rest'
  ] },
  // Short draw to the waist and a straight lunge. Feet stay on their marks.
  { skill: 'duelist_quick_cut', family: 'fighter', stance: [54, 112], keys: [
    'rest',
    [79, 105, 6, 73, 101, 109, 91, -7],
    [75, 107, 8, 65, 96, 113, 84, -7],
    [72, 108, 12, 54, 97, 108, 87, -7],
    [94, 108, 26, 137, 89, 61, 87, -7, 'open'],
    [93, 109, 23, 130, 90, 65, 95, -7, 'open'],
    [82, 106, 12, 81, 97, 102, 90, -7],
    'rest'
  ] },
  // Draw a spark in, cup it and push both hands into the cast.
  { skill: 'fire_mage_fireball', family: 'mage', stance: [60, 100], keys: [
    'rest',
    [79, 106, -3, 108, 97, 66, 95, 8],
    [77, 108, -6, 106, 83, 84, 101, -7, 'open'],
    [76, 109, -7, 104, 79, 91, 96, -7, 'open'],
    [85, 106, 12, ...release, 107, 97, -7, 'open'],
    [87, 107, 15, 128, 90, 111, 102, 8, 'open'],
    [82, 106, 6, 117, 99, 86, 106, 8],
    'rest'
  ] },
  // Trace a clockwise corner with the staff, seal with the second hand.
  { skill: 'rune_mage_rune_mark', family: 'mage', stance: [63, 96], keys: [
    'rest',
    [80, 104, 0, 122, 99, 58, 103, 8, 'point'],
    [79, 104, -4, 117, 64, 52, 86, -34, 'point'],
    [79, 105, -5, 103, 89, 68, 78, -7, 'point'],
    [82, 105, 5, ...release, 102, 86, -7, 'point'],
    [83, 105, 7, 124, 93, 100, 99, 8, 'point'],
    [81, 104, 3, 111, 102, 76, 103, 8, 'open'],
    'rest'
  ] },
  // Pull lightning overhead. Sharp downward release with open trailing hand.
  { skill: 'storm_mage_chain_bolt', family: 'mage', stance: [56, 103], keys: [
    'rest',
    [80, 106, 0, 115, 98, 49, 101, -7],
    [78, 106, -3, 121, 72, 37, 84, -34, 'open'],
    [76, 103, -7, 104, 43, 34, 59, -62, 'open'],
    [85, 108, 13, ...release, 41, 98, -7, 'open'],
    [84, 110, 14, 117, 110, 50, 114, 8, 'open'],
    [82, 107, 7, 110, 108, 61, 112, 8],
    'rest'
  ] },
  // Sink into a low, stable draw, sight down the string, slight recoil.
  { skill: 'sniper_aimed_shot', family: 'archer', stance: [54, 105], keys: [
    'rest',
    [80, 109, 3, 117, 101, 83, 104, 8],
    drawBow(81, 114, 5, 126, 87),
    drawBow(81, 115, 6, 128, 83),
    [79, 114, 4, ...cast, 48, 83, 8, 'open'],
    [78, 112, 1, 126, 85, 45, 91, 8, 'open'],
    [79, 108, 1, 114, 96, 55, 104, 8],
    'rest'
  ] },
  // Keep the bow relaxed and clear the ground with the free hand.
  { skill: 'trapper_snare_trap', family: 'archer', stance: [58, 101], relaxedBow: true, keys: [
    'rest',
    [80, 108, 8, 108, 104, 65, 108, 25],
    [80, 115, 18, 120, 100, 81, 112, 8],
    [82, 122, 29, 125, 99, 103, 129, -7],
    [85, 126, 33, 130, 98, 113, 140, -7, 'open'],
    [85, 123, 29, 129, 97, 104, 132, -7, 'open'],
    [82, 112, 16, 116, 102, 85, 115, 8],
    'rest'
  ] },
  // Whistle, snap into the double shot, then point to direct the companion.
  { skill: 'beast_archer_companion_strike', family: 'archer', stance: [60, 99], keys: [
    'rest',
    [78, 104, -2, 108, 104, 96, 71, 25, 'point'],
    drawBow(77, 103, -4, 121, 87),
    drawBow(77, 102, -6, 124, 81),
    [81, 103, 2, ...cast, 43, 74, 8, 'open'],
    [84, 105, 7, 119, 104, 91, 76, 25, 'point'],
    [85, 106, 12, 106, 112, 131, 86, 42, 'point'],
    'rest'
  ] }
];

// Airborne keys include independent bent knee and boot tracks. From
// takeoff to descent the back foot trails and the front knee lifts first.
const aerial = [
  { family: 'fighter', keys: [
    [79, 102, 7, 55, 97, 111, 89, -7],
    [78, 102, 3, 44, 74, 107, 93, -34],
    [78, 103, 0, 59, 40, 109, 99, -62],
    [82, 102, 18, 126, 102, 56, 92, -7],
    [83, 104, 23, 119, 119, 52, 95, 8],
    [82, 105, 18, 111, 126, 52, 100, 8],
    [81, 104, 11, 77, 108, 106, 100, 8],
    [80, 104, 7, 57, 106, 103, 105, 8]
  ] },
  { family: 'archer', keys: [
    [79, 102, 3, 103, 104, 62, 103, 25],
    [79, 103, 1, 116, 94, 74, 98, 8],
    drawBow(79, 103, -2, 125, 85),
    drawBow(79, 103, -3, 128, 82),
    [77, 104, -4, ...cast, 43, 76, 8, 'open'],
    [78, 104, -2, 126, 86, 40, 85, 8, 'open'],
    [80, 104, 0, 118, 97, 48, 98, 8],
    [80, 104, 2, 105, 109, 61, 110, 25]
  ] }
];

const legs = [
  // rear knee, rear ankle + tilt, front knee, front ankle + tilt
  [62, 114, 44, 115, 30, 98, 108, 96, 127, -15],
  [62, 115, 45, 117, 30, 99, 106, 98, 125, -15],
  [64, 117, 46, 120, 30, 100, 104, 101, 123, -15],
  [66, 119, 50, 126, 30, 104, 108, 109, 125, -15],
  [68, 120, 53, 129, 20, 102, 112, 114, 126, -15],
  [70, 120, 55, 130, 15, 101, 114, 113, 129, -15],
  [69, 121, 58, 132, 10, 100, 117, 110, 131, -7],
  [68, 122, 59, 133, 10, 98, 119, 106, 133, -7]
];

module.exports = { signatures, aerial, legs };
