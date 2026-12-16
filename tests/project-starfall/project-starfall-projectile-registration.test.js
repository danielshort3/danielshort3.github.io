'use strict';

const assert = require('node:assert/strict');
const sharp = require('sharp');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { createRenderer } = require('../../js/games/project-starfall/project-starfall-renderer-pixi.js');

// Read the packed image independently of the runtime's registration landmarks.
function solidBounds(image, frame) {
  const { frameWidth: w, frameHeight: h, row, frameIndex } = frame;
  let left = w, top = h, right = 0, bottom = 0;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const index = (row * h + y) * image.info.width + frameIndex * w + x;
      if (image.data[index * 4 + 3] < 128) continue;
      left = Math.min(left, x);
      right = Math.max(right, x + 1);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y + 1);
    }
  }
  assert(left < right && top < bottom);
  return [left / w, top / h, right / w, bottom / h];
}

function verifyBody(shot, pixels, draw, label) {
  const [left, top, right, bottom] = pixels;
  const xs = [draw.x + left * draw.w, draw.x + right * draw.w];
  const bounds = [Math.min(...xs), draw.y + top * draw.h, Math.max(...xs), draw.y + bottom * draw.h];
  const expected = [shot.x, shot.y, shot.x + shot.w, shot.y + shot.h];
  assert.equal(Math.sign(draw.w), Math.sign(shot.vx), label + ' tip faces travel');
  for (let i = 0; i < 4; i += 1) {
    assert(Math.abs(bounds[i] - expected[i]) < 0.01, label + ' solid edges ' + bounds + ' vs ' + expected);
  }
}

function canvasDraw(engine, shot) {
  let draw;
  const ctx = {
    globalAlpha: 1, save() {}, restore() {},
    translate(x, y) { this.x = x; this.y = y; },
    scale(sx, sy) { this.sx = sx; this.sy = sy; },
    drawImage(image, u, v, sw, sh, dx, dy, w, h) {
      const frame = shot.animationFrame;
      assert.equal(image, frame.sheet);
      assert.deepEqual([u, v, sw, sh], [frame.frameIndex * sw, frame.row * sh, frame.frameWidth, frame.frameHeight]);
      draw = { x: this.x + dx * this.sx, y: this.y + dy * this.sy, w: w * this.sx, h: h * this.sy };
    }
  };
  engine.drawProjectile(ctx, shot);
  return draw;
}

function pixiDraw(renderer, shot) {
  let draw;
  renderer.getFrameTexture = frame => frame.sheet;
  renderer.drawTexture = (layer, texture, x, y, width, height, options) => {
    assert.equal(texture, shot.animationFrame.sheet);
    assert(!options.rotation, 'turning trails must not rotate a tip outside the axis-aligned shot');
    const w = options.flipX ? -width : width;
    draw = { x: x - options.anchorX * w, y: y - options.anchorY * height, w, h: height };
  };
  renderer.renderProjectiles({ bounds: { left: 0, top: 0, right: 640, bottom: 360 }, projectiles: [shot] });
  return draw;
}

async function verifyMeleeFrames(engine, renderer) {
  const animation = engine.getBasicAttackCombatFxAnimation('fighter');
  const image = await sharp(animation.sheet).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  engine.chooseClass('fighter');
  engine.getAsset = sheet => sheet;
  renderer.getFrameTexture = frame => frame.sheet;
  for (const facing of [-1, 1]) {
    const p = engine.state.player;
    p.facing = facing;
    for (const w of [76, 114, 170]) {
      const footprint = { x: facing > 0 ? 336 : 304 - w, y: 412, w, h: 48 };
      engine.pushMeleeSweep(footprint);
      const effect = engine.effects.pop();
      const count = animation.states.trail.frames;
      for (let i = 0; i < count; i += 1) {
        effect.ttl = effect.duration * (1 - (i + 0.5) / count);
        const snapshot = engine.getWorldEffectRenderSnapshot(effect);
        const frame = snapshot.animationFrame;
        assert.equal(frame.frameIndex, i);
        const [left, top, right, bottom] = solidBounds(image, frame);
        let canvas;
        engine.drawAnimationFrame = (ctx, sheet, cell, x, y, width, height, direction) => {
          assert.equal(cell.frameIndex, i, 'Timed attacks advance beyond frame zero in Canvas');
          canvas = [x + width / 2, y + height / 2, width, height, direction];
        };
        engine.drawEffectCombatFx({ save() {}, restore() {}, globalAlpha: 1 }, effect);
        let pixi;
        renderer.drawTexture = (layer, texture, x, y, width, height, options) => {
          pixi = [x, y, width, height, options.flipX ? -1 : 1];
        };
        renderer.renderWorldEffects({ worldEffects: [snapshot], visualQuality: {} });
        assert(pixi.every((value, index) => Math.abs(value - canvas[index]) < 1e-6), 'Same placement in Canvas and Pixi');
        const [x, y, width, height, direction] = canvas;
        assert.equal(direction, facing);
        const x1 = x + (left - 0.5) * width * direction;
        const x2 = x + (right - 0.5) * width * direction;
        const edges = [Math.min(x1, x2), y + (top - 0.5) * height,
          Math.max(x1, x2), y + (bottom - 0.5) * height];
        const expected = [footprint.x, footprint.y, footprint.x + w, footprint.y + footprint.h];
        assert(edges.every((edge, j) => Math.abs(edge - expected[j]) <= (i < 2 ? 0.01 : 1.8)),
          'Visible stroke follows the melee reach through the fade ' + edges + ' vs ' + expected);
      }
    }
  }
}

async function main() {
  const engine = createProjectStarfallEngine(null, data);
  const renderer = createRenderer({ PIXI: {}, data });
  renderer.drawLine = () => {};
  const shots = [];
  for (const classId of ['mage', 'archer']) {
    const basic = createProjectStarfallEngine(null, data);
    assert(basic.chooseClass(classId));
    assert(basic.basicAttack());
    basic.advancePendingBasicAttack(basic.pendingPlayerAttack.releaseAt);
    shots.push(basic.projectiles[0]);
  }
  for (const skill of data.SKILLS.filter(skill => skill.targeting?.projectileType)) {
    const family = data.ADVANCED_CLASSES[skill.owner]?.baseClass || skill.owner;
    assert(engine.chooseClass(family));
    const player = engine.state.player;
    if (family !== skill.owner) player.advancedClassId = skill.owner;
    for (const facing of [-1, 1]) {
      player.facing = facing;
      engine.projectiles = [];
      engine.effects = [];
      engine.enemies = [];
      engine.fireSkillProjectiles(skill, 1, engine.getStats());
      const flash = engine.effects.at(-1);
      const forward = (flash.x - player.x - player.w / 2) * facing;
      assert(Math.abs(forward - (family === 'mage' ? 51.3 : 25.4)) < 0.2, skill.id + ' release aligned to equipment');
      const volley = engine.projectiles;
      for (const [i, shot] of volley.entries()) {
        assert.equal(shot.x + shot.w / 2, flash.x);
        const offset = (i - (volley.length - 1) / 2) * (skill.targeting.spreadY || 0);
        assert(Math.abs(shot.y + shot.h / 2 - flash.y - offset) < 1e-6, skill.id + ' centered spread');
        assert.equal(Math.sign(shot.vx), facing);
      }
    }
    shots.push(engine.projectiles[0]);
  }
  engine.visualQuality = { reduceEffects: true };
  engine.getAsset = sheet => sheet;
  let checks = 0;
  for (const source of shots) {
    const animation = engine.getProjectileCombatFxAnimation(source);
    const image = await sharp(animation.sheet).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    const row = animation.states.projectile;
    for (let i = 0; i < row.frames; i += 1) {
      const ttl = 1 - (i + 0.5) / row.fps;
      const frame = engine.getProjectileRendererAnimationFrame({ ...source, ttl, totalTtl: 1 });
      assert.equal(frame.frameIndex, i);
      const pixels = solidBounds(image, frame);
      const variants = [source];
      if (source.sourceSkillId) variants.push({ ...source, owner: 'party', w: 18, h: 10 });
      for (const variant of variants) {
        for (const vx of [-500, 500]) {
          for (const vy of [-240, 0, 240]) {
            const shot = { ...variant, x: 110.25, y: 150.5, vx, vy, ttl, totalTtl: 1, animationFrame: frame };
            const label = [animation.sheet, i, shot.owner, vx, vy].join(' ');
            verifyBody(shot, pixels, canvasDraw(engine, shot), 'Canvas ' + label);
            verifyBody(shot, pixels, pixiDraw(renderer, shot), 'Pixi ' + label);
            checks += 2;
          }
        }
      }
    }
  }
  await verifyMeleeFrames(engine, renderer);
  console.log('Starfall registration passed for all melee frames, ' + shots.length + ' travel sheets and ' + checks + ' projectile draws.');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
