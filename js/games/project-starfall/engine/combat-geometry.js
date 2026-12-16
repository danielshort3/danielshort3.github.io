(function initProjectStarfallCombatGeometry(global) {
  'use strict';

  // The terrain body drives navigation. Incoming damage ignores headwear,
  // equipment, attack poses and recoil, always measuring from the feet.
  function characterBody(actor) {
    return { x: actor.x + (actor.w - 32) / 2, y: actor.y + actor.h - 60, w: 32, h: 60 };
  }

  function meleeReach(actor, facing, range) {
    return {
      x: facing > 0 ? actor.x + actor.w - 4 : actor.x + 4 - range,
      y: actor.y + 12, w: range, h: 48
    };
  }

  function enemyMeleeReach(enemy, facing) {
    // Convert the original center-to-center reach to a fixed strike area.
    // A body may overlap the attacker by up to ten pixels at contact.
    const center = enemy.x + enemy.w / 2;
    const halfBody = 16;
    const reach = Math.max(64, enemy.w * 0.72 + 22) - halfBody;
    const inset = halfBody - 10;
    return {
      x: facing > 0 ? center + inset : center - reach,
      y: enemy.y + enemy.h - 38, w: reach - inset, h: 38
    };
  }

  function fieldBounds(effect, tolerance) {
    const radius = Math.max(1, Number(effect.r || 0));
    return { x: effect.x - radius, y: effect.y - tolerance, w: 2 * radius, h: 2 * tolerance };
  }

  function enemyShot(enemy, type, aim) {
    const speed = type === 'knife' ? 300 : type === 'firebolt' ? 220 : 240;
    const x = enemy.x + enemy.w / 2;
    const y = enemy.y + enemy.h * 0.45;
    const dx = aim ? aim.x - x : enemy.facing;
    const dy = aim ? aim.y - y : 0;
    const distance = Math.hypot(dx, dy) || 1;
    const vx = dx / distance * speed;
    const vy = dy / distance * speed;
    return { x, y, vx, vy: type === 'knife' ? Math.min(80, vy - 55) : vy };
  }

  // Open intervals match static overlap: sliding along an edge is a miss.
  // Return the earliest fraction of this simulation step, or Infinity.
  function sweepRect(rect, dx, dy, target) {
    let enter = 0;
    let leave = 1;
    if (dx) {
      const a = (target.x - rect.x - rect.w) / dx;
      const b = (target.x + target.w - rect.x) / dx;
      enter = Math.max(enter, Math.min(a, b));
      leave = Math.min(leave, Math.max(a, b));
    } else if (rect.x + rect.w <= target.x || rect.x >= target.x + target.w) return Infinity;
    if (dy) {
      const a = (target.y - rect.y - rect.h) / dy;
      const b = (target.y + target.h - rect.y) / dy;
      enter = Math.max(enter, Math.min(a, b));
      leave = Math.min(leave, Math.max(a, b));
    } else if (rect.y + rect.h <= target.y || rect.y >= target.y + target.h) return Infinity;
    return enter < leave ? enter : Infinity;
  }

  function bossFootprint(pending) {
    const { profile, bossX, bossY, targetX, targetY, platformY } = pending;
    if (profile.shape === 'lane' || profile.shape === 'charge') {
      return {
        x: Math.min(bossX, targetX) - 80,
        y: platformY - 24,
        w: Math.abs(targetX - bossX) + 160,
        h: 24
      };
    }
    if (profile.shape === 'wall') {
      const w = profile.width || 74;
      return { x: targetX - w / 2, y: platformY - 190, w, h: 190 };
    }
    if (profile.shape === 'volley' || profile.shape === 'add' || profile.shape === 'expose') return null;
    const bossCentered = profile.shape === 'pulse' && profile.hitOrigin !== 'target';
    return {
      x: bossCentered ? bossX : targetX,
      y: bossCentered ? bossY : targetY,
      r: profile.radius || 150,
      safe: profile.hitRule === 'outsideRadius'
    };
  }

  function hazardHits(footprint, body) {
    if (!footprint) return false;
    if (!footprint.r) return sweepRect(body, 0, 0, footprint) === 0;
    // Judge radial zones by the stable body center, preserving the same
    // inside/outside threshold for danger and sanctuary.
    const dx = body.x + body.w / 2 - footprint.x;
    const dy = body.y + body.h / 2 - footprint.y;
    const inside = dx * dx + dy * dy <= footprint.r * footprint.r;
    return footprint.safe ? !inside : inside;
  }

  const api = { characterBody, meleeReach, enemyMeleeReach, fieldBounds, enemyShot, sweepRect, bossFootprint, hazardHits };
  const modules = global.ProjectStarfallEngineModules || {};
  modules.combatGeometry = api;
  global.ProjectStarfallEngineModules = modules;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
