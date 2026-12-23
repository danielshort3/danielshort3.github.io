(function initProjectStarfallEngineVisuals(global) {
  'use strict';

  const CoreMath = (typeof require === 'function' ? require('../core/math.js') : null) || global.ProjectStarfallCore || {};
  const CoreIds = (typeof require === 'function' ? require('../core/ids.js') : null) || global.ProjectStarfallCore || {};
  const CombatGeometry = (typeof require === 'function' ? require('./combat-geometry.js') : null) || global.ProjectStarfallEngineModules?.combatGeometry;
  const clamp = CoreMath.clamp || function clampFallback(value, min, max) {
    return Math.max(min, Math.min(max, value));
  };
  const rectOverlapsBox = CoreMath.rectOverlapsBox || function rectOverlapsBoxFallback(rect, x, y, w, h) {
    return !!rect && x < rect.x + rect.w && x + w > rect.x && y < rect.y + rect.h && y + h > rect.y;
  };
  const normalizeId = CoreIds.normalizeId || function normalizeIdFallback(value) {
    return String(value || '').trim();
  };
  const PLAYER_SPRITE_REGISTRATION = Object.freeze({
    originX: 80,
    groundY: 150,
    authoredBodyHeight: 140
  });
  const ENEMY_SPRITE_REGISTRATION = Object.freeze({
    originX: 64,
    groundY: 118,
    authoredBodyHeight: 102
  });
  const ENEMY_SPRITE_RENDER_PROFILES = Object.freeze({
    // Painted height relative to a 74-unit hero. Terrain bodies stay independent.
    default: Object.freeze({ size: 54, grounded: true }),
    sturdy: Object.freeze({ size: 62, grounded: true }),
    flyer: Object.freeze({ size: 48, grounded: false }),
    boss: Object.freeze({ size: 150, grounded: true }),
    stormbreakRoc: Object.freeze({ size: 178, grounded: true }),
    astralArchivist: Object.freeze({ size: 154, grounded: true })
  });

  function getEnemySpriteRenderProfile(enemy) {
    const source = enemy || {};
    const data = source.data || source;
    const enemyId = normalizeId(source.id || data.id);
    if (enemyId === 'stormbreakRoc') return ENEMY_SPRITE_RENDER_PROFILES.stormbreakRoc;
    if (enemyId === 'astralArchivist') return ENEMY_SPRITE_RENDER_PROFILES.astralArchivist;
    if (data.behavior === 'boss') return ENEMY_SPRITE_RENDER_PROFILES.boss;
    if (enemyId === 'mossback' || enemyId === 'orebackBeetle') return ENEMY_SPRITE_RENDER_PROFILES.sturdy;
    if (data.behavior === 'flyer') return ENEMY_SPRITE_RENDER_PROFILES.flyer;
    return ENEMY_SPRITE_RENDER_PROFILES.default;
  }

  function createEnemySpriteRenderBox(enemy) {
    if (!enemy) return { x: 0, y: 0, w: 0, h: 0 };
    const profile = getEnemySpriteRenderProfile(enemy);
    const size = Math.max(1, Number(profile.size || 0));
    const x = Number(enemy.x || 0);
    const y = Number(enemy.y || 0);
    const width = Number(enemy.w || 0);
    const height = Number(enemy.h || 0);
    return {
      x: x + width / 2 - size / 2,
      y: profile.grounded ? y + height - size - 2 : y + height / 2 - size / 2,
      w: size,
      h: size
    };
  }

  // The shared actor atlas has eight poses per row. Preserve the original
  // run and ladder cadence at 220 and 230 world pixels per second respectively.
  const RUN_CYCLE_DISTANCE = 132;
  const CLIMB_CYCLE_DISTANCE = 184;
  const LANDING_SECONDS = 0.1;

  function advanceLocomotionPose(actor, previous, start, delta, jumpSpeed) {
    const dx = actor.x - start.x;
    const dy = actor.y - start.y;
    if (actor.climbing) {
      // Climb poses face away from the camera. Retrace them when descending
      // and keep the same grip when the actor pauses on a rung.
      const phase = previous?.state === 'climb' ? previous.phase : 0;
      const distance = actor.climbMoving ? -dy : 0;
      const next = ((phase + distance / CLIMB_CYCLE_DISTANCE) % 1 + 1) % 1;
      return { state: 'climb', phase: next, frame: Math.round(next * 8 + 1e-9) % 8 };
    }
    if (!actor.grounded) {
      // The extended arms in jump 7 meet fall 0 at the apex. Fall 5–7
      // plant both boots and are reserved for actual contact with terrain.
      const speed = Math.max(1, jumpSpeed);
      if (actor.vy < 0) {
        const ascent = clamp(1 + actor.vy / speed, 0, 1);
        return { state: 'jump', frame: Math.min(7, Math.floor(ascent * 8)) };
      }
      return { state: 'fall', frame: Math.min(4, Math.floor(actor.vy / speed * 5)) };
    }
    // Even the first small acceleration step must cancel a landing at 240 Hz.
    const minimumTravel = previous?.state === 'fall' ? 0 : 18 * delta;
    if (Math.abs(dx) > minimumTravel) {
      const phase = previous?.state === 'run' ? previous.phase : 0;
      const next = (phase + Math.abs(dx) / RUN_CYCLE_DISTANCE) % 1;
      return { state: 'run', phase: next, frame: Math.floor(next * 8 + 1e-9) % 8 };
    }
    if (previous?.state === 'fall' && previous.frame >= 1) {
      // A strike can cover the touchdown. Start counting the visible landing
      // only when contact has finished. Jumping or moving still cancels it.
      const landing = previous.landing == null || previous.holdLanding ? 0 : previous.landing + delta;
      if (landing + 1e-9 < LANDING_SECONDS) {
        return { state: 'fall', frame: 5 + Math.floor(3 * landing / LANDING_SECONDS + 1e-9), landing };
      }
    }
    return { state: 'idle' };
  }

  function getActorAnimationElapsed(frameDef, actor, now, getAnimationDuration) {
    const source = actor || {};
    const elapsed = Math.max(0, Number(now || 0) - Number(source.animationStartedAt || 0));
    if (!frameDef || !frameDef.loop || source.animationLoop === false) return elapsed;
    const phase = clamp(Number(source.animationPhaseOffset || 0), 0, 0.999999);
    if (phase <= 0) return elapsed;
    const duration = typeof getAnimationDuration === 'function'
      ? Math.max(0.01, Number(getAnimationDuration(frameDef)) || 0.01)
      : Math.max(0.01, Math.max(1, Number(frameDef.frames || 1)) / Math.max(1, Number(frameDef.fps || 1)));
    return elapsed + duration * phase;
  }

  function getEffectDrawBox(effect) {
    if (!effect) return { x: 0, y: 0, w: 0, h: 0 };
    if (effect.type === 'chainLine') {
      const x1 = Number(effect.x || 0);
      const y1 = Number(effect.y || 0);
      const x2 = Number(effect.x2 == null ? x1 : effect.x2);
      const y2 = Number(effect.y2 == null ? y1 : effect.y2);
      const pad = 72;
      return {
        x: Math.min(x1, x2) - pad,
        y: Math.min(y1, y2) - pad,
        w: Math.abs(x2 - x1) + pad * 2,
        h: Math.abs(y2 - y1) + pad * 2
      };
    }
    if (effect.shots && effect.shots.length) {
      const xs = [effect.x, ...effect.shots.map(shot => shot.targetX)];
      const ys = [effect.y, ...effect.shots.map(shot => shot.targetY)];
      const left = Math.min(...xs);
      const top = Math.min(...ys);
      return { x: left - 32, y: top - 32, w: Math.max(...xs) - left + 64, h: Math.max(...ys) - top + 64 };
    }
    if (effect.type === 'telegraph' || (effect.type === 'bossHazard' && effect.w && effect.h)) {
      const pad = 32;
      return {
        x: Number(effect.x || 0) - pad,
        y: Number(effect.y || 0) - pad,
        w: Math.max(1, Number(effect.w || 0)) + pad * 2,
        h: Math.max(1, Number(effect.h || 0)) + pad * 2
      };
    }
    if (effect.type === 'damageSplat') {
      return {
        x: Number(effect.x || 0) - 96,
        y: Number(effect.y || 0) - 58,
        w: 192,
        h: 116
      };
    }
    const radius = Math.max(34, Number(effect.r || effect.radius || 46));
    const width = Math.max(radius * 2, Number(effect.w || 0));
    const height = Math.max(radius * 2, Number(effect.h || 0));
    const x = Number(effect.x || 0);
    const y = Number(effect.y || 0);
    return {
      x: x - width / 2 - radius * 0.5,
      y: y - height / 2 - radius * 0.5,
      w: width + radius,
      h: height + radius
    };
  }

  function isEffectVisible(effect, viewBox) {
    if (!effect || !viewBox) return false;
    const box = getEffectDrawBox(effect);
    return rectOverlapsBox(viewBox, box.x, box.y, box.w, box.h);
  }

  function getEnemyDrawBox(enemy) {
    if (!enemy) return { x: 0, y: 0, w: 0, h: 0 };
    return {
      x: Number(enemy.x || 0) - 160,
      y: Number(enemy.y || 0) - 180,
      w: Math.max(1, Number(enemy.w || 0)) + 320,
      h: Math.max(1, Number(enemy.h || 0)) + 320
    };
  }

  function getProjectileDrawBox(projectile) {
    if (!projectile) return { x: 0, y: 0, w: 0, h: 0 };
    const radius = Math.max(28, Number(projectile.r || projectile.radius || projectile.size || 0));
    return {
      x: Number(projectile.x || 0) - radius,
      y: Number(projectile.y || 0) - radius,
      w: Math.max(1, Number(projectile.w || 0)) + radius * 2,
      h: Math.max(1, Number(projectile.h || 0)) + radius * 2
    };
  }

  function getVisibleEnemiesForDraw(enemies, viewBox, target) {
    const sourceEnemies = enemies || [];
    if (!viewBox && !Array.isArray(target)) return sourceEnemies;
    const visible = Array.isArray(target) ? target : [];
    visible.length = 0;
    for (let index = 0; index < sourceEnemies.length; index += 1) {
      const enemy = sourceEnemies[index];
      if (!enemy) continue;
      const box = getEnemyDrawBox(enemy);
      if (!viewBox || rectOverlapsBox(viewBox, box.x, box.y, box.w, box.h)) visible.push(enemy);
    }
    return visible;
  }

  function getVisibleProjectilesForDraw(projectiles, viewBox, target) {
    const sourceProjectiles = projectiles || [];
    if (!viewBox && !Array.isArray(target)) return sourceProjectiles;
    const visible = Array.isArray(target) ? target : [];
    visible.length = 0;
    for (let index = 0; index < sourceProjectiles.length; index += 1) {
      const projectile = sourceProjectiles[index];
      if (!projectile) continue;
      if (!viewBox) {
        visible.push(projectile);
        continue;
      }
      const box = getProjectileDrawBox(projectile);
      if (rectOverlapsBox(viewBox, box.x, box.y, box.w, box.h)) visible.push(projectile);
    }
    return visible;
  }

  function createVisualBudgetStats(options) {
    const settings = options || {};
    return {
      reducedEffects: !!settings.reducedEffects,
      damageNumbers: settings.damageNumbers || 'normal',
      visualQualityLevel: 'normal',
      effectBudget: Number(settings.effectBudget || 260),
      damageSplatBudget: Number(settings.damageSplatBudget || 220),
      worldEffectsDrawn: 0,
      worldEffectsVisible: 0,
      worldEffectsSkippedOffscreen: 0,
      worldEffectsSkippedBudget: 0,
      damageSplatsDrawn: 0,
      damageSplatsVisible: 0,
      damageSplatsSkippedOffscreen: 0,
      damageSplatsSkippedBudget: 0,
      simplifiedDamageSplats: false
    };
  }

  function createVisualFrameStats(samples, options) {
    const settings = options || {};
    const sourceSamples = Array.isArray(samples) ? samples : [];
    const sampleCount = sourceSamples.length;
    const sampleLimit = Math.max(1, Math.floor(Number(settings.sampleLimit || 45) || 45));
    const averageValue = typeof settings.averageValue === 'function'
      ? settings.averageValue
      : (values) => {
        const list = (values || []).filter((value) => Number.isFinite(Number(value)));
        if (!list.length) return 0;
        return list.reduce((sum, value) => sum + Number(value), 0) / list.length;
      };
    const percentileValue = typeof settings.percentileValue === 'function'
      ? settings.percentileValue
      : (values, percentile) => {
        const list = (values || [])
          .map((value) => Number(value))
          .filter(Number.isFinite)
          .sort((a, b) => a - b);
        if (!list.length) return 0;
        const index = Math.max(0, Math.min(list.length - 1, Math.ceil(list.length * percentile) - 1));
        return list[index];
      };
    const frameMsValues = [];
    const start = Math.max(0, sampleCount - sampleLimit);
    for (let index = start; index < sampleCount; index += 1) {
      const value = Number(sourceSamples[index] && sourceSamples[index].frameMs || 0);
      if (value > 0) frameMsValues.push(value);
    }
    return frameMsValues.length ? {
      averageFrameMs: averageValue(frameMsValues),
      p95FrameMs: percentileValue(frameMsValues, 0.95)
    } : { averageFrameMs: 0, p95FrameMs: 0 };
  }

  function createAdaptiveVisualQualityState(totalEffects, totalDamageSplats, options) {
    const settings = options || {};
    const frameStats = settings.frameStats || {};
    const enemies = settings.enemies || [];
    const projectiles = settings.projectiles || [];
    let liveEnemies = 0;
    for (let index = 0; index < enemies.length; index += 1) {
      const enemy = enemies[index];
      if (enemy && Number(enemy.hp || 0) > 0) liveEnemies += 1;
    }
    const projectileCount = Number(projectiles.length || 0);
    const effectPressure = Number(totalEffects || 0) >= Number(settings.effectPressureCount || 520);
    const damagePressure = Number(totalDamageSplats || 0) >= Number(settings.damageSplatPressureCount || 260);
    const combatPressure = liveEnemies >= Number(settings.enemyPressureCount || 58) ||
      projectileCount >= Number(settings.projectilePressureCount || 90) ||
      effectPressure ||
      damagePressure;
    const framePressure = Number(frameStats.averageFrameMs || 0) >= Number(settings.averageFrameMs || 20) ||
      Number(frameStats.p95FrameMs || 0) >= Number(settings.p95FrameMs || 28);
    const userReducedEffects = !!settings.userReducedEffects;
    const reduced = !!(userReducedEffects || combatPressure || framePressure);
    return {
      level: reduced ? 'reduced' : 'normal',
      reduceEffects: reduced,
      simplifyDamageSplats: userReducedEffects || combatPressure || damagePressure || framePressure,
      hideFarHpBars: reduced && (combatPressure || framePressure),
      framePressure,
      combatPressure,
      averageFrameMs: Number(frameStats.averageFrameMs || 0),
      p95FrameMs: Number(frameStats.p95FrameMs || 0),
      liveEnemies,
      projectileCount,
      totalEffects: Number(totalEffects || 0),
      totalDamageSplats: Number(totalDamageSplats || 0)
    };
  }

  function getWorldEffectDrawBudget(totalEffects, quality, options) {
    const settings = options || {};
    const visualQuality = quality || {};
    const effectPressureCount = Number(settings.effectPressureCount || 520);
    const normalBudget = Number(settings.normalBudget || 260);
    const reducedBudget = Number(settings.reducedBudget || 120);
    const pressureBudget = Number(settings.pressureBudget || 72);
    const pressure = Number(totalEffects || 0) >= effectPressureCount;
    if (visualQuality.combatPressure || visualQuality.framePressure) return pressureBudget;
    return visualQuality.reduceEffects || pressure ? reducedBudget : normalBudget;
  }

  function getDamageSplatDrawBudget(totalSplats, mode, quality, options) {
    const settings = options || {};
    const visualQuality = quality || {};
    const pressureCount = Number(settings.pressureCount || 260);
    const normalBudget = Number(settings.normalBudget || 220);
    const reducedBudget = Number(settings.reducedBudget || 140);
    const pressureBudget = Number(settings.pressureBudget || 48);
    const minimalBudget = Number(settings.minimalBudget || 32);
    if (mode === 'minimal') return minimalBudget;
    if (visualQuality.reduceEffects || Number(totalSplats || 0) >= pressureCount) return pressureBudget;
    if (mode === 'reduced') return reducedBudget;
    return normalBudget;
  }

  function createSemanticRecoveryDrawState(effect) {
    const duration = Math.max(0.01, Number(effect.duration || 0.5));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const preparing = effect.phase === 'prepare';
    const resource = effect.recoveryKind === 'resource';
    const enemy = effect.ownership === 'enemy';
    const color = resource ? '#668FFF' : '#62D995';
    const x = Number(effect.x || 0), y = Number(effect.y || 0);
    const radius = Math.max(14, Number(effect.r || 32));
    const alpha = preparing ? 0.45 + progress * 0.45 : 1 - progress * 0.65;
    // Ground contours establish the recipient; semantic marks must survive actor occlusion.
    const lines = [], orbs = [];
    const ringRadius = radius * (preparing ? 0.7 + progress * 0.15 : 0.65 + progress * 0.6);
    for (let index = 0; index < 48; index += 1) {
      if (enemy && index % 4 === 3) continue;
      const a = index * Math.PI * 2 / 48, b = (index + 1) * Math.PI * 2 / 48;
      lines.push({ layer: 'ground', x1: x + Math.cos(a) * ringRadius, y1: y + Math.sin(a) * ringRadius * 0.3, x2: x + Math.cos(b) * ringRadius, y2: y + Math.sin(b) * ringRadius * 0.3, width: 2 });
    }
    if (preparing || resource) {
      for (let index = 0; index < 5; index += 1) {
        const angle = index * Math.PI * 2 / 5 - Math.PI / 2;
        const distance = radius * (1 - progress * 0.8);
        const ox = x + Math.cos(angle) * distance, oy = y - 13 + Math.sin(angle) * distance;
        orbs.push({ layer: 'symbol', x: ox, y: oy, radius: preparing ? 2 : 3 });
        if (resource) lines.push({ layer: 'symbol', x1: ox + Math.cos(angle) * 5, y1: oy + Math.sin(angle) * 5, x2: ox, y2: oy, width: 3 });
      }
    } else {
      for (let index = -1; index <= 1; index += 1) {
        // Frame the caster's face. Keep the recipient's marks close to its feet.
        const span = effect.caster ? 0.88 : enemy ? 0.7 : 0.48;
        const ox = x + index * radius * span;
        const oy = y - (enemy && index === 0 ? 6 : 14) - progress * (enemy && index === 0 ? 10 : 28)
          - (index === 0 && !enemy ? 9 : 0);
        const size = effect.caster ? 6 : index === 0 ? 5 : 4;
        lines.push({ layer: 'symbol', x1: ox - size, y1: oy, x2: ox + size, y2: oy, width: 3 });
        lines.push({ layer: 'symbol', x1: ox, y1: oy - size, x2: ox, y2: oy + size, width: 3 });
      }
    }
    return { color, alpha, lines, orbs, preparing, resource, enemy };
  }

  function getWorldEffectPriority(effect) {
    const type = effect && effect.type || '';
    let score = 0;
    if (type === 'telegraph' || effect.phase === 'prepare' || (type === 'bossHazard' && !effect.spent)) score = 1400;
    else if (type === 'recoveryPulse' && effect.caster) score = 900;
    else if (type === 'lootPickup' || type === 'upgradeResult' || type === 'potentialCubeResult') score = 800;
    else if (type === 'recoveryPulse') score = 650;
    else if (type === 'skillImpact' || type === 'shockBurst') score = 500;
    else if (type === 'slash' || type === 'cast' || type === 'arrowRelease') score = 420;
    else if (type === 'chainLine') score = 320;
    else if (type === 'field') score = 140;
    else if (type === 'trapZone' || (type === 'skillArea' && !effect.accentOnly)) score = 480;
    score += Math.max(0, Number(effect && effect.ttl || 0)) * 10;
    return score;
  }

  function getDamageSplatPriority(effect) {
    if (!effect) return 0;
    let score = 0;
    const targetType = effect.targetType || '';
    if (targetType === 'player' || targetType === 'xp') score += 1200;
    if (effect.critical) score += 700;
    if (effect.isBossDamage) score += 500;
    if (effect.isTickDamage) score -= 180;
    score -= Math.max(0, Number(effect.lineIndex || 0)) * 24;
    const amount = effect.amount ? Math.abs(Number(effect.amount || 0)) : 0;
    if (amount > 0) score += Math.min(240, Math.log10(amount + 1) * 42);
    const visibleAge = Math.max(0, Number(effect.age || 0));
    score += Math.max(0, 120 - visibleAge * 60);
    return score;
  }

  function isBudgetedEffectEntryWorse(a, b) {
    if (a.priority !== b.priority) return a.priority < b.priority;
    return a.index < b.index;
  }

  function siftBudgetedEffectEntryUp(heap, index) {
    let current = index;
    while (current > 0) {
      const parent = Math.floor((current - 1) / 2);
      if (!isBudgetedEffectEntryWorse(heap[current], heap[parent])) break;
      const swap = heap[parent];
      heap[parent] = heap[current];
      heap[current] = swap;
      current = parent;
    }
  }

  function siftBudgetedEffectEntryDown(heap, index) {
    let current = index;
    while (true) {
      const left = current * 2 + 1;
      const right = left + 1;
      let worst = current;
      if (left < heap.length && isBudgetedEffectEntryWorse(heap[left], heap[worst])) worst = left;
      if (right < heap.length && isBudgetedEffectEntryWorse(heap[right], heap[worst])) worst = right;
      if (worst === current) break;
      const swap = heap[current];
      heap[current] = heap[worst];
      heap[worst] = swap;
      current = worst;
    }
  }

  function selectBudgetedEffectEntries(entries, skippedOffscreen, budget, getPriority, options) {
    const settings = options || {};
    const sourceEntries = entries;
    const drawBudget = Math.max(0, Math.floor(Number(budget) || 0));
    const visibleCount = sourceEntries.length;
    let selectedEntries = sourceEntries;
    let skippedBudget = 0;
    if (drawBudget && visibleCount > drawBudget) {
      skippedBudget = visibleCount - drawBudget;
      selectedEntries = [];
      const priorityMode = getPriority === 'damageSplat' || getPriority === 'world' ? getPriority : '';
      const priorityFn = priorityMode ? null : getPriority;
      const worldPriority = settings.getWorldEffectPriority || getWorldEffectPriority;
      const damageSplatPriority = settings.getDamageSplatPriority || getDamageSplatPriority;
      for (let index = 0; index < sourceEntries.length; index += 1) {
        const entry = sourceEntries[index];
        entry.priority = priorityMode === 'damageSplat'
          ? damageSplatPriority(entry.effect)
          : priorityMode === 'world'
            ? worldPriority(entry.effect)
            : priorityFn(entry.effect);
        if (selectedEntries.length < drawBudget) {
          selectedEntries.push(entry);
          siftBudgetedEffectEntryUp(selectedEntries, selectedEntries.length - 1);
        } else if (isBudgetedEffectEntryWorse(selectedEntries[0], entry)) {
          selectedEntries[0] = entry;
          siftBudgetedEffectEntryDown(selectedEntries, 0);
        }
      }
      selectedEntries.sort((a, b) => a.index - b.index);
    }
    const effects = new Array(selectedEntries.length);
    for (let index = 0; index < selectedEntries.length; index += 1) effects[index] = selectedEntries[index].effect;
    return {
      effects,
      visible: visibleCount,
      skippedOffscreen,
      skippedBudget,
      budget: drawBudget || visibleCount
    };
  }

  function getBudgetedVisibleEffects(effects, type, viewBox, budget, options) {
    const settings = options || {};
    const entries = [];
    let skippedOffscreen = 0;
    const sourceEffects = effects || [];
    const effectVisible = settings.isEffectVisible || isEffectVisible;
    for (let index = 0; index < sourceEffects.length; index += 1) {
      const effect = sourceEffects[index];
      if (!effect || effect.type !== type) continue;
      if (!effectVisible(effect, viewBox)) {
        skippedOffscreen += 1;
        continue;
      }
      entries.push({ effect, index });
    }
    return selectBudgetedEffectEntries(entries, skippedOffscreen, budget, type === 'damageSplat' ? 'damageSplat' : 'world', settings);
  }

  function getVisibleWorldEffects(effects, viewBox, budget, options) {
    const settings = options || {};
    const entries = [];
    let skippedOffscreen = 0;
    const sourceEffects = effects || [];
    const effectVisible = settings.isEffectVisible || isEffectVisible;
    for (let index = 0; index < sourceEffects.length; index += 1) {
      const effect = sourceEffects[index];
      if (!effect || !(effect.type !== 'damageSplat' && effect.type !== 'levelUpBurst')) continue;
      if (!effectVisible(effect, viewBox)) {
        skippedOffscreen += 1;
        continue;
      }
      entries.push({ effect, index });
    }
    return selectBudgetedEffectEntries(
      entries,
      skippedOffscreen,
      budget,
      'world',
      settings
    );
  }

  function createVisualDrawListState(effects, worldViewBox, splatViewBox, options) {
    const settings = options || {};
    const sourceEffects = effects || [];
    const effectVisible = settings.isEffectVisible || isEffectVisible;
    const worldEntries = [];
    const splatEntries = [];
    const levelUpBursts = [];
    let damageSplatCount = 0;
    let worldSkippedOffscreen = 0;
    let splatSkippedOffscreen = 0;
    for (let index = 0; index < sourceEffects.length; index += 1) {
      const effect = sourceEffects[index];
      if (!effect) continue;
      if (effect.type === 'damageSplat') {
        damageSplatCount += 1;
        if (effectVisible(effect, splatViewBox)) splatEntries.push({ effect, index });
        else splatSkippedOffscreen += 1;
        continue;
      }
      if (effect.type === 'levelUpBurst') {
        if (effectVisible(effect, worldViewBox)) levelUpBursts.push(effect);
        continue;
      }
      if (effectVisible(effect, worldViewBox)) worldEntries.push({ effect, index });
      else worldSkippedOffscreen += 1;
    }
    const visualQuality = typeof settings.getAdaptiveVisualQuality === 'function'
      ? settings.getAdaptiveVisualQuality(sourceEffects.length, damageSplatCount)
      : settings.visualQuality || {};
    const damageMode = typeof settings.getDamageNumberMode === 'function'
      ? settings.getDamageNumberMode()
      : settings.damageMode || 'normal';
    const worldBudget = getWorldEffectDrawBudget(sourceEffects.length, visualQuality, {
      effectPressureCount: settings.effectPressureCount,
      normalBudget: settings.worldEffectNormalBudget,
      reducedBudget: settings.worldEffectReducedBudget,
      pressureBudget: settings.worldEffectPressureBudget
    });
    const splatBudget = getDamageSplatDrawBudget(damageSplatCount, damageMode, visualQuality, {
      pressureCount: settings.damageSplatPressureCount,
      normalBudget: settings.damageSplatNormalBudget,
      reducedBudget: settings.damageSplatReducedBudget,
      pressureBudget: settings.damageSplatPressureBudget,
      minimalBudget: settings.damageSplatMinimalBudget
    });
    const world = selectBudgetedEffectEntries(
      worldEntries,
      worldSkippedOffscreen,
      worldBudget,
      'world',
      settings
    );
    const splats = selectBudgetedEffectEntries(
      splatEntries,
      splatSkippedOffscreen,
      splatBudget,
      'damageSplat',
      settings
    );
    const qualitySnapshot = Object.assign({}, visualQuality, {
      damageNumbers: damageMode,
      worldEffectBudget: world.budget,
      damageSplatBudget: splats.budget,
      simplifyDamageSplats: !!(visualQuality.simplifyDamageSplats || damageSplatCount >= Number(settings.damageSplatPressureCount || 260)),
      reduceEffects: !!(visualQuality.reduceEffects || world.effects.length < worldEntries.length)
    });
    return {
      worldEffects: world.effects,
      damageSplats: splats.effects,
      levelUpBursts,
      visualQuality: qualitySnapshot,
      visualBudgetStats: {
        reducedEffects: qualitySnapshot.reduceEffects,
        damageNumbers: damageMode,
        visualQualityLevel: qualitySnapshot.level,
        effectBudget: world.budget,
        damageSplatBudget: splats.budget,
        worldEffectsDrawn: world.effects.length,
        worldEffectsVisible: world.visible,
        worldEffectsSkippedOffscreen: world.skippedOffscreen,
        worldEffectsSkippedBudget: world.skippedBudget,
        damageSplatsDrawn: splats.effects.length,
        damageSplatsVisible: splats.visible,
        damageSplatsSkippedOffscreen: splats.skippedOffscreen,
        damageSplatsSkippedBudget: splats.skippedBudget,
        simplifiedDamageSplats: qualitySnapshot.simplifyDamageSplats
      }
    };
  }

  function createAnimationFrameSourceRect(frameDef, options) {
    if (!frameDef) return null;
    const settings = options || {};
    const frameWidth = Number(frameDef.frameWidth) || Number(settings.frameWidth) || 160;
    const frameHeight = Number(frameDef.frameHeight) || Number(settings.frameHeight) || 160;
    return {
      sourceX: Math.max(0, Number(frameDef.frameIndex || 0)) * frameWidth,
      sourceY: Math.max(0, Number(frameDef.row || 0)) * frameHeight,
      frameWidth,
      frameHeight
    };
  }

  function createAnimationFrameDrawState(frameDef, x, y, width, height, facing, options) {
    const source = createAnimationFrameSourceRect(frameDef, options);
    if (!source) return null;
    const settings = options || {};
    const registration = settings.registration;
    if (registration) {
      const originX = Number.isFinite(Number(registration.originX)) ? Number(registration.originX) : PLAYER_SPRITE_REGISTRATION.originX;
      const groundY = Number.isFinite(Number(registration.groundY)) ? Number(registration.groundY) : PLAYER_SPRITE_REGISTRATION.groundY;
      const authoredBodyHeight = Math.max(1, Number(registration.authoredBodyHeight) || PLAYER_SPRITE_REGISTRATION.authoredBodyHeight);
      const scale = Math.max(0.01, Number(height || 0) / authoredBodyHeight);
      return Object.assign({}, source, {
        translateX: Number(x || 0) + Number(width || 0) / 2,
        translateY: Number(y || 0) + Number(height || 0) * (registration.centered ? 0.5 : 1),
        scaleX: (Number(facing) || 1) < 0 ? -1 : 1,
        scaleY: 1,
        drawX: -originX * scale,
        drawY: -groundY * scale,
        drawWidth: source.frameWidth * scale,
        drawHeight: source.frameHeight * scale
      });
    }
    return Object.assign({}, source, {
      translateX: x + width / 2,
      translateY: y + height / 2,
      scaleX: (Number(facing) || 1) < 0 ? -1 : 1,
      scaleY: 1,
      drawX: -width / 2,
      drawY: -height / 2,
      drawWidth: width,
      drawHeight: height
    });
  }

  function createRendererAnimationFrame(animation, frame) {
    if (!frame || !animation || !animation.sheet) return null;
    return {
      sheet: animation.sheet,
      row: Number(frame.row || 0),
      frameIndex: Number(frame.frameIndex || 0),
      frameWidth: Number(frame.frameWidth || animation.frameWidth || 160),
      frameHeight: Number(frame.frameHeight || animation.frameHeight || 160)
    };
  }

  function createRendererAnimationFrameForIndex(animation, state, frameIndex, options) {
    if (!animation || !animation.sheet || !animation.states) return null;
    const settings = options || {};
    const normalize = typeof settings.normalizeId === 'function' ? settings.normalizeId : normalizeId;
    const getAnimationFrameUnits = typeof settings.getAnimationFrameUnits === 'function'
      ? settings.getAnimationFrameUnits
      : (frameDef) => frameDef || {};
    const stateId = normalize(state);
    const frameDef = stateId && animation.states[stateId];
    if (!frameDef) return null;
    const units = getAnimationFrameUnits(frameDef);
    const frameCount = Math.max(1, Number(units && units.frameCount || frameDef.frames || 1) || 1);
    return {
      sheet: animation.sheet,
      row: Number(frameDef.row || 0),
      frameIndex: clamp(Math.floor(Number(frameIndex || 0) || 0), 0, frameCount - 1),
      frameWidth: Number(animation.frameWidth || 160),
      frameHeight: Number(animation.frameHeight || 160)
    };
  }

  function getCombatFxAnimationState(animation, requestedState, options) {
    if (!animation || !animation.states) return '';
    const settings = options || {};
    const normalize = typeof settings.normalizeId === 'function' ? settings.normalizeId : normalizeId;
    const state = normalize(requestedState);
    if (state && animation.states[state]) return state;
    if (animation.states.impact) return 'impact';
    if (animation.states.projectile) return 'projectile';
    if (animation.states.cast) return 'cast';
    return Object.keys(animation.states)[0] || '';
  }

  function createCombatFxAnimationFrame(animation, requestedState, elapsedSeconds, options) {
    const settings = options || {};
    const stateId = getCombatFxAnimationState(animation, requestedState, settings);
    if (!stateId || !animation || !animation.states || !animation.sheet) return null;
    const frameDef = animation.states[stateId];
    if (!frameDef) return null;
    const elapsed = Math.max(0, Number(elapsedSeconds || 0));
    const getWeightedAnimationFrameIndex = typeof settings.getWeightedAnimationFrameIndex === 'function'
      ? settings.getWeightedAnimationFrameIndex
      : (sourceFrameDef, sourceElapsed) => {
        const frames = Math.max(1, Number(sourceFrameDef && sourceFrameDef.frames || 1) || 1);
        const fps = Math.max(1, Number(sourceFrameDef && sourceFrameDef.fps || 1) || 1);
        return Math.floor(Math.max(0, Number(sourceElapsed || 0)) * fps) % frames;
      };
    return {
      sheet: animation.sheet,
      row: Number(frameDef.row || 0),
      frameIndex: getWeightedAnimationFrameIndex(frameDef, elapsed),
      frameWidth: Number(animation.frameWidth || 160),
      frameHeight: Number(animation.frameHeight || 160)
    };
  }

  function createTimedCombatFxAnimationFrame(animation, requestedState, ttl, duration, options) {
    const settings = options || {};
    const stateId = getCombatFxAnimationState(animation, requestedState, settings);
    const frameDef = stateId && animation && animation.states ? animation.states[stateId] : null;
    const getAnimationDuration = typeof settings.getAnimationDuration === 'function'
      ? settings.getAnimationDuration
      : (sourceFrameDef) => Number(sourceFrameDef && sourceFrameDef.duration || 0);
    const fallbackDuration = frameDef
      ? getAnimationDuration(frameDef)
      : 0.35;
    const resolvedDuration = Math.max(0.01, Number(duration || fallbackDuration) || fallbackDuration);
    const elapsed = clamp(resolvedDuration - Number(ttl || 0), 0, resolvedDuration);
    if (frameDef && frameDef.loop === false) {
      const frameCount = Math.max(1, Math.floor(Number(frameDef.frames || 1) || 1));
      const sequence = Array.isArray(frameDef.sequence) && frameDef.sequence.length
        ? frameDef.sequence
        : null;
      const stepCount = sequence ? sequence.length : frameCount;
      const progress = clamp(elapsed / resolvedDuration, 0, 0.999999);
      const stepIndex = Math.min(stepCount - 1, Math.floor(progress * stepCount + 1e-7));
      const frameIndex = sequence
        ? clamp(Math.floor(Number(sequence[stepIndex] || 0) || 0), 0, frameCount - 1)
        : Math.min(frameCount - 1, stepIndex);
      return {
        sheet: animation.sheet,
        row: Number(frameDef.row || 0),
        frameIndex,
        frameWidth: Number(animation.frameWidth || 160),
        frameHeight: Number(animation.frameHeight || 160)
      };
    }
    if (typeof settings.createCombatFxAnimationFrame === 'function') {
      return settings.createCombatFxAnimationFrame(animation, stateId, elapsed);
    }
    return createCombatFxAnimationFrame(animation, stateId, elapsed, settings);
  }

  function getEffectCombatFxState(effect, fallback) {
    if (!effect) return fallback || 'impact';
    if (effect.combatFxState) return effect.combatFxState;
    if (effect.type === 'skillCast' || effect.type === 'cast' || effect.type === 'arrowRelease' || effect.type === 'partyBuff') return 'cast';
    if (effect.type === 'skillArea' || effect.type === 'field' || effect.type === 'shockBurst') return 'area';
    if (effect.type === 'slash') return effect.enemyFxId ? 'melee' : 'trail';
    if (effect.type === 'bossPhase' || effect.type === 'telegraph') return 'telegraph';
    return fallback || 'impact';
  }

  // Bounds of the solid travel drawing (alpha >= 128) inside each 160px cell.
  // The six frames share three pulse positions. Sparse accent sparks and the
  // separately drawn trail are not part of the projectile's contact rectangle.
  const PROJECTILE_CORE_BOUNDS = {
    basicArrow: [[40, 71, 122, 89], [39, 72, 123, 91], [41, 70, 121, 88]],
    basicBolt: [[39, 64, 110, 96], [38, 65, 111, 98], [40, 63, 110, 94]],
    skillArrow: [[48, 72, 114, 88], [47, 73, 115, 89], [48, 72, 113, 86]],
    skillBolt: [[48, 67, 105, 93], [47, 67, 105, 95], [48, 66, 104, 92]]
  };
  const PROJECTILE_CORE_PHASE = [0, 1, 1, 0, 2, 2];

  function createFriendlyProjectileDrawState(projectile, frame) {
    if (!projectile || projectile.owner === 'enemy' || !frame) return null;
    // Lure Shot launches like an arrow but its travel drawing is a bolt.
    const arrow = projectile.type === 'arrow' && projectile.sourceSkillId !== 'trapper_lure_shot';
    const rows = projectile.sourceSkillId
      ? (arrow ? PROJECTILE_CORE_BOUNDS.skillArrow : PROJECTILE_CORE_BOUNDS.skillBolt)
      : (arrow ? PROJECTILE_CORE_BOUNDS.basicArrow : PROJECTILE_CORE_BOUNDS.basicBolt);
    const bounds = rows[PROJECTILE_CORE_PHASE[frame.frameIndex]];
    if (!bounds || !projectile.w || !projectile.h) return null;
    const [left, top, right, bottom] = bounds;
    // Keep the body on its axis-aligned swept rectangle during homing. The
    // tail can turn with travel without rotating a long tip outside that box.
    return {
      width: projectile.w * frame.frameWidth / (right - left),
      height: projectile.h * frame.frameHeight / (bottom - top),
      anchorX: (left + right) / (2 * frame.frameWidth),
      anchorY: (top + bottom) / (2 * frame.frameHeight),
      flipX: (projectile.vx || projectile.facing || 1) < 0,
      alpha: 0.96
    };
  }

  function getProjectileCombatFxSize(projectile) {
    const explicitSize = Number(projectile && (projectile.projectileVisualSize || projectile.visualSize) || 0);
    if (explicitSize > 0) return explicitSize;
    const width = Number(projectile && projectile.w || 0);
    const height = Number(projectile && projectile.h || 0);
    const radius = Number(projectile && (projectile.r || projectile.radius) || 0);
    const type = String(projectile && projectile.type || '');
    const base = projectile && projectile.owner === 'enemy'
      ? 88
      : type === 'arrow'
        ? 92
        : type === 'lightning'
          ? 104
          : 96;
    return Math.max(base, radius * 3.2, Math.max(width, height) * 4.2);
  }

  function createProjectileCombatFxDrawState(projectile, options) {
    if (!projectile) return null;
    const settings = options || {};
    const getSize = typeof settings.getProjectileCombatFxSize === 'function'
      ? settings.getProjectileCombatFxSize
      : getProjectileCombatFxSize;
    const totalTtl = Math.max(0.01, Number(projectile.totalTtl || projectile.ttl || 0.6));
    return {
      centerX: Number(projectile.x || 0) + Number(projectile.w || 0) / 2,
      centerY: Number(projectile.y || 0) + Number(projectile.h || 0) / 2,
      angle: Math.atan2(Number(projectile.vy || 0), Number(projectile.vx || 1)),
      totalTtl,
      ttl: Number(projectile.ttl || 0),
      size: getSize(projectile),
      state: projectile.combatFxState || 'projectile',
      alpha: settings.alpha == null ? 0.96 : Number(settings.alpha)
    };
  }

  function createEffectCombatFxDrawState(effect, state, options) {
    if (!effect || effect.type === 'chainLine') return null;
    const settings = options || {};
    const duration = Math.max(0.01, Number(effect.duration || effect.ttl || 0.36));
    const ttl = Number(effect.ttl || 0);
    const lifeRatio = clamp(ttl / duration, 0, 1);
    const radius = Math.max(18, Number(effect.r || effect.radius || 42));
    const resolvedState = state || getEffectCombatFxState(effect);
    const frameDef = settings.frameDef || null;
    const oneShot = frameDef
      ? frameDef.loop === false
      : resolvedState === 'cast' || resolvedState === 'impact' || resolvedState === 'trail' || resolvedState === 'melee';
    const frameCount = Math.max(1, Math.floor(Number(frameDef && frameDef.frames || 6) || 6));
    const fadeWindow = 1 / frameCount;
    const fadeAlpha = oneShot ? clamp(lifeRatio / fadeWindow, 0, 1) : lifeRatio;
    const baseAlpha = effect.alpha == null ? 1 : clamp(Number(effect.alpha), 0, 1);
    const alpha = baseAlpha * fadeAlpha;
    const size = resolvedState === 'area'
      ? Math.max(124, radius * 2.15)
      : resolvedState === 'melee' || resolvedState === 'trail'
        ? Math.max(96, radius * 2.2)
        : Math.max(86, radius * 1.85);
    // At contact the solid sweep fills [30,129) x [37,121) of its 160px
    // cell. The remaining frames fade inward by one texel at each edge.
    const sweep = effect.type === 'slash' && effect.basicFxId === 'fighter' && effect.footprint;
    const width = sweep ? sweep.w * 160 / 99 : size;
    const height = sweep ? sweep.h * 160 / 84 : size;
    return {
      state: resolvedState,
      duration,
      ttl,
      lifeRatio,
      alpha,
      oneShot,
      radius,
      size,
      width,
      height,
      elapsed: Number.isFinite(Number(effect.visualAge)) ? Number(effect.visualAge) : null,
      x: sweep ? effect.x + (effect.facing < 0 ? -1 : 1) * width / 320 : effect.x,
      y: sweep ? effect.y + height / 160 : effect.y,
      facing: Number(effect.facing || 1)
    };
  }

  function createFxAnimationDrawState(effect, animation, options) {
    if (!effect || !animation || !animation.states) return null;
    const settings = options || {};
    const state = animation.states[effect.type] ? effect.type : Object.keys(animation.states)[0];
    const frameDef = animation.states[state];
    if (!frameDef) return null;
    const getAnimationDuration = typeof settings.getAnimationDuration === 'function'
      ? settings.getAnimationDuration
      : (sourceFrameDef) => Number(sourceFrameDef && sourceFrameDef.duration || 0);
    const getWeightedAnimationFrameIndex = typeof settings.getWeightedAnimationFrameIndex === 'function'
      ? settings.getWeightedAnimationFrameIndex
      : (sourceFrameDef, sourceElapsed) => {
        const frames = Math.max(1, Number(sourceFrameDef && sourceFrameDef.frames || 1) || 1);
        const fps = Math.max(1, Number(sourceFrameDef && sourceFrameDef.fps || 1) || 1);
        return Math.floor(Math.max(0, Number(sourceElapsed || 0)) * fps) % frames;
      };
    const duration = Math.max(0.01, Number(effect.duration) || Number(effect.ttl) || getAnimationDuration(frameDef));
    const elapsed = clamp(duration - Number(effect.ttl || 0), 0, duration);
    const frameIndex = getWeightedAnimationFrameIndex(frameDef, elapsed);
    const alpha = clamp(Number(effect.ttl || 0) / duration, 0, 1);
    const size = Math.max(42, Number(effect.r || 48) * (effect.type === 'partyBuff' || effect.type === 'defeatBurst' ? 2 : 1.65));
    return {
      state,
      frameDef,
      frame: Object.assign({}, frameDef, {
        frameIndex,
        frameWidth: animation.frameWidth,
        frameHeight: animation.frameHeight
      }),
      duration,
      elapsed,
      frameIndex,
      alpha,
      size,
      x: effect.x,
      y: effect.y,
      facing: effect.facing || 1
    };
  }

  function createLootPickupEffectDrawState(effect) {
    if (!effect) return null;
    const duration = Math.max(0.01, Number(effect.duration || 0.26));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const ease = 1 - Math.pow(1 - progress, 3);
    const startX = Number(effect.x || 0);
    const startY = Number(effect.y || 0);
    const targetX = Number(effect.targetX || startX);
    const targetY = Number(effect.targetY || startY);
    return {
      duration,
      progress,
      ease,
      startX,
      startY,
      targetX,
      targetY,
      x: startX + (targetX - startX) * ease,
      y: startY + (targetY - startY) * ease - Math.sin(progress * Math.PI) * 22,
      size: Math.max(12, Number(effect.size || 32) * (1 - progress * 0.28)),
      alpha: clamp(1 - progress * 0.86, 0, 1)
    };
  }

  function createUpgradeResultEffectDrawState(effect) {
    if (!effect) return null;
    const duration = Math.max(0.01, Number(effect.duration || 1.15));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const alpha = clamp(1 - Math.max(0, progress - 0.72) / 0.28, 0, 1);
    const success = effect.outcome === 'success';
    const destroy = effect.outcome === 'destroy';
    const color = effect.color || (success ? '#34c759' : destroy ? '#7f1d1d' : '#d64545');
    const accent = effect.accentColor || '#ffffff';
    const bob = success
      ? -Math.sin(progress * Math.PI) * 18
      : Math.sin(progress * Math.PI * 8) * (1 - progress) * 8;
    return {
      duration,
      progress,
      alpha,
      success,
      destroy,
      color,
      accent,
      bob,
      x: Number(effect.x || 0) + (destroy ? Math.sin(progress * Math.PI * 10) * (1 - progress) * 6 : 0),
      y: Number(effect.y || 0) - progress * 22 + bob,
      ringRadius: 28 + Math.sin(progress * Math.PI) * 5,
      symbol: success ? '+' : destroy ? 'X' : 'v',
      text: String(effect.text || '').toUpperCase(),
      itemName: String(effect.itemName || '').slice(0, 28),
      textFill: success ? '#eaffea' : '#fff0f0'
    };
  }

  function createPotentialCubeResultEffectDrawState(effect) {
    if (!effect) return null;
    const duration = Math.max(0.01, Number(effect.duration || 1.35));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const alpha = clamp(1 - Math.max(0, progress - 0.82) / 0.18, 0, 1);
    const color = effect.color || '#9e72ff';
    const accent = effect.accentColor || '#ff8fc2';
    const pulse = Math.sin(progress * Math.PI);
    const size = 24 + pulse * 9;
    const rings = [];
    for (let ring = 0; ring < 3; ring += 1) {
      const ringProgress = clamp(progress * 1.18 - ring * 0.14, 0, 1);
      if (ringProgress <= 0) continue;
      rings.push({
        index: ring,
        progress: ringProgress,
        alpha: alpha * (0.5 - ring * 0.1) * (1 - ringProgress * 0.62),
        color: ring % 2 ? accent : color,
        lineWidth: ring === 0 ? 3 : 1.6,
        radius: 26 + ringProgress * (46 + ring * 10)
      });
    }
    const motes = [];
    for (let index = 0; index < 10; index += 1) {
      const angle = progress * Math.PI * 2 + index * Math.PI / 3;
      const moteRadius = 22 + progress * 36 + (index % 3) * 4;
      motes.push({
        index,
        angle,
        radius: moteRadius,
        x: Math.cos(angle) * moteRadius,
        y: Math.sin(angle) * moteRadius * 0.72,
        drawRadius: index % 3 === 0 ? 3.2 : 2.3,
        color: index % 2 ? accent : '#ffffff',
        alpha: alpha * (0.35 + (1 - progress) * 0.5)
      });
    }
    const streaks = [];
    for (let streak = -1; streak <= 1; streak += 1) {
      streaks.push({
        index: streak,
        fromX: -52,
        fromY: streak * 10 + 18 - progress * 36,
        toX: 52,
        toY: streak * 10 - 18 + progress * 36
      });
    }
    return {
      duration,
      progress,
      alpha,
      color,
      accent,
      x: Number(effect.x || 0),
      y: Number(effect.y || 0) - pulse * 24 - progress * 12,
      pulse,
      size,
      rings,
      motes,
      streaks,
      streakAlpha: alpha * 0.46 * pulse,
      rotation: progress * Math.PI * 1.5,
      squareX: -size / 2,
      squareY: -size / 2,
      squareSize: size,
      innerSquareX: -size / 4,
      innerSquareY: -size / 4,
      innerSquareSize: size / 2,
      text: String(effect.text || 'ATTUNEMENT').toUpperCase(),
      itemName: String(effect.itemName || '').slice(0, 28)
    };
  }

  function createPetTeleportEffectDrawState(effect, options) {
    if (!effect) return null;
    const settings = options || {};
    const duration = Math.max(0.01, Number(effect.duration || settings.duration || 0.42));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const pulse = Math.sin(progress * Math.PI);
    const color = effect.color || '#7bdff2';
    const accent = effect.accentColor || '#ffe16a';
    const createGate = (x, y, reverse) => {
      const motes = [];
      for (let index = 0; index < 6; index += 1) {
        const angle = progress * Math.PI * 2 + index * Math.PI * 2 / 6;
        motes.push({
          index,
          angle,
          x: Math.cos(angle) * (18 + pulse * 8),
          y: Math.sin(angle) * (28 + pulse * 8),
          w: 3,
          h: 3
        });
      }
      return {
        x: Number(x || 0),
        y: Number(y || 0),
        translateX: Number(x || 0),
        translateY: Number(y || 0) - 20,
        reverse: !!reverse,
        alpha: clamp(0.18 + pulse * 0.72, 0, 1),
        outerRadiusX: 15 + pulse * 10,
        outerRadiusY: 29 + pulse * 12,
        outerRotation: reverse ? -progress * 1.8 : progress * 1.8,
        innerRadiusX: 7 + pulse * 7,
        innerRadiusY: 22 + pulse * 8,
        innerRotation: reverse ? progress * 2.4 : -progress * 2.4,
        motes
      };
    };
    const startX = Number(effect.x || 0);
    const startY = Number(effect.y || 0);
    const endX = Number(effect.x2 || effect.x || 0);
    const endY = Number(effect.y2 || effect.y || 0);
    return {
      duration,
      progress,
      pulse,
      color,
      accent,
      gates: [
        createGate(startX, startY, true),
        createGate(endX, endY, false)
      ],
      linkAlpha: pulse * 0.45,
      link: {
        fromX: startX,
        fromY: startY - 20,
        toX: endX,
        toY: endY - 20,
        dash: [6, 8]
      }
    };
  }

  function createBossPhaseEffectDrawState(effect) {
    if (!effect) return null;
    const duration = Math.max(0.01, Number(effect.duration || 1.05));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const alpha = clamp(Number(effect.ttl || 0) / duration, 0, 1);
    const radius = Math.max(72, Number(effect.r || 110));
    const color = effect.color || '#ffbe55';
    const accent = effect.accentColor || '#ffffff';
    const pulse = Math.sin(progress * Math.PI);
    const motes = [];
    for (let index = 0; index < 8; index += 1) {
      const angle = progress * Math.PI * 2 + index * Math.PI / 4;
      motes.push({
        index,
        angle,
        x: Math.cos(angle) * radius * 0.48,
        y: Math.sin(angle) * radius * 0.2,
        w: 4,
        h: 4
      });
    }
    return {
      duration,
      progress,
      alpha,
      radius,
      color,
      accent,
      pulse,
      translateX: Number(effect.x || 0),
      translateY: Number(effect.y || 0),
      compositeOperation: 'lighter',
      shadowBlur: 24 * alpha,
      outerEllipse: {
        radiusX: radius * (0.58 + progress * 0.38),
        radiusY: radius * (0.24 + progress * 0.18),
        rotation: 0
      },
      innerEllipse: {
        radiusX: radius * (0.34 + progress * 0.32),
        radiusY: radius * (0.14 + progress * 0.12),
        rotation: 0
      },
      motes,
      labelAlpha: alpha * clamp(0.35 + pulse, 0, 1),
      text: String(effect.text || 'PHASE').toUpperCase().slice(0, 24),
      textY: -radius * 0.36,
      subtitle: effect.subtitle ? String(effect.subtitle || '').slice(0, 46) : '',
      subtitleY: -radius * 0.21
    };
  }

  function createBossHazardEffectDrawState(effect) {
    if (!effect) return null;
    const duration = Math.max(0.01, Number(effect.duration || 0.62));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const lifeRatio = clamp(Number(effect.ttl || 0) / duration, 0, 1);
    const telegraph = !!effect.telegraph;
    const urgency = progress * progress * (3 - 2 * progress);
    const alpha = telegraph ? clamp(0.62 + urgency * 0.38, 0, 1) : lifeRatio;
    const pulse = Math.sin(progress * Math.PI);
    const radius = Math.max(56, Number(effect.r || 150));
    const shape = normalizeId(effect.shape) || 'circle';
    const actionId = normalizeId(effect.actionId);
    const family = actionId === 'solarFlare'
      ? 'solar'
      : actionId === 'lunarMark'
        ? 'lunar'
        : actionId === 'eclipseSigils'
          ? 'totality'
          : 'standard';
    const safeZone = effect.hazardPolarity === 'safe' || effect.hitRule === 'outsideRadius';
    const color = safeZone ? '#63D7E8' : shape === 'add' ? '#F2EBDD' : shape === 'expose' ? '#B88AF3' : '#F06A60';
    const accent = safeZone ? '#DDFBFF' : shape === 'add' || shape === 'expose' ? effect.accentColor || '#ffffff' : '#FFD5D0';
    const primaryColor = color;
    const secondaryColor = accent;
    // Dangerous edges describe collision geometry and never breathe or shrink.
    const boundaryScale = 1;
    const sectionLabel = String(effect.spatialSectionLabel || '').trim();
    const label = String(effect.label || '').trim().toUpperCase().slice(0, 24);
    if (!telegraph && effect.spent) {
      // Broken neutral strokes leave the ground passable at a glance.
      const span = effect.w || radius * 1.6;
      const count = Math.max(1, Math.floor(span / 64));
      const width = 22 * lifeRatio;
      const x = Number(effect.x || 0) + (effect.w || 0) / 2 - ((count - 1) * 64 + width) / 2;
      const y = Number(effect.y || 0) + (effect.h || radius * 0.25);
      return {
        duration, progress, alpha: lifeRatio * 0.6, color: '#DED5C5', primaryColor: '#DED5C5',
        residue: { x, y, count, width }, shape, actionId, telegraph, safeZone: false,
        label: '', callout: '', labelAlpha: 0, spatialInstruction: ''
      };
    }
    const iceWarning = telegraph && actionId === 'iceShockwave';
    const callout = effect.spatialResponseType === 'reachSection' && effect.hitOrigin !== 'target'
      ? label
      : sectionLabel
      ? ((safeZone ? 'SAFE: ' : 'DANGER: ') + sectionLabel.toUpperCase()).slice(0, 32)
      : safeZone
        ? 'SAFE ZONE'
        : label;
    return {
      duration,
      progress,
      lifeRatio,
      urgency,
      alpha,
      pulse,
      telegraph,
      radius,
      shape,
      actionId,
      family,
      iceWarning,
      safeZone,
      color,
      accent,
      primaryColor,
      secondaryColor,
      x: Number(effect.x || 0),
      y: Number(effect.y || 0),
      centerY: Number(effect.y || 0),
      boundaryWidth: radius * 2 * boundaryScale,
      boundaryHeight: radius * 2 * boundaryScale,
      innerWidth: radius * (safeZone ? 1.5 : 1.05),
      innerHeight: Math.max(22, radius * (safeZone ? 0.32 : 0.24)),
      rotation: progress * Math.PI * 2,
      label: iceWarning ? '' : label,
      callout: iceWarning ? '' : callout,
      labelAlpha: telegraph ? clamp(0.78 + urgency * 0.22, 0, 1) : alpha,
      spatialInstruction: String(effect.spatialInstruction || effect.spatialObjective || '').trim()
    };
  }

  function createRuneFieldTimerBarDrawState(effect, color, lifeRatio, options) {
    if (!effect || Number(effect.ttl || 0) <= 0) return null;
    const settings = options || {};
    const radius = Math.max(1, Number(effect.r || 80));
    const duration = Math.max(0.01, Number(effect.duration || effect.baseDuration || effect.ttl || 1));
    const fillRatio = clamp(lifeRatio, 0, 1);
    const barW = clamp(radius * 1.18, 72, 164);
    const barH = 6;
    const x = Number(effect.x || 0) - barW / 2;
    const y = Number(effect.y || 0) - Math.max(28, radius * 0.26);
    const currentTime = Number(settings.nowSeconds);
    const refillPulseSeconds = Math.max(0.01, Number(settings.refillPulseSeconds || 0.35));
    const lastExtension = Math.max(0, Number(effect.lastExtensionAmount || 0));
    let refillPulse = null;
    if (lastExtension > 0 && Number.isFinite(currentTime)) {
      const pulseAge = currentTime - Number(effect.lastExtendedAt || 0);
      if (pulseAge >= 0 && pulseAge < refillPulseSeconds) {
        const pulseAlpha = 0.78 * (1 - pulseAge / refillPulseSeconds);
        const pulseW = Math.max(5, barW * clamp(lastExtension / duration, 0.035, 0.45));
        const pulseX = x + Math.max(0, barW * fillRatio - pulseW);
        refillPulse = {
          age: pulseAge,
          alpha: pulseAlpha,
          x: pulseX,
          y,
          w: Math.min(pulseW, x + barW - pulseX),
          h: barH
        };
      }
    }
    return {
      radius,
      duration,
      fillRatio,
      color,
      x,
      y,
      w: barW,
      h: barH,
      fillW: barW * fillRatio,
      outline: {
        x: x - 0.5,
        y: y - 0.5,
        w: barW + 1,
        h: barH + 1
      },
      refillPulse
    };
  }

  function createRuneFieldGroundVisualDrawState(effect, color, lifeRatio, options) {
    const settings = options || {};
    const strokes = [];
    if (!effect || effect.ttl <= 0 || effect.activationDelay > 0 || settings.pulse === false) return { strokes };
    const bounds = settings.bounds || CombatGeometry.fieldBounds(effect, effect.verticalTolerance || 60);
    const progress = clamp(Number(effect.pulseProgress || 0), 0, 1);
    if (progress > 0.02 && !settings.reduced) {
      const pulse = Math.sin(progress * Math.PI);
      strokes.push({
        x: bounds.x + bounds.w * (1 - progress) / 2, y: bounds.y + bounds.h * (1 - progress) / 2,
        w: bounds.w * progress, h: bounds.h * progress,
        alpha: 0.45 * pulse, width: 1.4 + pulse * 1.6
      });
    }
    const age = Number(settings.nowSeconds) - Number(effect.lastPulseAt || 0);
    if (effect.lastPulseHits > 0 && age >= 0 && age < 0.16) {
      strokes.push({ ...bounds, alpha: (settings.reduced ? 0.22 : 0.46) * (1 - age / 0.16), width: 2 });
    }
    return { strokes };
  }

  function createShockBurstEffectDrawState(effect, visual) {
    if (!effect) return null;
    const duration = Math.max(0.01, Number(effect.duration || 0.72));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const alpha = clamp(effect.ttl, 0, 1);
    const color = visual && visual.color || effect.color || '#d8f6ff';
    const accent = visual && visual.accent || effect.accentColor || '#7aa7ff';
    const radius = Number(effect.r || 46);
    const bodyW = Math.max(22, Number(effect.w || 36));
    const bodyH = Math.max(34, Number(effect.h || 58));
    const pulseIndex = Number(effect.pulseIndex || 0);
    const flicker = 0.72 + Math.sin((progress + pulseIndex) * Math.PI * 8) * 0.18;
    const x = effect.x;
    const y = effect.y;
    const bolts = [];
    for (let index = 0; index < 6; index += 1) {
      const side = index % 2 ? -1 : 1;
      const top = y - bodyH * 0.48 + index * bodyH * 0.16;
      const startX = x + side * (bodyW * 0.34 + Math.sin(progress * 8 + index) * 5);
      bolts.push({
        index,
        side,
        startX,
        top,
        midX: startX + side * (10 + index % 3 * 4),
        midY: top + 9,
        endX: startX - side * 4,
        endY: top + 18
      });
    }
    const sparks = [];
    for (let index = 0; index < 7; index += 1) {
      const angle = progress * Math.PI * 2 + index * Math.PI * 2 / 7;
      const sparkRadius = radius * (0.38 + (index % 3) * 0.12);
      sparks.push({
        index,
        angle,
        radius: sparkRadius,
        x: x + Math.cos(angle) * sparkRadius,
        y: y + Math.sin(angle) * sparkRadius * 0.72,
        w: 3,
        h: 3
      });
    }
    return {
      duration,
      progress,
      alpha,
      color,
      accent,
      radius,
      bodyW,
      bodyH,
      pulseIndex,
      flicker,
      bodyAlpha: alpha * flicker,
      bodyEllipse: {
        x,
        y,
        radiusX: bodyW * 0.78 + progress * 11,
        radiusY: bodyH * 0.58 + progress * 9,
        rotation: 0
      },
      bolts,
      sparks
    };
  }

  function createChainLineEffectDrawState(effect, visual) {
    if (!effect) return null;
    const duration = Math.max(0.01, Number(effect.duration || 0.24));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const color = visual && visual.color || effect.color || '#d8f6ff';
    const accent = visual && visual.accent || effect.accentColor || '#7aa7ff';
    const dx = Number(effect.x2 || effect.x) - Number(effect.x || 0);
    const dy = Number(effect.y2 || effect.y) - Number(effect.y || 0);
    const length = Math.max(1, Math.hypot(dx, dy));
    const tx = dx / length;
    const ty = dy / length;
    const nx = -ty;
    const ny = tx;
    const head = effect.flightProgress == null
      ? clamp(0.08 + progress * 1.08, 0.08, 1)
      : 0.08 + effect.flightProgress * 0.92;
    const tail = clamp(head - 0.42, 0, 1);
    const pulseIndex = Number(effect.pulseIndex || 0);
    const points = [];
    for (let index = 0; index <= 5; index += 1) {
      const localT = index / 5;
      const t = tail + (head - tail) * localT;
      const jag = (index === 0 || index === 5) ? 0 : (index % 2 ? 1 : -1) * (8 + progress * 8 + pulseIndex * 1.5);
      points.push({
        index,
        localT,
        t,
        jag,
        x: effect.x + dx * t + nx * jag,
        y: effect.y + dy * t + ny * jag
      });
    }
    const branches = points.slice(1, -1).map((point, index) => {
      const side = index % 2 ? -1 : 1;
      return {
        index,
        side,
        fromX: point.x,
        fromY: point.y,
        toX: point.x + nx * side * (16 + progress * 10) + tx * 12,
        toY: point.y + ny * side * (16 + progress * 10) + ty * 12
      };
    });
    const pulseAlpha = Math.max(0.18, Math.sin(progress * Math.PI) * 0.86);
    const headPoint = points[points.length - 1] || { x: effect.x, y: effect.y };
    return {
      duration,
      progress,
      color,
      accent,
      dx,
      dy,
      length,
      tx,
      ty,
      nx,
      ny,
      head,
      tail,
      pulseIndex,
      pulseAlpha,
      shadowBlur: 18 * pulseAlpha,
      points,
      branches,
      headPoint,
      headRadius: 3.5 + progress * 2.5
    };
  }

  function createRecoveryPulseEffectDrawState(effect) {
    if (!effect) return null;
    const alpha = clamp(effect.ttl, 0, 1);
    const duration = Math.max(0.01, Number(effect.duration || 0.5));
    const progress = clamp(1 - Number(effect.ttl || 0) / duration, 0, 1);
    const color = effect.color || '#72e6c9';
    const accent = effect.accentColor || '#ffffff';
    const radius = Math.max(14, Number(effect.r || 42));
    const ringW = radius * (1.05 + progress * 0.65);
    const ringH = Math.max(16, radius * 0.36 * (1 + progress * 0.28));
    const x = effect.x;
    const y = effect.y;
    const rays = [];
    for (let index = -1; index <= 1; index += 1) {
      const gx = x + index * radius * 0.22;
      rays.push({
        index,
        fromX: gx,
        fromY: y - ringH * 0.68 - progress * 8,
        toX: gx + index * 4,
        toY: y - ringH * 1.22 - progress * 13
      });
    }
    return {
      alpha,
      duration,
      progress,
      color,
      accent,
      radius,
      ringW,
      ringH,
      drawAlpha: alpha * (1 - progress * 0.25),
      fillAlpha: 0.16,
      strokeAlpha: 0.74,
      accentStrokeAlpha: 0.68 * (1 - progress * 0.35),
      fillEllipse: { x, y, radiusX: ringW, radiusY: ringH, rotation: 0 },
      strokeEllipse: { x, y, radiusX: ringW * 0.82, radiusY: ringH * 0.9, rotation: 0 },
      lineWidth: 2.4,
      accentLineWidth: 1.6,
      rays
    };
  }

  function createFloatingNumberEffectDrawState(effect) {
    if (!effect) return null;
    const alpha = clamp(effect.ttl, 0, 1);
    return {
      alpha,
      color: effect.color || '#ffffff',
      font: 'bold 16px system-ui',
      textAlign: 'center',
      text: effect.text,
      x: effect.x,
      y: effect.y - (1 - alpha) * 24
    };
  }

  // Row 3 in the native 160px skill sheets draws the damaging crest around
  // (80, 101), half-width 39px. Status glyphs are centered in the cell.
  // Keep one scale and anchor across all frames. The contour marks the
  // exact extent of the resolving skill as the animated spikes move.
  function createSkillZoneDrawState(effect, bounds, category) {
    const radius = Math.max(1, Number(effect.r || 0));
    const field = effect.type === 'field';
    if (field && !bounds) bounds = CombatGeometry.fieldBounds(effect, effect.verticalTolerance || 60);
    const trap = effect.type === 'trapZone';
    const glyph = category === 'mobility' || category === 'buff' ||
      /power_break|spell_mark|burning_mark|rune_mark|mana_seal|weak_point_mark|pierce_armor|snare|tripwire/.test(effect.skillId || '');
    const duration = Math.max(0.01, Number(effect.duration || effect.ttl || 1));
    const life = clamp(Number(effect.ttl || 0) / duration, 0, 1);
    const visible = effect.activationDelay > 0 || !life ? 0 : 1;
    const fade = field || trap ? visible : visible * Math.min(1, life * 2);
    const x = Number(effect.x || 0);
    const y = Number(effect.y || 0);
    const reach = field ? Math.min(radius, bounds.h / 2) : radius;
    const size = Math.min(reach * (field || glyph ? 3 : 3.6), effect.accentOnly ? 170 : Infinity);
    // The trap's short-lived slow is a separate rectangular debuff. Its
    // circular damage cue follows charges independently of the slow.
    const slowOnly = field && effect.slow && !effect.damage;
    return {
      x, y, radius, size, lifeRatio: life, duration,
      shape: effect.accentOnly ? 'accent' : field ? 'rect' : 'circle',
      bounds,
      color: slowOnly ? '#B88AF3' : trap && !effect.armed ? '#F2EBDD' : '#F06A60',
      edgeAlpha: fade * (trap ? 0.44 : field ? 0.54 : 0.72),
      fillAlpha: fade * (trap ? 0.028 : field ? 0.065 : 0.075),
      alpha: trap || slowOnly ? 0 : fade * (field ? 0.45 : 0.82),
      spriteY: glyph ? y : y - size * 21 / 160
    };
  }

  function createFieldEffectDrawState(effect) {
    if (!effect) return null;
    const color = effect.color || '#28c7b7';
    const duration = Math.max(0.01, Number(effect.duration || effect.baseDuration || effect.ttl || 1));
    const lifeRatio = clamp(Number(effect.ttl || 0) / duration, 0, 1);
    return {
      color,
      duration,
      lifeRatio,
      runeField: !!effect.runeField
    };
  }

  function createTelegraphEffectDrawState(effect) {
    if (!effect) return null;
    const color = effect.color || '#F06A60';
    const committed = !!effect.active || Number(effect.ttl || 0) <= 0.2;
    let x = effect.x;
    let w = effect.w;
    const lines = [];
    if (effect.telegraphKind === 'charge') {
      const sign = effect.facing < 0 ? -1 : 1;
      if (effect.active && Number.isFinite(effect.front)) {
        const front = clamp(effect.front, x, x + w);
        w = sign > 0 ? x + w - front : front - x;
        if (sign > 0) x = front;
      }
      const y = effect.y + effect.h / 2;
      const count = Math.min(5, Math.floor(w / 34));
      for (let i = 0; i < count; i += 1) {
        const cx = x + (i + 0.5) * w / count;
        lines.push({ x: cx - sign * 4, y: y - 3, x2: cx + sign * 3, y2: y });
        lines.push({ x: cx - sign * 4, y: y + 3, x2: cx + sign * 3, y2: y });
      }
    } else if (effect.shots) {
      for (const shot of effect.shots) {
        const dx = shot.targetX - shot.x;
        const dy = shot.targetY - shot.y;
        for (let i = 0; i < 3; i += 1) {
          const start = i / 3;
          const end = (i + 0.75) / 3;
          lines.push({ x: shot.x + dx * start, y: shot.y + dy * start, x2: shot.x + dx * end, y2: shot.y + dy * end });
        }
      }
    }
    return {
      color,
      alpha: committed ? 0.98 : 0.72,
      fillAlpha: effect.active ? 0.35 : committed ? 0.22 : 0.1,
      thickness: committed ? 3 : 1.5,
      lines,
      x,
      y: effect.y,
      w,
      h: effect.h
    };
  }

  function createFallbackCircleEffectDrawState(effect) {
    if (!effect) return null;
    return {
      strokeStyle: effect.color || '#ffffff',
      lineWidth: 4,
      arc: {
        x: effect.x,
        y: effect.y,
        radius: effect.r || 36,
        startAngle: 0,
        endAngle: Math.PI * 2
      }
    };
  }

  function createAttractScreenDrawState(width, height) {
    const centerX = width / 2;
    const centerY = height / 2;
    return {
      background: {
        fillStyle: 'rgba(9,31,59,0.52)',
        x: 0,
        y: 0,
        w: width,
        h: height
      },
      textFillStyle: '#ffffff',
      textAlign: 'center',
      title: {
        text: 'Project Starfall',
        font: '700 28px system-ui',
        x: centerX,
        y: centerY - 12
      },
      subtitle: {
        text: 'Choose Fighter, Mage, or Archer to start the prototype.',
        font: '16px system-ui',
        x: centerX,
        y: centerY + 22
      }
    };
  }

  function createProjectileRendererAnimationFrame(projectile, animation, options) {
    if (!animation) return null;
    const settings = options || {};
    const createFrame = typeof settings.createCombatFxAnimationFrame === 'function'
      ? settings.createCombatFxAnimationFrame
      : (sourceAnimation, state, elapsed) => createCombatFxAnimationFrame(sourceAnimation, state, elapsed, settings);
    const elapsed = Math.max(0, Number(projectile && projectile.totalTtl || projectile && projectile.ttl || 0) - Number(projectile && projectile.ttl || 0));
    return createFrame(animation, projectile && projectile.combatFxState || 'projectile', elapsed);
  }

  function createEffectRendererAnimationFrame(effect, animation, options) {
    if (!animation) return null;
    const settings = options || {};
    const getFxState = typeof settings.getEffectCombatFxState === 'function'
      ? settings.getEffectCombatFxState
      : getEffectCombatFxState;
    const createFrame = typeof settings.createCombatFxAnimationFrame === 'function'
      ? settings.createCombatFxAnimationFrame
      : (sourceAnimation, state, elapsed) => createCombatFxAnimationFrame(sourceAnimation, state, elapsed, settings);
    const createTimedFrame = typeof settings.createTimedCombatFxAnimationFrame === 'function'
      ? settings.createTimedCombatFxAnimationFrame
      : (sourceAnimation, state, ttl, duration) => createTimedCombatFxAnimationFrame(sourceAnimation, state, ttl, duration, settings);
    const state = getFxState(effect);
    if (Number.isFinite(Number(effect && effect.visualAge))) {
      return createFrame(animation, state, Number(effect.visualAge));
    }
    return createTimedFrame(
      animation,
      state,
      effect && effect.ttl,
      effect && effect.duration
    );
  }

  // Keep the bright contact mark separate from the painted FX under actors.
  // Only the mark holds on a finisher. Simulation time, poses and masks do not.
  function createContactAccent(effect, reduced) {
    const finish = !!effect.finisher;
    const strong = finish || effect.critical;
    const hold = reduced ? 0 : finish ? 0.055 : strong ? 0.035 : 0;
    const age = Math.max(0, effect.duration - effect.ttl - hold);
    const progress = clamp(age / (reduced ? 0.1 : strong ? 0.205 : 0.145), 0, 1);
    if (progress >= 1) return null;
    const color = finish ? '#ffd166' : strong ? '#ffe998' : '#a7efff';
    const alpha = (1 - progress) * (reduced ? 0.66 : 0.96);
    const size = finish ? 34 : strong ? 25 : 16;
    const reach = size * (0.62 + Math.sqrt(progress) * 0.78);
    const lines = [];
    const count = reduced ? 0 : finish ? 10 : strong ? 7 : 4;
    for (let index = 0; index < count; index += 1) {
      const angle = index * (Math.PI * 2 / count) - 0.46;
      const length = reach * (index % 2 ? 0.69 : 1);
      const dx = length * Math.cos(angle) * (effect.facing < 0 ? -1 : 1);
      const dy = length * Math.sin(angle) * 0.8;
      const inset = 0.24 + progress * 0.7;
      lines.push({
        x: effect.x + dx * inset, y: effect.y + dy * inset,
        x2: effect.x + dx, y2: effect.y + dy,
        w: (index % 2 ? 1.7 : 3) * (1 - progress * 0.65),
        color: index % 2 ? '#fffdf2' : color
      });
    }
    return { x: effect.x, y: effect.y, alpha, lines, radius: (strong ? 5 : 3) * (1 - progress) };
  }

  const TRAIL_ALPHAS = [0.17, 0.38, 0.78];

  function getProjectileTravelDistance(projectile, speed) {
    if (projectile.owner === 'enemy' || !projectile.totalTtl || projectile.ttl == null) return Infinity;
    return Math.max(0, projectile.totalTtl - projectile.ttl) * speed;
  }

  function createProjectileTrail(projectile, vx, vy, reduced) {
    const speed = Math.hypot(vx, vy);
    if (!speed) return [];
    const length = Math.min(getProjectileTravelDistance(projectile, speed),
      projectile.owner === 'enemy' ? 36 : 56, speed * 0.084) * (reduced ? 0.5 : 1);
    if (!length) return [];
    const width = clamp(Number(projectile.h || 10) * 0.36, 2, 6);
    const x = projectile.x + Number(projectile.w || 0) / 2;
    const y = projectile.y + Number(projectile.h || 0) / 2;
    const lines = [];
    const count = reduced ? 1 : 3;
    for (let i = 0; i < count; i += 1) {
      const t = 1 - i / count;
      lines.push({
        x, y, x2: x - vx / speed * length * t, y2: y - vy / speed * length * t,
        w: width * (reduced ? 0.58 : 1.18 - i * 0.4),
        alpha: reduced ? 0.35 : TRAIL_ALPHAS[i]
      });
    }
    return lines;
  }

  function createHostileCore(projectile) {
    const w = Number(projectile.w || 12);
    const h = Number(projectile.h || 12);
    const x = projectile.x + w / 2;
    const y = projectile.y + h / 2;
    const r = clamp(Math.min(w, h) / 2, 3, 8);
    return [
      { x, y, r: r + 1, color: '#45182c' },
      { x, y, r, color: '#f05f52' },
      { x, y, r: r * 0.54, color: '#fff6de' }
    ];
  }

  // Resolve close, simultaneous hits once before either renderer sees them.
  // A spatial grid keeps the work bounded even for a full screen of damage.
  function layoutDamageSplats(effects, top = 0) {
    if (!effects.length) return effects;
    const occupied = new Map();
    const result = effects.slice();
    for (let index = effects.length - 1; index >= 0; index -= 1) {
      const effect = effects[index];
      if (effect.age < 0 || effect.targetType !== 'enemy' || !Number.isFinite(effect.x) || !Number.isFinite(effect.y)) continue;
      const halfWidth = clamp(String(effect.text || '').length * 6.5 * (effect.scale || 1), 16, 90);
      const left = Math.floor((effect.x - halfWidth) / 22);
      const right = Math.floor((effect.x + halfWidth) / 22);
      const minY = top + 18;
      if (effect.y < minY - 52) continue;
      // Earlier lines are already moving upward as each delayed line arrives.
      // Leave a full line of clearance after accounting for that drift.
      let y = Math.max(minY, effect.y - (effect.stacked ? Number(effect.lineIndex || 0) * 8 : 0));
      for (let step = 0; step < 3 && y >= minY + 22; step += 1) {
        let conflict = false;
        for (let column = left; column <= right && !conflict; column += 1) {
          const rows = occupied.get(column);
          if (!rows) continue;
          const row = Math.floor(y / 22);
          for (let key = row - 1; key <= row + 1; key += 1) {
            if (Math.abs(y - rows.get(key)) < 21) { conflict = true; break; }
          }
        }
        if (!conflict) break;
        y -= 22;
      }
      for (let column = left; column <= right; column += 1) {
        if (!occupied.has(column)) occupied.set(column, new Map());
        occupied.get(column).set(Math.floor(y / 22), y);
      }
      if (y !== effect.y) result[index] = { ...effect, y };
    }
    return result;
  }

  const ATTACK_TRACE_MS = 1000;
  const ATTACK_TRACE_LIMIT = 128;
  const HITBOX_COLORS = { friendly: '#67F5FF', hostile: '#FF756B', warning: '#FFD263' };

  // The diagnostic overlay owns only world coordinates. No combat entities or
  // effects are kept alive, even while the simulation is in hit stop.
  class AttackHitboxOverlay {
    constructor(now) {
      this.now = now;
      this.traces = [];
    }

    recordProjectile(projectile, hit) {
      this.record(projectile, {
        hostile: projectile.owner === 'enemy',
        hit: projectile.owner === 'party' ? undefined : hit
      });
    }

    record(shape, { hostile = false, hit } = {}) {
      if (!shape) return;
      const { x, y } = shape;
      const rect = shape.w > 0 && shape.h > 0;
      const w = rect ? shape.w : 0;
      const h = rect ? shape.h : 0;
      const r = rect ? 0 : shape.r;
      if (![x, y, w, h, r].every(Number.isFinite) || (!rect && r <= 0)) return;
      const safe = !!shape.safe;
      // Refresh identical footprints instead of stacking translucent fills.
      const index = this.traces.findIndex(t => t.x === x && t.y === y && t.w === w && t.h === h &&
        t.r === r && t.hostile === hostile && t.safe === safe);
      if (index >= 0) this.traces.splice(index, 1);
      if (this.traces.length >= ATTACK_TRACE_LIMIT) this.traces.shift();
      this.traces.push({ x, y, w, h, r, hostile, safe, hit, expiresAt: this.now() + ATTACK_TRACE_MS });
    }

    drawHistory(ctx) {
      const now = this.now();
      while (this.traces.length && this.traces[0].expiresAt <= now) this.traces.shift();
      let latest;
      for (const trace of this.traces) {
        const opacity = Math.min(1, (trace.expiresAt - now) / 200);
        this.drawShape(ctx, trace, trace.hostile ? 'hostile' : 'friendly', opacity);
        if (!trace.hostile && typeof trace.hit === 'boolean') latest = trace;
      }
      // One result label stays legible even when a volley lands together.
      if (latest) {
        const { x, y, w, h, r, hit, expiresAt } = latest;
        ctx.save();
        ctx.globalAlpha = Math.min(1, (expiresAt - now) / 200);
        ctx.translate(Math.round(x + w / 2), Math.round(y + (r > 48 ? -r : r || h) + 14));
        ctx.fillStyle = '#09172B';
        ctx.fillRect(-22, -9, 44, 18);
        ctx.fillStyle = hit ? HITBOX_COLORS.friendly : '#FFFFFF';
        ctx.font = 'bold 12px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(hit ? 'HIT' : 'MISS', 0, 1);
        ctx.restore();
      }
    }

    drawShape(ctx, shape, kind = 'friendly', traceOpacity = null) {
      const past = traceOpacity !== null;
      const color = shape.safe ? HITBOX_COLORS.friendly : HITBOX_COLORS[kind];
      ctx.save();
      ctx.beginPath();
      if (shape.w && shape.h) ctx.rect(shape.x, shape.y, shape.w, shape.h);
      else ctx.arc(shape.x, shape.y, shape.r, 0, Math.PI * 2);
      ctx.globalAlpha = past ? traceOpacity * 0.16 : 0.23;
      ctx.fillStyle = color;
      if (!shape.safe) ctx.fill();
      ctx.globalAlpha = past ? traceOpacity : 1;
      ctx.strokeStyle = '#09172B';
      ctx.lineWidth = 5;
      ctx.stroke();
      if (past) ctx.setLineDash([6, 3]);
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.restore();
    }
  }

  const api = {
    AttackHitboxOverlay,
    createContactAccent,
    getProjectileTravelDistance,
    createProjectileTrail,
    createHostileCore,
    layoutDamageSplats,
    PLAYER_SPRITE_REGISTRATION,
    ENEMY_SPRITE_REGISTRATION,
    ENEMY_SPRITE_RENDER_PROFILES,
    getEnemySpriteRenderProfile,
    createEnemySpriteRenderBox,
    advanceLocomotionPose,
    getActorAnimationElapsed,
    getEffectDrawBox,
    isEffectVisible,
    getEnemyDrawBox,
    getProjectileDrawBox,
    getVisibleEnemiesForDraw,
    getVisibleProjectilesForDraw,
    createVisualBudgetStats,
    createVisualFrameStats,
    createAdaptiveVisualQualityState,
    getWorldEffectDrawBudget,
    getDamageSplatDrawBudget,
    getWorldEffectPriority,
    getDamageSplatPriority,
    isBudgetedEffectEntryWorse,
    siftBudgetedEffectEntryUp,
    siftBudgetedEffectEntryDown,
    selectBudgetedEffectEntries,
    getBudgetedVisibleEffects,
    getVisibleWorldEffects,
    createVisualDrawListState,
    createAnimationFrameSourceRect,
    createAnimationFrameDrawState,
    createRendererAnimationFrame,
    createRendererAnimationFrameForIndex,
    getCombatFxAnimationState,
    createCombatFxAnimationFrame,
    createTimedCombatFxAnimationFrame,
    getEffectCombatFxState,
    createFriendlyProjectileDrawState,
    getProjectileCombatFxSize,
    createProjectileCombatFxDrawState,
    createEffectCombatFxDrawState,
    createFxAnimationDrawState,
    createLootPickupEffectDrawState,
    createUpgradeResultEffectDrawState,
    createPotentialCubeResultEffectDrawState,
    createPetTeleportEffectDrawState,
    createBossPhaseEffectDrawState,
    createBossHazardEffectDrawState,
    createRuneFieldTimerBarDrawState,
    createRuneFieldGroundVisualDrawState,
    createShockBurstEffectDrawState,
    createChainLineEffectDrawState,
    createRecoveryPulseEffectDrawState,
    createSemanticRecoveryDrawState,
    createFloatingNumberEffectDrawState,
    createFieldEffectDrawState,
    createSkillZoneDrawState,
    createTelegraphEffectDrawState,
    createFallbackCircleEffectDrawState,
    createAttractScreenDrawState,
    createProjectileRendererAnimationFrame,
    createEffectRendererAnimationFrame
  };

  const modules = global.ProjectStarfallEngineModules || {};
  modules.visuals = Object.assign({}, modules.visuals || {}, api);
  global.ProjectStarfallEngineModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
