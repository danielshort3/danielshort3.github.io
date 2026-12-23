(function initStarfallPractice(global) {
  'use strict';

  // A separate, disposable simulation keeps temporary ranks, loot, time,
  // input, mastery and vitals out of the hero's save and autosave paths.
  const modes = { target: 'Stationary target', moving: 'Moving target', pack: 'Group of four', boss: 'Brambleking', tempo: 'Tempo drill' };
  const practiceSkills = { Digit1: '0', Digit2: '1', Digit3: '2', Digit4: '3' };

  function createPracticeEngine(canvas, source) {
    class PracticeEngine extends global.ProjectStarfallEngine {
      // The world renderer owns the only Pixi context. Reuse decoded art on
      // a detached Canvas renderer and load missing practice assets normally.
      setupRendererBackend() {}
      loadAssets() {
        this.assets = Object.assign({}, source.assets);
        this.resolveAssetLoadReady();
      }
      spawnInitialEnemies() {}
      updateWaveSpawns() {}
      updateDungeonBossRespawns() {}
      saveGame() { return false; }
      update(delta) {
        // Practice runs its own animation loop, bypassing the main frame
        // driver. Refresh targeting and stats as actors move or buffs change.
        this.frameId += 1;
        this.invalidateFrameStatsCache();
        super.update(delta);
      }
      defeatEnemy(enemy) {
        if (enemy.defeatedAt) return;
        enemy.defeatedAt = Date.now() / 1000;
        enemy.hp = 0;
        this.clearEnemyAttackTelegraphs(enemy);
        this.stopEnemyCharge(enemy);
      }
      resolvePreparedSkill(skill, ...args) {
        const lesson = this.tempoLesson;
        if (!lesson) return super.resolvePreparedSkill(skill, ...args);
        const before = this.state.player.classMechanics;
        const stacks = before.duelistTempoExpiresAt > Date.now() / 1000 ? before.duelistTempo : 0;
        const target = before.duelistTargetUid;
        const result = super.resolvePreparedSkill(skill, ...args);
        const after = this.state.player.classMechanics;
        if (skill.id === 'duelist_flash_step') lesson.stepped = true;
        if (skill.id === 'duelist_quick_cut' && stacks && after.duelistTempo && after.duelistTargetUid !== target) {
          lesson.switched = stacks;
        }
        // The live Burst consumes Tempo only on contact.
        if (skill.id === 'fighter_momentum_burst' && stacks && !after.duelistTempo) lesson.spent = stacks;
        return result;
      }
      updateEnemies(delta) {
        if (this.practiceMode === 'boss' || this.practiceMode === 'pack') return super.updateEnemies(delta);
        const enemy = this.enemies[0];
        if (!enemy || enemy.hp <= 0) return;
        this.practiceTime += delta;
        const offset = this.practiceMode === 'moving' ? Math.sin(this.practiceTime * 1.65) * 130 : 0;
        enemy.x = enemy.spawnX + offset;
        enemy.vx = this.practiceMode === 'moving' ? Math.cos(this.practiceTime * 1.65) * 215 : 0;
        enemy.facing = offset && enemy.vx > 0 ? 1 : -1;
        this.updateEnemyAnimationState(enemy);
      }
    }
    const engine = new PracticeEngine(canvas, source.data);
    engine.userSettings.audio.musicEnabled = false;
    engine.userSettings.audio.sfxEnabled = false;
    engine.userSettings.accessibility.reducedEffects = source.getUserSettings().accessibility.reducedEffects;
    engine.combatGeometryDebug = source.combatGeometryDebug;
    return engine;
  }

  function startRound(engine, hero, mode, getBar) {
    const data = engine.data;
    const advanced = data.ADVANCED_CLASSES[hero];
    const base = advanced?.baseClass || hero;
    if (!data.BASE_CLASSES[base] || !Object.hasOwn(modes, mode) || (mode === 'tempo' && hero !== 'duelist')) return null;
    engine.tempoLesson = mode === 'tempo' ? {} : null;
    engine.practiceMode = mode;
    engine.practiceTime = 0;
    engine.chooseClass(base, { name: 'Practice' });
    const player = engine.state.player;
    player.level = 35;
    player.advancedClassId = advanced ? hero : '';
    const active = [];
    for (const skill of data.SKILLS) {
      if (skill.owner !== base && skill.owner !== hero) continue;
      engine.state.skills[skill.id] = skill.maxRank;
      if (skill.category !== 'passive') active.push({ id: 'skill:' + skill.id, skillId: skill.id, label: skill.name });
    }
    const bar = getBar(active, {}, player).suggested;
    engine.invalidateStatsCache();
    engine.changeMap('bramblekingCourt', { silent: true });
    engine.runtime.portals = [];
    engine.runtime.questNpcs = [];
    const floor = engine.runtime.platforms[0];
    const stats = engine.getStats();
    Object.assign(player, {
      x: 1590, y: floor.y - player.h, facing: 1, hp: stats.maxHp, mp: stats.maxMp, resource: 0,
      grounded: true, groundedPlatformId: floor.id, vx: 0, vy: 0
    });
    engine.snapCameraToPlayer();
    const distance = hero === 'sniper' ? 380 : base === 'fighter' ? 96 : 235;
    const ids = mode === 'boss' ? ['brambleking'] : mode === 'pack'
      ? ['briarStag', 'vineSnapper', 'thornSprout', 'glowcapHealer']
      : mode === 'tempo' ? ['thornSprout', 'thornSprout'] : [mode === 'moving' ? 'vineSnapper' : 'thornSprout'];
    engine.enemies = ids.map((id, i) => {
      const template = data.ENEMIES.find(enemy => enemy.id === id);
      const x = player.x + distance + i * (mode === 'tempo' ? 392 : 75);
      const enemy = engine.createEnemy(template, { x, platformIndex: 0, platformId: floor.id });
      const hp = mode === 'boss' ? 6500 : mode === 'pack' ? 1250 : 4000;
      // Keep encounter bonuses and knockback rules in the boss preview.
      return Object.assign(enemy, { x, spawnX: x, y: floor.y - enemy.h, grounded: true, isEncounterBoss: mode === 'boss',
        groundedPlatformId: floor.id, hp, maxHp: hp, defense: 0, facing: -1 });
    });
    return bar;
  }

  function tempoHint(engine) {
    const { switched, stepped, spent } = engine.tempoLesson;
    const stacks = engine.state.player.classMechanics.duelistTempo;
    const change = switched ? `New target reset Tempo from ${switched} to 1. ` : '';
    if (spent) return change + `Burst spent ${spent} ${spent === 1 ? 'stack' : 'stacks'} for range and damage. ` +
      (switched ? 'Restart and try 1, 1, 1, 2, 4.' : 'Restart and switch early with 1, 1, 2, 1, 4.');
    if (!stacks) return 'MP pays for skills. Hit one foe with three Quick Cuts (1) to build Tempo.';
    if (stepped) return change + 'Face the second foe and use Momentum Burst (4) before Tempo expires.';
    if (stacks >= 3) return 'Flash Step (2) to the next foe. Keep your stacks for Momentum Burst (4).';
    return 'Quick Cut (1) again. Stored power adds damage. Tempo adds range and damage.';
  }

  function openPracticeArena(ui, helpers) {
    const dialog = document.createElement('dialog');
    dialog.className = 'project-starfall-practice';
    dialog.setAttribute('aria-label', 'Practice arena');
    dialog.innerHTML = `
      <header><strong>Practice arena</strong><span>Level 35 trial · No rewards or save changes</span>
        <button type="button" data-exit>Leave</button></header>
      <div class="sf-practice-options">
        <select aria-label="Practice class"></select><select aria-label="Practice opponent"></select>
        <button type="button" data-reset>Restart</button></div>
      <div data-lesson></div>
      <div class="sf-practice-stage"><canvas aria-label="Practice fight"></canvas>
        <output aria-live="off"></output><strong data-result hidden></strong></div>
      <div class="sf-practice-controls"></div>`;
    const [classes, opponents] = dialog.querySelectorAll('select');
    const data = ui.engine.data;
    for (const [id, info] of Object.entries({ ...data.BASE_CLASSES, ...data.ADVANCED_CLASSES })) {
      classes.add(new Option(info.name, id));
    }
    for (const [id, title] of Object.entries(modes)) opponents.add(new Option(title, id));
    const player = ui.engine.state.player;
    classes.value = helpers.lesson === 'tempo' ? 'duelist' : player.advancedClassId || player.classId;
    if (helpers.lesson === 'tempo') opponents.value = 'tempo';
    const lesson = dialog.querySelector('[data-lesson]');
    const canvas = dialog.querySelector('canvas');
    const output = dialog.querySelector('output');
    const result = dialog.querySelector('[data-result]');
    const controls = dialog.querySelector('.sf-practice-controls');
    const held = new Map();
    const cooldownLabels = [];
    const engine = createPracticeEngine(canvas, ui.engine);
    let bar;
    let frame;
    let previous;
    let totalHp;
    let nextReadout = 0;
    let finished = false;
    function input(action, down) {
      const skill = bar?.[action]?.skillId;
      if (skill) {
        engine.setHeldSkill(skill, down);
        if (down) engine.useSkill(skill);
      } else engine.setInput(action, down);
    }
    function press(id, action) {
      if (finished || held.has(id)) return;
      const alreadyHeld = [...held.values()].includes(action);
      held.set(id, action);
      if (!alreadyHeld) {
        controls.querySelector(`[data-input="${action}"]`)?.setAttribute('aria-pressed', 'true');
        input(action, true);
      }
    }
    function release(id) {
      const action = held.get(id);
      if (!held.delete(id)) return;
      if (![...held.values()].includes(action)) {
        controls.querySelector(`[data-input="${action}"]`)?.setAttribute('aria-pressed', 'false');
        input(action, false);
      }
    }
    function releaseAll() {
      for (const id of held.keys()) release(id);
      engine.clearMovementQueue();
      previous = null;
    }
    function reset() {
      releaseAll();
      finished = false;
      result.hidden = true;
      const tempo = opponents.querySelector('[value="tempo"]');
      tempo.disabled = classes.value !== 'duelist';
      if (tempo.disabled && opponents.value === 'tempo') opponents.value = 'target';
      bar = startRound(engine, classes.value, opponents.value, helpers.getSkillBar);
      const preview = helpers.getPreview(classes.value);
      lesson.textContent = engine.tempoLesson ? tempoHint(engine) : helpers.getHint(classes.value) || preview.tip;
      totalHp = engine.enemies.reduce((sum, enemy) => sum + enemy.maxHp, 0);
      nextReadout = 0;
      controls.replaceChildren();
      const commands = [['left', '←', ui.getPrimaryKeyLabel('moveLeft')], ['right', '→', ui.getPrimaryKeyLabel('moveRight')],
        ['sprint', 'Sprint', ui.getPrimaryKeyLabel('sprint')], ['jump', 'Jump', ui.getPrimaryKeyLabel('jump')],
        ['attack', 'Attack', ui.getPrimaryKeyLabel('attack')],
        ...bar.map((move, i) => [String(i), move.label, String(i + 1)])];
      cooldownLabels.length = 0;
      commands.forEach(([action, label, binding]) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.input = action;
        button.setAttribute('aria-pressed', 'false');
        const key = document.createElement('kbd');
        key.textContent = binding;
        if (bar[action]) cooldownLabels[action] = key;
        button.append(key, document.createTextNode(label));
        controls.append(button);
      });
    }
    function tick(time) {
      if (!dialog.open || !dialog.isConnected || !ui.isModalOpen || ui.isStartScreenOpen) {
        if (dialog.open) dialog.close();
        return;
      }
      if (!finished && !document.hidden) {
        const dt = Math.min(1 / 25, previous == null ? 1 / 60 : (time - previous) / 1000);
        previous = time;
        engine.update(dt);
        const hero = engine.state.player;
        const stats = engine.getStats();
        const remaining = engine.enemies.reduce((sum, enemy) => sum + Math.max(0, enemy.hp), 0);
        const defeated = engine.state.mapId !== 'bramblekingCourt';
        finished = defeated || remaining <= 0;
        if (time >= nextReadout || finished) {
          nextReadout = time + 100;
          const widget = global.ProjectStarfallUiModules.resourceWidgets.getResourceWidgetData({
            state: engine.state, stats, resourceTargets: engine.getClassResourceTargets()
          });
          if (engine.tempoLesson) {
            const hint = tempoHint(engine);
            if (lesson.textContent !== hint) lesson.textContent = hint;
          }
          const line = 'HP ' + Math.ceil(hero.hp) + '/' + stats.maxHp + ' · MP ' + Math.ceil(hero.mp) +
            ' · ' + (engine.tempoLesson ? 'Power stored' : engine.getResourceName()) + ' ' + Math.round(hero.resource) +
            (widget.status ? (engine.tempoLesson ? ' · Tempo ' : ' · ') + widget.status : '') + ' · Damage ' + Math.max(0, Math.round(totalHp - remaining));
          if (output.textContent !== line) output.textContent = line;
          const cooldowns = engine.getActiveCooldowns();
          bar.forEach((entry, i) => {
            const cd = cooldowns.find(item => item.skillId === entry.skillId);
            const key = cooldownLabels[i];
            const label = cd ? cd.remaining.toFixed(1) + 's' : String(i + 1);
            if (key.textContent !== label) key.textContent = label;
          });
        }
        if (!defeated) engine.draw();
        if (finished) {
          releaseAll();
          result.textContent = defeated ? 'Try again · Restart to practice' : 'Clear · Restart or try another class';
          result.hidden = false;
        }
      }
      frame = requestAnimationFrame(tick);
    }
    dialog.addEventListener('keydown', event => {
      if (event.target.tagName === 'SELECT' || event.metaKey || event.altKey) return;
      if (event.ctrlKey && event.code !== 'ControlLeft' && event.code !== 'ControlRight' &&
        !held.has('ControlLeft') && !held.has('ControlRight')) return;
      const binding = ui.getActionsForCode(event.code).find(entry =>
        (entry.type === 'hold' && entry.input !== 'loot') || entry.action === 'attack');
      const action = binding?.input || binding?.action || practiceSkills[event.code];
      if (action) {
        event.preventDefault();
        if (!event.repeat) press(event.code, action);
      }
    });
    dialog.addEventListener('keyup', event => release(event.code));
    controls.addEventListener('pointerdown', event => {
      if (event.button !== 0) return;
      const button = event.target.closest('[data-input]');
      if (!button) return;
      event.preventDefault();
      button.setPointerCapture(event.pointerId);
      press(event.pointerId, button.dataset.input);
    });
    controls.addEventListener('pointermove', event => {
      const action = held.get(event.pointerId);
      if (action === 'sprint' && event.pointerType === 'touch') {
        const direction = document.elementFromPoint(event.clientX, event.clientY)?.closest('[data-input]')?.dataset.input;
        const id = 'steer:' + event.pointerId;
        if (!held.has(id)) {
          if (direction === 'left' || direction === 'right') press(id, direction);
        } else if (held.get(id) !== direction) {
          release(id);
          release(event.pointerId);
        }
        return;
      }
      if (event.pointerType !== 'touch' || !['left', 'right', 'jump'].includes(action)) return;
      const target = document.elementFromPoint(event.clientX, event.clientY)?.closest('[data-input]');
      if (!target || !controls.contains(target)) return;
      const next = target.dataset.input;
      if (action === next) return;
      if (action === 'jump' ? next !== 'attack' && !bar[next] : next !== 'left' && next !== 'right') return;
      release(event.pointerId);
      press(event.pointerId, next);
    });
    for (const name of ['pointerup', 'lostpointercapture', 'pointercancel']) {
      controls.addEventListener(name, event => {
        if (held.has(event.pointerId) && name !== 'pointerup') engine.clearMovementQueue();
        release('steer:' + event.pointerId);
        release(event.pointerId);
      });
    }
    controls.addEventListener('click', event => {
      const button = event.target.closest('[data-input]');
      if (!button || event.detail !== 0) return;
      press('activate', button.dataset.input);
      requestAnimationFrame(() => release('activate'));
    });
    const restart = () => { reset(); dialog.querySelector('[data-reset]').focus({ preventScroll: true }); };
    classes.onchange = opponents.onchange = restart;
    dialog.querySelector('[data-reset]').onclick = restart;
    dialog.querySelector('[data-exit]').onclick = () => dialog.close();
    dialog.addEventListener('close', () => {
      cancelAnimationFrame(frame);
      releaseAll();
      window.removeEventListener('blur', releaseAll);
      orientation?.removeEventListener?.('change', releaseAll);
      document.removeEventListener('visibilitychange', releaseAll);
      engine.stop();
      dialog.remove();
      ui.practiceArena = null;
      ui.focusCanvas();
    }, { once: true });
    const orientation = window.matchMedia?.('(orientation: landscape)');
    orientation?.addEventListener?.('change', releaseAll);
    window.addEventListener('blur', releaseAll);
    document.addEventListener('visibilitychange', releaseAll);
    ui.getFullscreenHost().appendChild(dialog);
    dialog.showModal();
    reset();
    frame = requestAnimationFrame(tick);
    return dialog;
  }

  const api = { openPracticeArena, createPracticeEngine, startRound };
  const modules = global.ProjectStarfallUiModules = global.ProjectStarfallUiModules || {};
  modules.practice = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
