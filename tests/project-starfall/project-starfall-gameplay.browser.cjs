'use strict';

const assert = require('node:assert/strict');
const os = require('node:os');
const path = require('node:path');
const fs = require('node:fs');
const { chromium } = require('playwright');
const { expect } = require('@playwright/test');
const { createLocalServer } = require('../../build/dev');

const canvas = '#project-starfall-canvas';
const confirm = '[data-starfall-character-create-confirm]';

async function capture(page, name) {
  if (!process.env.BROWSER_ARTIFACT_DIR) return;
  fs.mkdirSync(process.env.BROWSER_ARTIFACT_DIR, { recursive: true });
  await page.screenshot({ path: path.join(process.env.BROWSER_ARTIFACT_DIR, 'starfall-' + name + '.png') });
}

async function visitTitle(page, base) {
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== base) return route.abort();
    if (url.pathname.startsWith('/api/')) return route.fulfill({ status: 503, json: {} });
    return route.continue();
  });
  await page.goto(base + '/games/project-starfall', { waitUntil: 'domcontentloaded' });
  const consent = page.locator('#pcz-reject');
  if (await consent.isVisible()) await consent.evaluate(button => button.click());
  await expect(page.locator('.project-starfall-stage-panel')).not.toHaveClass(/is-playing/);
}

async function start(page, base, hero, mobile) {
  await visitTitle(page, base);
  await page.locator('[data-starfall-start-screen] [data-starfall-action="load"]').click();
  await page.locator('[data-starfall-character-slot]').first().click();
  await page.locator('[data-starfall-character-create-open]').click();
  await page.locator('[data-starfall-character-name]').fill('Nova');
  await page.locator(confirm).click();
  for (const id of mobile ? [hero] : ['fighter', 'archer', hero]) {
    await page.locator('[data-starfall-character-class="' + id + '"]').click();
    await expect.poll(() => page.evaluate(id => {
      const { ui, engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      const preview = ui.getCharacterSelectPreviewContexts().find(entry => !entry.slot);
      if (!preview || preview.classData.id !== id) return false;
      const paths = ui.getCharacterSelectPreviewAssetPaths();
      return paths.some(path => path.includes('class-actions-')) && paths.some(path => path.includes('equipment-atlases/')) &&
        paths.every(path => !!engine.getAsset(path));
    }, id)).toBe(true);
    if (mobile) continue;
    const sample = async () => page.evaluate(() => {
      const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      const preview = ui.getCharacterSelectPreviewContexts().find(entry => !entry.slot);
      const start = ui.characterSelectPreviewStartedAt;
      try {
        const frames = [0.82, 1.01].map(age => {
          ui.characterSelectPreviewStartedAt = Date.now() / 1000 - age;
          if (!ui.drawCharacterSelectSpritePreviewFrame(preview)) throw Error('Missing class preview');
          return preview.canvas.toDataURL();
        });
        return frames[0] !== frames[1];
      } finally {
        ui.characterSelectPreviewStartedAt = start;
      }
    });
    assert(await sample(), id + ' anticipation and contact must have different silhouettes');
    await page.emulateMedia({ reducedMotion: 'reduce' });
    assert.equal(await sample(), false, 'reduced-motion character selection uses a still pose');
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    // A Playwright click can silently scroll a clipped confirmation button into view.
    await expect(page.locator(confirm)).toBeInViewport({ ratio: 1 });
    await expect.poll(() => page.locator('.project-starfall-character-choice-art').evaluateAll(icons => {
      const inside = icons.every(icon => {
        const tile = icon.parentElement.getBoundingClientRect();
        const img = icon.getBoundingClientRect();
        return icon.naturalWidth > 0 && img.width >= 32 && img.top >= tile.top && img.bottom <= tile.bottom;
      });
      return inside ? new Set(icons.map(icon => icon.src)).size : 0;
    })).toBe(3);
  }
  if (!mobile) await capture(page, 'classes');
  await page.locator(confirm).click();
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.running);
}

async function clickRegion(page, fields) {
  const point = await page.waitForFunction(fields => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const hit = ui.canvasHitRegions.find(region => Object.entries(fields).every(([key, value]) => region[key] === value));
    if (!hit) return null;
    const el = document.querySelector('#project-starfall-canvas');
    const rect = el.getBoundingClientRect();
    return [rect.left + (hit.x + hit.w / 2) * rect.width / el.width,
      rect.top + (hit.y + hit.h / 2) * rect.height / el.height];
  }, fields);
  await page.mouse.click(...await point.jsonValue());
  await point.dispose();
}

async function checkQuestOverlay(page, backend) {
  const alignment = await page.evaluate(async backend => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    engine.setRendererBackend(backend);
    const npc = engine.getQuestNpcSnapshot('greenrootMeadow').npcs.find(entry => entry.id === 'greenroot_guide');
    const player = engine.state.player;
    player.x = npc.x;
    player.y = npc.y - player.h + npc.h;
    engine.snapCameraToPlayer();
    const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
    await frame();
    await frame();
    const offsets = [];
    engine.setInput('right', true);
    try {
      for (let step = 0; step < 35; step += 1) {
        await frame();
        const marker = ui.canvasHitRegions.find(r => r.npcId === npc.id && r.questId === npc.iconStates[0].questId &&
          r.type.startsWith('quest-npc-'));
        if (marker && engine.rendererBackendStatus === backend) {
          // Damage can leave a short camera impulse. Compare to the rendered world, including that movement.
          const cameraX = engine.camera.x + engine.getCombatFeedbackCameraOffset().x;
          offsets.push({ x: marker.x, world: marker.x + Math.round(cameraX * engine.getWorldZoom()) });
        }
      }
    } finally {
      engine.setInput('right', false);
    }
    const world = offsets.map(sample => sample.world);
    return { drift: Math.max(...world) - Math.min(...world), positions: new Set(offsets.map(sample => sample.x)).size };
  }, backend);
  assert(alignment.positions > 4 && alignment.drift <= 1, backend + ' quest icon must track the camera ' + JSON.stringify(alignment));
}

async function checkQuestScroll(page) {
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.setQuestPrompt({
    action: 'active', title: 'A long journey', npcName: 'Quartermaster', buttonLabel: 'Close',
    summary: 'Return to Greenroot Meadow and speak with your guide. '.repeat(60),
    objectives: Array.from({ length: 9 }, (_, i) => ({ label: 'Waypoint ' + (i + 1), goal: 3, value: i % 3 })),
    rewardSummary: '75 coins'
  }));
  const quest = page.locator('.project-starfall-touch-quest');
  const body = quest.getByRole('region');
  await expect(quest.locator('[data-quest-confirm]')).toBeInViewport({ ratio: 1 });
  assert(!await quest.evaluate(el => el.matches(':modal')), 'NPC windows must leave the world interactive');
  const position = () => page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.state.player.x;
  });
  const x = await position();
  await page.keyboard.down('ArrowRight');
  await expect.poll(position).toBeGreaterThan(x + 4);
  await page.keyboard.up('ArrowRight');
  await expect(quest).toBeVisible();
  assert(await body.evaluate(el => el.scrollHeight > el.clientHeight));
  await expect(body.locator('li')).toHaveCount(9);
  await expect(body.locator('li').last()).toContainText('Waypoint 9');
  await body.focus();
  await page.keyboard.press('End');
  await expect(quest.getByText(/75 coins/)).toBeInViewport({ ratio: 1 });
  await expect(quest.locator('[data-quest-confirm]')).toBeInViewport({ ratio: 1 });
  await page.keyboard.press('Escape');
  await expect(quest).toBeHidden();
}

async function followFirstGate(page) {
  // The two ramps carry a new character above the door. Following the guide
  // must get the player down to the gate without placing them there by hand.
  const gate = await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.runtime.portals.find(portal => portal.destinationMapId === 'greenrootMeadow');
  });
  const reach = x => page.waitForFunction(left => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.state.player.x >= left;
  }, x);
  await page.keyboard.down('ArrowRight');
  await page.keyboard.down('x');
  await reach(gate.x - 200);
  await page.keyboard.up('x');
  await reach(gate.x - 8);
  await page.keyboard.up('ArrowRight');
  await page.waitForFunction(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const step = ui.snapshot.onboarding.nextStep;
    return engine.state.player.grounded && step?.id === 'travel_greenroot' &&
      ui.getGuideInstruction(step).includes('Hold Down and press Space');
  });
  await capture(page, 'gate-above');
  await page.keyboard.down('ArrowDown');
  await page.keyboard.press('Space');
  await page.waitForFunction(id => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.state.player.activePortalId === id && engine.state.player.grounded;
  }, gate.id);
  await page.keyboard.up('ArrowDown');
  await page.keyboard.press('ArrowUp');
  await page.waitForFunction(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.state.mapId === 'greenrootMeadow' && !ui.mapTransition?.active && engine.enemies.length > 1;
  });
}

async function checkKeybindPrompt(page) {
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('keybinds'));
  const points = await page.waitForFunction(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const el = document.querySelector('#project-starfall-canvas');
    const rect = el.getBoundingClientRect();
    const keys = ['Space', 'ControlLeft'].map(code => ui.canvasHitRegions.find(r => r.type === 'key-target' && r.code === code));
    return keys.every(Boolean) && keys.map(r => [rect.x + (r.x + r.w / 2) * rect.width / el.width,
      rect.y + (r.y + r.h / 2) * rect.height / el.height]);
  });
  const [from, to] = await points.jsonValue();
  await points.dispose();
  await page.mouse.move(...from);
  await page.mouse.down();
  await page.mouse.move(...to, { steps: 8 });
  await page.mouse.up();
  const bindings = () => page.evaluate(() => {
    const { ui, engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return [ui.getEditorKeyOwner('ControlLeft'), ui.getKeyOwner('Space'), engine.serialize().ui.keybinds.jump,
      ui.confirmPrompt?.id || '', ui.openWindows.includes('keybinds')];
  });
  await clickRegion(page, { type: 'close-window', panelId: 'keybinds' });
  await expect.poll(bindings).toEqual(['jump', 'jump', ['Space'], 'save-keybinds', true]);
  await capture(page, 'save-keybindings');
  await clickRegion(page, { type: 'confirm-prompt-cancel' });
  await expect.poll(bindings).toEqual(['jump', 'jump', ['Space'], '', true]);
  await page.keyboard.press('Escape');
  await clickRegion(page, { type: 'confirm-prompt-discard' });
  await expect.poll(bindings).toEqual(['', 'jump', ['Space'], '', false]);
}

async function checkJumpChords(page) {
  const previous = await page.evaluate(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const previous = structuredClone(ui.keybinds);
    ui.openPanel('keybinds');
    if (!ui.assignActionToKey('jump', 'ControlLeft')) throw Error('Could not bind Ctrl to Jump');
    ui.closePanel('keybinds');
    if (ui.selectedBindActionId) throw Error('Closed controls retained a selected binding');
    window.addEventListener('keydown', event => {
      if (event.ctrlKey && event.code === 'KeyD') window.starfallChordHandled = event.defaultPrevented;
    });
    return previous;
  });
  try {
    await clickRegion(page, { type: 'confirm-prompt-accept' });
    await page.waitForFunction(() => {
      const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      return !ui.confirmPrompt && !ui.isModalOpen && ui.getKeyOwner('ControlLeft') === 'jump';
    });
    await page.keyboard.down('ControlLeft');
    await page.keyboard.down('d');
    assert(await page.evaluate(() => {
      const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      return window.starfallChordHandled && engine.input.jump && engine.input.right;
    }), 'jump + D must steer right and consume the shortcut');
    await page.keyboard.up('d');
    await page.keyboard.down('ArrowLeft');
    await page.keyboard.down('j');
    await page.waitForFunction(() => {
      const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      const { left, jump, attack } = engine.input;
      return left && jump && attack && !engine.state.player.grounded;
    });
    await page.keyboard.up('ControlLeft');
    await page.waitForFunction(() => {
      const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      return engine.input.left && engine.state.player.grounded && engine.state.player.animationState === 'basic';
    });
  } finally {
    for (const key of ['j', 'ArrowLeft', 'ControlLeft', 'd']) await page.keyboard.up(key);
    await page.evaluate(bindings => {
      const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      ui.keybinds = bindings;
      ui.saveKeybinds();
    }, previous);
  }
}

async function desktop(page, base) {
  await start(page, base, 'mage', false);
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.rendererBackendStatus === 'pixi');
  const previewLoads = await page.evaluate(() => performance.getEntriesByType('resource')
    .filter(entry => entry.name.includes('/players/class-actions-')).length);
  assert.equal(previewLoads, 1, 'Pixi reuses the class sheet decoded for the preview');
  for (const [width, height] of [[1280, 720], [1366, 768], [1440, 900], [1920, 1080], [2560, 1440], [1280, 720]]) {
    await page.setViewportSize({ width, height });
    await expect.poll(() => page.locator(canvas).evaluate(el => {
      const stage = el.getBoundingClientRect();
      return stage.width > 800 && Math.abs(stage.height - innerHeight) <= 1 &&
        Math.abs(stage.width / stage.height - 1280 / 806) < 0.01 &&
        stage.left >= -1 && stage.right <= innerWidth + 1 &&
        [stage.top + 4, stage.bottom - 4].every(y => el === document.elementFromPoint(innerWidth / 2, y));
    }), { message: 'Entire play area and status bar must fit at ' + width + 'x' + height }).toBe(true);
    if (width === 1440) await capture(page, 'town');
  }

  const player = () => page.evaluate(() => {
    const { hp, mp, x } = document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player;
    return { hp, mp, x };
  });
  const initial = await player();
  await page.keyboard.down('ArrowLeft');
  await expect.poll(async () => (await player()).x).toBeLessThan(initial.x - 10);
  await page.keyboard.press('i');
  const liveBag = () => page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return ui.isInventoryOnly() && !engine.combatPaused;
  });
  await expect.poll(liveBag).toBe(true);
  const opening = await player();
  await expect.poll(async () => (await player()).x).toBeLessThan(opening.x - 8);
  await page.keyboard.up('ArrowLeft');
  await page.keyboard.down('ArrowRight');
  await expect.poll(async () => (await player()).x).toBeGreaterThan(opening.x + 8);
  await page.keyboard.up('ArrowRight');
  await page.keyboard.press('j');
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.snapshot.onboarding.nextStep?.id === 'travel_greenroot');
  assert(await liveBag(), 'the attack must work with Inventory still open');
  await page.keyboard.press('i');
  await expect.poll(liveBag).toBe(false);
  await page.waitForFunction(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return !engine.pendingPlayerAttack && !engine.getBasicAttackBlockReason(engine.state.player);
  });
  await clickRegion(page, { type: 'hud-skill' });
  await expect.poll(async () => (await player()).mp).toBeLessThan(initial.mp);
  assert.equal((await player()).hp, initial.hp, 'firing left in town must not hit the caster');

  for (const active of [true, false]) {
    await page.keyboard.press('Alt+F3');
    await expect.poll(() => page.evaluate(() =>
      !!document.querySelector('[data-starfall-root]').ProjectStarfall.engine.combatGeometryDebug)).toBe(active);
  }

  await page.keyboard.press('Escape');
  const menu = () => page.evaluate(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return ui.isCommandOpen && ui.commandPage;
  });
  await expect.poll(menu).toBe('main');
  for (const sub of ['channels', 'more']) {
    await clickRegion(page, { type: 'menu-action', action: sub + 'Menu' });
    await expect.poll(menu).toBe(sub);
    await page.keyboard.press('Escape');
    await expect.poll(menu).toBe('main');
  }
  await page.keyboard.press('Escape');
  await expect.poll(menu).toBe(false);
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.setRendererBackend('canvas'));
  await expect(page.locator('.project-starfall-canvas-wrap')).not.toHaveClass(/is-pixi-renderer/);
  await clickRegion(page, { type: 'menu-panel', panelId: 'skills' });
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.getTopWindowId() === 'skills');
  await capture(page, 'skills-canvas');
  const progress = () => page.evaluate(() => {
    const { player, skills } = document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state;
    return { name: player.name, points: player.baseSkillPoints, skills: { ...skills } };
  });
  const before = await progress();
  const second = await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.canvasHitRegions
    .filter(region => region.type === 'skill-card')[1].skillId);
  await clickRegion(page, { type: 'skill-card', skillId: second });
  await page.waitForFunction(id => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.selectedSkillId === id, second);
  await clickRegion(page, { type: 'skill-card', skillId: 'mage_magic_bolt' });
  assert.deepEqual(await progress(), before, 'inspecting a skill should never spend a point');
  await clickRegion(page, { type: 'skill-rank' });
  await expect.poll(async () => (await progress()).points).toBe(before.points - 1);
  const ranked = await progress();
  assert.notDeepEqual(ranked.skills, before.skills);
  const mageKey = () => page.evaluate(() =>
    document.querySelector('[data-starfall-root]').ProjectStarfall.ui.keybinds['skill:mage_magic_bolt']);
  const barClick = command => clickRegion(page, { type: 'skill-bar', command });
  await barClick('mage_magic_bolt');
  await barClick('slot:2');
  await expect.poll(mageKey).toEqual(['Digit3']);
  await barClick('suggest');
  await barClick('cancel');
  assert.deepEqual(await mageKey(), ['Digit3'], 'preview should leave custom shortcuts alone');
  assert.deepEqual(await progress(), ranked, 'moving a skill must not use skill points');
  await barClick('practice');
  const trial = page.getByRole('dialog', { name: 'Practice arena' });
  await expect(trial).toBeVisible();
  await trial.getByLabel('Practice class').selectOption('fighter');
  await page.keyboard.down('1');
  try {
    await expect(trial.locator('output')).toContainText(/Damage [1-9]/);
  } finally {
    await page.keyboard.up('1');
  }
  await trial.getByLabel('Practice opponent').selectOption('boss');
  await expect(trial.getByLabel('Practice opponent')).toHaveValue('boss');
  await capture(page, 'practice-boss');
  await page.keyboard.press('Escape');
  await expect(trial).toHaveCount(0);
  assert.deepEqual(await progress(), ranked);
  assert.deepEqual(await mageKey(), ['Digit3']);
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => !document.querySelector('[data-starfall-root]').ProjectStarfall.ui.getTopWindowId());
  await checkKeybindPrompt(page);
  assert.equal((await player()).hp, initial.hp);
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('settings'));
  await clickRegion(page, { type: 'difficulty', value: 'ascendant' });
  await expect.poll(() => page.evaluate(() =>
    document.querySelector('[data-starfall-root]').ProjectStarfall.engine.getDifficultyId())).toBe('ascendant');
  await clickRegion(page, { type: 'difficulty', value: 'veteran' });
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => !document.querySelector('[data-starfall-root]').ProjectStarfall.ui.getTopWindowId());
  await page.keyboard.press('Escape');
  await clickRegion(page, { type: 'menu-action', action: 'save' });
  await expect.poll(menu).toBe(false);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.locator('[data-starfall-start-screen] [data-starfall-action="load"]').click();
  await page.locator('[data-starfall-character-slot]').first().click();
  await expect.poll(() => page.evaluate(() => {
    const { ui, engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const preview = ui.getCharacterSelectPreviewContexts()?.find(entry => entry.slot);
    if (!preview) return '';
    const weapon = ui.getPreviewEquipment(preview).weapon;
    return weapon && engine.getAsset(engine.getEquipmentVisual(weapon)?.atlas?.sheet) ? weapon.id : '';
  })).toBe('training_wand');
  await page.locator('[data-starfall-character-start]').click();
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.running);
  assert.deepEqual(await progress(), ranked, 'reload must preserve the character and exactly one upgrade');
  assert.deepEqual(await mageKey(), ['Digit3'], 'the shortcut belongs to the saved character');

  // Keep the same physical Sprint hold across neutral and an attack.
  const sprinting = () => page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.input.sprint && engine.state.player.vx > engine.getStats().speed * 1.5;
  });
  await page.keyboard.down('x');
  await page.keyboard.down('ArrowRight');
  await expect.poll(sprinting).toBe(true);
  await page.keyboard.up('ArrowRight');
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.vx === 0);
  await page.keyboard.down('ArrowRight');
  await expect.poll(sprinting).toBe(true);
  await page.keyboard.press('j');
  await page.waitForFunction(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.state.player.animationState === 'basic' && engine.input.sprint;
  });
  await expect.poll(sprinting).toBe(true);
  await page.keyboard.up('x');
  await expect.poll(sprinting).toBe(false);
  await page.keyboard.up('ArrowRight');

  await followFirstGate(page);
  await page.keyboard.press('Escape');
  const paused = () => page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.combatPaused);
  await expect.poll(menu).toBe('main');
  await expect.poll(paused).toBe(false);
  const field = () => page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return [engine.state.player.hp, ...engine.enemies.map(enemy => [enemy.x, enemy.y, enemy.hp])];
  });
  const beforeMenuMove = await field();
  await expect.poll(field).not.toEqual(beforeMenuMove);
  const startX = (await player()).x;
  await page.keyboard.down('ArrowRight');
  await expect.poll(async () => (await player()).x).toBeGreaterThan(startX + 6);
  await expect.poll(menu).toBe('main');
  await page.keyboard.press('Escape');
  await page.keyboard.press('k');
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.getTopWindowId() === 'skills');
  const withSkills = (await player()).x;
  await expect.poll(async () => (await player()).x).toBeGreaterThan(withSkills + 6);
  await page.keyboard.up('ArrowRight');
  await page.keyboard.press('j');
  await page.waitForFunction(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return ui.isModalOpen && !engine.combatPaused && engine.state.player.animationState === 'basic';
  });
  await page.keyboard.press('Escape');
  await page.keyboard.press('i');
  await expect.poll(liveBag).toBe(true);
  const movingField = await field();
  await expect.poll(field).not.toEqual(movingField);
  assert(await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const player = engine.state.player;
    player.invulnerableUntil = 0;
    const hp = player.hp;
    engine.damagePlayer(10, engine.enemies[0]);
    return player.hp < hp;
  }), 'Inventory must not shield the player from incoming damage');
  await page.keyboard.press('Escape');
  await expect.poll(liveBag).toBe(false);
  await checkQuestOverlay(page, 'pixi');
  await checkQuestOverlay(page, 'canvas');
  await checkQuestScroll(page);
  await checkJumpChords(page);

  const other = await page.context().newPage();
  await visitTitle(other, base);
  await other.locator('[data-starfall-start-screen] [data-starfall-action="load"]').click();
  await expect(other.locator('.project-starfall-save-notice')).toContainText('another tab');
  await page.keyboard.press('Escape');
  await clickRegion(page, { type: 'menu-action', action: 'title' });
  await expect(page.locator('[data-starfall-start-screen]')).toBeVisible();
  await expect(page.locator('.project-starfall-stage-panel')).not.toHaveClass(/is-playing/);
  await other.getByRole('button', { name: 'Try again' }).click();
  await expect(other.locator('[data-starfall-character-slot]').first()).toContainText('Nova');
  await other.close();
}

async function checkTouchGestures(page) {
  const controls = page.locator('[data-starfall-touch-controls]');
  const point = async (selector, id) => {
    const rect = await controls.locator(selector).boundingBox();
    return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2, id };
  };
  const button = (id, finger) => point('[data-starfall-touch-action="' + id + '"]', finger);
  const center = await point('[data-starfall-touch-stick]', 1);
  const left = await button('moveLeft', 1);
  const right = await button('moveRight', 1);
  const sprint = await button('sprint', 1);
  const jump = await button('jump', 2);
  const attack = await button('attack', 2);
  const input = () => page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return ['left', 'right', 'up', 'down', 'jump', 'attack', 'sprint'].filter(key => engine.input[key]);
  });
  const session = await page.context().newCDPSession(page);
  const touch = (type, ...touchPoints) => session.send('Input.dispatchTouchEvent', { type, touchPoints });
  await touch('touchStart', sprint);
  await touch('touchMove', right);
  await expect.poll(input).toEqual(['right', 'sprint']);
  await touch('touchStart', right, attack);
  await expect.poll(input).toEqual(['right', 'attack', 'sprint']);
  await touch('touchEnd', attack);
  await expect.poll(input).toEqual(['right', 'sprint']);
  await touch('touchCancel');
  await expect.poll(input).toEqual([]);
  const secondFinger = { ...right, id: 2 };
  await touch('touchStart', sprint);
  await touch('touchStart', sprint, secondFinger);
  await expect.poll(input).toEqual(['right', 'sprint']);
  await touch('touchEnd', secondFinger);
  await expect.poll(input).toEqual(['sprint']);
  await touch('touchStart', sprint, { ...left, id: 2 });
  await expect.poll(input).toEqual(['left', 'sprint']);
  await touch('touchEnd');
  await expect.poll(input).toEqual([]);
  await touch('touchStart', center);
  await touch('touchMove', right);
  await expect.poll(input).toEqual(['right']);
  await touch('touchStart', right, attack);
  await expect.poll(input).toEqual(['right', 'attack']);
  await touch('touchMove', center, attack);
  await expect.poll(input).toEqual(['attack']);
  await touch('touchMove', left, attack);
  await expect.poll(input).toEqual(['left', 'attack']);
  await touch('touchCancel');
  await expect.poll(input).toEqual([]);
  await expect(controls.locator('[aria-pressed="true"]')).toHaveCount(0);
  await touch('touchStart', right, jump);
  await expect.poll(input).toEqual(['right', 'jump']);
  await touch('touchMove', right, attack);
  await expect.poll(input).toEqual(['right', 'attack']);
  await touch('touchEnd');
  await expect.poll(input).toEqual([]);
  await touch('touchStart', left, jump, { ...attack, id: 3 });
  await expect.poll(input).toEqual(['left', 'jump', 'attack']);
  await touch('touchEnd', jump);
  await expect.poll(input).toEqual(['left', 'attack']);
  await touch('touchEnd');
  await expect.poll(input).toEqual([]);
  await touch('touchStart', attack);
  await expect.poll(input).toEqual(['attack']);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(input).toEqual([]);
  await touch('touchEnd');
  await session.detach();
}

async function checkMageRoll(page, jump, attack, bolt, blink) {
  const session = await page.context().newCDPSession(page);
  const touch = async (type, button) => {
    const rect = button && await button.boundingBox();
    const touchPoints = rect ? [{ id: 1, x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 }] : [];
    await session.send('Input.dispatchTouchEvent', { type, touchPoints });
  };
  try {
    for (const action of [attack, bolt, blink].filter(Boolean)) {
      await touch('touchStart', jump);
      await expect(jump).toHaveAttribute('aria-pressed', 'true');
      if (!blink) await page.waitForFunction(() => !document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.grounded);
      await touch('touchMove', action);
      await expect(action).toHaveAttribute('aria-pressed', 'true');
      await expect(jump).toHaveAttribute('aria-pressed', 'false');
      // Release the first attack in midair. Keep the second gesture held through landing.
      if (!blink && action === bolt) {
        const mana = () => page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.mp);
        const before = await mana();
        await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.grounded);
        await expect.poll(mana).toBeLessThan(before);
      }
      await touch('touchEnd');
      await expect(action).toHaveAttribute('aria-pressed', 'false');
      if (!blink) await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.grounded);
    }
  } finally {
    await session.detach();
  }
}

async function touchMage(page, base) {
  await start(page, base, 'mage', true);
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.dismissOnboardingGuide());
  await expect(page.locator('[data-starfall-touch-hint]')).toHaveText('Hold Attack to fire on landing.');
  const bolt = page.locator('[data-starfall-touch-skill="mage_magic_bolt"]');
  const mana = () => page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.mp);
  const before = await mana();
  await checkMageRoll(page, page.locator('[data-starfall-touch-action="jump"]'),
    page.locator('[data-starfall-touch-action="attack"]'), bolt);
  assert(await mana() < before, 'holding Magic Bolt through landing casts it');
  await capture(page, 'touch-mage');
  const prompt = page.getByRole('dialog', { name: 'Save keybinding changes?' });
  for (const [width, height, choice] of [[320, 568, 'Keep editing'], [568, 320, 'Discard'], [390, 844, 'Save']]) {
    await page.setViewportSize({ width, height });
    await page.evaluate(() => {
      const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      if (!ui.openWindows.includes('keybinds')) {
        ui.openPanel('keybinds');
        ui.assignActionToKey('jump', 'ControlLeft');
      }
      ui.closePanel('keybinds');
    });
    await expect(prompt).toBeInViewport({ ratio: 1 });
    await prompt.getByRole('button', { name: choice, exact: true }).tap();
    await expect(prompt).toBeHidden();
    assert.deepEqual(await page.evaluate(() => {
      const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      return [ui.keybinds.jump, ui.isModalOpen, !!ui.keybindDraft];
    }), [choice === 'Save' ? ['ControlLeft'] : ['Space'], choice === 'Keep editing', choice === 'Keep editing']);
  }
}

async function checkTouchQuest(page) {
  const interact = page.locator('[data-starfall-touch-action="interact"]');
  // Place the player at each target, but let normal proximity checks,
  // touch input and map transitions own the interaction.
  await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const gate = engine.runtime.portals.find(p => p.destinationMapId === 'greenrootMeadow');
    const player = engine.state.player;
    player.x = gate.x + (gate.w - player.w) / 2;
    player.y = gate.y + gate.h - player.h - 1;
  });
  await expect(interact).toHaveAccessibleName(/Travel.*Greenroot Gate/);
  await interact.tap();
  await page.waitForFunction(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.state.mapId === 'greenrootMeadow' && !ui.mapTransition.active;
  });
  await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const npc = engine.getQuestNpcSnapshot('greenrootMeadow').npcs.find(n => n.id === 'greenroot_guide');
    const player = engine.state.player;
    player.x = npc.x;
    player.y = npc.y - player.h + npc.h;
  });
  await expect(interact).toHaveAccessibleName(/Talk.*Quartermaster/);
  await interact.tap();
  const quest = page.locator('.project-starfall-touch-quest');
  await expect(quest).toBeVisible();
  await page.setViewportSize({ width: 568, height: 320 });
  await expect(quest.locator('[data-quest-confirm]')).toBeInViewport({ ratio: 1 });
  await capture(page, 'quest-phone');
  await expect(quest.getByRole('button', { name: 'Close quest window' })).toBeVisible();
  assert(!await quest.evaluate(el => el.matches(':modal')));
  await quest.locator('[data-quest-confirm]').tap();
  await expect(quest).toBeHidden();
}

async function checkSkillActions(page, sheet) {
  const pages = sheet.locator('.starfall-skill-pages');
  const actions = sheet.locator('.project-starfall-skill-buttons button');
  const visible = () => actions.evaluateAll(buttons => buttons.length === 2 && buttons.every(button => {
    const box = button.getBoundingClientRect();
    return box.width >= 44 && box.height >= 44 && box.top >= 0 && box.bottom <= innerHeight &&
      button.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
  }));
  for (const [width, height] of [[320, 568], [568, 320], [390, 844], [844, 390]]) {
    await page.setViewportSize({ width, height });
    await pages.evaluate(el => { el.scrollTop = 0; });
    await expect.poll(visible, { message: 'Upgrade and slot fit before scrolling at ' + width + '×' + height }).toBe(true);
    await expect(sheet.locator('[data-starfall-skill-bar="practice"]')).toBeInViewport({ ratio: 1 });
    await expect(sheet.locator('[data-starfall-skill-bar="suggest"]')).toBeInViewport({ ratio: 1 });
    await capture(page, 'skills-' + width);
    await pages.evaluate(el => { el.scrollTop = el.scrollHeight; });
    await expect.poll(visible).toBe(true);
    await pages.evaluate(el => { el.scrollTop = 0; });
  }
  const choices = sheet.locator('[data-starfall-skill-select]');
  await choices.last().tap();
  await expect(choices.last()).toHaveAttribute('aria-pressed', 'true');
  await expect(sheet.locator('#starfall-touch-title')).toContainText('Archer Damage Mastery');
  // The scroller rounds scrollTop to whole pixels on fractional font metrics.
  await expect(choices.last()).toBeInViewport({ ratio: 0.99 });
  await choices.first().tap();
  await expect(choices.first()).toHaveAttribute('aria-pressed', 'true');
  await expect(sheet.locator('#starfall-touch-title')).toContainText('Quick Shot');
  await expect.poll(visible).toBe(true);
}

async function touch(page, base) {
  await start(page, base, 'archer', true);
  const controls = page.locator('[data-starfall-touch-controls]');
  await expect(controls.locator('button')).toHaveCount(13);
  await expect(controls.locator('[data-starfall-touch-hint]')).toHaveText('Hold Left or Right to walk.');
  for (const [width, height] of [[390, 844], [320, 568], [568, 320], [768, 1024], [1024, 768], [844, 390]]) {
    await page.setViewportSize({ width, height });
    await expect(controls).toBeInViewport({ ratio: 0.99 });
    await expect(page.locator(canvas)).toBeInViewport({ ratio: 0.99 });
    await expect(page.locator('.project-starfall-hud-actions [data-starfall-command-toggle]')).toBeInViewport({ ratio: 1 });
    await expect.poll(() => page.locator(canvas).evaluate(el => {
      const { width, height } = el.getBoundingClientRect();
      return Math.abs(width / height - el.width / el.height);
    })).toBeLessThan(0.01);
    const movement = await controls.locator('[data-starfall-touch-pad]').boundingBox();
    const combat = await controls.locator('.project-starfall-touch-combat').boundingBox();
    assert(movement.x + movement.width < width / 2 && combat.x > width / 2, 'each hand has its own half');
    await expect.poll(() => controls.locator('button').evaluateAll(buttons => buttons.every(button => {
      const r = button.getBoundingClientRect();
      const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
      return r.width >= 44 && r.height >= 44 && button.contains(hit);
    }))).toBe(true);
    await capture(page, 'touch-' + width);
  }
  const mana = () => page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.mp);
  const initial = await mana();
  await controls.locator('[data-starfall-touch-skill]').first().tap();
  await expect.poll(mana).toBeLessThan(initial);
  await expect(controls.locator('[aria-pressed="true"]')).toHaveCount(0);
  await page.locator('.project-starfall-hud-actions [data-starfall-command-toggle]').tap();
  await page.locator('.project-starfall-command-deck [data-starfall-command-toggle]').tap();
  await checkTouchGestures(page);
  const menu = page.locator('.project-starfall-command-deck');
  await page.locator('.project-starfall-hud-actions [data-starfall-command-toggle]').tap();
  await menu.locator('[data-starfall-action="moreMenu"]').tap();
  await expect(menu.locator('[data-starfall-action="mainMenu"]')).toBeVisible();
  await menu.locator('[data-starfall-command-toggle]').tap();
  await page.locator('.project-starfall-hud-actions [data-starfall-command-toggle]').tap();
  await menu.locator('[data-starfall-action="menu"]').tap();
  await expect(menu).toBeHidden();
  await expect.poll(() => page.evaluate(() =>
    document.querySelector('[data-starfall-root]').ProjectStarfall.engine.combatPaused)).toBe(false);
  const sheet = page.locator('.project-starfall-touch-sheet');
  for (const id of ['inventory', 'equipment', 'skills', 'worldmap']) {
    await page.locator('.project-starfall-hud-actions [data-starfall-open-panel="' + id + '"]').tap();
    await expect(sheet).toBeVisible();
    await expect(sheet).toHaveAttribute('data-panel', id);
    await expect(sheet.getByRole('dialog')).toHaveAttribute('aria-modal', 'false');
    await expect.poll(() => controls.locator('button').evaluateAll(buttons => buttons.every(button => {
      const box = button.getBoundingClientRect();
      return button.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
    }))).toBe(true);
    assert(await sheet.evaluate(el => {
      const body = el.querySelector('.project-starfall-panel-body');
      const minWidth = el.classList.contains('is-live') ? Math.min(240, innerWidth - 16) : innerWidth - 2;
      return body.clientWidth >= minWidth && body.scrollWidth <= body.clientWidth + 1 &&
        Array.from(el.querySelectorAll('button,select')).filter(b => b.offsetWidth > 0).every(b =>
          b.closest('[inert]') || (b.offsetWidth >= 44 && b.offsetHeight >= 44));
    }), id + ' fits the mobile screen and has touch-sized controls');
    if (id === 'inventory') {
      await expect(sheet.getByRole('dialog')).toHaveAttribute('aria-modal', 'false');
      for (const [width, height] of [[320, 568], [390, 844], [568, 320], [844, 390]]) {
        await page.setViewportSize({ width, height });
        await expect.poll(() => controls.locator('button').evaluateAll(buttons => buttons.every(button => {
          const box = button.getBoundingClientRect();
          return button.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
        }))).toBe(true);
        await expect(sheet.locator('[data-starfall-close]')).toBeInViewport({ ratio: 1 });
        await expect(sheet.locator('[data-starfall-inventory-tab="usable"]')).toBeInViewport({ ratio: 1 });
      }
      await sheet.locator('[data-starfall-inventory-tab="usable"]').tap();
      await expect(sheet.locator('[data-starfall-inventory-tab="usable"]')).toHaveAttribute('aria-pressed', 'true');
      await checkTouchGestures(page);
      await expect(sheet).toBeVisible();
      await page.setViewportSize({ width: 844, height: 390 });
    }
    if (id === 'skills') {
      await checkSkillActions(page, sheet);
      await sheet.locator('[data-starfall-skill]:enabled').first().tap();
      await expect(sheet.locator('.project-starfall-skill').first()).toContainText('Lv 2/');
      const barButton = command => sheet.locator('[data-starfall-skill-bar="' + command + '"]');
      await page.setViewportSize({ width: 568, height: 320 });
      await barButton('archer_quick_shot').tap();
      await expect(barButton('slot:3')).toBeInViewport({ ratio: 1 });
      await barButton('slot:3').tap();
      await page.setViewportSize({ width: 844, height: 390 });
      await expect(barButton('archer_quick_shot')).toHaveText('Slot 4');
      await barButton('suggest').tap();
      await barButton('apply').tap();
      await expect(barButton('archer_quick_shot')).toHaveText('Slot 1');
      await barButton('practice').tap();
      const trial = page.getByRole('dialog', { name: 'Practice arena' });
      await expect(trial).toBeVisible();
      await trial.locator('[data-input="0"]').tap();
      await expect(trial.locator('output')).toContainText(/Damage [1-9]/);
      await trial.getByLabel('Practice class').selectOption('mage');
      const action = id => trial.locator('[data-input="' + id + '"]');
      await checkMageRoll(page, action('jump'), action('attack'), action('0'), action('1'));
      await expect(trial.locator('output')).toContainText('Damage 0');
      await page.setViewportSize({ width: 568, height: 320 });
      await expect(trial.locator('[data-input="left"]')).toBeInViewport({ ratio: 1 });
      await expect(trial.locator('[data-input="attack"]')).toBeInViewport({ ratio: 1 });
      await expect(trial.locator('[data-exit]')).toBeInViewport({ ratio: 1 });
      await trial.locator('[data-exit]').tap();
      await expect(trial).toHaveCount(0);
      await page.setViewportSize({ width: 390, height: 844 });
      await expect(sheet).toHaveAttribute('data-panel', 'skills');
    }
    if (id === 'worldmap') {
      await sheet.locator('[data-starfall-destination]').selectOption('greenrootMeadow');
      await expect(sheet.locator('[data-starfall-world-map-guide]')).toHaveAttribute('data-starfall-world-map-guide', 'greenrootMeadow');
    }
    await sheet.locator('[data-starfall-close]').tap();
    await expect(sheet).toBeHidden();
  }
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('settings'));
  await expect(sheet).toHaveAttribute('data-panel', 'settings');
  const gentler = sheet.locator('[data-starfall-difficulty="adventure"]');
  await gentler.tap();
  await expect(gentler).toHaveAttribute('aria-pressed', 'true');
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('beta'));
  await expect(sheet).toHaveAttribute('data-panel', 'beta');
  await sheet.locator('[data-starfall-expedition="open"]').tap();
  const contract = sheet.locator('[data-starfall-expedition="guarded"]');
  await contract.tap();
  await expect(contract).toHaveAttribute('aria-pressed', 'true');
  await sheet.locator('[data-starfall-expedition="standard"]').tap();
  await sheet.locator('[data-starfall-expedition="weekly"]').tap();
  await expect(sheet.locator('[data-starfall-expedition="open"]')).toBeVisible();
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
  await checkTouchQuest(page);
  await checkQuestScroll(page);
}

(async () => {
  const server = createLocalServer({ envDir: os.tmpdir() });
  let browser;
  try {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const base = 'http://127.0.0.1:' + server.address().port;
    browser = await chromium.launch({ headless: true });
    for (const play of [desktop, touch, touchMage]) {
      const mobile = play !== desktop;
      const context = await browser.newContext({
        viewport: mobile ? { width: 390, height: 844 } : { width: 1280, height: 720 },
        isMobile: mobile, hasTouch: mobile, serviceWorkers: 'block'
      });
      const page = await context.newPage();
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      page.setDefaultTimeout(12000);
      await play(page, base);
      assert.deepEqual(errors, []);
      await context.close();
    }
    console.log('Project Starfall desktop resizing, class selection, Pixi/Canvas controls and mobile touch passed.');
  } finally {
    await browser?.close();
    server.closeAllConnections();
    server.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
