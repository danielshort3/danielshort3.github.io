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

async function expectCreationFocus(control) {
  await expect(control).toBeFocused();
  await expect.poll(() => control.evaluate(node => {
    const r = node.getBoundingClientRect();
    return [r.top + 4, r.bottom - 4].every(y => node.contains(document.elementFromPoint(r.x + r.width / 2, y)));
  })).toBe(true);
}

async function start(page, base, hero, singleClass) {
  await visitTitle(page, base);
  await page.locator('[data-starfall-start-screen] [data-starfall-action="load"]').click();
  await page.locator('[data-starfall-character-slot]').first().click();
  // A compact frame scrolls with the page. Its old title height must
  // not leave Next below the last reachable part of the roster.
  await expect.poll(() => page.locator('[data-starfall-root]').evaluate(root => {
    const stage = root.closest('[data-frame-compact="true"] .site-frame__stage');
    return !stage || stage.scrollHeight <= stage.clientHeight + 1;
  })).toBe(true);
  // The shared light theme must not supply dark heading and paragraph
  // colors on the game's dark roster panels.
  await expect(page.locator('[data-starfall-character-popover] h3')).toHaveCSS('color', 'rgb(255, 255, 255)');
  await page.locator('[data-starfall-character-create-open]').click();
  const name = page.locator('[data-starfall-character-name]');
  await expectCreationFocus(name);
  if (!singleClass) {
    await page.keyboard.press('Enter');
    const error = page.locator('.project-starfall-character-error');
    await expect(error).toContainText('Enter a character name');
    await expect(error).toHaveCSS('color', 'rgb(255, 209, 102)');
  }
  await name.fill('Nova');
  await page.locator(confirm).click();
  for (const id of singleClass ? [hero] : ['fighter', 'archer', hero]) {
    await page.locator('[data-starfall-character-class="' + id + '"]').click();
    await expect.poll(() => page.evaluate(id => {
      const { ui, engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      const preview = ui.getCharacterSelectPreviewContexts().find(entry => !entry.slot);
      if (!preview || preview.classData.id !== id) return false;
      const paths = ui.getCharacterSelectPreviewAssetPaths();
      return paths.some(path => path.includes('class-actions-')) && paths.some(path => path.includes('equipment-atlases/')) &&
        paths.every(path => !!engine.getAsset(path));
    }, id)).toBe(true);
    await expect(page.locator('.project-starfall-character-paths')).toHaveCSS('color', 'rgb(255, 243, 207)');
    if (singleClass) continue;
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
  if (!singleClass) await capture(page, 'classes');
  const cancel = page.locator('[data-starfall-character-create-cancel]');
  await cancel.focus();
  await page.keyboard.press('Tab');
  await expectCreationFocus(page.locator('[data-starfall-character-class]').first());
  await page.keyboard.press('Shift+Tab');
  await expectCreationFocus(cancel);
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

async function checkKeyEditor(page) {
  const sheet = page.locator('.project-starfall-touch-sheet');
  const action = sheet.locator('[data-starfall-binding]');
  const capture = sheet.locator('[data-starfall-rebind]');
  const press = key => page.keyboard.press(key);
  const changes = () => page.evaluate(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return [ui.keybinds.jump, ui.keybinds.loot, ui.keybindDraft?.jump, ui.keybindDraft?.loot];
  });
  await press('Backslash');
  await expect(page.locator('[data-starfall-hud-status]')).toContainText('Tab for controls');
  await press('Tab');
  await expect(action).toBeFocused();
  await press('j');
  await expect(action).toHaveValue('jump');
  await press('Tab');
  await expect(capture).toBeFocused();
  await press('Enter');
  await expect(capture).toContainText('Esc cancels');
  await press('Escape');
  await expect(capture).toBeFocused();
  await press('Enter');
  await press('z');
  const prompt = page.locator('dialog.project-starfall-roster-dialog[open]');
  await expect(prompt).toContainText('Loot will lose Z');
  await expect(prompt.getByRole('button', { name: 'Cancel' })).toBeFocused();
  await press('Tab');
  await expect(prompt.getByRole('button', { name: 'Assign' })).toBeFocused();
  await press('Enter');
  await expect.poll(changes).toEqual([['Space'], ['KeyZ'], ['KeyZ'], []]);
  await press('Escape');
  await expect(prompt).toContainText('Save keybinding changes?');
  await press('Shift+Tab');
  await expect(prompt.getByRole('region')).toBeFocused();
  await expect(prompt.getByRole('region')).toContainText('Loot · Z → Unbound');
  await press('Shift+Tab');
  await expect(prompt.getByRole('button', { name: 'Discard' })).toBeFocused();
  await press('Enter');
  await expect(page.locator(canvas)).toBeFocused();
  assert.deepEqual(await changes(), [['Space'], ['KeyZ'], undefined, undefined]);
}

async function checkSettingsControls(page) {
  await page.keyboard.press('F10');
  await page.keyboard.press('Tab');
  const sheet = page.locator('.project-starfall-touch-sheet');
  await expect(sheet).toHaveAttribute('data-panel', 'settings');
  const field = id => sheet.locator('[data-starfall-setting="' + id + '"]');
  const width = field('width');
  await width.focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.type('1440');
  await expect(width).toHaveValue('1440');
  await page.keyboard.press('Tab');
  await expect(field('height')).toBeFocused();
  assert.equal(await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.getUserSettings().video.width), 1440);
  await sheet.locator('[data-starfall-setting-preset="standard"]').click();
  await expect(width).toHaveValue('1280');
  const volume = field('sfxVolume');
  await volume.focus();
  const value = Number(await volume.inputValue());
  for (const direction of ['Left', 'Right']) {
    await page.keyboard.press('Arrow' + direction);
    await expect(volume).toBeFocused();
  }
  assert.equal(Number(await volume.inputValue()), value);
  await page.keyboard.press('Escape');
  await expect(page.locator(canvas)).toBeFocused();
}

async function checkJournalControls(page) {
  const sheet = page.locator('.project-starfall-touch-sheet');
  const open = async key => {
    await page.keyboard.press(key);
    await page.keyboard.press('Tab');
    await expect(sheet).toBeVisible();
  };
  const close = async () => {
    await page.keyboard.press('Escape');
    await expect(sheet).toBeHidden();
    await expect(page.locator(canvas)).toBeFocused();
  };
  await open('q');
  await expect(sheet.getByRole('tab')).toHaveCount(4);
  for (const [index, tab] of ['quests', 'trials', 'dungeons', 'accomplishments', 'quests'].entries()) {
    if (index) await page.keyboard.press('ArrowRight');
    const target = sheet.locator('[data-starfall-journal="tab:' + tab + '"]');
    await expect(target).toBeFocused();
    await expect(target).toHaveAttribute('aria-selected', 'true');
    if (tab === 'dungeons') await expect(sheet.locator('[data-starfall-journal^="enter:"]')).toHaveCount(0);
  }
  await close();
  await open('v');
  const destinations = sheet.locator('[data-starfall-destination]');
  await expect(destinations).toBeFocused();
  await page.keyboard.press('ArrowDown');
  await expect(destinations).toHaveValue('greenrootMeadow');
  await expect(destinations).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(sheet.getByRole('button', { name: 'Set Guide to Starfall Verge' })).toBeFocused();
  await close();
}

async function checkEquipmentControls(page) {
  await page.evaluate(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    ui.openPanel('character');
    ui.setCharacterPanelTab('overview');
  });
  await clickRegion(page, { type: 'character-equipment-open', panelId: 'character' });
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.getTopWindowId() === 'equipment');
  const weapon = await page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    ui.closePanel('equipment');
    ui.closePanel('character');
    ui.openPotentialPrompt('', { consumableId: 'potential_cube', allowEmpty: true });
    const equipped = engine.state.equipment.weapon;
    if (!ui.setPotentialPromptTarget(equipped.uid)) throw Error('Cannot select starter weapon');
    return JSON.stringify(equipped);
  });
  await clickRegion(page, { type: 'potential-help-open' });
  await page.waitForFunction(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return ui.potentialHelpOpen && ui.potentialHelpWindow.maxScroll > 0;
  });
  await page.keyboard.press('PageDown');
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.potentialHelpWindow.scroll > 0);
  await page.keyboard.press('Escape');
  assert(await page.evaluate(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return ui.potentialPromptOpen && !ui.potentialHelpOpen;
  }));
  // Escape updates the model before the canvas swaps its hit regions. The
  // help layer must have left the screen before we click the X behind it.
  await page.waitForFunction(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const close = ui.canvasHitRegions.find(region => region.type === 'potential-prompt-close');
    return close && !ui.canvasHitRegions.some(region => region.type === 'potential-help-close') &&
      ui.findCanvasRegion({ x: close.x + close.w / 2, y: close.y + close.h / 2 }) === close;
  });
  await clickRegion(page, { type: 'potential-prompt-close' });
  await page.waitForFunction(() => !document.querySelector('[data-starfall-root]').ProjectStarfall.ui.potentialPromptOpen);
  assert.equal(await page.evaluate(() =>
    JSON.stringify(document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.equipment.weapon)), weapon);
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
  assert(!await quest.evaluate(el => el.matches(':modal')), 'A standalone preview leaves the world interactive');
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
  // Give movement control back without teleporting if the art stalls.
  await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const preload = engine.preloadMapAssets;
    // A little momentum can remain until the key arrives. Compare from
    // the input edge through the entire stall with no position tolerance.
    const read = () => [engine.state.player.hp, engine.state.player.x, engine.state.playtest.activeSeconds];
    window.addEventListener('keydown', event => {
      if (event.code === 'ArrowUp') window.travelAtInput = read();
    }, { once: true, capture: true });
    engine.preloadMapAssets = () => new Promise(resolve => {
      window.travelAtPreload = read();
      window.finishOldTravel = () => {
        engine.preloadMapAssets = preload;
        resolve({ failed: 0 });
      };
    });
  });
  await page.keyboard.press('ArrowUp');
  await page.waitForFunction(() => !!window.finishOldTravel);
  const timer = () => page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return [engine.state.player.hp, engine.state.player.x, engine.state.playtest.activeSeconds, !!ui.mapTransition.active];
  });
  const held = await timer();
  const edge = await page.evaluate(() => [window.travelAtInput, window.travelAtPreload]);
  assert.deepEqual(edge[1], edge[0]);
  assert.deepEqual(held.slice(0, 3), edge[0]);
  assert(held[3]);
  await page.keyboard.press('ArrowLeft');
  await page.waitForTimeout(210);
  assert.deepEqual(await timer(), held);
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => !document.querySelector('[data-starfall-root]').ProjectStarfall.ui.mapTransition.active);
  await page.evaluate(() => window.finishOldTravel());
  assert.equal(await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.mapId), 'starfallCrossing');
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
    const keys = ['Space', 'ControlLeft', 'Escape', 'Tab', 'CapsLock'].map((code, index) =>
      ui.canvasHitRegions.find(r => r.type === (index < 2 ? 'key-target' : 'disabled-key') && r.code === code));
    return keys.every(Boolean) && keys.map(r => [rect.x + (r.x + r.w / 2) * rect.width / el.width,
      rect.y + (r.y + r.h / 2) * rect.height / el.height]);
  });
  const [from, to, ...reserved] = await points.jsonValue();
  await points.dispose();
  for (const blocked of [from, ...reserved]) {
    await page.mouse.move(...from);
    await page.mouse.down();
    await page.mouse.move(...blocked, { steps: 8 });
    await page.mouse.up();
    const draft = await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.keybindDraft);
    expect(draft).toBeFalsy();
  }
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

async function checkBossPhaseFallback(page) {
  await page.waitForFunction(() => !document.querySelector('[data-starfall-root]').ProjectStarfall.engine.isCombatLocked());
  const startFrame = await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    engine.setRendererBackend('canvas');
    const player = engine.state.player;
    Object.assign(player, { level: 25, advancedClassId: 'stormMage' });
    if (!engine.startDungeon('bramble_depths', { silent: true })) throw Error('Bramble entry failed');
    const boss = engine.enemies.find(enemy => enemy.id === 'brambleking');
    Object.assign(player, { x: boss.x - 93, y: boss.y + boss.h - player.h, vx: 0, vy: 0 });
    engine.snapCameraToPlayer();
    // Exercise the fallback even if another check warmed the boss sheet.
    const draw = engine.drawEffectCombatFx;
    window.starfallPhaseFallbacks = { phase: false, break: false };
    engine.drawEffectCombatFx = function (ctx, effect, ...rest) {
      if (effect?.type === 'bossPhase') {
        if (effect.text === 'BREAK') {
          window.starfallPhaseFallbacks.break = true;
          engine.drawEffectCombatFx = draw;
        } else {
          window.starfallPhaseFallbacks.phase = true;
        }
        return false;
      }
      return draw.call(this, ctx, effect, ...rest);
    };
    engine.damageEnemy(boss, Math.ceil(boss.maxHp * 0.4), 'test');
    return engine.frameId;
  });
  await page.waitForFunction(first => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.rendererBackendStatus === 'canvas' && window.starfallPhaseFallbacks.phase &&
      engine.frameId > first + 2 && engine.enemies.some(e => e.id === 'brambleking' && e.bossPhaseIndex === 1);
  }, startFrame);
  const x = await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const boss = engine.enemies.find(enemy => enemy.id === 'brambleking');
    if (!engine.applyBossBreakProgress(boss, boss.maxHp * 3)) throw Error('Bramble break failed');
    return engine.state.player.x;
  });
  await page.keyboard.down('ArrowLeft');
  try {
    await page.waitForFunction(start => {
      const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      return window.starfallPhaseFallbacks.break && engine.state.player.x < start - 10;
    }, x);
  } finally {
    await page.keyboard.up('ArrowLeft');
  }
}

async function checkContextLoss(page) {
  const before = await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    engine.setRendererBackend('pixi');
    const gl = engine.rendererBackend.app.renderer.gl;
    const extension = gl?.getExtension('WEBGL_lose_context');
    if (!extension) return null;
    const frame = engine.frameId;
    extension.loseContext();
    return frame;
  });
  if (before == null) return;
  await page.waitForFunction(frame => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return engine.frameId > frame && engine.rendererBackendStatus === 'canvas' &&
      engine.getRendererBackendInfo().error === 'WebGL context lost';
  }, before);
  await expect(page.locator('.project-starfall-pixi-stage')).toBeHidden();
  const fallback = await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const status = engine.setRendererBackend('pixi');
    return [status, engine.rendererBackend.active, engine.rendererPacing.finished];
  });
  assert.deepEqual(fallback, ['canvas', false, true]);
}

async function desktop(page, base) {
  await start(page, base, 'mage', false);
  await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.rendererBackendStatus === 'pixi');
  const previewLoads = await page.evaluate(() => performance.getEntriesByType('resource')
    .filter(entry => entry.name.includes('/players/class-actions-')).length);
  assert.equal(previewLoads, 1, 'Pixi reuses the class sheet decoded for the preview');
  for (const [width, height] of [[1024, 600], [1280, 720], [1366, 768], [1440, 900], [1920, 1080], [2560, 1440], [1280, 720]]) {
    await page.setViewportSize({ width, height });
    if (width === 1024) {
      // Polling for the settled position missed the site frame moving the
      // fixed stage (and its active keyboard controls) during resize.
      const drift = await page.locator('.project-starfall-stage-panel').evaluate(async stage => {
        let max = 0;
        for (let i = 0; i < 6; i += 1) {
          await new Promise(requestAnimationFrame);
          const rect = stage.getBoundingClientRect();
          max = Math.max(max, Math.abs(rect.top), Math.abs(rect.left), Math.abs(rect.bottom - innerHeight));
        }
        return max;
      });
      assert(drift <= 1, 'Keep the playing stage fixed during resize. Drift was ' + drift + 'px');
    }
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
  await checkJournalControls(page);
  await checkKeyEditor(page);
  await checkSettingsControls(page);
  await checkEquipmentControls(page);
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
  const resume = page.locator('[data-starfall-start-screen] [data-starfall-action="load"]');
  await expect(resume).toHaveAccessibleDescription(/character/i);
  // The selected slot decides where play resumes, including unfinished dungeons.
  await expect(resume).not.toHaveAccessibleDescription(/Starfall Crossing/);
  await resume.click();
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
  await checkBossPhaseFallback(page);
  await checkContextLoss(page);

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

async function inventoryKeyboard(page, base) {
  await start(page, base, 'fighter', true);
  const sheet = page.locator('.project-starfall-touch-sheet:visible');
  const dialog = page.locator('dialog[open]');
  const press = async target => {
    await expect(target).toBeEnabled();
    await target.press('Enter');
  };
  const confirmAction = async () => {
    await press(dialog.locator('footer button').last());
    await expect(dialog).toHaveCount(0);
  };
  await page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const state = engine.state;
    state.inventory = Array.from({ length: 18 }, (_, i) => ({ ...state.equipment.weapon, uid: 'gear' + i, locked: false }));
    state.consumables = { minor_health_potion: 2 };
    state.player.x = 360;
    engine.updateActiveStation();
    engine.reconcileInventorySlotOrder('equipment');
    engine.reconcileInventorySlotOrder('usable');
    engine.emitChange();
    ui.focusCanvas();
  });
  await page.keyboard.press('i');
  await page.keyboard.press('Tab');
  const lock = sheet.locator('[data-starfall-toggle-lock="gear15"]');
  await press(lock);
  await expect(lock).toHaveAttribute('aria-label', /^Unlock /);
  await expect(lock).toBeFocused();
  await expect(lock).toBeInViewport();
  await page.keyboard.press('Enter');
  await expect(lock).toHaveAttribute('aria-label', /^Lock /);
  const spare = sheet.locator('[data-starfall-equip="gear15"]');
  await expect(spare).toHaveAccessibleName(/^Equip /);
  await press(spare);
  await expect(spare).toHaveCount(0);
  await press(sheet.locator('[data-starfall-inventory-tab="usable"]'));
  const dose = sheet.locator('[data-starfall-select-consumable="minor_health_potion"]');
  await expect(dose).toHaveAccessibleName(/^Use /);
  await page.evaluate(() => {
    document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.hp = 1;
  });
  await dose.press('Space');
  await expect(dose).toBeFocused();
  assert.equal(await page.evaluate(() =>
    document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.consumables.minor_health_potion
  ), 1);
  await page.keyboard.press('Escape');
  await page.keyboard.press('e');
  await page.keyboard.press('Tab');
  const worn = sheet.locator('[data-starfall-unequip="gear15"]');
  await expect(worn).toHaveAccessibleName(/^Unequip /);
  await press(worn);
  await expect(worn).toHaveCount(0);
  const gearTab = sheet.getByRole('tab', { name: 'Gear', exact: true });
  await expect(gearTab).toBeFocused();
  await page.keyboard.press('ArrowRight');
  await expect(sheet.getByRole('tab', { name: 'Cards', selected: true })).toBeFocused();
  await expect(sheet.getByRole('group', { name: 'Card decks' })).toBeVisible();
  await page.keyboard.press('ArrowLeft');
  await expect(gearTab).toBeFocused();
  await page.keyboard.press('Escape');
  await page.keyboard.press('f');
  await page.keyboard.press('Tab');
  const usable = sheet.locator('[data-starfall-storage-tab="usable"]');
  await press(usable);
  for (const side of ['inventory', 'storage']) {
    await press(sheet.locator(`[data-starfall-transfer="${side}"][data-transfer-id="minor_health_potion"]`));
    await confirmAction();
    await expect(usable).toBeFocused();
  }
  await page.keyboard.press('Escape');

  await page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    engine.changeMap('rustcoilOutpost');
    const state = engine.state;
    state.player.level = 30;
    state.player.currency = 300;
    state.player.activeShopVendorId = 'rustcoil_outpost_supply_shop_host';
    state.session.selectedPanel = 'shop';
    const axe = engine.getShopItemPreview('iron_axe');
    const item = (uid, power) => ({ ...axe, uid, stats: { ...axe.stats, power }, baseCost: axe.cost });
    state.equipment.weapon = { ...item('worn', 60), upgrade: 10 };
    state.inventory = [item('one', 41), item('two', 49)];
    engine.reconcileInventorySlotOrder('equipment');
    engine.invalidateStatsCache();
    engine.emitChange();
    ui.openPanel('shop');
  });
  await page.keyboard.press('Tab');
  const bulk = sheet.locator('[data-starfall-shop-sell-bulk="weak"]');
  await press(bulk);
  const labels = await dialog.locator('label').allTextContents();
  assert.equal(new Set(labels).size, 2, 'same-price axes must have distinguishable quotes');
  await dialog.locator('input[type="checkbox"]').last().press('Space');
  await confirmAction();
  await expect(bulk).toBeFocused();
  await press(sheet.locator('[data-starfall-shop-sell-item="two"]'));
  await confirmAction();
  await expect(sheet.locator('[data-starfall-close]')).toBeFocused();
  assert.deepEqual(await page.evaluate(() => {
    const { state } = document.querySelector('[data-starfall-root]').ProjectStarfall.engine;
    return [state.inventory.length, state.player.currency];
  }), [0, 686]);
}

async function reviewConflict(page, base) {
  const withoutLocks = () => Object.defineProperty(navigator, 'locks', { value: undefined, configurable: true });
  await page.addInitScript(withoutLocks);
  await start(page, base, 'fighter', true);
  const other = await page.context().newPage();
  await other.addInitScript(withoutLocks);
  await visitTitle(other, base);
  // Write a genuine next revision. A hand-edited primary disagrees with its
  // recovery copy and should be rejected, even after explicit confirmation.
  await other.evaluate(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    ui.characterRoster = ui.loadCharacterRoster();
    const hero = ui.characterRoster.slots[0].character;
    hero.level = hero.payload.state.player.level = 14;
    if (!ui.persistCharacterRoster()) throw new Error('Could not stage the competing save');
    const key = ui.getRosterStorageKey();
    const raw = localStorage.getItem(key);
    const mirror = ui.getRosterRevisionKey(JSON.parse(raw).revision);
    if (localStorage.getItem(mirror) !== raw) throw new Error('Competing save has no matching recovery');
  });
  await other.close();
  const review = page.getByRole('button', { name: 'Review', exact: true });
  const keep = page.getByRole('button', { name: 'Keep current session' });
  const discard = page.getByRole('button', { name: 'Discard and reload' });
  await review.focus();
  await page.keyboard.press('Enter');
  await expect(keep).toBeFocused();
  await expect(discard).toBeInViewport({ ratio: 1 });
  await page.keyboard.press('y');
  await page.keyboard.press('Escape');
  await expect(review).toBeFocused();
  await page.keyboard.press('Space');
  await expect(keep).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(review).toBeFocused();
  assert.equal(await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.level), 1);
  await review.click();
  await page.keyboard.press('Tab');
  await expect(discard).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(keep).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await expect(discard).toBeFocused();
  await page.keyboard.press('Enter');
  await expect.poll(() => page.evaluate(() => {
    const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    return ui.isCharacterSelectOpen && ui.characterRoster.slots[0].character.level;
  })).toBe(14);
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

async function checkMageRoll(page, jump, attack, bolt) {
  const session = await page.context().newCDPSession(page);
  const touch = async (type, button) => {
    const rect = button && await button.boundingBox();
    const touchPoints = rect ? [{ id: 1, x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 }] : [];
    await session.send('Input.dispatchTouchEvent', { type, touchPoints });
  };
  try {
    for (const action of [attack, bolt]) {
      await touch('touchStart', jump);
      await expect(jump).toHaveAttribute('aria-pressed', 'true');
      await page.waitForFunction(() => !document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.grounded);
      await touch('touchMove', action);
      await expect(action).toHaveAttribute('aria-pressed', 'true');
      await expect(jump).toHaveAttribute('aria-pressed', 'false');
      // Release the first attack in midair. Keep the second gesture held through landing.
      if (action === bolt) {
        const mana = () => page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.mp);
        const before = await mana();
        await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.grounded);
        await expect.poll(mana).toBeLessThan(before);
      }
      await touch('touchEnd');
      await expect(action).toHaveAttribute('aria-pressed', 'false');
      await page.waitForFunction(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.state.player.grounded);
    }
  } finally {
    await session.detach();
  }
}

// The practice dialog has a separate animation loop. Observe only that
// engine and restore the prototype as soon as its first frame is seen.
async function observeMagePractice(trial) {
  return trial.evaluateHandle(dialog => {
    const canvas = dialog.querySelector('canvas');
    const prototype = window.ProjectStarfallEngine.prototype;
    const original = prototype.update;
    const stop = new AbortController();
    const trace = { casts: [] };
    let engine;
    const read = () => ({
      frame: engine.frameId,
      grounded: engine.state.player.grounded,
      jump: engine.input.jump,
      basic: engine.input.attack,
      skills: [...engine.heldSkillIds],
      mp: engine.state.player.mp,
      damage: engine.enemies.reduce((sum, enemy) => sum + enemy.maxHp - Math.max(0, enemy.hp), 0)
    });
    prototype.update = function (...args) {
      if (this.canvas === canvas) {
        prototype.update = original;
        engine = this;
        for (const name of ['basicAttack', 'useSkill']) {
          const act = engine[name];
          engine[name] = function (...params) {
            const before = read();
            const accepted = act.apply(this, params);
            if (accepted) trace.casts.push({
              ...before, action: name === 'useSkill' ? params[0] : 'basic', afterMp: engine.state.player.mp
            });
            return accepted;
          };
        }
      }
      return original.apply(this, args);
    };
    for (const name of ['pointerdown', 'pointermove', 'pointerup']) {
      dialog.addEventListener(name, event => {
        if (event.pointerType === 'touch' && engine) trace[name] = read();
      }, { signal: stop.signal });
    }
    return {
      read: () => engine && read(),
      trace,
      reset() {
        for (const key of Object.keys(trace)) delete trace[key];
        trace.casts = [];
        trace.start = read();
      },
      restore() {
        stop.abort();
        if (!engine) prototype.update = original;
        else {
          delete engine.basicAttack;
          delete engine.useSkill;
        }
      }
    };
  });
}

function checkPracticeTrace(trace, skill, hold) {
  const { start, pointerdown: down, pointermove: transfer, pointerup: up, end, casts } = trace;
  const details = JSON.stringify({ skill, hold, ...trace });
  assert(start.grounded && down.jump && !transfer.grounded && !transfer.jump, details);
  assert(skill === 'basic' ? transfer.basic : transfer.skills.includes(skill), details);
  assert(!up.jump && !up.basic && !up.skills.length && !end.basic && !end.skills.length, details);
  assert.equal(up.grounded, hold, details);
  // Blink is a mobility action. Only projectile attacks require landing.
  if (skill === 'mage_blink') return;
  assert(casts.every(cast => cast.action === skill && cast.grounded && cast.frame >= transfer.frame), details);
  if (!hold) {
    assert.equal(casts.length, 0, details);
    assert.equal(end.damage, start.damage, details);
  } else {
    assert(casts.length && casts[0].frame <= up.frame && end.damage > start.damage, details);
    if (skill === 'mage_magic_bolt') assert(casts[0].afterMp < casts[0].mp, details);
  }
}

async function checkMagePractice(page, trial) {
  const probe = await observeMagePractice(trial);
  const session = await page.context().newCDPSession(page);
  const point = async id => {
    const rect = await trial.locator('[data-input="' + id + '"]').boundingBox();
    return { id: 1, x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
  };
  const send = (type, touch) => session.send('Input.dispatchTouchEvent', { type, touchPoints: touch ? [touch] : [] });
  try {
    await page.waitForFunction(ref => !!ref.read(), probe);
    for (const [id, skill, hold] of [
      ['attack', 'basic', false], ['0', 'mage_magic_bolt', false], ['1', 'mage_blink', false],
      ['attack', 'basic', true], ['0', 'mage_magic_bolt', true]
    ]) {
      await trial.locator('[data-reset]').tap();
      const jump = await point('jump');
      const target = await point(id);
      await probe.evaluate(ref => ref.reset());
      await send('touchStart', jump);
      await page.waitForFunction(ref => !ref.read().grounded, probe);
      await send('touchMove', target);
      if (hold) await page.waitForFunction(ref => ref.read().grounded && ref.trace.casts.length, probe);
      await send('touchEnd');
      // Give a legal projectile time to arrive. A wall-clock wait is not a frame count.
      await page.waitForFunction(ref => {
        const now = ref.read();
        return ref.trace.pointerup && now.grounded && now.frame >= ref.trace.pointerup.frame + 35;
      }, probe);
      const trace = await probe.evaluate(ref => ({ ...ref.trace, end: ref.read() }));
      checkPracticeTrace(trace, skill, hold);
      if (skill !== 'mage_blink') {
        await expect(trial.locator('output')).toContainText(hold ? /Damage [1-9]/ : 'Damage 0');
      }
    }
  } finally {
    await probe.evaluate(ref => ref.restore());
    await probe.dispose();
    await session.detach();
  }
}

async function touchMage(page, base) {
  await page.setViewportSize({ width: 844, height: 390 });
  await start(page, base, 'mage', true);
  await page.setViewportSize({ width: 390, height: 844 });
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
  await expect(quest).toContainText('Combat and buffs pause');
  const readState = () => page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const { x, y, hp, mp } = engine.state.player;
    return [x, y, hp, mp, !!engine.input.attack, ui.holdsQuestConversation()];
  });
  const reading = await readState();
  assert(reading.at(-1) && !reading.at(-2));
  await page.keyboard.down('ArrowRight');
  await page.keyboard.press('ControlLeft');
  await page.waitForTimeout(260);
  await page.keyboard.up('ArrowRight');
  assert.deepEqual(await readState(), reading);
  await capture(page, 'quest-phone');
  await expect(quest.getByRole('button', { name: 'Close quest window' })).toBeVisible();
  assert(!await quest.evaluate(el => el.matches(':modal')));
  await quest.locator('[data-quest-confirm]').tap();
  await expect(quest).toBeHidden();
}

async function checkSkillActions(page, sheet) {
  const pages = sheet.locator('.starfall-skill-pages');
  const actions = sheet.locator('.project-starfall-skill-buttons button');
  const visible = () => actions.evaluateAll(buttons => buttons.length === 3 && buttons.every(button => {
    const box = button.getBoundingClientRect();
    return box.width >= 44 && box.height >= 44 && box.top >= 0 && box.bottom <= innerHeight &&
      button.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
  }));
  for (const [width, height] of [[320, 568], [568, 320], [390, 844], [844, 390]]) {
    await page.setViewportSize({ width, height });
    await pages.evaluate(el => { el.scrollTop = 0; });
    await expect.poll(visible, { message: 'Upgrade, slot and use fit before scrolling at ' + width + '×' + height }).toBe(true);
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
  await expect(sheet.locator('[data-starfall-use-skill]')).toHaveCount(0);
  // The scroller rounds scrollTop to whole pixels on fractional font metrics.
  await expect(choices.last()).toBeInViewport({ ratio: 0.99 });
  await choices.first().tap();
  await expect(choices.first()).toHaveAttribute('aria-pressed', 'true');
  await expect(sheet.locator('#starfall-touch-title')).toContainText('Quick Shot');
  await expect(sheet.getByRole('button', { name: 'Use Quick Shot', exact: true })).toHaveCount(1);
  await expect.poll(visible).toBe(true);
}

async function checkTouchResearch(page, sheet) {
  await page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const enemy = id => window.ProjectStarfallData.ENEMIES.find(item => item.id === id);
    for (let i = 0; i < 50; i += 1) engine.recordMonsterGuideDefeat(enemy('rustRatchet'));
    engine.recordMonsterGuideSighted(enemy('cloudcallAcolyte'));
    engine.selectMonsterGuideEnemy('rustRatchet');
    ui.openPanel('monsters');
  });
  await expect(sheet).toHaveAttribute('data-panel', 'monsters');
  const query = sheet.locator('[data-starfall-research="query"]');
  await query.fill('Upgrade Dust');
  await expect(sheet.locator('li.is-match')).toContainText('Upgrade Dust ×3–4');
  await sheet.locator('[data-starfall-research="prev"]').tap();
  await expect(sheet.locator('li[data-drop-row]').first()).toContainText('Clockwork Scrap');
  await query.fill('Prism Shard');
  await sheet.locator('[data-starfall-research="monster"]').selectOption('cloudcallAcolyte');
  await expect(sheet.locator('[data-starfall-target-farm]')).toHaveAttribute('data-starfall-target-farm', 'cloudcallAcolyte');
  await expect(sheet.locator('[data-drop-row]')).toHaveCount(0);
  await expect(sheet).toContainText('Storm support');
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
}

async function checkTouchPlinko(page, sheet) {
  await page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    engine.state.consumables.plinko_ball_polished = 2;
    engine.selectPlinkoBall('plinko_ball_polished');
    ui.openPanel('plinko');
  });
  await expect(sheet).toHaveAttribute('data-panel', 'plinko');
  // This status is on a solid navy panel. A generic paragraph rule once
  // left the count at 1.89:1 even though the surrounding buttons were clear.
  const balance = sheet.locator('.starfall-tray-balance [role="status"]');
  await expect(balance).toBeVisible();
  const contrast = await balance.evaluate(node => {
    const luminance = color => {
      const [r, g, b] = color.match(/[\d.]+/g).map(channel => {
        const x = Number(channel) / 255;
        return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const fg = luminance(getComputedStyle(node).color);
    const bg = luminance(getComputedStyle(node.parentElement).backgroundColor);
    return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05);
  });
  assert(contrast >= 4.5, 'Plinko tray status contrast ' + contrast.toFixed(2));
  const odds = sheet.locator('[data-plinko-control="odds"]');
  await odds.tap();
  const prizes = sheet.locator('.project-starfall-plinko-slot-card');
  await expect(prizes).toHaveCount(21);
  await expect(prizes.last()).toContainText('From launch · 1/65,536');
  const drop = sheet.locator('[data-starfall-plinko-drop]');
  await expect(drop).toBeEnabled();
  await drop.tap();
  await expect.poll(() => page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const { plinko, consumables } = engine.state;
    return [consumables.plinko_ball_polished, plinko.totalDrops, plinko.pendingDrops.length, plinko.lastRewards.length];
  }), { timeout: 10000 }).toEqual([1, 1, 0, 1]);
  await expect(sheet.locator('[data-plinko-board]')).toBeVisible();
  await expect(prizes.last()).toBeVisible();
  assert.equal(await sheet.locator('.project-starfall-panel-body').evaluate(el => el.scrollWidth <= el.clientWidth + 1), true);
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
}

async function checkNarrowEquipment(page, sheet) {
  const size = page.viewportSize();
  await page.setViewportSize({ width: 568, height: 320 });
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('character'));
  const summary = sheet.locator('.project-starfall-character-overview-identity');
  await expect(summary.locator('small')).toBeVisible();
  const fits = nodes => nodes.length > 0 && nodes.every(n => n.clientWidth && n.scrollWidth <= n.clientWidth + 1);
  await expect.poll(() => summary.locator(':scope > *').evaluateAll(fits)).toBe(true);
  await expect.poll(() => sheet.getByRole('tab').evaluateAll(fits)).toBe(true);
  await sheet.locator('[data-starfall-close]').tap();
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('equipment'));
  await sheet.locator('[data-starfall-equipment-tab="gear"]').tap();
  const cells = sheet.locator('[data-starfall-equipment-slot]');
  await expect.poll(() => cells.evaluateAll(fits)).toBe(true);
  await expect.poll(() => cells.locator('.project-starfall-gear-copy strong').evaluateAll(fits)).toBe(true);
  await sheet.locator('[data-starfall-close]').tap();
  await page.setViewportSize(size);
}

async function checkTouchCollection(page, sheet) {
  const expected = await page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const cards = window.ProjectStarfallData.CARD_DEFINITIONS.slice(0, 12);
    for (const { id } of cards) {
      for (const rank of [1, 2, 3]) engine.addCardToInventory(id, { rank, quantity: 4, silent: true });
    }
    engine.state.materials.whiteStarCard = 7;
    engine.emitChange();
    ui.openPanel('equipment');
    // Earlier play may have earned other stacks. Check all IDs, including overflow.
    return engine.state.cards.collection.map(card => card.uid).sort();
  });
  await sheet.locator('[data-starfall-equipment-tab="cards"]').tap();
  const picker = sheet.locator('[data-starfall-card-picker]');
  assert(new Set(expected).size >= 36);
  const options = picker.locator('option');
  await expect(options).toHaveCount(expected.length);
  const ids = await options.evaluateAll(rows => rows.map(row => row.value));
  assert.deepEqual(ids.slice().sort(), expected);
  const last = ids.at(-1);
  await picker.selectOption(last);
  const inspector = sheet.locator('.project-starfall-card-inspector');
  await expect(inspector.locator('[data-starfall-card-lock="' + last + '"]')).toBeVisible();
  await expect(picker).toHaveValue(last);
  await inspector.locator('[data-starfall-card-equip]').tap();
  const remove = sheet.locator('[data-starfall-card-unequip]');
  await expect(remove).toHaveCount(1);
  await sheet.locator('.project-starfall-card-owned-entry [data-starfall-card-equip]:enabled').first().tap();
  await expect(remove).toHaveCount(2);
  await sheet.locator('[data-starfall-card-unequip="0"]').tap();
  await expect(sheet.locator('[data-starfall-card-unequip="1"]')).toBeVisible();
  const exchange = sheet.locator('[data-starfall-star-card-exchange="whiteStarCard"]');
  await exchange.tap();
  const review = page.locator('dialog[open][data-review="cards"]');
  await expect(review).toContainText('7 → 2');
  await review.getByRole('button', { name: 'Cancel' }).tap();
  await expect(exchange).toBeEnabled();
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
  await page.setViewportSize({ width: 568, height: 320 });
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('inventory'));
  await sheet.locator('[data-starfall-inventory-tab="cards"]').tap();
  const stacks = sheet.locator('[data-starfall-select-card]');
  await expect(stacks).toHaveCount(expected.length);
  assert.deepEqual(await stacks.evaluateAll(rows => rows.map(row => row.dataset.starfallSelectCard).sort()), expected);
  await expect(sheet.getByRole('button', { name: /Active$/ })).toHaveCount(1);
  await expect.poll(() => stacks.first().evaluate(node => {
    const body = node.closest('.project-starfall-panel-body');
    const box = body.getBoundingClientRect();
    const row = node.getBoundingClientRect();
    return body.scrollWidth <= body.clientWidth && row.height >= 44 &&
      row.top >= box.top && row.bottom <= box.bottom;
  })).toBe(true);
  await stacks.last().tap();
  await expect(stacks.last()).toHaveAttribute('aria-pressed', 'true');
  const tools = sheet.locator('[data-starfall-card-tools]');
  await expect(exchange).toBeHidden();
  await tools.tap();
  await expect(exchange).toBeEnabled();
  await expect(sheet.locator('[data-starfall-card-upgrade-all]')).toBeInViewport();
  await tools.tap();
  await expect(exchange).toBeHidden();
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.openPanel('daily'));
  const claim = sheet.locator('[data-starfall-daily-login-claim]');
  await claim.tap();
  await expect(claim).toBeDisabled();
  await expect(sheet).toContainText('Next · Day 2');
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
}

async function touch(page, base) {
  await start(page, base, 'archer', true);
  const controls = page.locator('[data-starfall-touch-controls]');
  await expect(controls.locator('button')).toHaveCount(13);
  await expect(controls.locator('[data-starfall-touch-hint]')).toHaveText('Hold Left or Right to walk.');
  for (const [width, height] of [[390, 844], [320, 568], [320, 460], [375, 480], [375, 320], [568, 320], [768, 1024], [1024, 768], [844, 390]]) {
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
    // The HUD can scroll. HP and MP should start inside it, including
    // the bottom of each track on a short portrait viewport.
    const meters = page.locator('.project-starfall-meter-group .project-starfall-meter-track:visible');
    for (const meter of [meters.nth(0), meters.nth(1)]) {
      await expect(meter).toBeInViewport({ ratio: 0.99, timeout: 1800 });
    }
    if (width === 320 && height === 460) {
      // At the Crossing spawn the player used to disappear under a
      // last-dose message. The game is live during this announcement.
      await page.evaluate(() => {
        const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
        engine.toast('Last Greater MP Tonic: 90 MP. Cinder Supply Shop or Frostfen Supply Shop', {
          placement: 'top', kind: 'supply', noEmit: true, noLog: true
        });
      });
      const notice = page.locator('[data-starfall-panel-feedback]');
      await expect(notice).toContainText('Frostfen');
      assert(await notice.evaluate(el => {
        const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
        const box = engine.canvas.getBoundingClientRect();
        const top = (engine.state.player.y - engine.camera.y) * engine.getWorldZoom();
        const rect = el.getBoundingClientRect();
        return rect.height > 0 && rect.bottom <= box.top + top * box.height / engine.canvas.height;
      }), 'Keep the supply notice above the player in town');
    }
    // Read each value against a full bar even when the current XP is zero.
    const contrast = await page.locator('.project-starfall-meter-value:visible').evaluateAll(nodes => {
      const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
      const paint = color => {
        ctx.fillStyle = color;
        ctx.fillRect(0, 0, 1, 1);
        const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
        const linear = v => v <= 10 ? v / 3294.6 : ((v / 255 + 0.055) / 1.055) ** 2.4;
        return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
      };
      return nodes.map(node => {
        const track = node.parentElement;
        const style = getComputedStyle(node);
        if (node.offsetWidth > track.clientWidth || node.offsetHeight > track.clientHeight) return 0;
        paint(getComputedStyle(track.querySelector('i')).backgroundColor);
        const background = paint(style.backgroundColor);
        const text = paint(style.color);
        return (text + 0.05) / (background + 0.05);
      });
    });
    assert(contrast.length >= 2 && Math.min(...contrast) >= 4.5, 'Visible meters must fit and stay readable at ' + width + ': ' + contrast);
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
  // Save stays reachable while combat and scrolling continue. Keep the
  // first command focused and leave the title action with Session.
  const save = menu.locator('[data-starfall-action="save"]');
  await expect(save).toHaveCount(1);
  await expect(menu.locator('header').getByRole('button', { name: 'Save character' })).toBeInViewport({ ratio: 0.99, timeout: 1600 });
  await expect(menu.locator('[data-starfall-open-panel="character"]')).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await page.keyboard.press('Shift+Tab');
  await expect(save).toBeFocused();
  // A replacement button can look focused but lose the original press.
  await page.keyboard.down('Space');
  try {
    assert(await page.evaluate(() => {
      const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      const daily = ui.snapshot.dailyLogin;
      const activity = () => ui.elements.hud.querySelector('[data-starfall-action="moreMenu"] span');
      const ready = !activity().textContent.includes('Reward ready');
      try {
        ui.snapshot.dailyLogin = { ...daily, claimable: ready };
        ui.renderHud();
        return activity().textContent.includes('Reward ready') === ready;
      } finally {
        ui.snapshot.dailyLogin = daily;
        ui.renderHud();
      }
    }), 'A daily reward update must still reach the open menu');
  } finally {
    await page.keyboard.up('Space');
  }
  await expect(menu).toBeHidden({ timeout: 1500 });
  await page.locator('.project-starfall-hud-actions [data-starfall-command-toggle]').tap();
  // Touch focuses Character on the next frame. Begin the scroll from
  // that settled state, as when navigating to the default command.
  await expect(menu.locator('[data-starfall-open-panel="character"]')).toBeFocused();
  const resume = menu.locator('[data-starfall-action="menu"]');
  await resume.evaluate(button => button.scrollIntoView({ block: 'center' }));
  await expect(resume).toBeInViewport({ ratio: 0.99 });
  const top = await menu.evaluate(deck => deck.scrollTop);
  assert(top > 0, 'Session requires scrolling at this height');
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.renderHud());
  assert.equal(await menu.evaluate(deck => deck.scrollTop), top);
  await expect(save).toBeInViewport({ ratio: 0.99 });
  await resume.focus();
  await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.ui.renderHud());
  await expect(resume).toBeFocused();
  await expect(resume).toBeInViewport({ ratio: 0.99 });
  // Reverse navigation used to hide commands behind the fixed heading.
  const commands = menu.locator('button:enabled');
  const expectCommand = async i => {
    await expect(commands.nth(i)).toBeFocused();
    await expect.poll(() => commands.nth(i).evaluate(button => {
      const rect = button.getBoundingClientRect();
      const label = button.querySelector('span');
      return (!label || label.scrollWidth <= label.clientWidth) &&
        [rect.top + 5, rect.bottom - 5].every(y => button.contains(document.elementFromPoint(rect.left + rect.width / 2, y)));
    }), { message: 'Show the focused command and its full label at index ' + i, timeout: 1800 }).toBe(true);
  };
  const lastCommand = await commands.count() - 1;
  // A three-line Rift status can leave only a sliver below the sticky
  // heading. Tab back to Save & return with the status present.
  const menuViewport = page.viewportSize();
  for (const [width, height] of [[721, 1024], [768, 1024], [480, 320], [320, 460]]) {
    await page.setViewportSize({ width, height });
    await expect.poll(() => menu.evaluate(deck => {
      const { ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      const visible = node => {
        const r = node.getBoundingClientRect();
        return [r.left + 5, r.right - 5].every(x => [r.top + 5, r.bottom - 5].every(y =>
          node.contains(document.elementFromPoint(x, y))));
      };
      ui.setRosterIssue('write');
      try {
        const meter = deck.parentElement.querySelector('.project-starfall-meter-track');
        const scene = ui.elements.canvas.getBoundingClientRect();
        // Landscape intentionally overlays the meters on the scene.
        const separate = window.innerWidth > window.innerHeight || scene.bottom <= meter.getBoundingClientRect().top + 1;
        return scene.top >= -1 && separate &&
          visible(meter) && visible(ui.rosterNotice) && visible(ui.rosterNotice.querySelector('button')) &&
          [...deck.querySelectorAll('header button')].every(visible);
      } finally {
        ui.setRosterIssue('');
      }
    }), { message: 'Retry and menu actions stay reachable at ' + width, timeout: 2000 }).toBe(true);
    if (width > height) {
      await commands.nth(1).focus();
      await page.keyboard.press('Tab');
      await expectCommand(2);
    }
  }
  await page.evaluate(() => {
    const { engine, ui } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    engine.getFirstHuntTip = () => ui.getRiftReadout({ mapModifiers: { rift: {
      active: true, operationVersion: 1, tier: 15, endsAt: Date.now() + 103000, score: 3456, nextTierScore: 7500,
      antiCampStacks: 4, rewardScale: 0.52, lastSpawn: 'SW', surgeKills: 12, surgeGroups: 4
    } } }, true);
  });
  await expect(controls.locator('[data-starfall-rift-live]')).toContainText('Surge');
  await commands.last().focus();
  await page.keyboard.press('Shift+Tab');
  await expectCommand(lastCommand - 1);
  await expect(menu.locator('[data-starfall-action="title"]')).toBeFocused();
  for (const width of [375, 480, 568]) {
    await page.setViewportSize({ width, height: 320 });
    await expect.poll(() => controls.locator('[data-starfall-rift-live]').evaluate(hint => {
      const r = hint.getBoundingClientRect();
      const stage = hint.closest('.project-starfall-stage-panel');
      const blocked = stage.querySelectorAll('.project-starfall-meter-group, [data-starfall-command-menu], [data-starfall-touch-controls] button');
      return r.height > 0 && r.top >= 0 && hint.scrollWidth <= hint.clientWidth &&
        [...blocked].every(node => {
          const b = node.getBoundingClientRect();
          return b.left >= r.right || r.left >= b.right || b.top >= r.bottom || r.top >= b.bottom;
        });
    }), { message: 'Read the Rift while using the menu and both pads at ' + width, timeout: 2000 }).toBe(true);
  }
  // Activating the last tonic in a Rift can put both messages in
  // the same space, even when each clears the buttons by itself.
  const toggleDeck = page.locator('.project-starfall-hud-actions [data-starfall-command-toggle]');
  await menu.locator('[data-starfall-command-toggle]').tap();
  const expectMessages = async () => {
    await page.evaluate(() => {
      const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
      engine.toast('Last Standard MP Tonic: 90 MP. Rustcoil Supply Shop', {
        placement: 'top', kind: 'supply', noEmit: true, noLog: true
      });
    });
    await expect.poll(() => controls.locator('[data-starfall-rift-live]').evaluate(hint => {
      const notice = hint.closest('.project-starfall-stage-panel').querySelector('[data-starfall-panel-feedback]');
      const a = hint.getBoundingClientRect();
      const b = notice.getBoundingClientRect();
      return a.height > 0 && b.height > 0 && notice.textContent.includes('Rustcoil') && a.bottom <= b.top;
    }), { message: 'Read both the Rift and the last-dose notice', timeout: 1500 }).toBe(true);
  };
  await expectMessages();
  await page.locator('.project-starfall-hud-actions [data-starfall-open-panel="inventory"]').tap();
  await expectMessages();
  await page.setViewportSize({ width: 360, height: 320 });
  await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const bag = engine.state.consumables;
    const previous = bag.minor_resource_tonic;
    bag.minor_resource_tonic = 15;
    try {
      engine.useConsumable('greater_resource_tonic');
    } finally {
      bag.minor_resource_tonic = previous;
    }
  });
  await expect.poll(() => controls.locator('[data-starfall-rift-live]').evaluate(hint => {
    const full = hint.closest('.project-starfall-stage-panel').querySelector('[data-starfall-panel-feedback]');
    const brief = hint.querySelector('[data-starfall-bag-notice]');
    const visible = brief?.offsetWidth ? brief : full;
    const rect = visible.getBoundingClientRect();
    const pad = hint.parentElement.querySelector('[data-starfall-touch-pad]').getBoundingClientRect();
    return full.textContent.includes('Frostfen') && visible.textContent.includes('15 MP items') &&
      rect.height > 0 && hint.getBoundingClientRect().bottom <= rect.top && rect.bottom <= pad.top;
  }), { message: 'Keep the reserve between the operation and movement controls', timeout: 1800 }).toBe(true);
  await page.evaluate(() => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    engine.announceSupply('Pet supplies empty · HP ≤45% → Frostfen / MP ≤35% → Stormbreak',
      'Pet out · HP ≤45% / MP ≤35%');
  });
  await expect.poll(() => controls.locator('[data-starfall-rift-live]').evaluate(hint => {
    const { engine } = document.querySelector('[data-starfall-root]').ProjectStarfall;
    const canvas = engine.canvas.getBoundingClientRect();
    const head = canvas.top + (engine.state.player.y - engine.camera.y) *
      engine.getWorldZoom() * canvas.height / engine.canvas.height;
    const warning = hint.querySelector('[data-starfall-bag-notice]');
    const rect = warning?.getBoundingClientRect();
    return rect?.height > 0 && warning.textContent.includes('MP ≤35%') &&
      hint.getBoundingClientRect().bottom <= rect.top && rect.bottom <= head &&
      warning.scrollWidth <= warning.clientWidth;
  }), { message: 'Keep both pet thresholds above the player beside the Bag', timeout: 1800 }).toBe(true);
  // With a three-line call the Bag used to leave only 4px for scrolling.
  const liveBag = page.locator('.project-starfall-touch-sheet.is-live');
  const usable = liveBag.locator('[data-starfall-inventory-tab="usable"]');
  await page.setViewportSize({ width: 320, height: 430 });
  await expect(usable).toBeInViewport({ ratio: 1 });
  await usable.tap();
  await expect(usable).toHaveAttribute('aria-pressed', 'true');
  await page.setViewportSize({ width: 320, height: 568 });
  await expect(liveBag.locator('[data-starfall-select-consumable]').first()).toBeInViewport({ ratio: 1 });
  await liveBag.locator('[data-starfall-inventory-tab="equipment"]').tap();
  await page.locator('.project-starfall-touch-sheet [data-starfall-close]').tap();
  await page.setViewportSize({ width: 568, height: 320 });
  await toggleDeck.tap();
  await page.evaluate(() => { delete document.querySelector('[data-starfall-root]').ProjectStarfall.engine.getFirstHuntTip; });
  await page.setViewportSize(menuViewport);
  await commands.last().focus();
  for (let i = lastCommand - 1; i >= 0; i -= 1) {
    await page.keyboard.press('Shift+Tab');
    await expectCommand(i);
  }
  await menu.locator('[data-starfall-action="moreMenu"]').tap();
  await expect(menu.locator('[data-starfall-action="mainMenu"]')).toBeVisible();
  await expectCommand(1);
  await menu.locator('[data-starfall-action="mainMenu"]').tap();
  await menu.locator('[data-starfall-action="channelsMenu"]').tap();
  const channelNote = await page.evaluate(() =>
    document.querySelector('[data-starfall-root]').ProjectStarfall.engine.getChannelChangeNote());
  const header = menu.locator('header');
  await expect(header).toContainText(channelNote, { timeout: 1700 });
  await menu.locator('[data-starfall-command-channel]').last().focus();
  await page.keyboard.press('Shift+Tab');
  await expect(header).toBeInViewport({ ratio: 0.99 });
  await expect(header).toContainText(channelNote);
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
      await checkMagePractice(page, trial);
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
      await sheet.getByRole('button', { name: 'Set Guide to Starfall Verge' }).tap();
      await expect(sheet.locator('[data-starfall-panel-status]')).toHaveText('Guiding to Starfall Verge.');
      assert(await page.evaluate(() => document.querySelector('[data-starfall-root]').ProjectStarfall.engine.getQuestGuidanceSnapshot().pinned));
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
  const previousSize = page.viewportSize();
  await page.setViewportSize({ width: 844, height: 390 });
  const headline = sheet.locator('.project-starfall-fracture-hero h2');
  await expect.poll(() => headline.evaluate(h => h.clientWidth >= 200 && h.scrollWidth <= h.clientWidth + 1)).toBe(true);
  await page.setViewportSize(previousSize);
  await sheet.locator('[data-starfall-expedition="open"]').tap();
  const contract = sheet.locator('[data-starfall-expedition="guarded"]');
  await contract.tap();
  await expect(contract).toHaveAttribute('aria-pressed', 'true');
  await sheet.locator('[data-starfall-expedition="standard"]').tap();
  await sheet.locator('[data-starfall-expedition="weekly"]').tap();
  await expect(sheet.locator('[data-starfall-expedition="open"]')).toBeVisible();
  await sheet.locator('[data-starfall-close]').tap();
  await expect(sheet).toBeHidden();
  await checkTouchResearch(page, sheet);
  await checkTouchPlinko(page, sheet);
  await checkNarrowEquipment(page, sheet);
  await checkTouchQuest(page);
  await checkQuestScroll(page);
  await checkTouchCollection(page, sheet);
}

(async () => {
  const server = createLocalServer({ envDir: os.tmpdir() });
  let browser;
  try {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    const base = 'http://127.0.0.1:' + server.address().port;
    browser = await chromium.launch({ headless: true });
    for (const play of [desktop, inventoryKeyboard, touch, touchMage, reviewConflict]) {
      const mobile = play !== desktop && play !== inventoryKeyboard;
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
