'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..', '..');
const hud = require(path.join(ROOT, 'js/games/project-starfall/ui/hud.js'));
const panels = require(path.join(ROOT, 'js/games/project-starfall/ui/panels.js'));
const input = require(path.join(ROOT, 'js/games/project-starfall/ui/input.js'));
const canvasWindows = require(path.join(ROOT, 'js/games/project-starfall/ui/canvas-windows.js'));
const skillDisplay = require(path.join(ROOT, 'js/games/project-starfall/ui/skill-display.js'));

assert.strictEqual(skillDisplay.formatSkillMissingRequirementSummary([
  'Heavy Strike level 5', 'One of Dash Slash level 3 / Ground Slam level 3 / Power Break level 3'
], 3), 'Heavy Strike Lv 5 and (Dash Slash Lv 3 or Ground Slam Lv 3 or Power Break Lv 3)',
'preserve every alternative and distinguish required groups from optional branches');

// The bar can still be moving when a player decides to cast or heal.
require('../../js/games/project-starfall/project-starfall-data.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const meterUi = Object.create(ProjectStarfallUi.prototype);
const halfway = { value: 50, max: 100, animating: true };
meterUi.getAnimatedHudMeterState = () => halfway;
for (const [label, amount, max] of [['MP', 0, 130], ['HP', 57, 135], ['XP', 7, 693]]) {
  const html = meterUi.renderMeter(label, amount, max, '#ffffff', label.toLowerCase());
  assert(html.includes(`${amount} / ${max}`));
  assert(html.includes(`aria-valuenow="${amount}"`) && html.includes(`aria-valuemax="${max}"`));
  assert(html.includes('width:50.00%'));
  if (label === 'XP') assert(html.includes('1.01%'));
  const painted = hud.getCanvasHudMeterMetadata(label, amount, max, '#ffffff', 0, 0, 240, 16, { animated: halfway });
  assert.strictEqual(painted.valueTextMeta.value, `${amount}/${max}`);
  assert.strictEqual(painted.fill.w, 118);
  if (label === 'XP') assert.strictEqual(painted.percentTextMeta.value, '1%');
}

// Keep a new action from dropping the XP receipt. In both exports the
// reward sits above the live status bar and expires independently.
for (const api of [hud, hud.createHudToastRewardUiHelpers()]) {
  const reward = api.getCanvasToastQueueUpdate([], { message: '+8 XP', placement: 'bottom-left', kind: 'xp' }, 50);
  const action = api.getCanvasToastQueueUpdate(reward.toasts, { message: 'Level 2.', kind: 'level' }, 50.1);
  assert.deepStrictEqual(action.toasts.map(item => item.placement), ['top', 'bottom-left']);
  for (const gap of [undefined, 20]) {
    const output = api.getCanvasRewardToastDisplayEntries(action.toasts, 50.25, 1280, 806, {
      statusHudTop: 720, bottomPanelGap: gap
    });
    assert.strictEqual(output.length, 1);
    assert(output[0].xp && output[0].message === '+8 XP');
    assert.strictEqual(output[0].y + output[0].h, 720 - (gap ?? 12));
  }
  assert.deepStrictEqual(api.getCanvasRewardToastDisplayEntries(action.toasts, 52, 1280, 806), []);
  assert.deepStrictEqual(api.getCanvasToastDisplayEntries(action.toasts, 52, 1280, 806).map(t => t.message), ['Level 2.']);
}

const hudBox = hud.getCanvasStatusHudBox(1280, 806, {
  settings: { video: { hudScale: 1 } },
  runtime: { hudTop: 722 },
  statusHudHeight: 84
});
const quickActions = hud.getCanvasHudQuickActions(['inventory', 'equipment', 'skills', 'worldmap'], {
  getBindableAction: (panel) => ({ panel, label: `${panel} Popup` })
});
const hudLayout = hud.getCanvasStatusHudLayout(hudBox, quickActions);
const hudFrame = hud.getCanvasStatusHudFrameMetadata(hudBox, hudLayout.frame, '#74ddff', {});
const commandGroups = hud.getCanvasMenuGroups({
  dailyLogin: { claimable: true },
  channel: { currentId: 'ch1', channels: [{ id: 'ch1', label: 'Ch. 1', current: true }] }
});
const commandFooter = hud.getCanvasMenuFooterAction();

const station = { id: 'storage', name: 'Storage Keeper', x: 360, y: 736, w: 88, h: 56 };
const nearby = {
  state: { player: { activeStation: station.id, activePortalId: 'gate' } },
  map: { stations: [{ id: 'storage', x: 360, platformIndex: 0 }] },
  runtime: { stations: [station] },
  portals: [{ id: 'gate', label: 'Greenroot Gate' }]
};
const storage = hud.getStationPromptContext(nearby, { keyLabels: { interact: 'E' } });
assert.strictEqual(storage.target, station);
assert.strictEqual(storage.promptAction, 'interact');
assert.strictEqual(storage.hint, 'E Use');
const storageBox = hud.getStationPromptLayout(1280, 806, 710, storage.target, {
  camera: { x: 0, y: 390, zoom: 1.32 }, artOffset: 48
});
assert(storageBox.y > 200 && storageBox.y + storageBox.h < 394, 'prompt sits above the chest in world space');
const tracker = { x: 16, y: 16, w: 340, h: 66 };
const highBox = hud.getStationPromptLayout(1280, 806, 710, { x: 200, y: 78 }, { obstacles: [tracker] });
assert(highBox.y > tracker.y + tracker.h, 'top-row interactions must clear the objective');
nearby.state.player.activeQuestNpcId = 'merchant';
nearby.questNpcs = { npcs: [{ id: 'merchant', name: 'Vendor', servicePanelId: 'shop' }] };
const vendor = hud.getStationPromptContext(nearby, { keyLabels: { npcTalk: 'Q' } });
assert.deepStrictEqual([vendor.title, vendor.hint, vendor.promptAction], ['Vendor', 'Q Talk', 'npcTalk']);
const quartermaster = { id: 'guide', x: 340, y: 600, w: 44, h: 74, iconStates: [{ action: 'active' }, { action: 'accept' }] };
const camera = { x: 50, y: 220, zoom: 1.32 };
const questBox = hud.getStationPromptLayout(1280, 806, 710, quartermaster, { camera });
const icons = hud.getQuestNpcIconEntries({ camera, questNpcs: { npcs: [quartermaster] } }, 1280);
assert.strictEqual(icons.length, 2);
assert(icons.every(icon => questBox.y + questBox.h < icon.y), 'quest icons must leave the NPC name and talk prompt readable');

// Starfall Crossing's service host and Class Master stand on the same platform.
// Their nameplates start 22 world pixels above their heads even without badges.
const host = { x: 2260, y: 472, w: 38, h: 68, servicePanelId: 'plinko', iconStates: [] };
for (const zoom of [1, 1.32, 1.6]) {
  const view = { x: 1750, y: 200, zoom };
  const player = { x: 2195, y: 466, w: 44, h: 74 };
  const layout = () => hud.getStationPromptLayout(1280, 806, 710, host, { camera: view, player });
  const labelTop = (host.y - 22 - view.y) * zoom;
  const talk = layout();
  assert(talk.y + talk.h <= labelTop - 4, 'service prompt must clear both labels at zoom ' + zoom);
  player.y -= 60;
  const jumping = layout();
  assert(jumping.y + jumping.h < (player.y - view.y) * zoom, 'a jump must not take the player behind a service prompt');
}

assert.strictEqual(quickActions.length, 4, 'the compact HUD should preserve its four direct panel shortcuts');
assert.strictEqual(hudFrame.shadowRect, null, 'the status HUD should not render a full-width background slab');
assert.strictEqual(hudFrame.panels.length, 3, 'character, vitals, and shortcut groups should render as floating modules');
assert(hudFrame.panels.every((panel) => !String(panel.stroke).includes('245,207,114')),
  'floating HUD modules should use restrained cyan lines instead of ornate gold borders');
assert.deepStrictEqual(commandGroups.map((group) => group.title), ['CHARACTER', 'PROGRESSION', 'SETTINGS', 'SESSION']);
assert.deepStrictEqual(commandGroups[3].items.map(item => item.action), ['fullscreen', 'save', 'title', 'menu']);
const headerGroups = hud.getCanvasMenuGroups({}, { headerSave: true });
assert.deepStrictEqual(headerGroups[3].items.map(item => item.action), ['fullscreen', 'menu', 'title']);
assert(commandGroups[1].items.some((item) => item.panel === 'worldmap' && item.label === 'World Map'));
assert(commandGroups[1].items.some((item) => item.action === 'moreMenu' && item.label.includes('Reward')));
assert(!commandGroups.flatMap(group => group.items).some(item => item.channelId));
assert.strictEqual(hud.getCanvasMenuGroups({}, { page: 'channels' })[0].items[0].label, 'Channel 1');
assert.strictEqual(commandFooter.label, 'Character Select');
assert.strictEqual(canvasWindows.getWindowTitle('worldmap'), 'World Map');
assert.strictEqual(panels.getDomPanelPresentation('skills').title, 'Skills');
assert.strictEqual(hudLayout.skillSlots.length, 4);
assert(hudLayout.skillSlots[0].x > hudLayout.meters.xp.x + hudLayout.meters.xp.w);
assert(hudLayout.skillSlots[3].x + hudLayout.skillSlots[3].size < hudLayout.quickX);
Object.keys(canvasWindows.WINDOW_TITLES).forEach((panelId) => {
  assert.strictEqual(panels.getDomPanelPresentation(panelId).title, canvasWindows.getWindowTitle(panelId),
    `${panelId} should use the canonical canvas-window title in semantic panels`);
});
const channelTarget = {
  hasAttribute: (name) => name === 'data-starfall-command-channel',
  getAttribute: (name) => name === 'data-starfall-command-channel' ? 'ch2' : null
};
assert.deepStrictEqual(panels.getPanelShellDomAction(channelTarget), {
  handled: true,
  type: 'changeChannel',
  channelId: 'ch2'
}, 'semantic signal controls should reuse the command menu interaction router');
assert(input.DOM_CLICK_TARGET_ATTRIBUTES.includes('data-starfall-command-channel'),
  'signal controls should be discoverable when a nested label receives the click');

const stableAnnouncement = hud.getHudStatusAnnouncement({
  state: { player: { classId: 'vanguard', level: 4, hp: 80 } },
  stats: { maxHp: 100 },
  classData: { name: 'Vanguard' },
  onboarding: { nextStep: { id: 'reach_verge', title: 'Reach the Verge' } }
});
const stableAnnouncementAfterDamage = hud.getHudStatusAnnouncement({
  state: { player: { classId: 'vanguard', level: 4, hp: 55 } },
  stats: { maxHp: 100 },
  classData: { name: 'Vanguard' },
  onboarding: { nextStep: { id: 'reach_verge', title: 'Reach the Verge' } }
});
const criticalAnnouncement = hud.getHudStatusAnnouncement({
  state: { player: { classId: 'vanguard', level: 4, hp: 20 } },
  stats: { maxHp: 100 },
  classData: { name: 'Vanguard' },
  onboarding: { nextStep: { id: 'reach_verge', title: 'Reach the Verge' } }
});

assert.strictEqual(stableAnnouncement.signature, stableAnnouncementAfterDamage.signature,
  'routine health changes should not repeatedly announce the entire HUD');
assert.notStrictEqual(criticalAnnouncement.signature, stableAnnouncement.signature,
  'crossing the critical-health threshold should create a dedicated status update');
assert(criticalAnnouncement.message.includes('Health critical.'), 'critical HUD status should be announced clearly');

const riftAnnouncement = hud.getHudStatusAnnouncement({
  state: { player: { classId: 'vanguard', level: 4, hp: 80 } },
  stats: { maxHp: 100 },
  classData: { name: 'Vanguard' },
  mapModifiers: { rift: { counterplay: { active: [{ id: 'break_guard', label: 'Shatter the Guard' }] } } }
});
assert(riftAnnouncement.message.includes('Rift response active: Shatter the Guard.'),
  'the dedicated status region should announce live Rift counterplay');

const cue = hud.getHudStatusAnnouncement({
  state: { player: { classId: 'vanguard', level: 4, hp: 80 } },
  stats: { maxHp: 100 },
  mapModifiers: { rift: { active: true, warning: 'Sidestep the wall' } }
});
assert(cue.message.startsWith('Sidestep the wall.'), 'put the current dodge before passive bonuses');
assert.notStrictEqual(cue.signature, stableAnnouncement.signature);

const hudCss = fs.readFileSync(path.join(ROOT, 'css/games/project-starfall/hud.css'), 'utf8');
const responsiveCss = fs.readFileSync(path.join(ROOT, 'css/games/project-starfall/responsive.css'), 'utf8');
const starfallPage = fs.readFileSync(path.join(ROOT, 'pages/games/project-starfall.html'), 'utf8');
const uiCode = fs.readFileSync(path.join(ROOT, 'js/games/project-starfall/project-starfall-ui.js'), 'utf8');

assert(hudCss.includes('.project-starfall-hud-actions'), 'semantic mobile HUD should expose the same shortcut group as the canvas HUD');
assert(responsiveCss.includes('@media (max-width: 700px)') && responsiveCss.includes('clip-path: none'),
  'the semantic HUD should become visible and legible below the canvas on narrow screens');
assert(responsiveCss.includes('min-height: 44px'), 'narrow-screen HUD controls should meet the 44px touch target');
assert(hudCss.includes('visibility: hidden') && responsiveCss.includes('visibility: visible'),
  'the clipped desktop HUD should stay out of keyboard navigation while the narrow HUD remains interactive');
assert(!starfallPage.includes('data-starfall-hud aria-live="polite"'), 'the repeatedly replaced HUD should not be one large live region');
assert(starfallPage.includes('data-starfall-hud-status role="status" aria-live="polite"'),
  'HUD milestones should use a dedicated polite status region');
assert(uiCode.includes("this.questTrackerState = { x: 0, y: 0, compact: true, userPlaced: false }"),
  'the quest tracker should start compact so the field remains visually dominant');
assert(uiCode.includes('data-starfall-open-panel="${escapeHtml(action.panel)}"'),
  'the semantic HUD shortcut buttons should reuse the existing panel interaction contract');
assert(uiCode.includes('data-starfall-command-toggle aria-expanded='),
  'the semantic HUD Menu button should reuse the existing command toggle contract');
assert(uiCode.includes('renderDomCommandDeck()') &&
  uiCode.includes('data-starfall-command-menu') &&
  uiCode.includes('aria-controls="project-starfall-command-deck"') &&
  uiCode.includes("commandDeck.toggleAttribute('inert', !interactive)"),
  'the focus-managed command deck should remain inert until requested on desktop');
assert(hudCss.includes('.project-starfall-command-deck-item') &&
  responsiveCss.includes('.project-starfall-command-deck:not([hidden])'),
  'the semantic command deck should expose full-size themed controls on narrow screens');
assert(uiCode.includes('project-starfall-rift-counterplay'),
  'active Rift counterplay should remain visible beyond its activation toast');
assert(uiCode.includes('RIFT RESPONSE'), 'canvas HUD should label the active Rift response');
assert(uiCode.includes('formatRiftOperationStatus') &&
  uiCode.includes('project-starfall-rift-operation') &&
  uiCode.includes('RIFT OP'),
  'timed Rift operations should expose one consistent status formatter across semantic and canvas HUDs');
assert(uiCode.includes('remaining - Tier') &&
  uiCode.includes('weeklyRewardClaimed') &&
  uiCode.includes('riftOperationStatus.record') &&
  uiCode.includes('riftOperationStatus.reward'),
  'Rift operation surfaces should communicate time, progression, personal records, and the weekly cache');
assert(hudCss.includes('.project-starfall-rift-operation') &&
  responsiveCss.includes('.project-starfall-rift-operation'),
  'Rift operation status should retain its observatory styling and mobile layout');
assert(uiCode.includes('drawCanvasCommandDeckFrame') && uiCode.includes('rgba(5,18,31,0.97)'),
  'the canvas command deck should use a dark observatory frame rather than the cream legacy menu skin');

console.log('Project Starfall professional HUD tests passed.');
