'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const data = require('../../js/games/project-starfall/project-starfall-data.js');
const { createProjectStarfallEngine } = require('../../js/games/project-starfall/project-starfall-engine.js');
const { ProjectStarfallUi } = require('../../js/games/project-starfall/project-starfall-ui.js');
const { getCanvasMenuGroups } = require('../../js/games/project-starfall/ui/hud.js');
const { createCharacterRecord } = require('../../js/games/project-starfall/ui/character-record.js');
const { createUpgradeUiHelpers } = require('../../js/games/project-starfall/ui/upgrades.js');
const { getMonsterCoinReward } = require('../../js/games/project-starfall/engine/combat-formulas.js');

function game(classId = 'fighter') {
  const engine = createProjectStarfallEngine(null, data);
  assert(engine.chooseClass(classId));
  return engine;
}

function reload(engine) {
  const next = game();
  assert(next.restore(JSON.parse(JSON.stringify(engine.serialize()))));
  return next;
}

function withRoll(value, fn) {
  const random = Math.random;
  try {
    Math.random = () => value;
    return fn();
  } finally {
    Math.random = random;
  }
}

function reviewUi(engine) {
  return Object.assign(Object.create(ProjectStarfallUi.prototype), {
    engine,
    snapshot: engine.snapshot(),
    openReviewDialog(settings) { this.review = settings; return true; },
    refreshInventoryActivationState() { this.snapshot = engine.snapshot(); },
    showToast(message) { this.message = message; }
  });
}

function testCardCollectionPicker() {
  const engine = game();
  const stacks = data.CARD_DEFINITIONS.slice(0, 12).flatMap(({ id }) =>
    [1, 2, 3].map(rank => engine.addCardToInventory(id, { rank, quantity: 4, silent: true })));
  const ui = reviewUi(engine);
  const last = ui.getDeckAvailableCards(engine.getCardSnapshot(), stacks.length).at(-1);
  engine.toggleCardLock(last.uid, { silent: true });
  assert(engine.selectCard(last.uid));
  ui.snapshot.cards = engine.getCardSnapshot();
  const html = ui.renderCardDeckPanel();
  const ids = Array.from(html.matchAll(/<option value="([^"]+)"/g), match => match[1]);
  assert.deepEqual(ids.sort(), stacks.map(c => c.uid).sort(), 'every tier and locked stack is inspectable');
  assert(html.includes('value="' + last.uid + '" selected'));
  assert(html.includes('data-starfall-card-lock="' + last.uid + '">Unlock'));
  assert.equal((html.match(/data-starfall-select-card=/g) || []).length, 6);
}

function testStarExchange() {
  const chain = game();
  for (const [from, to, rate] of [
    ['white', 'green', 5], ['green', 'blue', 4], ['blue', 'purple', 3], ['purple', 'orange', 2]
  ]) {
    const key = from + 'StarCard';
    chain.state.materials[key] = rate * 2;
    assert(chain.exchangeStarCards(key, 2));
    assert.equal(chain.state.materials[key] || 0, 0);
    assert.equal(chain.state.materials[to + 'StarCard'], 2);
  }
  const engine = game();
  const id = 'whiteStarCard';
  const green = 'greenStarCard';
  const wallet = hero => [hero.state.materials[id] || 0, hero.state.materials[green] || 0];
  engine.state.materials[id] = 7;
  engine.state.materials[green] = 0;
  for (const n of [0, -1, 0.5, NaN, Infinity, 2]) {
    assert.equal(engine.exchangeStarCards(id, n, { silent: true }), false);
    assert.deepEqual(wallet(engine), [7, 0]);
  }
  const messages = [];
  const toast = engine.toast;
  engine.toast = text => messages.push(text);
  assert(!engine.exchangeStarCards(id, 0));
  assert.equal(messages.length, 1);
  engine.toast = toast;
  const ui = reviewUi(engine);
  assert(ui.openStarExchange(id));
  assert.match(ui.review.message, /7.*2.*0.*1/);
  assert.deepEqual(wallet(engine), [7, 0]);
  fillTab(engine, 'etc');
  assert(!ui.review.onConfirm(), 'a new drop fills the last slot before payment');
  assert(!engine.getStarCardExchangeSnapshot()[0].canExchange);
  assert.deepEqual(wallet(engine), [7, 0]);
  engine.state.materials[id] = 5;
  assert(ui.openStarExchange(id));
  engine.state.materials[id] = 6;
  assert(!ui.review.onConfirm(), 'a new balance requires review');
  engine.state.materials[id] = 5;
  assert(ui.openStarExchange(id));
  assert(ui.review.onConfirm());
  assert(!ui.review.onConfirm());
  const saved = reload(engine);
  assert.equal(saved.getInventoryUsedSlots('etc'), saved.getInventoryCapacity('etc'));
  assert.deepEqual(wallet(saved), [0, 1]);
  saved.state.materials[id] = 10;
  assert(saved.exchangeStarCards(id, 2));
  assert.deepEqual(wallet(reload(saved)), [0, 3]);
}

function testCardPayments() {
  const engine = game();
  const card = engine.addCardToInventory('gel_spark', { quantity: 6, silent: true });
  for (const index of [0, 1]) {
    engine.setActiveCardDeck('deck_' + (index + 1), { silent: true });
    assert(engine.equipCard(card.uid, index));
  }
  engine.state.materials.whiteStarCard = 7;
  engine.state.materials.greenStarCard = 2;
  const ui = reviewUi(engine);
  assert(ui.openCardCombinePrompt(card.uid));
  const quantity = ui.review.rows[0];
  quantity.onQuantity(NaN);
  assert(ui.review.confirmation().disabled && !ui.review.onConfirm());
  quantity.onQuantity(2);
  assert.match(ui.review.total(), /6 copies.*Keep 0.*Gain 2/);
  assert(ui.review.onOther());
  assert.equal(ui.review.confirmLabel, 'Spend Stars');
  assert.match(ui.review.total(), /3 .*White Star Card.*1 .*Green Star Card/);
  engine.state.materials.whiteStarCard -= 1;
  assert(!ui.review.onConfirm(), 'changed wallet needs another review');
  assert.equal(card.quantity, 6);
  assert(ui.openCardCombinePrompt(card.uid) && ui.review.onOther());
  assert(ui.review.onConfirm());
  assert.deepEqual([engine.state.materials.whiteStarCard, engine.state.materials.greenStarCard], [3, 1]);
  const upgraded = reload(engine);
  assert.equal(upgraded.findCard(card.uid).quantity, 5);
  const higher = upgraded.findCardStack(card.cardId, 2);
  assert.equal(higher.quantity, 1);
  for (const index of [0, 1]) assert.equal(upgraded.state.cards.decks[index].slots[index], higher.uid);
  assert(upgraded.combineCardStack(card.uid, 1));
  assert.equal(higher.quantity, 2);
  assert.equal(upgraded.findCard(card.uid).quantity, 2);
  assert.equal(upgraded.state.materials.whiteStarCard, 3);

  const full = game();
  const source = full.addCardToInventory('gel_spark', { quantity: 4, silent: true });
  for (const def of data.CARD_DEFINITIONS.slice(1)) {
    for (const rank of [1, 2, 3]) {
      if (full.getInventoryUsedSlots('cards') < full.getInventoryCapacity('cards')) {
        full.addCardToInventory(def.id, { rank, silent: true });
      }
    }
  }
  assert.equal(full.getInventoryUsedSlots('cards'), full.getInventoryCapacity('cards'));
  full.state.materials.whiteStarCard = 3;
  full.state.materials.greenStarCard = 1;
  assert.equal(full.getCardCombinePreview(source.uid).maxCreate, 0);
  assert.equal(full.getCardUpgradePreview(source.uid).maxCreate, 0);
  assert(!full.upgradeCardStack(source.uid, 1));
  assert.equal(full.state.materials.whiteStarCard, 3);
  full.addCardToInventory('gel_spark', { quantity: 2, silent: true });
  assert.equal(full.getCardCombinePreview(source.uid).minCreate, 2);
  assert(!full.combineCardStack(source.uid, 1));
  assert(full.combineCardStack(source.uid, 2));
  assert.equal(full.findCard(source.uid).rank, 2);
  assert.equal(full.getInventoryUsedSlots('cards'), full.getInventoryCapacity('cards'));
}

function testCardBulkReview() {
  const engine = game();
  const gel = engine.addCardToInventory('gel_spark', { quantity: 4, silent: true });
  for (const index of [0, 1]) {
    engine.setActiveCardDeck('deck_' + (index + 1), { silent: true });
    assert(engine.equipCard(gel.uid, index));
  }
  assert(engine.toggleCardLock(gel.uid, { silent: true }));
  const ui = reviewUi(engine);
  assert.equal(ui.openCardBulkUpgradePrompt(), false);
  const clock = engine.addCardToInventory('clockwork_patience', { quantity: 4, silent: true });
  const preview = engine.getCardSnapshot().bulkUpgrade;
  assert.equal(preview.consumedCards, 3);
  assert(ui.openCardBulkUpgradePrompt());
  assert.deepEqual(ui.review.rows.map(row => row.label), ['Clockwork Patience · Tier 1 · −3', 'Clockwork Patience · Tier 2 · +1']);
  assert(ui.review.onConfirm());
  assert(!ui.review.onConfirm());
  const saved = reload(engine);
  assert.equal(saved.findCard(gel.uid).quantity, 4);
  assert(saved.findCard(gel.uid).locked);
  assert.equal(saved.findCard(clock.uid).quantity, 1);
  assert.equal(saved.findCardStack(clock.cardId, 2).quantity, 1);
  assert(!saved.findCardStack(gel.cardId, 2));
  for (const index of [0, 1]) assert.equal(saved.state.cards.decks[index].slots[index], gel.uid);

  const cards = engine.addCardToInventory('thorn_focus', { quantity: 27, silent: true });
  assert(ui.openCardBulkUpgradePrompt());
  assert.deepEqual(ui.review.rows.map(row => row.label), ['Thorn Focus · Tier 1 · −27', 'Thorn Focus · Tier 4 · +1']);
  engine.addCardToInventory('ember_glint', { quantity: 3, silent: true });
  assert(!ui.review.onConfirm(), 'a drop during review must not be spent by a stale confirmation');
  assert.equal(engine.findCard(cards.uid).quantity, 27);
  assert(ui.openCardBulkUpgradePrompt());
  assert(ui.review.onConfirm());
  assert.equal(engine.findCard(cards.uid).rank, 4);
  assert.equal(engine.findCard(cards.uid).quantity, 1);
}

function testUnnamedStarMaterial(withCards) {
  const target = require.resolve('../../js/games/project-starfall/project-starfall-engine.js');
  const local = require('node:module').createRequire(target);
  const context = {
    module: { exports: {} },
    require: id => id === './engine/cards.js' && !withCards ? {} : local(id),
    ProjectStarfallData: { ...data, STAR_CARD_MATERIAL_IDS: { ...data.STAR_CARD_MATERIAL_IDS, white: 'silverStarCard' } }
  };
  vm.runInNewContext(fs.readFileSync(target, 'utf8'), context, { filename: target });
  const { ProjectStarfallEngine } = context.module.exports;
  const wallet = ProjectStarfallEngine.prototype.getStarCardWallet.call({
    ensureRuntimeState() {},
    state: { materials: { silverStarCard: 4 } }
  });
  const item = wallet.find(entry => entry.id === 'silverStarCard');
  assert.equal(item.name, 'Silver Star Card');
  assert.equal(item.count, 4);
}

function testDeveloperAccess() {
  const engine = game();
  assert(!engine.canUseAdminTools());
  assert(!engine.restoreAdminConsoleItem());
  assert(!engine.setAdminRate('dropRate', 100));
  assert(!engine.executeAdminCommand('set player currency 123456').ok);
  assert(!engine.adminGrantItem({ kind: 'equipment', id: 'iron_sword', count: 1 }));
  const record = createCharacterRecord('slot_1', engine.serialize(), { getConsumableItem: () => true });
  assert(!record.payload.state.consumables.admin_worldwright_console);
  const dev = createProjectStarfallEngine(null, data, { developerTools: true });
  assert(dev.chooseClass('mage') && dev.state.playtest.assisted);
  assert(dev.canUseAdminTools());
  assert(dev.executeAdminCommand('set player currency 123456').ok);
  assert(dev.setAdminRate('xpRate', 100) && dev.setAdminRate('dropRate', 200));
  const payload = dev.serialize();
  payload.state.developerTools = true;
  assert(engine.restore(payload));
  assert(!engine.canUseAdminTools() && !engine.state.consumables.admin_worldwright_console);
  assert.equal(engine.getAdminRate('xpRate'), 1);
  assert.equal(engine.getAdminRate('dropRate'), 1);
  assert.equal(engine.state.player.currency, 123456);
  assert.equal(engine.state.equipment.weapon.uid, payload.state.equipment.weapon.uid);
  assert.notEqual(dev.saveKey, engine.saveKey);
  const rosterKey = (instance) => ProjectStarfallUi.prototype.getRosterStorageKey.call({ engine: instance });
  assert.equal(rosterKey(engine), data.CHARACTER_ROSTER_KEY);
  assert.notEqual(rosterKey(dev), rosterKey(engine));
  const showAdmin = (developerTools) => getCanvasMenuGroups({}, { page: 'more', developerTools })
    .some((group) => group.items.some((item) => item.panel === 'admin'));
  assert(!showAdmin(false) && showAdmin(true));
  const boot = fs.readFileSync(require.resolve('../../js/games/project-starfall/project-starfall-main.js'), 'utf8');
  for (const [href, allowed] of [
    ['http://localhost:8080/?dev=1', true], ['http://127.0.0.1/?dev=1', true],
    ['http://localhost/', false], ['https://example.com/?dev=1', false],
    ['https://localhost.example.com/?dev=1', false]
  ]) {
    const context = {
      URL, location: { href }, document: { querySelector: () => ({}), getElementById: () => ({}) },
      createProjectStarfallUi: () => {},
      createProjectStarfallEngine(canvas, source, options) {
        assert.equal(options.developerTools, allowed, href);
        throw new Error('launch verified');
      }
    };
    assert.throws(() => vm.runInNewContext(boot, context), /launch verified/);
  }
}

function testGearComparison() {
  const engine = game();
  const { player, skills, inventory, equipment } = engine.state;
  const piece = (id, upgrade = 2) => {
    const base = data.BOSS_EQUIPMENT_ITEMS.find(entry => entry.id === id);
    return { ...base, upgrade, uid: id, baseStats: base.stats };
  };
  player.level = 40;
  player.advancedClassId = 'berserker';
  skills.fighter_damage_mastery = 20;
  for (const id of ['barkplate_harness', 'grasping_thorn_gloves', 'briar_crown', 'rootstep_greaves']) {
    const armor = piece(id);
    equipment[armor.slot] = armor;
  }
  equipment.weapon = { ...engine.getShopItemPreview('iron_axe'), uid: 'axe', upgrade: 15 };
  const sword = { ...piece('thorncrown_greatsword'), locked: true, traitId: 'rift_hunter',
    stats: { power: 89, hp: 100, armorBreak: 10 }, statRoll: { meanMultiplier: 1.36 } };
  const axe = { ...piece('emberjaw_cleaver', 15), traitId: 'field_sweeper',
    stats: { power: 110, armorBreak: 12, burnDamage: 14 } };
  inventory.push(sword, axe);
  engine.invalidateStatsCache();
  assert.strictEqual(engine.getInventoryItemPowerDelta(sword), 0);
  const current = engine.getStats();
  const equipped = structuredClone(equipment);
  const comparison = withRoll(0.3, () => {
    Math.random = () => assert.fail('An inspection may not reroll an item.');
    return engine.getGearComparison(sword);
  });
  assert.strictEqual(engine.getStats(), current);
  assert.deepEqual(equipment, equipped);
  assert.deepEqual(comparison.ranges.hp, [67, 150]);
  const delta = (choice, keys) => keys.map(key => choice.projected[key] - choice.current[key]);
  assert.deepEqual(delta(comparison, ['maxHp', 'power', 'speed', 'crit', 'armorBreak', 'damageFloor']), [116, 9, -2, 5, 3, 0]);
  assert(comparison.thresholds[0].gained && comparison.thresholds[0].pieces === 5);
  assert.strictEqual(engine.getGearComparison(engine.getShopItemPreview('birch_wand')).projected, null);
  assert.equal(engine.getGearComparison(axe).eligible, false);
  assert(engine.equipItem(sword.uid));
  assert.deepEqual(engine.getStats(), comparison.projected);
  assert(equipment.weapon.locked);
  player.level = 45;
  equipment.weapon.upgrade = 15;
  engine.invalidateStatsCache();
  const cleaver = engine.getGearComparison(axe);
  assert(!cleaver.thresholds[0].gained && cleaver.thresholds[0].pieces === 5);
  assert.deepEqual(delta(cleaver, ['maxHp', 'power', 'crit', 'armorBreak', 'burnDamage', 'areaDamage']), [-220, 43, -5, 4, 31, 3]);
  assert(engine.equipItem(axe.uid));
  assert.deepEqual(engine.getStats(), cleaver.projected);
  assert(engine.state.inventory.some(item => item.uid === sword.uid && item.locked));
  const penalty = { ...engine.getShopItemPreview('iron_axe'), uid: 'slow', stats: { speed: -4, power: 39 } };
  assert.equal(delta(engine.getGearComparison(penalty), ['speed'])[0], -4);
}

function testVendors() {
  const engine = game();
  const player = engine.state.player;
  player.level = 120;
  player.currency = 1000000;
  for (const item of data.SHOP_ITEMS) {
    const value = engine.getItemSellValue({ ...item, upgrade: 20, baseCost: 1000000 });
    assert(value >= 0 && value <= item.cost, item.id + ' should never exceed its list price');
  }
  let offers = 0;
  let paid = 0;
  for (const shop of data.SHOP_VENDOR_CATALOGS) {
    player.activeShopVendorId = shop.id;
    engine.state.mapId = shop.townId;
    engine.state.session.selectedPanel = 'shop';
    for (const entry of shop.entries.filter((item) => item.kind === 'equipment')) {
      const gear = data.SHOP_ITEMS.find((item) => item.id === entry.itemId);
      const advanced = data.ADVANCED_CLASSES[gear.classId];
      player.classId = data.BASE_CLASSES[gear.classId] ? gear.classId : advanced && advanced.baseClass || 'fighter';
      player.advancedClassId = advanced ? gear.classId : '';
      const start = player.currency;
      const cost = entry.cost ?? gear.cost;
      const catalog = structuredClone(gear);
      const quote = withRoll(0.3, () => {
        Math.random = () => assert.fail('An offer must not roll or create an item.');
        return engine.createShopEntrySnapshot(entry, shop);
      });
      engine.invalidateStatsCache();
      const comparison = engine.getGearComparison(quote.item);
      assert(comparison.eligible);
      assert(!quote.disabled && !quote.item.uid);
      assert.equal(quote.cost, cost);
      assert.deepEqual(quote.item.baseStats, gear.stats);
      offers++;
      if (cost > 0) {
        paid++;
        const count = engine.state.inventory.length;
        player.currency = cost - 1;
        assert(!engine.buyShopVendorEntry(gear.id));
        assert.equal(player.currency, cost - 1);
        assert.equal(engine.state.inventory.length, count);
        player.currency = start;
      }
      assert(engine.buyShopVendorEntry(gear.id), gear.id);
      const purchased = engine.state.inventory.at(-1);
      assert.equal(purchased.id, gear.id);
      assert.equal(start - player.currency, cost);
      assert.deepEqual(purchased.stats, quote.item.stats);
      assert.deepEqual(gear, catalog);
      const slot = engine.state.equipment[gear.slot];
      engine.state.equipment[gear.slot] = purchased;
      engine.invalidateStatsCache();
      assert.deepEqual(engine.getStats(), comparison.projected);
      assert.equal(engine.getInventoryItemPowerDelta(engine.getShopItemPreview(gear.id)), 0);
      engine.state.equipment[gear.slot] = slot;
      if (gear.id === 'astral_index_blade') {
        assert.deepEqual(purchased.stats, { power: 154, resourceGain: 11, crit: 10 });
      }
      if (gear.id === 'iron_axe') assert.equal(purchased.stats.speed, 1);
      const sale = engine.confirmGearSale(engine.getGearSaleQuote('single', purchased.uid), [purchased.uid]);
      assert.equal(sale.count, 1);
      assert.equal(sale.coins, Math.round(gear.cost * 0.25));
      assert(player.currency <= start, shop.name + ' should never pay players to buy and resell ' + gear.id);
    }
  }
  assert.equal(offers, 50);
  assert.equal(paid, 47);
  assert.equal(getMonsterCoinReward(6, false), 8);
  assert.equal(getMonsterCoinReward(32, false), 21);
  assert.equal(getMonsterCoinReward(100, true), 70);
}

function visitShop(engine, vendor) {
  const player = engine.state.player;
  const type = vendor.typeId[0].toUpperCase() + vendor.typeId.slice(1);
  engine.changeMap(vendor.townId + type + 'Shop');
  const npc = engine.getQuestNpcById(vendor.id);
  player.x = npc.x;
  player.y = npc.y;
  engine.updateActiveStation();
  assert(engine.talkToNpc());
  assert.equal(player.activeShopVendorId, vendor.id);
}

function testExchange() {
  const engine = game();
  engine.state.player.currency = 1000;
  engine.awardCashShopCurrency(500, 'test');
  const offers = engine.getCashShopSnapshot().items.filter(item => item.cosmetic?.slot === 'aura');
  assert.equal(offers.length, 3);
  const before = JSON.stringify(engine.state.cashShop);
  for (const { id, cosmeticId, lockedReason } of offers) {
    assert.match(lockedReason, /unavailable/);
    assert(!engine.buyCashShopItem(id));
    assert(!engine.buyCosmetic(cosmeticId));
  }
  assert.equal(engine.state.player.currency, 1000);
  assert.equal(JSON.stringify(engine.state.cashShop), before);
  assert.deepEqual(engine.state.cosmetics.unlockedIds, []);

  // A previous purchase stays selectable, including after saving a cleared slot.
  engine.unlockCosmetic('crossing_cape');
  assert(engine.buyCashShopItem('ember_impact_splat_cash'));
  const loaded = reload(engine);
  assert(!loaded.clearCosmetic('ember_trim'));
  assert(loaded.clearCosmetic('crossing_cape'));
  assert(!loaded.clearCosmetic('crossing_cape'));
  const after = reload(loaded);
  assert.equal(after.state.cosmetics.equippedId, '');
  assert.deepEqual(after.state.cosmetics.equippedBySlot, { damageSplat: 'ember_impact_splat' });
  assert(after.buyCashShopItem('crossing_cape_cash'));
  assert(after.clearCosmetic('ember_impact_splat'));
  assert.deepEqual(after.state.cosmetics.equippedBySlot, { aura: 'crossing_cape' });
  assert.equal(after.getCashShopSnapshot().balance, 405);
  const other = game('mage');
  assert(!other.equipCosmetic('crossing_cape'));
  assert(!other.clearCosmetic('crossing_cape'));

  for (const { days, reward } of data.DAILY_LOGIN_MILESTONES.filter(m => m.reward.cosmeticId)) {
    const login = game();
    assert(!login.buyCosmetic(reward.cosmeticId));
    login.state.dailyLogin.totalClaimedDays = days - 1;
    login.state.dailyLogin.claimedMilestoneIds = data.DAILY_LOGIN_MILESTONES.filter(m => m.days < days).map(m => m.id);
    assert(login.claimDailyLoginReward());
    const saved = reload(login);
    const earned = saved.getCashShopSnapshot().earned;
    assert.equal(earned.length, 1);
    assert.equal(earned[0].cosmeticId, reward.cosmeticId);
    assert(earned[0].owned && earned[0].equipped);
    assert(!saved.claimDailyLoginReward());
    assert(saved.clearCosmetic(reward.cosmeticId));
    assert(saved.equipCosmetic(reward.cosmeticId));
  }
}

function testSlotBroker() {
  for (const [tab, cost] of Object.entries({ equipment: 1496, usable: 1299, etc: 1172, cards: 1365 })) {
    const engine = game();
    const { state } = engine;
    const player = state.player;
    const review = () => engine.getInventoryExpansionReview(tab);
    const pay = (offer, method = 'coins') => engine.confirmInventoryExpansion(offer, method);
    const atBroker = () => {
      engine.placePlayerOnRuntimePlatform(2, 1099);
      engine.updateActiveStation();
      assert.equal(player.activeStation, 'slots');
      assert(engine.interact());
      assert.equal(state.session.selectedPanel, 'inventory');
    };
    atBroker();
    const id = review().couponId;
    for (let n = 1; n <= 8; n++) {
      state.inventorySections[tab] = n;
      if (tab === 'equipment') state.inventorySlots.equipment = n * 36;
      for (const coupons of [0, 1]) {
        state.consumables[id] = coupons;
        const offer = review();
        assert.equal(offer.coupons, coupons);
        assert.equal(offer.currentSlots, n * 36);
        assert.equal(offer.slotsAdded, n === 8 ? 0 : 36);
        assert.equal(offer.available, n <= 6);
        assert(Number.isSafeInteger(offer.cost));
        if (n >= 7) assert(!pay(offer));
        if (n === 8 || !coupons) assert(!pay(offer, 'coupon'));
        assert.equal(engine.getInventoryCapacity(tab), n * 36);
        assert.equal(state.consumables[id], coupons);
      }
    }
    state.inventorySections[tab] = 1;
    if (tab === 'equipment') state.inventorySlots.equipment = 36;
    assert.equal(review().cost, cost);
    player.currency = cost - 1;
    assert(!pay(review()));
    assert.equal(player.currency, cost - 1);
    player.currency++;
    const exact = review();
    state.consumables[id] = 0;
    assert(!pay(exact));
    state.consumables[id] = 1;
    player.currency++;
    assert(!pay(exact));
    player.currency--;
    engine.placePlayerOnRuntimePlatform(0, 220);
    assert(!pay(exact));
    assert(!pay(exact, 'coupon'));
    assert.equal(player.currency, cost);
    atBroker();
    assert(pay(review()));
    assert(!pay(exact));
    const next = reload(engine);
    assert.equal(next.state.consumables[id], 1);
    assert.equal(next.state.player.currency, 0);
    assert.equal(next.getInventoryCapacity(tab), 72);
    state.inventorySections[tab] = 7;
    if (tab === 'equipment') state.inventorySlots.equipment = 252;
    const last = review();
    assert(pay(last, 'coupon'));
    assert(!pay(last, 'coupon'));
    const max = reload(engine);
    assert.equal(max.getInventoryCapacity(tab), 288);
    assert.equal(max.state.consumables[id], 0);
    assert.equal(max.state.player.currency, 0);
  }
}

function testBranchCounter() {
  const vendor = data.SHOP_VENDOR_CATALOGS.find(shop => shop.name === 'Ember Counter');
  const stock = data.SHOP_ITEMS.filter(item => item.source === 'Class Supplier');
  assert.equal(stock.length, 9);
  assert(vendor.entries.some(entry => entry.id === 'cinder_prism_cache' && entry.cost === 920));
  for (const item of stock) {
    const branch = data.ADVANCED_CLASSES[item.classId];
    const engine = game(branch.baseClass);
    const s = engine.state;
    s.player.level = 25;
    s.player.currency = 1145;
    visitShop(engine, vendor);
    assert(!engine.buyShopVendorEntry(item.id));
    assert.equal(s.player.currency, 1145);
    engine.getProgressState().completedTrials[branch.id] = true;
    assert(engine.chooseAdvancedClass(branch.id));
    const entries = engine.getShopVendorSnapshot().entries;
    const eligible = entries.filter(x => x.kind === 'equipment' && !x.disabled);
    const other = stock.find(t => t.classId !== branch.id);
    assert(!engine.buyShopVendorEntry(other.id));
    assert.equal(s.player.currency, 1145);
    s.player.currency--;
    assert(!engine.buyShopVendorEntry(item.id));
    assert.equal(s.player.currency, 1144);
    s.player.currency++;
    const existing = s.inventory.slice();
    while (s.inventory.length < engine.getInventoryCapacity('equipment')) {
      s.inventory.push({ ...s.equipment.weapon, uid: 'spare' + s.inventory.length });
    }
    assert(!engine.buyShopVendorEntry(item.id));
    assert.equal(s.player.currency, 1145);
    s.inventory = existing;
    assert.equal(eligible.length, 1);
    assert.equal(entries[0].itemId, item.id);
    assert.equal(entries[0].item.source, vendor.name);
    assert.equal(entries.filter(x => x.kind === 'equipment').length, 9);
    assert(engine.buyShopVendorEntry(item.id));
    assert.equal(s.player.currency, 0);
    const bought = s.inventory.at(-1);
    assert.equal(bought.id, item.id);
    assert.equal(bought.source, vendor.name);
    assert.deepEqual(bought.stats, entries[0].item.stats);
    const next = reload(engine);
    assert(next.equipItem(bought.uid));
    const last = reload(next);
    assert.equal(last.state.equipment.offhand.uid, bought.uid);
    assert.equal(last.state.player.currency, 0);
    assert.deepEqual(last.state.equipment.offhand.stats, bought.stats);
  }
}

function testSupplyHints() {
  const engine = game();
  const { state } = engine;
  const notes = [];
  let notice;
  engine.onToast = value => {
    notice = value;
    notes.push(value.message || value);
  };
  let offers = 0;
  for (const shop of data.SHOP_VENDOR_CATALOGS.filter(vendor => vendor.typeId === 'supply')) {
    engine.changeMap(shop.townId + 'SupplyShop');
    for (const entry of shop.entries) {
      const id = entry.consumableId;
      const item = data.CONSUMABLE_ITEMS.find(row => row.id === id);
      if (!(item?.hpFlat || item?.resourceFlat)) continue;
      offers++;
      state.consumables[id] = 2;
      notes.length = 0;
      const use = silent => {
        state.player.hp = state.player.mp = 1;
        return engine.useConsumable(id, { silent });
      };
      const coins = state.player.currency;
      assert(use(false));
      assert.equal(notes.length, 1);
      assert(!notes[0].includes('Supply Shop'));
      assert.equal(notice.kind, 'supply', 'a dose before the last also needs a readable result');
      assert.match(notice.bagNotice, /\d+ (HP|MP)/);
      assert(use(false));
      assert.equal(notes.length, 2);
      assert(notes[1].includes(item.name));
      assert.match(notes[1], /\d+ (HP|MP)/);
      assert(!use(false));
      assert.equal(notes.length, 3);
      assert.match(notes[2], /out of stock/);
      for (const text of notes.slice(1)) {
        assert(text.includes(shop.name), text);
        assert(text.includes(entry.cost + ' coins'), text);
      }
      state.consumables[id] = 1;
      assert(use(true));
      assert(!use(true));
      assert.equal(notes.length, 3);
      assert.equal(state.player.currency, coins);
      assert.equal(state.mapId, shop.townId + 'SupplyShop');
    }
  }
  assert.equal(offers, 18);
  engine.changeMap('starfallCrossing');
  // An empty shortcut can still leave a usable reserve in the Bag.
  // Count doses for that meter only, including food that restores both.
  const chosen = state.pet.mpPotionId;
  Object.assign(state.consumables, {
    standard_resource_tonic: 1, minor_resource_tonic: 15,
    minor_health_potion: 4, camp_ration: 0
  });
  state.player.mp = 0;
  assert(engine.useConsumable('standard_resource_tonic'));
  assert.match(notes.at(-1), /Last Standard MP Tonic: 90 MP.*15 MP items in Bag.*Rustcoil/);
  assert.equal(state.log[0], notes.at(-1));
  assert(!engine.useConsumable('standard_resource_tonic'));
  assert.match(notes.at(-1), /out of stock.*15 MP items in Bag.*Rustcoil/);
  assert.equal(state.pet.mpPotionId, chosen);
  assert.equal(state.consumables.minor_resource_tonic, 15);
  state.consumables.minor_resource_tonic = 0;
  assert(!engine.useConsumable('standard_resource_tonic'));
  assert(!notes.at(-1).includes('Bag'));
  state.consumables.camp_ration = 1;
  assert(!engine.useConsumable('standard_resource_tonic'));
  assert.match(notes.at(-1), /1 MP item in Bag/);
  assert(!engine.useConsumable('standard_health_potion'));
  assert.match(notes.at(-1), /5 HP items in Bag/);
  assert(!engine.useConsumable('hero_ration'));
  assert(!notes.at(-1).includes('Bag'), 'one meter alone cannot replace a ration');
  assert.equal(state.consumables.camp_ration, 1);
  state.consumables.greater_resource_tonic = 0;
  assert(!engine.useConsumable('greater_resource_tonic'));
  assert.match(notes.at(-1), /Cinder.*Frostfen/);
  assert(!notes.at(-1).includes('Crossing'));
  engine.changeMap('frostfenOutskirts');
  state.consumables.greater_resource_tonic = 1;
  state.player.mp = 1;
  assert(engine.useConsumable('greater_resource_tonic'));
  assert.match(notes.at(-1), /Frostfen Supply Shop.*24 coins/);
  assert(engine.useConsumable('pet_whistle'));
  assert(engine.setPetPotion('mp', 'greater_resource_tonic'));
  state.consumables.greater_resource_tonic = 1;
  state.player.mp = 1;
  notes.length = 0;
  assert(engine.useConsumable('greater_resource_tonic'));
  assert(!engine.usePetSupply('greater_resource_tonic'));
  assert.equal(notes.length, 1, 'an automatic check must not repeat a manual depletion');
  state.consumables.greater_resource_tonic = 1;
  state.player.mp = 1;
  assert(engine.usePetSupply('greater_resource_tonic'));
  assert.equal(notes.length, 2, 'a new stack can run out again');
  assert.match(notes[1], /Pet auto MP.*Frostfen Supply Shop.*24 coins/);
}

function testPetSupplies() {
  const engine = game();
  const s = engine.state;
  const p = s.player;
  p.level = 55;
  p.advancedClassId = 'guardian';
  engine.invalidateStatsCache();
  engine.changeMap('frostfenOutskirts');
  s.consumables.minor_health_potion = 0;
  s.consumables.minor_resource_tonic = 1;
  s.consumables.greater_resource_tonic = 100;
  s.consumables.expedition_ration = 3;
  assert(engine.useConsumable('pet_whistle'));
  const tick = () => {
    p.hp = 1;
    p.mp = 0;
    engine.petRuntime.hp = engine.petRuntime.mp = 0;
    engine.updatePetAssist(1 / 60);
  };
  let notes = [];
  engine.onToast = value => notes.push(value.message || value);
  for (let i = 0; i < 10; i++) tick();
  assert.equal(s.consumables.minor_resource_tonic, 0);
  assert.equal(s.consumables.greater_resource_tonic, 100);
  assert.equal(p.mp, 0);
  assert.equal(notes.length, 1, 'two empty stacks on the same check share the single live message');
  assert.match(notes[0], /HP ≤45%.*Crossing.*MP ≤35%.*Crossing/);
  const detail = s.log[0].split('\n');
  assert.equal(detail.length, 2, 'keep both full supply notices on separate lines in the log');
  assert.match(detail[0], /HP ≤45%.*Minor Health Potion.*Crossing/);
  assert.match(detail[1], /MP ≤35%.*Minor MP Tonic.*Crossing/);
  assert(engine.setPetPotion('mp', 'greater_resource_tonic'));
  tick();
  assert.equal(s.consumables.greater_resource_tonic, 99);
  assert.equal(p.mp, 180);
  assert(engine.setPetPotion('hp', 'expedition_ration'));
  assert(engine.setPetPotion('mp', 'expedition_ration'));
  for (let i = 0; i < 3; i++) {
    tick();
    assert.equal(s.consumables.expedition_ration, 2 - i);
    assert.equal(p.mp, 110);
    assert.equal(p.hp, 221);
  }
  tick();
  assert.equal(notes.length, 2);
  assert.match(notes[1], /HP ≤45%.*MP ≤35%.*Expedition Ration.*Frostfen/);
  assert.equal(s.consumables.greater_resource_tonic, 99);
  s.consumables.expedition_ration = 1;
  engine.togglePetSetting('autoHp');
  engine.togglePetSetting('autoMp');
  tick();
  assert.equal(s.consumables.expedition_ration, 1);
  engine.togglePetSetting('autoMp');
  tick();
  tick();
  assert.equal(notes.length, 3);
  assert.match(notes[2], /auto MP ≤35%.*Expedition Ration/);
  assert.equal(reload(engine).state.pet.mpPotionId, 'expedition_ration');
}

function testRestocking() {
  for (const [town, hp, mp, cost] of [
    ['starfallCrossing', 10, 20, 240], ['rustcoilOutpost', 18, 32, 750], ['frostfenCamp', 56, 150, 4944]
  ]) {
    const engine = game();
    const s = engine.state;
    const vendor = data.SHOP_VENDOR_CATALOGS.find(v => v.townId === town && v.typeId === 'supply');
    visitShop(engine, vendor);
    const [a, b, ration] = vendor.entries.map(x => x.consumableId);
    const order = { [a]: hp, [b]: mp };
    const review = () => engine.getRefillQuote(order);
    s.player.currency = cost - 1;
    const before = { ...s.consumables };
    assert.match(review().reason, /coins/);
    assert(!engine.buyRefill(review()));
    assert.equal(s.player.currency, cost - 1);
    s.player.currency++;
    const quote = review();
    assert.equal(quote.total, cost);
    assert(!quote.reason);
    for (const bad of [-1, 1.1, '2', Number.MAX_VALUE, NaN]) {
      assert(engine.getRefillQuote({ ...order, [ration]: bad }).reason);
    }
    assert(!engine.buyRefill({ ...quote, total: 1 }));
    assert(!engine.buyRefill({ ...quote, additions: { ...order, pet_whistle: 1 } }));
    const map = s.mapId;
    s.mapId = town;
    assert(!engine.buyRefill(quote));
    s.mapId = map;
    assert.deepEqual(s.consumables, before);
    assert(engine.buyRefill(quote));
    assert.equal(s.player.currency, 0);
    s.player.currency = cost;
    assert(!engine.buyRefill(quote));
    assert.equal(s.player.currency, cost);
    const saved = reload(engine);
    assert.equal(saved.state.player.currency, cost);
    assert.deepEqual(saved.state.consumables, { ...before, [a]: before[a] + hp, [b]: before[b] + mp });
    assert.equal(saved.state.pet.mpPotionId, 'minor_resource_tonic');
  }
  const engine = game();
  const s = engine.state;
  visitShop(engine, data.SHOP_VENDOR_CATALOGS.find(v => v.townId === 'rustcoilOutpost' && v.typeId === 'supply'));
  s.player.currency = 75;
  s.consumables.standard_health_potion = engine.getStackCap('usable', 'standard_health_potion') - 2;
  const order = { standard_health_potion: 3, standard_resource_tonic: 2 };
  const quote = engine.getRefillQuote(order);
  fillTab(engine, 'usable', 1);
  const before = { ...s.consumables };
  assert.match(engine.getRefillQuote(order).reason, /Free 1 slot/);
  assert(!engine.buyRefill(quote));
  assert.deepEqual(s.consumables, before);
  assert.equal(s.player.currency, 75);
  fillTab(engine, 'usable', 0);
  assert(!engine.buyRefill(quote));
  assert(engine.buyRefill(engine.getRefillQuote({ standard_health_potion: 2 })));
  assert.equal(s.player.currency, 45);
  assert.equal(s.consumables.standard_health_potion, engine.getStackCap('usable', 'standard_health_potion'));
}

function testShopCoupons() {
  let pairs = 0;
  for (const shop of data.SHOP_VENDOR_CATALOGS) {
    for (const entry of shop.entries.filter(x => /_coupon_.*_1h$/.test(x.consumableId))) {
      const id = entry.consumableId;
      const listing = data.MARKET_LISTINGS.find(x => x.reward.consumables?.[id]);
      assert.deepEqual(listing.reward, { consumables: { [id]: 1 } });
      assert(!listing.once);
      assert.equal(entry.quantity, 1);
      const engine = game();
      const player = engine.state.player;
      player.level = 100;
      visitShop(engine, shop);
      const count = () => engine.state.consumables[id] || 0;
      for (const [cost, buy] of [
        [entry.cost, () => engine.buyShopVendorEntry(id)],
        [listing.cost, () => engine.buyMarketListing(listing.id)]
      ]) {
        const before = count();
        player.currency = cost - 1;
        assert(!buy());
        assert.equal(player.currency, cost - 1);
        assert.equal(count(), before);
        player.currency = cost;
        assert(buy());
        assert.equal(player.currency, 0);
        assert.equal(count(), before + 1);
      }
      assert.equal(entry.cost, listing.cost);
      assert.equal(engine.getConsumableReplacementCost(id), listing.cost);
      const type = id.split('_')[0];
      assert(engine.useConsumable(id));
      assert.equal(count(), 1);
      const active = engine.getActiveRateCoupon(type);
      assert.equal(active.itemId, id);
      assert(active.remaining > 3590 && active.remaining <= 3600);
      const next = reload(engine);
      assert.equal(next.getActiveRateCoupon(type).expiresAt, active.expiresAt);
      assert(next.useConsumable(id));
      assert.equal(next.state.consumables[id] || 0, 0);
      assert.equal(next.getActiveRateCoupon(type).multiplier, active.multiplier);
      assert(next.getActiveRateCoupon(type).remaining <= 3600);
      pairs++;
    }
  }
  assert.equal(pairs, 6);
}

function testSaleRolls() {
  const engine = game();
  const s = engine.state;
  s.player.level = 30;
  s.player.activeShopVendorId = 'rustcoil_outpost_supply_shop_host';
  s.session.selectedPanel = 'shop';
  s.mapId = 'rustcoilOutpost';
  const base = engine.getShopItemPreview('iron_axe');
  const axe = (uid, power, traitId = '') => ({
    ...base, uid, baseCost: base.cost, stats: { ...base.stats, power }, traitId
  });
  s.equipment.weapon = { ...axe('worn', 60), upgrade: 10 };
  s.inventory = [axe('first', 41), axe('second', 49), axe('third', 41, 'field_sweeper')];
  const ui = reviewUi(engine);
  ui.elements = { stage: { ownerDocument: {} } };
  assert(ui.reviewGearSale('weak'));
  const labels = ui.review.rows.map(row => row.label);
  assert.equal(new Set(labels).size, 3, 'same-price axes must show their different rolls and traits');
  assert.match(labels[0], /Power \+41/);
  assert.match(labels[1], /Power \+49/);
  assert.match(labels[2], /Field Sweeper/);
  const cash = s.player.currency;
  assert.equal(ui.review.confirmation().label, 'Sell 3 · 579 coins');
  s.inventory[1].traitId = 'field_sweeper';
  ui.review.onConfirm();
  assert.equal(s.inventory.length, 3, 'a changed trait invalidates the quote');
  assert.equal(s.player.currency, cash);
  assert(ui.review.confirmation().disabled);
  ui.review.rows[0].onChange(true);
  assert.equal(ui.review.confirmation().label, 'Sell 1 · 193 coins');
  ui.review.onConfirm();
  assert.deepEqual(s.inventory.map(item => item.uid), ['second', 'third']);
  assert.equal(s.player.currency, cash + 193);
}

function testSavedSaleRules() {
  const engine = game();
  const axe = engine.getShopItemPreview('iron_axe');
  const gear = (uid, power, classId = 'fighter') => ({
    ...axe, uid, classId, stats: { ...axe.stats, power }, baseCost: axe.cost
  });
  engine.state.player.level = 30;
  engine.state.equipment.weapon = gear('worn', 60);
  const original = JSON.stringify(engine.serialize());
  for (const [overrides, sell, classId] of [
    [{ autoSell: 'false' }, false],
    [{ autoSell: 1 }, false],
    [{ autoSell: [] }, false],
    [{ autoSell: true, matchWeak: 'false' }, false],
    [{ autoSell: true, matchWeak: false, matchNonClass: 'false' }, false, 'mage'],
    [{ autoSell: true, matchWeak: false, rarities: { Uncommon: 'false' } }, false],
    [{ autoSell: false }, false],
    [{ autoSell: true }, true],
    [{ autoSell: true, matchWeak: false, matchNonClass: true }, true, 'mage'],
    [{ autoSell: true, matchWeak: false, rarities: { uncommon: true } }, true]
  ]) {
    const save = JSON.parse(original);
    Object.assign(save.state.inventorySellRules, overrides);
    assert(engine.restore(save));
    const { state } = engine;
    const { x, y, currency } = state.player;
    const item = gear('axe', 41, classId);
    state.lootDrops = [{ uid: 'loot', mapId: state.mapId, item, x, y, landY: y, w: 34, h: 34, seed: 1, createdAt: 1 }];
    assert(engine.lootItem('loot', { source: 'pet' }));
    assert.equal(state.inventory.some(row => row.uid === item.uid), !sell, JSON.stringify(overrides));
    assert.equal(state.player.currency - currency, sell ? engine.getItemSellValue(item) : 0);
  }
  assert(!engine.setInventorySellRule('autoSell', 'false'));
  assert(!engine.setInventorySellRarity('Rare', 'false'));
}

function testGearIdentity() {
  const engine = game();
  const { state } = engine;
  const weapon = state.equipment.weapon;
  const spare = { ...weapon, uid: 'spare', name: 'Spare', locked: false };
  const second = { ...spare, name: 'Keep', locked: true };
  state.materials.upgradeDust = 200;
  const contents = () => JSON.stringify([
    state.inventory, state.equipment, state.lootDrops, state.materials, state.player.currency,
    state.consumables, state.pendingPotentialChoice
  ]);

  for (const onHero of [false, true]) {
    const id = onHero ? weapon.uid : 'spare';
    state.inventory = onHero ? [{ ...spare, uid: id }] : [spare, second];
    const original = contents();
    for (const method of [
      'equipItem', 'dropInventoryEquipment', 'removeItem', 'upgradeItem', 'toggleItemLock',
      ...(onHero ? ['unequipItem', 'dropEquippedEquipment'] : [])
    ]) {
      assert.equal(engine[method](id), false, method + ' must refuse an ambiguous gear ID');
      assert.equal(contents(), original);
    }
    assert.equal(engine.getGearSaleQuote('rules'), null);
    assert.equal(contents(), original);
  }

  // Reloading a damaged save should not lock the player out or rewrite IDs.
  state.inventory = [spare, second, { ...spare, uid: 'independent' }];
  const copy = reload(engine);
  assert(!copy.dropInventoryEquipment('spare'));
  assert(copy.toggleItemLock('independent'));
  assert.deepEqual(copy.state.inventory.map(item => [item.uid, item.locked]), [
    ['spare', false], ['spare', true], ['independent', true]
  ]);

  // Spending and a pending choice must also be tied to exactly one item.
  Object.assign(state.consumables, { potential_cube: 2, preservation_cube: 2, line_catalyst: 2 });
  state.inventory = [spare];
  withRoll(0.001, () => assert(engine.rerollItemPotential(spare.uid)));
  assert.equal(spare.potential.lineCount, 1);
  state.inventory.push(second);
  for (const action of ['upgradeItemPotentialLine', 'rerollItemPotential', 'startPreservedPotentialRoll']) {
    engine.itemActionCooldowns = {};
    const before = contents();
    assert(!engine[action](spare.uid));
    assert.equal(contents(), before);
  }
  state.inventory = [spare];
  assert(engine.startPreservedPotentialRoll(spare.uid));
  state.inventory.unshift(second);
  const pending = contents();
  assert(!engine.resolvePreservedPotentialRoll(true));
  assert.equal(contents(), pending);
  state.inventory.shift();
  assert(engine.resolvePreservedPotentialRoll(false));

  // Copies of the same weapon with distinct instance IDs remain independent.
  state.inventory = [spare, { ...second, uid: 'keep' }];
  assert(engine.equipItem('spare'));
  assert.equal(state.equipment.weapon.uid, 'spare');
  assert(state.inventory.some(item => item.uid === 'keep' && item.locked));
  assert(engine.dropInventoryEquipment(weapon.uid));
  assert.deepEqual(state.inventory.map(item => item.uid), ['keep']);
}

function testSaleReview() {
  const engine = game();
  const s = engine.state;
  s.player.level = 30;
  s.player.activeShopVendorId = 'rustcoil_outpost_supply_shop_host';
  s.session.selectedPanel = 'shop';
  s.mapId = 'rustcoilOutpost';
  const gloves = engine.getBossGearTarget('brambleking').choices.find(t => t.slot === 'gloves');
  const spare = i => ({ uid: 'extra' + i, id: 'review_spare', name: 'Spare', slot: 'gloves', classId: 'any',
    level: 15, baseCost: 400, rarity: 'Common', stats: { power: 3 + i } });
  s.equipment.gloves = { ...spare(99), stats: { power: 50 }, upgrade: 10 };
  const special = { ...gloves, uid: 'gloves', upgrade: 2 };
  const weak = () => engine.getGearSaleQuote('weak');
  const sell = (q, ids = q.items.filter(i => !i.flags.length).map(i => i.uid)) => engine.confirmGearSale(q, ids);
  for (const count of [13, 12, 25, 1]) {
    s.inventory = [special, ...Array.from({ length: count - 1 }, (_, i) => spare(i))];
    const quote = weak();
    assert.equal(quote.items.length, count);
    assert.equal(quote.items[0].upgrade, 2);
    assert(quote.items[0].flags.includes('Above your level'));
    assert(quote.items[0].flags.includes('Last set copy'));
    assert.equal(s.inventory.length, count);
    const cash = s.player.currency;
    const result = sell(quote);
    assert.equal(result.count, count - 1);
    assert.equal(s.player.currency, cash + 100 * (count - 1));
    assert.deepEqual(s.inventory.map(i => i.uid), ['gloves']);
    assert.equal(sell(quote).count, 0);
  }
  const initial = s.player.currency;
  for (const change of [
    () => { s.inventory[1].locked = true; },
    () => { s.inventory[1].baseCost *= 2; },
    () => { s.inventory[1].stats.power = 88; },
    () => { s.inventory.push(spare(9)); },
    () => { s.inventory.push(spare(1)); },
    () => { s.session.selectedPanel = ''; }
  ]) {
    s.session.selectedPanel = 'shop';
    s.inventory = [special, spare(1)];
    const quote = weak();
    change();
    assert.equal(sell(quote).count, 0);
    assert.equal(s.player.currency, initial);
    assert(s.inventory.includes(special));
  }
  s.session.selectedPanel = 'shop';
  s.inventory = [special, spare(1)];
  const quote = weak();
  assert.equal(reload(engine).confirmGearSale(quote, ['extra1']).count, 0);
  assert.equal(sell(weak(), ['unknown', 'extra1']).count, 0);
  assert.equal(sell(weak(), ['extra1', 'extra1']).count, 0);
  assert.equal(sell(weak(), ['gloves']).count, 1);
  assert.equal(s.inventory[0].uid, 'extra1');
  s.player.level = 100;
  engine.setInventorySellRule('autoSell', true);
  const target = { ...spare(3), bossGearTarget: true, name: 'Rootstep Greaves' };
  const better = { ...spare(4), stats: { power: 51 } };
  const tie = { ...s.equipment.gloves, uid: 'tie' };
  for (const item of [target, better, tie, special, { ...spare(5), level: 101 }]) {
    assert.equal(engine.shouldAutoSellLootItem({}, item), false);
    s.inventory.push(item);
  }
  assert(engine.shouldAutoSellLootItem({}, spare(7)));
  const configured = () => engine.getGearSaleQuote('rules');
  const rulesQuote = configured();
  assert.equal(rulesQuote.items.length, 6);
  assert.equal(rulesQuote.items.filter(i => !i.flags.length).length, 1);
  engine.setInventorySellRule('matchWeak', false);
  assert.equal(sell(rulesQuote).count, 0);
  assert.equal(configured().items.length, 0);
  assert.equal(weak().items.length, 6);
  s.inventory.push({ ...special, uid: 'duplicate', upgrade: 0 });
  assert.equal(sell(weak()).count, 2);
  assert(s.inventory.some(i => i.uid === 'gloves'));
  s.inventory = [{ ...spare(2), classId: 'mage' }];
  assert.equal(engine.getGearSaleQuote('nonClass').items.length, 1);
}

function testUpgrades() {
  const ui = createUpgradeUiHelpers({ data });
  const aides = ['upgradeCatalyst', 'wardingScroll', 'refinementCore'];
  let engine = game();
  let gear = engine.state.equipment.weapon;
  engine.state.materials.upgradeDust = 500;
  for (const id of aides) engine.state.materials[id] = 5;
  for (let level = 0; level < data.MAX_GEAR_UPGRADE; level += 1) {
    const item = { ...gear, upgrade: level };
    const standard = ui.getUpgradePreview(item, []);
    assert.equal(standard.outcomes.reduce((sum, outcome) => sum + outcome.chance, 0), 100);
    assert(!standard.outcomes.some((outcome) => outcome.id === 'destroy'));
    assert.equal(standard.failLevel, level);
    assert.equal(standard.guaranteed, level < 5);
    const risky = ui.getUpgradePreview(item, [], { highRisk: true });
    assert.equal(risky.highRisk, level >= 11);
    if (risky.highRisk) {
      assert.equal(risky.outcomes[0].chance, standard.outcomes[0].chance + 15);
      assert.equal(risky.successLevels, Math.min(2, data.MAX_GEAR_UPGRADE - level));
      assert(risky.failLevel >= risky.floor);
    }
  }
  for (let rank = 0; rank < 5; rank += 1) {
    assert(engine.upgradeItem(gear.uid, { aideIds: aides.slice(0, 2), skipCooldown: true }));
    assert.equal(gear.upgrade, rank + 1);
  }
  assert.equal(engine.state.materials.upgradeCatalyst, 5);
  assert.equal(engine.state.materials.wardingScroll, 5);
  gear.upgrade = 16;
  for (let misses = 1; misses <= 5; misses += 1) {
    assert(engine.upgradeItem(gear.uid, { skipCooldown: true }));
    assert.equal(gear.upgradeFailures, misses);
    assert.equal(gear.upgrade, 16);
    assert(engine.findItem(gear.uid));
  }
  engine = reload(engine);
  gear = engine.state.equipment.weapon;
  const plan = ui.getUpgradePreview(gear, []);
  assert.equal(plan.outcomes[0].chance, 100);
  assert.equal(plan.failures, 5);
  assert(engine.upgradeItem(gear.uid, { skipCooldown: true }));
  assert.equal(gear.upgrade, 17);
  assert.equal(ui.getUpgradePreview(gear, []).failures, 0);
  gear.upgrade = 15;
  const dust = engine.state.materials.upgradeDust;
  assert(engine.upgradeItem(gear.uid, { highRisk: true, aideIds: ['wardingScroll'], skipCooldown: true }));
  assert.equal(gear.upgrade, 15, 'protected failure cannot break the checkpoint');
  assert.equal(engine.state.materials.upgradeDust, dust - 3);
  assert.equal(engine.state.materials.wardingScroll, 4);
  withRoll(0, () => assert(engine.upgradeItem(gear.uid, { highRisk: true, aideIds: ['refinementCore'], skipCooldown: true })));
  assert.equal(gear.upgrade, 18);
  assert(engine.upgradeItem(gear.uid, { highRisk: true, skipCooldown: true }));
  assert.equal(engine.findItem(gear.uid), null);
}

function testBossTargets() {
  for (const [index, source] of data.BOSS_EQUIPMENT_SOURCES.entries()) {
    const id = source.bossId;
    let engine = game(['fighter', 'archer', 'mage'][index % 3]);
    const clear = () => engine.generateMonsterLootDrops({ id }, engine.state.player).items;
    const target = () => engine.getBossGearTarget(id);
    const limit = source.rarity === 'Epic' ? 12 : 20;
    const piece = target().choices.at(-1);
    assert.equal(target().limit, limit);
    assert(!engine.setBossGearTarget(id, 'missing'));
    assert(engine.setBossGearTarget(id, piece.id));
    assert.equal(engine.state.targetFarm.enemyId, id);
    clear();
    assert.equal(target().clears, 0, 'underlevel clears do not advance the target');
    engine.state.player.level = source.level;
    assert(target().choices.every((item) => engine.canUseItem(item)));
    const first = withRoll(0, clear);
    assert(first.some((item) => item.setId === source.setId && item.id !== piece.id));
    assert.equal(target().clears, 1, 'unrelated set drops preserve target progress');
    for (let n = 1; n < limit - 1; n += 1) assert(!clear().some((item) => item.id === piece.id));
    assert.equal(target().clears, limit - 1);
    engine = reload(engine);
    assert(target().guaranteed && target().piece.id === piece.id);
    assert.equal(engine.getBossDropPreview({ bossId: id }).dropChance, 1);
    const item = clear().find((candidate) => candidate.id === piece.id);
    assert(item && engine.canUseItem(item));
    assert(!engine.shouldAutoSellLootItem({}, item));
    assert.equal(target().clears, 0);
    engine.state.inventory.push(item);
    assert(!target().choices.some((choice) => choice.id === piece.id));
    assert(!engine.setBossGearTarget(id, piece.id));
  }
  const legacy = game();
  legacy.state.player.level = 120;
  delete legacy.state.bossGearTargets;
  legacy.state.bossSetMissesByBossId.brambleking = 30;
  const oldSave = reload(legacy);
  assert(oldSave.getBossGearTarget('brambleking').guaranteed, 'legacy pity carries into the first guarantee');
}

function testBossGearDelivery() {
  let engine = game();
  engine.state.player.level = 120;
  engine.setInventorySellRule('autoSell', true);
  engine.setInventorySellRule('matchNonClass', true);
  const held = [];
  const location = { x: 200, y: 240, w: 50, h: 50 };
  const beat = id => engine.generateMonsterLootDrops({ id }, engine.state.player).items;
  const target = id => engine.getBossGearTarget(id);
  const reserve = (source, lucky) => {
    const id = source.bossId;
    const piece = lucky ? target(id).choices[0] : target(id).choices.at(-1);
    assert(engine.setBossGearTarget(id, piece.id));
    if (!lucky) engine.state.bossGearTargets[id].clears = target(id).limit - 1;
    const item = withRoll(lucky ? 0 : 0.99, () => beat(id)).find(i => i.id === piece.id);
    assert(item?.bossGearTarget);
    assert.equal(target(id).clears, 0);
    assert(!target(id).choices.some(i => i.id === piece.id), 'a generated target is reserved before pickup');
    assert(!engine.setBossGearTarget(id, piece.id));
    const drop = engine.dropLootItem(item, location);
    Object.assign(drop, { airborne: false, settledAt: Date.now() });
    assert(!engine.getWaitingBossGear().some(i => i.uid === item.uid), 'prefer pickup on this map');
    held.push(JSON.parse(JSON.stringify(item)));
    return drop;
  };
  const first = reserve(data.BOSS_EQUIPMENT_SOURCES[0], true);
  assert(engine.lootItem(first.uid, { source: 'pet' }));
  assert.deepEqual(engine.findItem(first.item.uid), held.shift());
  assert(!engine.claimBossGear(first.item.uid));
  const a = reserve(data.BOSS_EQUIPMENT_SOURCES[0], false);
  const b = reserve(data.BOSS_EQUIPMENT_SOURCES[1], false);
  const c = reserve(data.BOSS_EQUIPMENT_SOURCES.at(-1), false);
  const capacity = engine.getInventoryCapacity('equipment');
  while (engine.state.inventory.length < capacity) {
    engine.state.inventory.push({ ...data.SHOP_ITEMS[0], uid: 'filler' + engine.state.inventory.length });
  }
  assert.equal(engine.lootItem(a.uid), false);
  assert.equal(engine.lootItem(b.uid, { source: 'pet' }), false);
  assert.equal(engine.claimBossGear(c.item.uid), false);
  const nextChoice = target('brambleking').choices.at(-1);
  assert(engine.setBossGearTarget('brambleking', nextChoice.id));
  withRoll(0.99, () => beat('brambleking'));
  assert.equal(target('brambleking').clears, 1);
  const oldMap = engine.state.mapId;
  engine.changeMap('greenrootMeadow');
  engine = reload(engine);
  assert.equal(engine.getWaitingBossGear().length, 3);
  assert(!engine.claimBossGear(b.item.uid));
  engine.changeMap(oldMap);
  for (let i = 0; i < 60; i++) engine.dropLootItem({ uid: 'filler_coin_' + i, kind: 'currency', amount: 1 }, location);
  assert.equal(engine.state.lootDrops.length, 50);
  assert(!engine.state.lootDrops.some(drop => drop.item.bossGearTarget));
  engine = reload(engine);
  assert.deepEqual(engine.getWaitingBossGear(), held);
  assert.equal(target('brambleking').clears, 1);
  const invalid = engine.serialize();
  invalid.state.pendingBossGear.push(invalid.state.pendingBossGear[0]);
  assert.equal(engine.restore(invalid), false);
  for (const item of held) {
    engine.state.inventory.splice(1, 1);
    assert(engine.claimBossGear(item.uid));
    assert(!engine.claimBossGear(item.uid));
    assert.deepEqual(engine.findItem(item.uid), item);
  }
  assert.equal(engine.getWaitingBossGear().length, 0);
  const sold = held[0];
  engine.state.player.activeShopVendorId = 'rustcoil_outpost_supply_shop_host';
  engine.state.session.selectedPanel = 'shop';
  const quote = engine.getGearSaleQuote('single', sold.uid);
  assert(quote.items[0].flags.includes('Boss target'));
  assert.equal(engine.confirmGearSale(quote, [sold.uid]).count, 1);
  engine = reload(engine);
  assert(!engine.findItem(sold.uid) && !engine.claimBossGear(sold.uid));
  assert(target('brambleking').choices.some(choice => choice.id === sold.id));
  engine.state.inventory.pop();
  const later = reserve(data.BOSS_EQUIPMENT_SOURCES[0], false);
  assert.equal(later.item.id, sold.id);
  assert.notEqual(later.item.uid, sold.uid);
  engine.changeMap('greenrootMeadow');
  assert(engine.claimBossGear(later.item.uid));
  engine.changeMap(oldMap);
  assert(!engine.lootItem(later.uid));
  assert(!engine.state.lootDrops.some(d => d.uid === later.uid));
  assert.equal(engine.state.inventory.filter(item => item.uid === later.item.uid).length, 1);
}

function fillTab(engine, tab, free = 0) {
  const filler = tab === 'usable' ? 'minor_health_potion' : 'starGlassChip';
  const counts = engine.getStackableSource(tab);
  counts[filler] = 0;
  const slots = engine.getInventoryCapacity(tab) - engine.getInventoryUsedSlots(tab) - free;
  assert(slots >= 0);
  counts[filler] = slots * engine.getStackCap(tab, filler);
  assert.equal(engine.getInventoryUsedSlots(tab), engine.getInventoryCapacity(tab) - free);
}

function checkPurchase(item, tokens, room) {
  const tab = item.reward.materials ? 'etc' : 'usable';
  const entries = Object.entries(item.reward.materials || item.reward.consumables);
  const engine = game();
  engine.state.player.currency = 10000;
  engine.getCashShopState().starTokens = 180;
  const counts = engine.getStackableSource(tab);
  if (room !== 'open') {
    entries.forEach(([id, amount], index) => {
      const free = room === 'exact' ? amount : index === 0 ? room : 0;
      counts[id] = engine.getStackCap(tab, id) - free;
    });
    fillTab(engine, tab);
  }
  const current = reload(engine);
  const quote = tokens ? current.getCashShopSnapshot().items : current.getMarketSnapshot().listings;
  const lock = quote.find(entry => entry.id === item.id).lockedReason;
  const accepted = tokens ? current.buyCashShopItem(item.id) : current.buyMarketListing(item.id);
  const saved = reload(current);
  const fits = room === 'open' || room === 'exact';
  const label = item.id + ' room=' + room;
  assert.equal(accepted, fits, label);
  if (!fits) assert.match(lock, tab === 'etc' ? /Etc.*slot/ : /Usable.*slot/, label);
  else assert(!lock, label);
  assert.equal(saved.state.player.currency, 10000 - (!tokens && fits ? item.cost : 0), label);
  assert.equal(saved.getCashShopState().starTokens, 180 - (tokens && fits ? item.price : 0), label);
  if (tokens) assert.equal(saved.getCashShopPurchaseCount(item.id), Number(fits), label);
  else assert.equal(saved.getMarketState().purchasedListingIds.includes(item.id), !!item.once && fits, label);
  for (const [id, quantity] of entries) {
    assert.equal(saved.getStackableSource(tab)[id], counts[id] + (fits ? quantity : 0), label);
  }
  if (fits && item.once) assert.equal(saved.buyMarketListing(item.id), false);
}

function testRegionalBundles() {
  let offers = 0;
  for (const shop of data.SHOP_VENDOR_CATALOGS) {
    for (const entry of shop.entries.filter(item => item.kind === 'bundle')) {
      offers++;
      const engine = game();
      const s = engine.state;
      s.player.currency = entry.cost;
      s.player.activeShopVendorId = shop.id;
      s.session.selectedPanel = 'shop';
      s.mapId = shop.townId;
      const demand = [['usable', entry.reward.consumables], ['etc', entry.reward.materials]];
      const buy = () => engine.buyShopVendorEntry(entry.id);
      const quote = () => engine.createShopEntrySnapshot(entry, shop);
      for (const [tab, items] of demand) {
        if (!items) continue;
        const counts = engine.getStackableSource(tab);
        for (const id of Object.keys(items)) counts[id] = 0;
        // The training bundle itself contains health potions. Use a different filler.
        const filler = tab === 'usable' ? 'town_return_scroll' : 'starGlassChip';
        counts[filler] = 0;
        const room = engine.getInventoryCapacity(tab) - engine.getInventoryUsedSlots(tab);
        const cap = engine.getStackCap(tab, filler);
        counts[filler] = (room - Object.keys(items).length) * cap;
        assert(!quote().disabled);
        counts[filler]++;
        assert.match(quote().disabledReason, /Free 1 slot/);
        const before = structuredClone([s.consumables, s.materials]);
        assert(!buy());
        assert.equal(s.player.currency, entry.cost);
        assert.deepEqual([s.consumables, s.materials], before);
        engine.getStackableSource(tab)[filler]--;
      }
      assert(buy());
      assert(!buy());
      const restored = reload(engine);
      assert.equal(restored.state.player.currency, 0);
      for (const [tab, items] of demand) {
        for (const [id, count] of Object.entries(items || {})) {
          assert.equal(restored.getStackableSource(tab)[id], count);
        }
      }
    }
  }
  assert.equal(offers, 6);
}

function testPaidBundles() {
  for (const item of data.MARKET_LISTINGS) {
    for (const room of ['open', 0, 'exact']) checkPurchase(item, false, room);
    const first = Object.values(item.reward.materials || item.reward.consumables)[0];
    if (first > 1) checkPurchase(item, false, 1);
    if (item.id === 'field_supply_crate') checkPurchase(item, false, 2);
  }
  for (const item of data.CASH_SHOP_ITEMS.filter(entry => entry.reward)) {
    for (const room of ['open', 0, 'exact']) checkPurchase(item, true, room);
  }
  const engine = game();
  engine.state.player.currency = 10000;
  engine.getCashShopState().starTokens = 180;
  const tonic = () => engine.getCashShopSnapshot().items.find(item => item.id === 'guard_tonic_pack');
  assert(!tonic().lockedReason);
  fillTab(engine, 'usable');
  assert(tonic().lockedReason);
  assert(!engine.buyCashShopItem('guard_tonic_pack'));
  assert(!engine.buyMarketListing('radiant_drop_coupon_offer'));
  assert.equal(engine.getCashShopState().starTokens, 180);
  assert.equal(engine.state.player.currency, 10000);
  engine.state.consumables.minor_health_potion = 0;
  assert(!tonic().lockedReason);
  assert(engine.buyCashShopItem('guard_tonic_pack'));
  assert(engine.buyMarketListing('radiant_drop_coupon_offer'));
  assert.equal(engine.getCashShopState().starTokens, 135);
  assert.equal(engine.state.player.currency, 6800);
  assert.equal(engine.state.consumables.drop_coupon_2_0_1h, 1);
}

function testCumulativePrizes() {
  const prizes = amounts => amounts.map((upgradeDust, index) => ({
    id: 'prize_' + index, ballId: 'plinko_ball_meteor', reward: { materials: { upgradeDust } }
  }));
  const total = list => list.reduce((sum, entry) => sum + entry.reward.materials.upgradeDust, 0);
  for (const [room, expected] of [[0, 0], [77, 1], [78, 1], [150, 2], [305, 3], [306, 4]]) {
    const engine = game();
    const start = engine.state.materials.upgradeDust = 500 - room;
    fillTab(engine, 'etc');
    engine.getPlinkoState().prizeTray = prizes([72, 78, 78, 78]);
    const preview = engine.getPlinkoSnapshot().prizeTray;
    assert.equal(preview.filter(entry => entry.claimable).length, expected);
    const result = engine.claimPlinkoPrizeTray();
    assert.deepEqual(result, { claimed: expected, remaining: 4 - expected });
    const next = reload(engine);
    assert.equal(next.state.materials.upgradeDust - start + total(next.getPlinkoState().prizeTray), 306);
    assert.equal(next.claimPlinkoPrizeTray().claimed, 0);
  }

  const engine = game();
  engine.state.materials.upgradeDust = 3422;
  fillTab(engine, 'etc');
  engine.getPlinkoState().prizeTray = prizes([72, 72, 72, 72, 72, 78, 78, 78, 78]);
  assert.deepEqual(engine.claimPlinkoPrizeTray(), { claimed: 1, remaining: 8 });
  const saved = reload(engine);
  assert.equal(total(saved.getPlinkoState().prizeTray), 600);
  saved.state.materials.starGlassChip = 0;
  assert.equal(saved.getPlinkoSnapshot().prizeTray.filter(entry => entry.claimable).length, 8);
  assert.equal(saved.claimPlinkoPrizeTray().claimed, 8);
  assert.equal(saved.state.materials.upgradeDust, 3422 + 672);
  assert.equal(saved.claimPlinkoPrizeTray().claimed, 0);
}

function testRewardDetails() {
  const engine = game('mage');
  const s = engine.state;
  s.player.level = 60;
  engine.setQuestTab('accomplishments');
  engine.recordProgressEvent('defeat', { enemyId: 'slimelet', count: 20 });
  const ui = Object.assign(reviewUi(engine), {
    isModalOpen: true, activePanel: 'quests', selectedCharacterSlotId: 'slot_1',
    checkCharacterRoster: () => true, renderPanel() {}
  });
  assert(ui.reviewAccomplishments());
  const lines = ui.review.rows.map(row => row.label).join('\n');
  assert.match(lines, /Rare Sentinel Greaves \+3.*Fighter.*34/);
  assert.match(lines, /Uncommon Plain Ring \+1/);
  assert.match(lines, /Vanguard.*HP \+60.*MP \+25.*Power \+2.*Defense \+2/);
  assert(!lines.includes('+1 more'));
  ui.review.onConfirm();
  const boots = s.inventory.find(item => item.id === 'sentinel_greaves');
  assert.deepEqual([boots.rarity, boots.upgrade, boots.classId, boots.level], ['Rare', 3, 'fighter', 34]);
  assert.equal(s.permanentStats.defense, 2);
  assert(!s.inventory.some(item => item.id === 'plain_ring'), 'the timed bundle stays unselected');
}

function testWaitingWeeklyBonus() {
  const { getSeasonCycleWindow } = require('../../js/games/project-starfall/engine/season.js');
  const clock = Date.now;
  let now = clock();
  try {
    Date.now = () => now;
    const engine = game();
    const s = engine.state;
    s.player.level = 25;
    s.player.advancedClassId = 'guardian';
    for (const goal of data.WORLD_ROUTES.find(route => route.id === 'forest').fieldGoals) {
      s.routeProgress.forest.killsByMap[goal.mapId] = goal.count;
    }
    for (let week = 0; week < 2; week++) {
      assert(engine.selectSeasonDirective('greenroot_echo_breach'));
      assert(engine.recordSeasonEvent('defeatBoss', { bossId: 'brambleking', count: 7 }));
      assert(engine.getSeasonSnapshot().complete);
      now = getSeasonCycleWindow(engine.getActiveSeasonData(), { nowMs: now }).endsAt;
      engine.getSeasonSnapshot();
    }
    const ui = reviewUi(engine);
    assert(ui.reviewEarnedMaterials());
    assert.equal(ui.review.rows.length, 2);
    assert.equal((JSON.stringify(ui.review).match(/Founder Spark/g) || []).length, 1);
    assert(!s.cosmetics.unlockedIds.includes('founder_spark'));
    ui.review.rows[1].select();
    assert(s.cosmetics.unlockedIds.includes('founder_spark'));
    assert(ui.reviewEarnedMaterials());
    assert.equal(ui.review.rows.length, 1);
    assert(!JSON.stringify(ui.review).includes('Founder Spark'));
    ui.review.onConfirm();
    assert.equal(s.season.waitingWeeks.length, 0);
    assert.equal(s.cosmetics.unlockedIds.filter(id => id === 'founder_spark').length, 1);
  } finally {
    Date.now = clock;
  }
}

function testAccomplishmentReview() {
  const engine = game();
  engine.recordProgressEvent('loot', { count: 5 });
  engine.recordProgressEvent('equip', {});
  engine.recordProgressEvent('rankSkill', {});
  engine.recordProgressEvent('useConsumable', { consumableId: 'pet_whistle' });
  engine.recordProgressEvent('defeat', { enemyId: 'slimelet', count: 20 });
  engine.state.materials.upgradeDust = 498;
  fillTab(engine, 'etc');
  engine.setQuestTab('accomplishments');
  let dialog;
  const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), {
    engine, isModalOpen: true, activePanel: 'quests', openWindows: ['quests'],
    selectedCharacterSlotId: 'slot_1', checkCharacterRoster: () => true,
    renderPanel() {}, showToast() {},
    openReviewDialog(config) { dialog = config; return true; }
  });
  const claimed = () => engine.getAccomplishmentState().claimedIds.slice();
  ui.readEngineSnapshot();
  assert.equal(ui.snapshot.accomplishments.claimableCount, 5);
  assert(ui.renderQuestsPanel().includes('data-starfall-journal="review"'));
  ui.handleJournalAction('review');
  assert.equal(dialog.rows.length, 5);
  assert(dialog.rows.slice(0, 4).every(row => row.checked));
  assert(!dialog.rows[4].checked && dialog.rows[4].label.includes('30s'));
  assert.match(dialog.total(), /Etc/);
  assert.equal(dialog.confirmation().label, 'Claim 2 of 4');
  dialog.rows[0].onChange(false);
  assert.equal(dialog.confirmation().label, 'Claim 2 of 3');
  dialog.rows.forEach(row => row.onChange(false));
  assert(dialog.confirmation().disabled);
  dialog.onCancel?.();
  assert.deepEqual(claimed(), []);

  ui.executeCanvasRegion({ type: 'review-accomplishments' });
  const first = dialog;
  first.onConfirm();
  assert.deepEqual(claimed(), ['first_cache', 'pet_assist']);
  assert.equal(engine.state.materials.upgradeDust, 500);
  assert.equal(dialog.rows.length, 4);
  assert.equal(dialog.rows.filter(row => row.label.includes('Claimed')).length, 2);
  assert.equal(dialog.rows.filter(row => row.label.includes('Etc')).length, 2);
  first.onConfirm();
  assert.deepEqual(claimed(), ['first_cache', 'pet_assist']);
  assert(!engine.state.player.buffs.guardTonic);
  engine.state.materials.upgradeDust = 490;
  ui.handleJournalAction('review');
  const stale = dialog;
  ui.selectedCharacterSlotId = 'slot_2';
  stale.onConfirm();
  assert.equal(claimed().length, 2);
  ui.selectedCharacterSlotId = 'slot_1';
  ui.handleJournalAction('review');
  engine.state.materials.upgradeDust = 500;
  dialog.onConfirm();
  assert.equal(claimed().length, 2);
  assert(dialog.rows.every(row => row.label.includes('Etc')));
  engine.state.materials.upgradeDust = 490;
  ui.handleJournalAction('review');
  dialog.rows.find(row => row.label.includes('30s')).onChange(true);
  dialog.onConfirm();
  assert.equal(engine.state.player.buffDurations.guardTonic, 30);
  assert.equal(engine.state.materials.upgradeDust, 494);
  assert.equal(claimed().length, 5);
  const restored = reload(engine);
  assert.deepEqual(restored.getAccomplishmentState().claimedIds, claimed());
  assert.equal(restored.getAccomplishmentSnapshot().claimableCount, 0);
  assert(!ui.renderQuestsPanel().includes('data-starfall-journal="review"'));
}

function testClaimSpace() {
  for (const classId of Object.keys(data.BASE_CLASSES)) {
    const engine = game(classId);
    const id = 'greenrootMeadow';
    assert(engine.startMapKillQuest(id));
    const hunt = engine.getMapKillQuestState()[id];
    hunt.progress = engine.getMapKillQuestGoal(id);
    hunt.completedAt = Date.now();
    const before = { ...hunt };
    fillTab(engine, 'usable');
    assert.equal(engine.claimMapKillQuestReward(id), false, classId);
    assert.deepEqual(engine.getMapKillQuestState()[id], before);
    const next = reload(engine);
    assert(next.getMapKillQuestSnapshot(id).claimable);
    next.state.consumables.minor_health_potion -= next.getStackCap('usable', 'minor_health_potion');
    assert(next.claimMapKillQuestReward(id));
    assert.equal(next.state.consumables.base_skill_manual, 1);
    assert(!next.claimMapKillQuestReward(id));
    assert.equal(next.getMapKillQuestState()[id].completions, 1);
  }

  const engine = game();
  const quest = data.QUESTS.find(q => q.id === 'first_steps');
  const points = engine.getStatUpgradeQuestBudget();
  assert(engine.completeQuest(quest));
  assert.equal(engine.getStatUpgradeQuestBudget(), points + 1);
  engine.recordProgressEvent('loot', { count: 5 });
  engine.state.materials.upgradeDust = 500;
  fillTab(engine, 'etc');
  const messages = [];
  engine.toast = text => messages.push(text);
  for (const attempt of [() => engine.claimQuestReward(quest.id), () => engine.claimAccomplishment('first_cache')]) {
    assert(!attempt());
    assert.match(messages.at(-1), /Etc.*1 slot/);
  }
  assert.equal(engine.getStatUpgradeQuestBudget(), points + 1);
  assert(!engine.getProgressState().claimedQuestIds.includes(quest.id));
  assert(!engine.getAccomplishmentState().claimedIds.includes('first_cache'));
  engine.state.materials.upgradeDust -= 4;
  assert(engine.claimQuestReward(quest.id));
  assert(engine.claimAccomplishment('first_cache'));
  assert.equal(engine.getStatUpgradeQuestBudget(), points + 1);
  assert.equal(engine.state.materials.upgradeDust, 500);
  assert(!engine.claimQuestReward(quest.id));
  assert(!engine.claimAccomplishment('first_cache'));
}

function testCardStackOverflow() {
  const initial = game();
  const id = 'mimic_cache';
  const types = [id, ...data.CARD_DEFINITIONS.map(card => card.id).filter(key => key !== id)];
  for (const key of types.slice(0, 18)) {
    const stack = initial.addCardToInventory(key, { quantity: 4, silent: true });
    assert(initial.combineCardStack(stack.uid, 1));
  }
  assert.equal(initial.getInventoryUsedSlots('cards'), 36);
  const next = types[18];
  const drop = initial.dropLootItem({ kind: 'card', uid: 'field_card', id: next, cardId: next }, initial.state.player);
  drop.airborne = false;
  drop.settledAt = Date.now() / 1000 - 1;
  assert(initial.lootItem(drop.uid, { silent: true }));
  const engine = reload(initial);
  const { state } = engine;
  assert.equal(engine.getInventoryUsedSlots('cards'), 37);
  assert.equal(engine.getInventoryCapacity('cards'), 36);

  // The milestone grants one more copy of an existing card at rank one.
  Object.assign(state.dailyLogin, {
    totalClaimedDays: 29, streak: 29, cycleIndex: 0,
    claimedMilestoneIds: ['login_7_day_route', 'login_14_day_starlit']
  });
  const day = { nowMs: Date.UTC(2026, 10, 30, 18) };
  const owned = engine.findCardStack(id, 1);
  assert.equal(owned.quantity, 1);
  assert(engine.getDailyLoginSnapshot(day).claimable);
  assert(engine.claimDailyLoginReward(day));
  assert(!engine.claimDailyLoginReward(day));
  assert.equal(engine.findCardStack(id, 1).quantity, 2);

  const same = { cards: [{ cardId: id, rank: 1, quantity: 2 }] };
  const higher = { cards: [{ cardId: id, rank: 3 }] };
  const other = { materials: { upgradeDust: 2 } };
  for (const reward of [same, other]) {
    assert(engine.canAcceptProgressReward(reward));
    assert(!engine.getPlinkoInventoryBlockReasonForReward(reward));
  }
  assert(!engine.canAcceptProgressReward({ cards: { [types[19]]: 1 } }));
  assert.equal(engine.getProgressRewardInventoryBlockReason(higher), 'Card inventory is full. Free 2 slots.');
  assert(engine.getPlinkoInventoryBlockReasonForReward(higher));
  const dust = state.materials.upgradeDust;
  engine.getPlinkoState().prizeTray = [higher, same, other].map((reward, i) => ({
    id: 'card_' + i, ballId: 'plinko_ball_meteor', reward
  }));
  assert.deepEqual(engine.getPlinkoSnapshot().prizeTray.map(entry => entry.claimable), [false, true, true]);
  assert.deepEqual(engine.claimPlinkoPrizeTray(), { claimed: 2, remaining: 1 });
  assert.equal(state.materials.upgradeDust, dust + 2);
  assert.equal(engine.getInventoryUsedSlots('cards'), 37);
  const saved = reload(engine);
  assert.equal(saved.findCardStack(id, 1).quantity, 4);
  assert.equal(saved.getPlinkoState().prizeTray[0].id, 'card_0');
  assert(!saved.findCardStack(id, 3));
  saved.state.consumables.card_slot_coupon = 1;
  assert(saved.confirmInventoryExpansion(saved.getInventoryExpansionReview('cards'), 'coupon'));
  assert.deepEqual(saved.claimPlinkoPrizeTray(), { claimed: 1, remaining: 0 });
  assert.equal(saved.getInventoryUsedSlots('cards'), 38);
  assert.equal(saved.findCardStack(id, 3).quantity, 1);
}

function testOverCapacityAndMixedTray() {
  const engine = game();
  engine.state.inventorySections.equipment = 2;
  const weapon = { items: [{ itemId: 'training_sword' }] };
  engine.awardRewardItems({ items: [{ itemId: 'training_sword', quantity: 71 }] });
  const tray = engine.getPlinkoState();
  tray.prizeTray = [weapon, weapon, { materials: { upgradeDust: 1 } }].map((reward, i) => ({
    id: 'mixed_' + i, ballId: 'plinko_ball_meteor', reward
  }));
  assert.deepEqual(engine.getPlinkoSnapshot().prizeTray.map(entry => entry.claimable), [true, false, true]);
  assert.deepEqual(engine.claimPlinkoPrizeTray(), { claimed: 2, remaining: 1 });
  assert.equal(engine.state.inventory.length, 72);
  assert.equal(engine.getPlinkoState().prizeTray[0].id, 'mixed_1');
  // Older saves could receive two weapons into the last open position.
  engine.awardRewardItems(weapon);
  const next = reload(engine);
  assert.equal(next.state.inventory.length, 73);
  assert.equal(next.getInventoryCapacity('equipment'), 72);
  assert(!next.canAcceptProgressReward(weapon));
  assert(next.canAcceptProgressReward({ materials: { upgradeDust: 1 } }));
  next.state.player.currency = 10000;
  assert(next.buyMarketListing('usable_slot_coupon_offer'));
  assert.equal(next.state.inventory.length, 73);
  assert.equal(next.state.consumables.usable_slot_coupon, 1);

  const many = game();
  many.state.inventorySections.etc = 8;
  fillTab(many, 'etc', 232);
  const totals = { upgradeDust: 33930, upgradeCatalyst: 13309, refinementCore: 7217, starGlassChip: 4624 };
  const before = { ...many.state.materials };
  many.getPlinkoState().prizeTray = Array.from({ length: 30 }, (_, i) => ({
    id: 'many_' + i,
    ballId: 'plinko_ball_polished',
    reward: { materials: Object.fromEntries(Object.entries(totals).map(([id, total]) => [
      id, Math.floor(total / 30) + Number(i < total % 30)
    ])) }
  }));
  const result = many.claimPlinkoPrizeTray();
  assert(result.claimed && result.remaining && result.claimed + result.remaining === 30);
  const saved = reload(many);
  for (const [id, total] of Object.entries(totals)) {
    const stored = saved.getPlinkoState().prizeTray.reduce((n, p) => n + p.reward.materials[id], 0);
    assert.equal(saved.state.materials[id] - before[id] + stored, total, id);
  }
}

function runFullBagSequence(sections, indices) {
  const hero = game();
  const { player, materials, inventorySections } = hero.state;
  player.level = 76;
  player.advancedClassId = 'guardian';
  inventorySections.etc = sections;
  const counts = { upgradeDust: 3500, upgradeCatalyst: 1000, gelDrop: sections === 3 ? 999 : 10, refinementCore: sections === 3 ? 50 : 10 };
  Object.assign(materials, counts);
  fillTab(hero, 'etc');
  const cash = player.currency;
  const xp = player.xp;
  indices.forEach((index, turn) => {
    const dungeon = data.DUNGEONS[index];
    hero.state.dungeons.bossRespawnAt = {};
    assert(hero.startDungeon(dungeon.id));
    const run = hero.state.dungeons.currentRun;
    if (turn === 9) run.objectives.spatial_control.complete = true;
    assert(hero.completeDungeon(dungeon));
    assert(hero.state.dungeons.currentRun.objectives.party_survival.claimed);
  });
  const actual = Object.fromEntries(Object.keys(counts).map(id => [id, hero.state.materials[id] - counts[id]]));
  const due = {};
  for (const reward of hero.state.rewardInbox?.entries || []) {
    for (const [key, amount] of Object.entries(reward.materials)) due[key] = (due[key] || 0) + amount;
  }
  return { hero, counts, actual, due, xp: player.xp - xp, cash: player.currency - cash };
}

function testEarnedMaterials() {
  const runs = [0, 3, 1, 0, 3, 1, 0, 3, 1, 0, 3];
  const { hero, counts, actual, due, xp, cash } = runFullBagSequence(2, runs);
  assert.deepEqual(actual, { upgradeDust: 0, upgradeCatalyst: 0, gelDrop: 8, refinementCore: 4 });
  assert.deepEqual(due, { upgradeDust: 76, upgradeCatalyst: 26 });
  assert.equal(xp, 5740);
  assert.equal(cash, 2900 + 11 * 150 + 60);
  const after = reload(hero);
  const inbox = after.state.rewardInbox;
  assert.equal(inbox.entries.length, 23);
  assert.equal(new Set(inbox.entries.map(r => r.id)).size, 23);
  assert.equal(after.collectEarnedMaterials(), 0);
  assert.deepEqual(inbox.entries, hero.state.rewardInbox.entries);
  const id = inbox.entries.at(-1).id;
  const wallet = [after.state.player.xp, after.state.player.currency];
  after.state.inventorySections.etc++;
  assert.equal(after.collectEarnedMaterials(id), 12);
  assert.equal(after.collectEarnedMaterials(id), 0);
  const again = reload(after);
  assert.equal(again.collectEarnedMaterials(), 90);
  assert.equal(again.collectEarnedMaterials(), 0);
  const saved = reload(again).state;
  assert.equal(saved.rewardInbox.entries.length, 0);
  assert.deepEqual([saved.player.xp, saved.player.currency], wallet);
  assert.equal(saved.materials.upgradeDust, counts.upgradeDust + 76);
  assert.equal(saved.materials.upgradeCatalyst, counts.upgradeCatalyst + 26);
  assert.equal(saved.materials.refinementCore, counts.refinementCore + 4);
  assert.equal(saved.materials.gelDrop, counts.gelDrop + 8);
  assert(!game().state.rewardInbox?.entries.length);
  const partial = runFullBagSequence(3, runs.slice(0, 3));
  assert.deepEqual(partial.due, { upgradeDust: 20, upgradeCatalyst: 7, gelDrop: 2, refinementCore: 1 });
  assert.equal(partial.hero.collectEarnedMaterials(), 1);
  assert.equal(partial.hero.state.materials.gelDrop, 1000);
  const reopened = reload(partial.hero);
  reopened.state.inventorySections.etc++;
  assert.equal(reopened.collectEarnedMaterials(), 29);
  assert.equal(reopened.state.materials.gelDrop, 1001);
  const invalid = hero.serialize();
  invalid.state.rewardInbox.version = 2;
  assert.equal(after.restore(invalid), false);
  invalid.state.rewardInbox.version = 1;
  invalid.state.rewardInbox.entries[0].materials.upgradeDust = -1;
  assert.equal(after.restore(invalid), false);
  assert.equal(after.state.rewardInbox, inbox);
}

function testRewardLimitsAndRift() {
  const hero = game();
  hero.state.player.level = 76;
  hero.state.player.advancedClassId = 'guardian';
  const { materials } = hero.state;
  materials.upgradeDust = 500;
  fillTab(hero, 'etc');
  const field = () => hero.awardProgressReward({ materials: { upgradeDust: 2 } }, 'Field');
  for (let i = 0; i < 47; i++) field();
  assert(!hero.getRewardInboxBlockReason());
  assert(hero.startDungeon('bramble_depths'));
  assert(hero.completeDungeon(data.DUNGEONS[0]));
  assert.match(hero.getRewardInboxBlockReason(), /Inventory/);
  const trial = data.CLASS_TRIALS.find(t => t.baseClass === 'fighter');
  hero.state.player.advancedClassId = '';
  assert(!hero.startClassTrial(trial.id));
  hero.state.player.advancedClassId = 'guardian';
  assert(!hero.startDungeon('bramble_depths'));
  assert(!hero.enterBossEncounter(data.BOSS_ENCOUNTERS[0].id));
  assert(!hero.changeMap('endlessRift'));
  assert(!hero.startRiftOperation().changed);
  assert(!hero.state.rift.active);
  assert.equal(hero.state.mapId, 'brambleDepths');
  assert(!hero.state.progress.activeTrialId);
  hero.state.dungeons.bossRespawnAt.bramble_depths = Date.now() - 10;
  hero.updateDungeonBossRespawns();
  assert(hero.state.dungeons.currentRun.bossDefeated);
  assert(hero.changeMap('greenrootMeadow'));
  for (let i = 0; i < 80; i++) field();
  const saved = reload(hero);
  assert.equal(saved.state.rewardInbox.entries.length, 64);
  saved.state.inventorySections.etc++;
  assert.equal(saved.collectEarnedMaterials(), 127 * 2 + 5 + 2 + 1);
  assert.equal(saved.state.materials.upgradeDust, 500 + 127 * 2 + 5);
  assert(saved.startDungeon('bramble_depths'));

  const rift = game();
  rift.state.player.level = 76;
  rift.state.player.advancedClassId = 'guardian';
  rift.state.materials.upgradeDust = 500;
  fillTab(rift, 'etc');
  const contract = rift.getRiftContracts().find(c => c.id === 'guarded');
  assert(rift.setExpeditionChoice(contract.id));
  assert(rift.changeMap('endlessRift'));
  rift.addRiftOperationScore(3000, { kills: 21 });
  rift.updateRiftOperation({ nowMs: rift.state.rift.endsAt, silent: true });
  const next = reload(rift);
  assert(!next.finishRiftOperation('timeout').changed);
  assert.equal(next.state.rewardInbox.entries.length, 2);
  next.state.inventorySections.etc++;
  assert.equal(next.collectEarnedMaterials(), contract.dust + 12 + 3);
  assert.equal(next.state.materials.riftSplinter, 12);
  assert.equal(next.state.materials.upgradeDust, 500 + contract.dust);
}

function testDailyReturn() {
  let engine = game();
  const options = day => ({ nowMs: new Date(2026, 1, 11 + day, 12).getTime() });
  const cycle = [0, 0, 1, 4, 3, 5, 6, 7, 8, 8, 9];
  const totals = [1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 8];
  for (const [i, day] of cycle.entries()) {
    const before = engine.getDailyLoginSnapshot(options(day));
    assert.equal(before.cycleRewards.filter(entry => entry.claimedInCycle).length, before.cycleIndex);
    assert.equal(before.cycleRewards.some(entry => entry.active), before.claimable);
    if (i === 3) {
      const full = reload(engine);
      fillTab(full, 'usable');
      assert(!full.claimDailyLoginReward(options(day)));
      assert.equal(reload(full).state.dailyLogin.totalClaimedDays, 2);
      assert.equal(before.nextStreak, 1);
    }
    assert.equal(engine.claimDailyLoginReward(options(day)), totals[i] > before.totalClaimedDays);
    engine = reload(engine);
    const saved = engine.getDailyLoginSnapshot(options(day));
    assert.equal(saved.totalClaimedDays, totals[i]);
    assert.equal(saved.streak, [1, 1, 2, 1, 1, 2, 3, 4, 5, 5, 6][i]);
    assert.equal(engine.state.dailyLogin.claimedMilestoneIds.length, totals[i] >= 7 ? 1 : 0);
    assert(!saved.cycleRewards.some(entry => entry.active));
    const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), { engine, snapshot: { dailyLogin: saved } });
    assert.match(ui.renderDailyLoginPanel(), /miss.*streak.*milestone/i);
  }
}

function testPlinkoOdds() {
  const engine = game();
  const { rollPlinkoPath } = require('../../js/games/project-starfall/engine/plinko.js');
  for (const ball of data.PLINKO_BALLS) {
    engine.state.plinko.selectedBallId = ball.id;
    const plinko = engine.getPlinkoSnapshot();
    // Count independent left/right sequences, including early finishes.
    const weights = new Map();
    let paths = 0;
    function visit(id, reach) {
      const slots = plinko.boards[id].slots;
      const rolls = 2 ** (slots.length - 1);
      for (let mask = 0; mask < rolls; mask += 1) {
        let bit = 0;
        const roll = rollPlinkoPath(slots.length, { random: () => ((mask >> bit++) & 1) * 0.8 });
        const slot = slots[roll.slotIndex];
        weights.set(slot, (weights.get(slot) || 0) + reach / rolls);
        if (slot.teleport) visit(slot.nextBoardId, reach / rolls);
        else paths += 1;
      }
    }
    visit(plinko.boardId, 1);
    assert.equal(paths, 442);
    const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), {
      engine, snapshot: { plinko, state: engine.state }
    });
    const html = ui.renderPlinkoPanel();
    assert.equal(weights.size, 21);
    for (const [slot, probability] of weights) {
      assert(slot.launchOdds, slot.id);
      const [wins, total] = slot.launchOdds.replaceAll(',', '').split('/').map(Number);
      assert.equal(wins / total, probability);
      assert(slot.tooltipLines.some(line => line.includes('From launch') && line.includes(slot.launchOdds)));
      assert(html.includes(slot.launchOdds));
    }
    const edge = plinko.boards[plinko.boardChain[2].id].slots[0];
    assert.equal(edge.launchOdds, '1/65,536');
    assert(edge.tooltipLines.some(line => line.includes('On this board') && line.includes('1/16')));
    assert(html.includes('240 coins') && html.includes('10 minor HP potions'));
    assert(html.includes('Apex odds stay the same') && html.includes(plinko.pityRewardSummary));
  }
}

function testPlinkoLaunches() {
  const id = 'plinko_ball_polished';
  const launch = (hero, index) => {
    hero.rollPlinkoPath = (n) => ({
      slotIndex: index, path: Array.from({ length: n - 1 }, (_, i) => i < index ? 'R' : 'L')
    });
    return hero.startPlinkoDrop(id);
  };
  const hero = game();
  hero.state.consumables[id] = 10;
  const dust = hero.state.materials.upgradeDust;
  const pending = [launch(hero, 4), launch(hero, 4), launch(hero, 4)];
  assert.deepEqual(pending.map(drop => drop.reward.materials.upgradeDust), [48, 52, 57]);
  assert.equal(hero.state.materials.upgradeDust, dust, 'nothing earned before the animation settles');
  const saved = reload(hero);
  assert.equal(saved.getPlinkoBoardSlots('polished')[4].reward.materials.upgradeDust, 62);
  for (const drop of pending.reverse()) {
    assert.deepEqual(saved.finalizePlinkoDrop(drop.id).reward, drop.reward);
    assert(!saved.finalizePlinkoDrop(drop.id));
  }
  assert.equal(saved.state.materials.upgradeDust, dust + 48 + 52 + 57);
  assert.equal(launch(saved, 4).reward.materials.upgradeDust, 62);

  const bonus = game();
  bonus.state.consumables[id] = 2;
  bonus.state.plinko.pityByBall[id] = 99;
  const special = launch(bonus, 3);
  assert(special.pityJackpot && special.reward.currency === 3200);
  const ordinary = launch(reload(bonus), 3);
  assert.deepEqual(ordinary.reward, { consumables: { drop_coupon_1_5_1h: 1 } });

  // A legacy save can have multiple in-flight balls with a shared offer.
  // Honor both and advance the board once per ball even across two restores.
  const legacy = game();
  legacy.state.consumables[id] = 4;
  const first = launch(legacy, 4);
  launch(legacy, 4);
  legacy.state.plinko.slotOverrides = {};
  for (const drop of legacy.state.plinko.pendingDrops) {
    delete drop.offerAdvanced;
    drop.reward = { materials: { upgradeDust: 48, upgradeCatalyst: 1 } };
  }
  let old = reload(legacy);
  assert.equal(old.getPlinkoBoardSlots('polished')[4].reward.materials.upgradeDust, 57);
  old = reload(old);
  const second = old.getPlinkoState().pendingDrops[1];
  assert.deepEqual(old.finalizePlinkoDrop(first.id).reward, first.reward);
  assert.deepEqual(old.finalizePlinkoDrop(second.id).reward, first.reward);
  assert.equal(launch(old, 4).reward.materials.upgradeDust, 57);
  const board = old.getPlinkoBoard('polished');
  const offer = board.slots[4];
  old.getPlinkoState().slotOverrides[old.getPlinkoSlotOverrideKey(board.id, offer.id)] = {
    materials: { upgradeDust: 47259, upgradeCatalyst: 8740, cubeFragment: 6613, refinementCore: 2345 },
    currency: 3200
  };
  assert.deepEqual(launch(old, 4).reward, { materials: { upgradeDust: 500, upgradeCatalyst: 100 } });
}

function testLargePlinkoPrize() {
  const id = 'plinko_ball_polished';
  const hero = game();
  const state = hero.state;
  state.inventorySections.etc = 8;
  for (const key of Object.keys(state.materials)) state.materials[key] = 0;
  Object.assign(state.consumables, { plinko_ball_basic: 82, [id]: 84, plinko_ball_meteor: 75 });
  state.player.currency = 189496;
  state.plinko.totalDrops = 496;
  state.plinko.pityByBall[id] = 96;
  const dust = { upgradeDust: 47259, upgradeCatalyst: 8740, cubeFragment: 6613, refinementCore: 2345 };
  const core = { upgradeCatalyst: 11566, refinementCore: 9180 };
  state.plinko.prizeTray = Array.from({ length: 60 }, (_, i) => ({
    id: 'stored-' + i, ballId: id, boardId: 'polished',
    slotId: i < 41 ? 'polished_dust' : 'polished_core',
    reward: { materials: { ...(i < 41 ? dust : core) } }
  }));
  let next = reload(hero);
  const others = JSON.stringify(next.state.plinko.prizeTray.slice(1));
  let panel = next.getPlinkoSnapshot();
  assert(!panel.balls.some((b) => b.canDrop || b.canBuy));
  assert(!next.buyPlinkoBall(id, 1));
  assert.equal(panel.portion.total, 64957);
  assert.equal(panel.portion.count, 64512);
  assert.deepEqual(next.claimPlinkoPrizeTray(), { claimed: 0, remaining: 60, collected: 64512 });
  next = reload(next);
  assert.equal(next.state.plinko.prizeTray[0].id, 'stored-0');
  assert.deepEqual(next.state.plinko.prizeTray[0].reward, { materials: { refinementCore: 445 } });
  assert(!next.getPlinkoSnapshot().canClaimPrizeTray);
  assert.deepEqual(next.claimPlinkoPrizeTray(), { claimed: 0, remaining: 60 });
  assert(!next.buyPlinkoBall(id, 1));
  const removed = { ...next.state.materials };
  for (const key of Object.keys(dust)) next.state.materials[key] = 0;
  next = reload(next);
  assert.deepEqual(next.claimPlinkoPrizeTray(), { claimed: 1, remaining: 59 });
  next = reload(next);
  for (const [key, total] of Object.entries(dust)) assert.equal(next.state.materials[key] + removed[key], total);
  assert.equal(JSON.stringify(next.state.plinko.prizeTray), others);
  assert.equal(next.state.plinko.pityByBall[id], 96);
  assert.equal(next.state.plinko.totalDrops, 496);
  assert.equal(next.state.player.currency, 189496);
  assert.deepEqual(data.PLINKO_BALLS.map((ball) => next.state.consumables[ball.id]), [82, 84, 75]);
  assert(next.getPlinkoSnapshot().balls.every((b) => b.canDrop && b.canBuy));
  assert(next.buyPlinkoBall(id, 1));
  assert.equal(next.state.player.currency, 188296);
}

function testGrowthQuotes() {
  const engine = game();
  engine.state.player.level = 88;
  engine.state.player.advancedClassId = 'berserker';
  engine.state.progress.completedQuestIds = data.QUESTS.filter(q => q.rewards?.statUpgradePoints).slice(0, 17).map(q => q.id);
  engine.state.consumables.stat_reset_scroll = 5;
  ['gel_spark', 'clockwork_patience', 'titan_gearheart', 'rustcoil_lens'].forEach((id, index) => {
    const card = engine.addCardToInventory(id, { rank: index ? 1 : 2 });
    assert(engine.equipCard(card.uid, index));
  });
  const ui = Object.assign(Object.create(ProjectStarfallUi.prototype), {
    engine, snapshot: engine.snapshot(), queueUiRefresh() {}, refreshInventoryActivationState() {},
    openConfirmPrompt(prompt) { this.confirmPrompt = prompt; return true; }
  });
  assert.deepEqual(ui.getEquipmentStatBreakdownLines('block'), ['Cards +3 Block']);
  const sample = { ...engine.state.equipment.weapon, stats: { avoid: 4, block: 3 }, upgrade: 10 };
  const before = structuredClone(sample);
  const notes = ui.getItemRatingNotes(sample);
  assert.match(notes[0], /Avoid \+7 .*14 PWR.*Rating only/);
  assert.match(notes[1], /Block \+5 .*16 PWR.*resource on hit/);
  assert.deepEqual(sample, before);
  assert(!ui.getEquipmentStatBreakdownLines('avoid').some(s => s.startsWith('Base') && s.includes('Precision')));
  delete ui.snapshot.statBreakdown;
  assert.match(ui.renderCharacterStatSheet(), /Cards \+3 Block/);
  assert.match(ui.getItemRatingNotes({ stats: { block: 3 } })[0], /9\.6 PWR/);
  for (const [classId, advancedClassId, effect] of [['mage', '', /inactive/], ['fighter', 'duelist', /only during Guard/]]) {
    const other = Object.create(ProjectStarfallUi.prototype);
    other.snapshot = { state: { player: { classId, advancedClassId } } };
    assert.match(other.getItemRatingNotes(sample)[1], effect);
  }
  assert.equal(ui.getEquipmentStatBreakdownLines('maxHp').filter(s => s.startsWith('Cards')).length, 1);
  assert.equal(ui.getEquipmentStatBreakdownLines('defense').filter(s => s.startsWith('Cards')).length, 2);
  for (const def of data.STAT_UPGRADE_DEFINITIONS) {
    if (['agility', 'guard'].includes(def.id)) assert(!ui.formatStatUpgradeEffect(def).includes('%'));
    for (const amount of [1, 5, 'max']) {
      const before = engine.getStats();
      const preview = engine.getStatUpgradePreview(def.id, amount);
      assert.equal(preview.applied, amount === 'max' ? 104 : amount);
      assert.equal(engine.getStatUpgradeBudget().available, 104);
      assert(engine.spendStatUpgrade(def.id, amount));
      const now = engine.getStats();
      for (const [key, from, to] of preview.effects) {
        assert.equal(from, before[key]);
        assert.equal(to, now[key]);
      }
      assert(engine.resetStatUpgrades({ consumeScroll: false, silent: true }));
    }
  }
  assert(engine.spendStatUpgrade('might', 62));
  assert(ui.reviewStatUpgrade('focus', 'max'));
  const quote = ui.confirmPrompt;
  assert.match(quote.message, /42/);
  assert.equal(engine.getStatUpgradeBudget().spent, 62, 'declining the review leaves the allocation alone');
  assert(engine.spendStatUpgrade('might', 1));
  assert.equal(quote.onConfirm(), false, 'stale Max cannot spend a different amount');
  ui.reviewStatUpgrade('focus', 'max');
  assert(ui.confirmPrompt.onConfirm());
  assert.equal(engine.state.statUpgrades.allocations.focus, 41);
  ui.openStatResetConfirmation();
  assert.match(ui.confirmPrompt.message, /1 Stat Reset Scroll.*5.*104/);
  assert.equal(engine.state.consumables.stat_reset_scroll, 5);
  assert(ui.confirmPrompt.onConfirm());
  assert.equal(engine.state.consumables.stat_reset_scroll, 4);
  assert.equal(engine.getStatUpgradeBudget().available, 104);
  assert(engine.setActiveCardDeck('deck_2'));
  ui.snapshot = engine.snapshot();
  assert.equal(ui.snapshot.stats.block, 0);
  assert.deepEqual(ui.getEquipmentStatBreakdownLines('block'), []);
  assert(engine.setActiveCardDeck('deck_1'));
  ui.snapshot = reload(engine).snapshot();
  assert.equal(ui.snapshot.stats.block, 3);
  assert.deepEqual(ui.getEquipmentStatBreakdownLines('block'), ['Cards +3 Block']);
}

testCardCollectionPicker();
testStarExchange();
testCardPayments();
testCardBulkReview();
testUnnamedStarMaterial(true);
testUnnamedStarMaterial(false);
testGrowthQuotes();
testDailyReturn();
testPlinkoOdds();
testPlinkoLaunches();
testLargePlinkoPrize();
testBossGearDelivery();
testSaleReview();
testGearIdentity();
testSaleRolls();
testSavedSaleRules();
testRewardLimitsAndRift();
testEarnedMaterials();
testClaimSpace();
testAccomplishmentReview();
testRewardDetails();
testWaitingWeeklyBonus();
testCardStackOverflow();
testOverCapacityAndMixedTray();
testPaidBundles();
testRegionalBundles();
testCumulativePrizes();
testDeveloperAccess();
testGearComparison();
testVendors();
testShopCoupons();
testBranchCounter();
testSlotBroker();
testExchange();
testRestocking();
testSupplyHints();
testPetSupplies();
withRoll(0.99999, testUpgrades);
withRoll(0.99999, testBossTargets);
console.log('Starfall vendor resale, upgrade safeguards, and boss target guarantees passed.');
