'use strict';

// This harness drives the actual runtime through player inputs. It never moves
// actors, removes enemies, awards damage/loot, or replaces combat calculations.
const skills = require('../../js/games/project-starfall/engine/skills.js');
const movement = require('../../js/games/project-starfall/engine/movement.js');
const geometry = require('../../js/games/project-starfall/engine/combat-geometry.js');
const { isPlatformJumpLinkTraversable } = require('../../js/games/project-starfall/engine/map-runtime.js');
const { getCampaignMapIds } = require('../../js/games/project-starfall/engine/world-map.js');
const { createDungeonStartBlockReason } = require('../../js/games/project-starfall/engine/dungeons.js');
const { itemMatchesPlayerClass } = require('../../js/games/project-starfall/engine/equipment.js');
const { ALL_CLASS_IDS, CLASS_ROTATIONS, ADVANCED_BASE_FILLERS, getMapSpawnPopulation } = require('./project-starfall-balance-harness.js');
const { COMBAT_SEEDS, getCombatProfile, rankCombatBuild, getCombatRotation, attemptCombatSkill } = require('./project-starfall-combat-profiles.js');

const TRAINING_SEEDS = Object.freeze(COMBAT_SEEDS.slice(0, 3));
const TRAINING_PROTOCOL = Object.freeze({ warmupSeconds: 60, measuredSeconds: 300, fps: 30, seeds: TRAINING_SEEDS });
const ROUND = (value) => Math.round(value * 1000) / 1000;
const BASE_TIME = Date.UTC(2026, 8, 19, 12);

function getPublicTrainingMaps(data) {
  return data.MAPS.filter((map) => !map.safeZone && !map.adminOnly && !map.isDungeon && Array.isArray(map.spawnGroups) && map.spawnGroups.length);
}

function getEligibleTrainingClasses(data, level) {
  return ALL_CLASS_IDS.filter((id) => !data.ADVANCED_CLASSES[id] || level >= data.ADVANCED_CLASSES[id].levelRequirement);
}

function getTrainingCohorts(data) {
  const maps = getPublicTrainingMaps(data);
  const cohorts = [];
  const included = new Set();
  // Pairwise overlap creates honest same-level comparisons, not comparisons of
  // each map's unrelated midpoint. Identical cohorts are deduplicated.
  for (let a = 0; a < maps.length; a += 1) {
    for (let b = a + 1; b < maps.length; b += 1) {
      const low = Math.max(maps[a].levelRange[0], maps[b].levelRange[0]);
      const high = Math.min(maps[a].levelRange[1], maps[b].levelRange[1]);
      if (low > high) continue;
      const level = Math.round((low + high) / 2);
      const mapIds = maps.filter((map) => map.levelRange[0] <= level && map.levelRange[1] >= level).map((map) => map.id);
      const key = `${level}:${mapIds.join(',')}`;
      if (included.has(key)) continue;
      included.add(key);
      cohorts.push({ id: `level-${level}`, level, mapIds });
    }
  }
  maps.filter((map) => !cohorts.some((cohort) => cohort.mapIds.includes(map.id))).forEach((map) => {
    cohorts.push({ id: `${map.id}-standalone`, level: Math.round((map.levelRange[0] + map.levelRange[1]) / 2), mapIds: [map.id] });
  });
  return cohorts.sort((a, b) => a.level - b.level);
}

function getTrainingProfile(options = {}) {
  const profile = getCombatProfile(options);
  const driverProfile = options.driverProfile ?? 'chase-v1';
  if (!['chase-v1', 'commit-v1', 'commit-v2'].includes(driverProfile)) throw new Error('Unknown driver profile: ' + driverProfile);
  if (profile.starter) return { ...profile, equipmentProfile: 'starter', rankProfile: 'starter', driverProfile };
  const equipmentProfile = options.equipmentProfile ?? 'catalog-v1';
  if (!['catalog-v1', 'receipts-v1'].includes(equipmentProfile)) throw new Error('Unknown equipment profile: ' + equipmentProfile);
  const rankProfile = options.rankProfile ?? 'tiers-v1';
  if (!['tiers-v1', 'bank-v1', 'spend-v1'].includes(rankProfile)) throw new Error('Unknown rank profile: ' + rankProfile);
  return { ...profile, equipmentProfile, rankProfile, driverProfile };
}

// A benchmark can assume earlier field goals and legally available dungeon
// clears. It cannot turn an unadvanced class into a late-game shopper.
function trainingAccess(data, player) {
  const dungeon = id => !id || !createDungeonStartBlockReason(data.DUNGEONS.find(entry => entry.id === id), player);
  // Shop interiors are hidden from the public map list but have real doors.
  const maps = data.MAPS.filter(map => !map.adminOnly || map.shopInterior).map(map => ({
    ...map,
    portals: (map.portals || []).filter(portal => (portal.requiredLevel || 0) <= player.level &&
      dungeon(portal.dungeonId) && dungeon(portal.requiredDungeonId))
  }));
  return getCampaignMapIds({ MAPS: maps, DUNGEONS: data.DUNGEONS });
}

function prepareEquipment(data, engine, profile, budget, upgrade, mapId) {
  const player = engine.state.player;
  const receipts = profile.equipmentProfile === 'receipts-v1';
  const reachable = trainingAccess(data, player);
  const sellers = new Map();
  for (const vendor of data.SHOP_VENDOR_CATALOGS) {
    const map = data.MAPS.find(place => place.parentTownId === vendor.townId && place.shopInterior &&
      place.questNpcs?.some(npc => npc.shopVendorId === vendor.id && npc.servicePanelId === 'shop'));
    for (const entry of vendor.entries) {
      if (entry.kind !== 'equipment') continue;
      const offer = { vendor, entry, map, available: !!map && reachable.has(map.id) };
      const list = sellers.get(entry.itemId) || [];
      list.push(offer);
      sellers.set(entry.itemId, list);
    }
  }
  const slots = ['weapon', 'chest', 'head', 'boots', 'gloves', 'ring', 'offhand', 'amulet'];
  const candidates = data.SHOP_ITEMS.map(item => {
    const offers = sellers.get(item.id) || [];
    const price = offer => Number(offer.entry.cost ?? item.cost ?? 0);
    const seller = offers.filter(offer => offer.available).sort((a, b) => price(a) - price(b))[0];
    const quote = receipts && seller && engine.createShopEntrySnapshot(seller.entry, seller.vendor);
    if (receipts && seller && !quote?.item) throw new Error('Missing equipment quote for ' + item.id);
    const cost = quote ? quote.cost : Number(item.cost || 0);
    return {
      id: item.id, slot: item.slot, level: item.level, cost, item: quote ? quote.item : item,
      classEligible: itemMatchesPlayerClass(item, player), levelEligible: item.level <= player.level,
      listed: offers.length > 0, available: !!seller, shopMapId: seller?.map.id, vendorId: seller?.vendor.id,
      entryId: seller && (seller.entry.id || item.id)
    };
  });
  const equipment = {};
  let remaining = budget;
  const purchases = [];
  const displaced = [];
  for (const slot of slots) {
    const choices = candidates.filter(entry => entry.slot === slot && entry.classEligible && entry.levelEligible &&
      (!receipts || entry.available)).sort((a, b) => b.level - a.level || b.cost - a.cost || a.id.localeCompare(b.id));
    const preferred = choices.find(entry => entry.cost <= budget);
    const selected = choices.find(entry => entry.cost <= remaining);
    if (preferred && preferred !== selected) {
      displaced.push({ slot, id: preferred.id, cost: preferred.cost, remaining, bought: selected?.id || null });
    }
    if (!selected) continue;
    const { id, item, cost, vendorId, shopMapId, entryId } = selected;
    equipment[slot] = { ...JSON.parse(JSON.stringify(item)), uid: `training-${id}`, upgrade };
    purchases.push({ id, slot, cost, vendorId, shopMapId, entryId });
    remaining -= cost;
  }
  engine.state.equipment = equipment;
  const offers = candidates.map(({ item, ...entry }) => ({ ...entry, affordable: entry.cost <= budget }));
  return {
    equipmentBudget: budget, equipmentSpent: budget - remaining, equipmentIds: purchases.map(entry => entry.id),
    mapReachable: mapId ? reachable.has(mapId) : null,
    equipmentPlan: { slots, offers, purchases, displaced }
  };
}

function prepareTrainingPlayer(data, engine, classId, level, options = {}) {
  const profile = getTrainingProfile(options);
  const baseId = data.ADVANCED_CLASSES[classId] ? data.ADVANCED_CLASSES[classId].baseClass : classId;
  if (!data.BASE_CLASSES[baseId] || !getEligibleTrainingClasses(data, level).includes(classId)) throw new Error(`Ineligible class ${classId} at level ${level}`);
  engine.chooseClass(baseId);
  if (profile.difficulty !== 'veteran' && (!engine.setDifficulty || !engine.setDifficulty(profile.difficulty))) {
    throw new Error('Unable to set difficulty ' + profile.difficulty);
  }
  const player = engine.state.player;
  if (profile.starter) {
    if (level !== 1 || classId !== baseId) throw new Error('Starter runs require a level-one base class.');
    const primary = skills.getPrimarySkillCandidate(engine.state, { data });
    const potionIds = ['minor_health_potion', 'minor_resource_tonic'];
    // Preserve the actual starting ranks, equipment, currency and supplies.
    // Check the threshold before XP can be converted into a level.
    engine.checkLevelUp = () => {};
    engine.addClassMasteryXp = () => 0;
    return {
      ...profile, classId, baseId, rotation: [primary.id], mobilitySkills: [], potionIds,
      equipmentIds: Object.values(engine.state.equipment).filter(Boolean).map(item => item.id),
      skills: { ...engine.state.skills },
      supplies: { counts: Object.fromEntries(potionIds.map(id => [id, engine.state.consumables[id]])) }
    };
  }
  player.level = level;
  player.advancedClassId = classId === baseId ? '' : classId;
  // Benchmark setup grants only the normal level-earned budget. rankSkill still
  // enforces prerequisite and per-skill caps; no manuals or quest SP are granted.
  const budget = skills.getSkillPointBudget(player, player.advancedClassId, { data });
  player.baseSkillPoints = budget.base;
  player.advancedSkillPoints = budget.advanced;
  player.skillPoints = budget.base + budget.advanced;
  engine.state.skills = Object.assign({}, skills.createDefaultRanks(baseId, { data }), player.advancedClassId ? skills.createDefaultRanks(classId, { data }) : {});
  const ids = [...(CLASS_ROTATIONS[classId] || []), ...(ADVANCED_BASE_FILLERS[classId] || [])];
  const accessible = rankCombatBuild(data, engine, ids, profile.rankProfile);
  const primary = skills.getPrimarySkillCandidate(engine.state, { data }) || accessible[0];
  const rotationIds = getCombatRotation(classId, primary.id, ids, profile.skillProfile);
  // Identical shop budget. Upgrades are achieved loadout snapshots, not free
  // item rolls counted as rewards. Equipment stats use the live upgrade field.
  const equipmentBudget = Math.max(0, level - 1) * 160;
  const upgrade = Math.min(data.MAX_GEAR_UPGRADE, Math.floor(level / 5), { ordinary: 0, upgraded: 4, optimized: 10 }[profile.gearProfile]);
  const purchase = prepareEquipment(data, engine, profile, equipmentBudget, upgrade, options.mapId);
  engine.state.inventory = [];
  engine.state.adminSettings = { xpRate: 1, dropRate: 1 };
  engine.state.pet = { enabled: false };
  const tier = level >= 70 ? 'superior' : level >= 40 ? 'greater' : level >= 15 ? 'standard' : 'minor';
  const potionIds = [`${tier}_health_potion`, `${tier}_resource_tonic`];
  const supplyBudget = profile.supplyProfile === 'benchmark' ? null : 175 + 20 * (level - 1);
  const unitCosts = potionIds.map((id) => engine.getConsumableReplacementCost(id));
  engine.state.consumables = Object.fromEntries(potionIds.map((id, i) => [id,
    supplyBudget === null ? 99 : Math.floor(supplyBudget * (i ? 0.4 : 0.6) / Math.max(1, unitCosts[i]))]));
  const supplies = { budget: supplyBudget, counts: { ...engine.state.consumables }, unitCosts };
  engine.invalidateStatsCache();
  const stats = engine.getStats();
  player.hp = stats.maxHp;
  player.mp = stats.maxMp;
  player.resource = profile.supplyProfile === 'benchmark' ? stats.secondaryResourceMax : 0;
  player.xp = 0;
  // Level and loadout are experimental controls. XP still goes through the
  // production award and telemetry paths; disable only level-up conversion.
  engine.checkLevelUp = () => {};
  // Mastery milestones grant permanent combat stats. Freeze their progression
  // along with level; otherwise faster maps change the benchmark's loadout.
  engine.addClassMasteryXp = () => 0;
  const resourceCost = (skill) => engine.getRuntimeSkillResourceCost(skill, engine.state.skills[skill.id], engine.getSkillModifierForSkill(skill), stats);
  const attackMpReserve = Math.max(0, ...accessible.filter((skill) => rotationIds.includes(skill.id) && engine.state.skills[skill.id] > 0).map(resourceCost));
  return { ...profile, classId, baseId, rotation: rotationIds, upgrade, supplies, ...purchase,
    skills: { ...engine.state.skills }, skillBudget: budget,
    unspent: { base: player.baseSkillPoints, advanced: player.advancedSkillPoints }, potionIds, attackMpReserve,
    mobilitySkills: accessible.filter((skill) => skill.movementEffect && skill.movementEffect.mode !== 'leap' && engine.state.skills[skill.id] > 0).map((skill) => ({ id: skill.id, movementEffect: skill.movementEffect, mpCost: resourceCost(skill) })) };
}

function useTrainingConsumables(engine, loadout) {
  const stats = engine.getStats();
  const player = engine.state.player;
  if (player.hp < stats.maxHp * 0.5) engine.useConsumable(loadout.potionIds[0], { silent: true });
  // Every class spends MP on skills; Momentum/Focus are separate meters.
  if (player.mp < stats.maxMp * 0.25) engine.useConsumable(loadout.potionIds[1], { silent: true });
}

function assessTrainingLoot(engine, admission, item) {
  const quantity = Math.max(1, Number(admission.quantity || 1));
  const equipment = admission.kind === 'equipment';
  return { equipmentCollected: equipment ? quantity : 0, equippableEquipment: equipment && engine.canUseItem(item) ? quantity : 0,
    potentialEquipmentResale: equipment ? engine.getItemSellValue(item) * quantity : 0,
    materialUnits: admission.kind === 'material' ? quantity : 0, consumableUnits: admission.kind === 'consumable' ? quantity : 0,
    cardUnits: admission.kind === 'card' ? quantity : 0 };
}

function getSurfaceY(platform, x) {
  if (platform.shape !== 'slope') return platform.y;
  return platform.y + (platform.y2 - platform.y) * Math.max(0, Math.min(1, (x - platform.x) / platform.w));
}

function getTrainingLinkLandingX(link, platforms, bodyWidth) {
  const next = platforms[link.to];
  const inset = Math.min(next.w / 2, bodyWidth / 2 + 2);
  return Math.max(next.x + inset, Math.min(next.x + next.w - inset, link.entryX));
}

function getTrainingRampDirection(link, from, to) {
  const ramp = from.shape === 'slope' ? from : to.shape === 'slope' ? to : null;
  return ramp && link.type.startsWith('ramp') ? Math.sign(ramp.y2 - ramp.y) * (link.type === 'ramp-up' ? -1 : 1) : 0;
}

function isTrainingDropTraversable(link, platforms, stats) {
  if (link.type !== 'drop') return true;
  const launchX = link.exitX;
  const landingX = getTrainingLinkLandingX(link, platforms, stats.bodyWidth);
  const fall = getSurfaceY(platforms[link.to], landingX) - getSurfaceY(platforms[link.from], launchX);
  if (fall <= 0) return false;
  let distance = 0;
  let velocity = 0;
  let duration = 0;
  while (distance < fall && duration < 3) { velocity += 1600 / 30; distance += velocity / 30; duration += 1 / 30; }
  return Math.abs(landingX - launchX) <= Math.max(0, duration - 0.1) * stats.speed;
}

function prepareTrainingDropLink(link, platforms, climbables, stats) {
  if (link.type !== 'drop') return link;
  const source = platforms[link.from];
  const half = stats.bodyWidth / 2;
  const candidates = [0, -90, 90, -150, 150, -220, 220].map((offset) => Math.max(source.x + half + 2, Math.min(source.x + source.w - half - 2, link.exitX + offset)));
  for (const exitX of candidates) {
    const sourceY = getSurfaceY(source, exitX);
    const overlapsLadder = climbables.some((climbable) => sourceY >= climbable.y - 20 && sourceY <= climbable.y + climbable.h + 20 && Math.abs(exitX - climbable.x - climbable.w / 2) < half + climbable.w / 2 + 40);
    if (overlapsLadder) continue;
    const adjusted = { ...link, exitX, entryX: getTrainingLinkLandingX({ ...link, entryX: exitX }, platforms, stats.bodyWidth) };
    if (isTrainingDropTraversable(adjusted, platforms, stats)) return adjusted;
  }
  const landingX = getTrainingLinkLandingX(link, platforms, stats.bodyWidth);
  // Jumping toward a lower, overlapping floor would land on the source again.
  // Across a real gap, normal jump input can supply a safe longer flight.
  if (landingX - half >= source.x + source.w || landingX + half <= source.x) return { ...link, type: 'jump', authoredType: 'drop' };
  return null;
}

function findTrainingRoute(graph, platforms, fromIndex, toIndex, startX, targetX, stats) {
  if (fromIndex < 0 || toIndex < 0) return { link: null, seconds: Infinity };
  const speed = Math.max(1, stats.speed);
  const walkTime = (platform, a, b) => Math.hypot(b - a, getSurfaceY(platform, b) - getSurfaceY(platform, a)) / speed;
  const queue = [{ index: fromIndex, x: startX, first: null, cost: 0 }];
  const bestCost = new Map();
  let result = { link: null, seconds: Infinity };
  while (queue.length) {
    queue.sort((a, b) => a.cost - b.cost);
    const current = queue.shift();
    if (current.cost >= result.seconds) break;
    const key = `${current.index}:${Math.round(current.x)}`;
    if (current.cost > (bestCost.get(key) ?? Infinity)) continue;
    if (current.index === toIndex) {
      const seconds = current.cost + walkTime(platforms[toIndex], current.x, targetX);
      if (seconds < result.seconds) result = { link: current.first, seconds };
    }
    for (const link of graph[current.index] || []) {
      const from = platforms[current.index];
      const next = platforms[link.to];
      let entryX = link.type === 'drop' || link.type === 'jump' ? getTrainingLinkLandingX(link, platforms, stats.bodyWidth) : link.entryX;
      if (link.type === 'walk' && from.shape !== 'slope' && next.shape !== 'slope') {
        const direction = Math.sign(next.x + next.w / 2 - from.x - from.w / 2) || 1;
        const handoff = direction > 0 ? from.x + from.w + stats.bodyWidth / 2 + 10 : from.x - stats.bodyWidth / 2 - 10;
        const inset = Math.min(next.w / 2, stats.bodyWidth / 2 + 10);
        entryX = Math.max(next.x + inset, Math.min(next.x + next.w - inset, handoff));
      }
      const vertical = Math.abs(getSurfaceY(next, entryX) - getSurfaceY(from, link.exitX));
      const transition = link.type.startsWith('ladder') ? vertical / 180 + 0.3 : link.type === 'jump' ? Math.max(0.65, Math.abs(entryX - link.exitX) / speed) : link.type === 'drop' ? Math.max(0.2, Math.sqrt(2 * vertical / 1600)) : Math.hypot(entryX - link.exitX, vertical) / speed;
      const cost = current.cost + walkTime(from, current.x, link.exitX) + transition;
      const nextKey = `${link.to}:${Math.round(entryX)}`;
      if (cost >= (bestCost.get(nextKey) ?? Infinity)) continue;
      bestCost.set(nextKey, cost);
      queue.push({ index: link.to, x: entryX, first: current.first || link, cost });
    }
  }
  return result;
}

function classifyTrainingPhase(options) {
  if (options.recovery) return 'recovery';
  if (options.combat) return 'combat';
  if (!options.hasRoute) return 'idle';
  if (!options.navigationInput && !options.moving && options.atCombatPocket && !options.localEnemyAlive && options.pendingLocalRespawn) return 'respawnWaiting';
  return 'travel';
}

function selectTrainingRoute(map, runtime, options) {
  const scope = options.routeScope || 'main';
  if (!['main', 'full', 'optional'].includes(scope)) throw new Error('Training route must be main, full or optional');
  const plan = options.routePlan || map.trainingRoute || {};
  const authored = scope === 'full' ? runtime.trainingRoute.routePlatformIds : plan[scope === 'main' ? 'mainPlatformIds' : 'optionalPlatformIds'];
  const fallback = !Array.isArray(authored) || !authored.length;
  const plannedPlatformIds = fallback ? [...runtime.trainingRoute.routePlatformIds] : [...authored];
  const missingPlatformIds = plannedPlatformIds.filter((id) => !runtime.platforms.some((platform) => platform.id === id));
  return { scope, fallback, plannedPlatformIds, missingPlatformIds,
    platformIds: plannedPlatformIds.filter((id) => !missingPlatformIds.includes(id)) };
}

// Use the live contact geometry and cost. At release a moving enemy can
// still dodge, or another enemy can be nearer under the actual target cap.
function tryTrainingCleave(engine, skill, target) {
  if (!skill || skill.id !== 'berserker_blood_cleave' || !target || target.hp <= 0) return false;
  const player = engine.state.player;
  const rank = engine.state.skills[skill.id];
  if (!rank || player.climbing || engine.pendingSkillActions?.length ||
      player.skillCooldowns[skill.id] > Date.now() / 1000) return false;
  const cost = engine.getRuntimeSkillResourceCost(skill, rank, engine.getSkillModifierForSkill(skill), engine.getStats());
  if (player.mp < cost) return false;
  const facing = target.x + target.w / 2 >= player.x + player.w / 2 ? 1 : -1;
  const { x, y, r } = engine.getBloodCleaveArea(rank, facing);
  if (!engine.findEnemiesNear(x, y, r, { skill, channel: 'area', nearestFirst: true }).includes(target)) return false;
  const previous = player.facing;
  player.facing = facing;
  if (engine.useSkill(skill.id, { silent: true, suppressCombatEmit: true })) return true;
  player.facing = previous;
  return false;
}

// A drop exit can be partway up a ramp crossing the current floor. The
// first step onto that ramp must not send the hunter back to the foot.
// Prefer one verified drop. Otherwise descend onto the floor underneath
// the ramp first, then continue towards the intended exit on that floor.
function continueTrainingDrop(approach, platform, destination, link, links, desiredX) {
  if (platform.shape !== 'slope' || link?.type !== 'ramp-down') return link;
  const dropTo = index => links.find(edge => edge.type === 'drop' && edge.to === index);
  if (approach && approach.goal === destination.id && link.to === approach.from &&
      approach.exitX >= platform.x && approach.exitX <= platform.x + platform.w) {
    return dropTo(approach.to) || dropTo(approach.from) || link;
  }
  // A target can be on the original floor beyond the ramp entrance.
  // Walking back to the foot to reach it would start the same climb again.
  const uphill = Math.sign(platform.x + platform.w / 2 - link.entryX);
  if (link.to === destination.index && (desiredX - link.entryX) * uphill > 0) return dropTo(link.to) || link;
  return link;
}

function createTrainingController(engine, classId, loadout, portalGoal, selectedRoute, boss) {
  // The walk back from a defeat can cross the same one-way slopes as a hunt.
  const commitDrops = !boss && ['commit-v1', 'commit-v2'].includes(loadout.driverProfile);
  const committed = commitDrops && !portalGoal;
  const cleave = committed && loadout.rotation.includes('berserker_blood_cleave') &&
    skills.getClassSkills(engine.state, { data: engine.data }).find(skill => skill.id === 'berserker_blood_cleave');
  let dropApproach = null;
  let passedFlyers = new WeakSet();
  const movementStats = engine.getStats();
  const routeStats = { speed: movementStats.speed, bodyWidth: engine.state.player.w };
  const jumpOptions = {
    jumpVelocity: movementStats.jump, moveSpeed: movementStats.speed, bodyWidth: engine.state.player.w, gravity: 1600, fps: 30
  };
  const graph = engine.runtime.platformGraph.map((links) => links.map((link) => prepareTrainingDropLink(link, engine.runtime.platforms, engine.runtime.climbables, routeStats))
    .filter((link) => link && isPlatformJumpLinkTraversable(link, engine.runtime.platforms, jumpOptions) && !(link.type === 'walk' && links.some((other) => other.to === link.to && other.type.startsWith('ramp')))));
  const portalPlatform = portalGoal && engine.runtime.platforms.find((platform) => platform.id === portalGoal.platformId);
  const route = portalPlatform ? [{ ...portalPlatform, x: portalGoal.x, w: portalGoal.w }] : (selectedRoute ? selectedRoute.platformIds : engine.runtime.trainingRoute.routePlatformIds).map((id) => engine.runtime.platforms.find((platform) => platform.id === id)).filter(Boolean);
  let routeIndex = 0;
  let arrivedAt = null;
  let nextDecision = 0;
  let nextJump = 0;
  let cachedTarget = null;
  let goal = route[0];
  let climbDestination = null;
  let climbCommand = null;
  let airTransfer = null;
  let passingEncounterUntil = 0;
  let passingEncounterUsed = false;
  const visited = new Set();
  let routeCycles = 0;
  let completedGoalsInOrder = 0;
  let routeAdvances = 0;
  let mobilityCasts = 0;
  let stuckSeconds = 0;
  let priorDirection = 0;
  let stalled = false;
  let retryTarget = null;
  let stuckTurns = 0;
  const emptyTrace = () => ({ committedDrops: 0, flyerCasts: 0, flyerPasses: 0, reversals: 0, stallFrames: 0, stalledReversals: 0, retries: 0,
    byPlatform: {}, turns: [], stalls: [], routeRetries: [] });
  let diagnostics = emptyTrace();
  let progressGoalId = '';
  let bestGoalDistance = Infinity;
  let lastProgressAt = 0;
  let bossHealth = boss?.hp;
  let lastBossHit = 0;
  const routeCostCache = new Map();

  function physicalRoute(fromIndex, toIndex, startX, targetX) {
    const from = engine.runtime.platforms[fromIndex];
    const to = engine.runtime.platforms[toIndex];
    if (!from || !to) return { link: null, seconds: Infinity };
    const x = startX ?? from.x + from.w / 2;
    const goalX = targetX ?? to.x + to.w / 2;
    const key = `${fromIndex}:${toIndex}:${Math.round(x / 16)}:${Math.round(goalX / 16)}`;
    if (routeCostCache.has(key)) return routeCostCache.get(key);
    const result = findTrainingRoute(graph, engine.runtime.platforms, fromIndex, toIndex, x, goalX, routeStats);
    routeCostCache.set(key, result);
    return result;
  }

  function advanceRoute() {
    completedGoalsInOrder = arrivedAt !== null ? completedGoalsInOrder + 1 : 0;
    if (completedGoalsInOrder >= route.length) { routeCycles += 1; completedGoalsInOrder = 0; }
    routeIndex = (routeIndex + 1) % Math.max(1, route.length);
    routeAdvances += 1;
    dropApproach = null;
    passedFlyers = new WeakSet();
    arrivedAt = null;
    goal = route[routeIndex];
    passingEncounterUntil = 0;
    passingEncounterUsed = false;
  }

  function drive(elapsed, dt) {
    const player = engine.state.player;
    const input = engine.input;
    input.left = input.right = input.up = input.down = input.attack = input.jump = false;
    input.loot = true;
    if (!goal) return { phase: 'idle', target: null };
    const platform = engine.getBodyPlatform(player);
    if (boss) goal = engine.getBodyPlatform(boss) || goal;
    if (airTransfer && (elapsed >= airTransfer.until || player.grounded && platform && platform.id === airTransfer.platform.id)) airTransfer = null;
    if (player.grounded && platform && route.includes(platform)) {
      visited.add(platform.id);
    }
    const live = engine.enemies.filter((enemy) => enemy.hp > 0);
    const px = player.x + player.w / 2;
    const py = player.y + player.h / 2;
    const melee = loadout.baseId === 'fighter';
    if (boss && boss.hp < bossHealth) lastBossHit = elapsed;
    if (boss) bossHealth = boss.hp;
    // A ranged target above a ramp can appear reachable while arrows hit
    // terrain. Close the gap if several attacks have made no progress.
    const closing = boss && elapsed - lastBossHit > 5;
    const range = melee ? 92 : closing ? 150 : classId === 'trapper' ? 205 : classId === 'runeMage' ? 255 : Math.max(255, Number(movementStats.range || 255));
    // Melee commits against a foot-aligned lane. A flyer can be nearby
    // without being reachable from the ground, even with a long swing.
    const shootable = (enemy) => Math.abs(enemy.x + enemy.w / 2 - px) <= range &&
      (melee ? engine.isPlayerMeleeAligned(enemy) : Math.abs(enemy.y + enemy.h / 2 - py) <= 65);
    if (elapsed >= nextDecision || cachedTarget && cachedTarget.hp <= 0) {
      nextDecision = elapsed + 0.15;
      const local = live.filter((enemy) => {
        if (Math.abs(enemy.x + enemy.w / 2 - px) >= 550 || Math.abs(enemy.y + enemy.h / 2 - py) >= 160) return false;
        if (shootable(enemy)) return true;
        if (committed && passedFlyers.has(enemy)) return false;
        const enemyPlatform = engine.getBodyPlatform(enemy);
        return platform && enemyPlatform && physicalRoute(platform.index, enemyPlatform.index, px, enemy.x + enemy.w / 2).seconds <= 6;
      });
      const score = (enemy) => Math.hypot(enemy.x - player.x, (enemy.y - player.y) * 1.8) - (enemy.data.behavior === 'healer' ? 70 : 0);
      local.sort((a, b) => Number(shootable(b)) - Number(shootable(a)) || score(a) - score(b));
      const candidate = local[0] || boss || null;
      // Finish a reachable living target. In particular, never abandon an
      // immediately shootable enemy for a nearer enemy on a different floor.
      if (boss) cachedTarget = boss;
      else if (!local.includes(cachedTarget) || !player.climbing && candidate && !shootable(cachedTarget) && shootable(candidate)) cachedTarget = candidate;
    }
    // Keep the encounter time budget after knockback or pursuing a target off
    // its platform. Otherwise ranged actors can camp forever beside the goal.
    if (arrivedAt !== null && elapsed - arrivedAt > 18) advanceRoute();
    if (player.grounded && platform && platform.id === goal.id) {
      if (arrivedAt === null) arrivedAt = elapsed;
      if (!cachedTarget && elapsed - arrivedAt > 1) advanceRoute();
    }
    const target = cachedTarget;
    const dx = target ? target.x + target.w / 2 - px : 0;
    const dy = target ? target.y + target.h / 2 - py : 0;
    const engaging = !portalGoal && (boss || arrivedAt !== null || platform && platform.id === goal.id);
    const withinWeaponReach = target && shootable(target);
    // Attack enemies encountered along the route instead of walking through
    // them. Bound each passing encounter so repeated nearby respawns cannot
    // indefinitely prevent reaching the next authored combat pocket.
    if (!portalGoal && !engaging && withinWeaponReach && !passingEncounterUsed && !airTransfer && !player.climbing) {
      passingEncounterUntil = elapsed + 4;
      passingEncounterUsed = true;
    }
    const passingEncounter = !portalGoal && !engaging && elapsed < passingEncounterUntil;
    const closeFlyer = committed && engaging && melee && !withinWeaponReach && !airTransfer &&
      !player.climbing && target?.data.behavior === 'flyer' && Math.abs(dx) < 75;
    const startedCleave = closeFlyer && tryTrainingCleave(engine, cleave, target);
    const casting = startedCleave || closeFlyer && engine.pendingSkillActions?.some(action => action.skill?.id === cleave?.id);
    if (startedCleave) diagnostics.flyerCasts += 1;
    if (closeFlyer && !casting && player.grounded && target.y + target.h >= player.y + player.h &&
        progressGoalId === `enemy:${target.uid}` && elapsed - lastProgressAt > 3) {
      // A jump cannot reach a lower foe. Skip it for this pocket unless
      // it comes back into normal basic range on its own.
      passedFlyers.add(target);
      diagnostics.flyerPasses += 1;
      cachedTarget = null;
      nextDecision = elapsed;
    }
    const inRange = casting || !airTransfer && (engaging || passingEncounter) && withinWeaponReach;
    let desiredX = goal.x + goal.w / 2;
    let desiredPlatform = goal;
    let chosenLink = null;
    if (target && engaging) {
      const meleeGap = target.data.behavior === 'flyer' ? 42 : 60;
      const rangedGap = classId === 'sniper' && loadout.skillProfile === 'optimized' ? 370 : 180;
      desiredX = target.x + target.w / 2 - Math.sign(dx || 1) * (melee ? meleeGap : rangedGap);
      if (boss && (closing || Math.abs(dy) > 65)) desiredX = boss.x + boss.w / 2;
      desiredPlatform = engine.getBodyPlatform(target) || goal;
    }
    // Keep the paid wind-up facing its victim until contact.
    let moving = !inRange;
    if (!casting && inRange && !player.climbing) {
      player.facing = dx >= 0 ? 1 : -1;
      // Skills, costs, cooldowns, anticipation and target masks are production.
      input.attack = !attemptCombatSkill(engine, loadout, target, dx, dy);
    } else if (airTransfer) {
      desiredX = airTransfer.x;
      // A graph drop can cross intervening one-way ramps. Continue the user's
      // down+jump input through those surfaces until the intended floor lands.
      if (airTransfer.type === 'drop' && player.grounded && elapsed >= nextJump) {
        input.down = input.jump = true;
        engine.queueJumpInput();
        nextJump = elapsed + 0.35;
      }
    } else if (!casting && platform && platform.id !== desiredPlatform.id) {
      const routeLink = boss && Math.abs(dx) > 1400 ? null : physicalRoute(platform.index, desiredPlatform.index, px, desiredX).link;
      let link = routeLink;
      // The target may be on the continuing lane beneath this ramp.
      // Reuse its validated drop edge only after a failed pursuit.
      if (commitDrops || (retryTarget && retryTarget === target)) {
        if (dropApproach && elapsed > dropApproach.until) dropApproach = null;
        link = continueTrainingDrop(dropApproach, platform, desiredPlatform, routeLink, graph[platform.index], desiredX);
        // A portal may be on a later branch of the same long floor.
        // If the next exit is beyond this ramp, cross it on the floor below.
        if (portalGoal && platform.shape === 'slope' && link?.type === 'ramp-down' && link.to !== desiredPlatform.index) {
          const next = physicalRoute(link.to, desiredPlatform.index, link.entryX, desiredX).link;
          if (next && next.to !== platform.index) {
            link = continueTrainingDrop(null, platform, engine.runtime.platforms[link.to], link, graph[platform.index], next.exitX);
          }
        }
        if (routeLink?.type === 'drop' && platform.shape !== 'slope' && player.grounded) {
          dropApproach = { ...routeLink, goal: desiredPlatform.id, until: elapsed + 1.5 };
        } else if (link === routeLink && link?.type !== 'drop') dropApproach = null;
      }
      if (link) {
        chosenLink = link;
        const next = engine.runtime.platforms[link.to];
        desiredX = link.exitX;
        if (link.type.startsWith('ladder')) {
          const climbable = engine.runtime.climbables.find((entry) => entry.id === link.climbableId);
          if (climbable) desiredX = climbable.x + climbable.w / 2;
          if (Math.abs(px - desiredX) < 18) {
            input.up = link.type === 'ladder-up';
            input.down = !input.up;
            moving = false;
            if (!player.climbing) {
              climbDestination = next;
              climbCommand = { id: link.climbableId, up: input.up, destination: next };
            }
          }
        } else if (link.type === 'jump' && Math.abs(px - desiredX) < 12 && player.grounded && elapsed >= nextJump) {
          input.jump = true;
          engine.queueJumpInput();
          nextJump = elapsed + 0.65;
          desiredX = Math.max(next.x + player.w / 2 + 2, Math.min(next.x + next.w - player.w / 2 - 2, link.entryX));
          airTransfer = { type: 'jump', platform: next, x: desiredX, until: elapsed + 2.5 };
        } else if (link.type === 'drop' && Math.abs(px - desiredX) < 25 && player.grounded && elapsed >= nextJump) {
          if (link !== routeLink) diagnostics.committedDrops += 1;
          dropApproach = null;
          input.down = input.jump = true;
          engine.queueJumpInput();
          nextJump = elapsed + 0.65;
          desiredX = getTrainingLinkLandingX(link, engine.runtime.platforms, player.w);
          airTransfer = { type: 'drop', platform: next, x: desiredX, until: elapsed + 3 };
        } else if (link.type === 'walk' || link.type.startsWith('ramp')) {
          const direction = getTrainingRampDirection(link, platform, next) || Math.sign(link.entryX - link.exitX) || (platform.shape === 'slope' ? Math.sign(link.exitX - platform.x - platform.w / 2) : 0) || Math.sign(next.x + next.w / 2 - (platform.x + platform.w / 2)) || Math.sign(link.entryX - px) || 1;
          desiredX = Math.abs(px - link.exitX) <= player.w + 60 ? link.entryX + direction * (player.w + 48) : link.exitX;
          if (link.type === 'walk' && platform.shape !== 'slope' && next.shape !== 'slope' && Math.abs(px - link.exitX) <= player.w + 60) {
            const inset = Math.min(next.w / 2, player.w / 2 + 10);
            const handoffX = direction > 0 ? platform.x + platform.w + player.w / 2 + 10 : platform.x - player.w / 2 - 10;
            desiredX = Math.max(next.x + inset, Math.min(next.x + next.w - inset, handoffX));
          }
          // A broad upper one-way floor can cover the descending ramp. Walking
          // left stays on that floor; use the player's real drop-through input
          // to transfer onto the ramp beneath it.
          if (link.type === 'ramp-down' && next.shape === 'slope' && platform.shape !== 'slope' && player.grounded &&
              px > next.x && px < next.x + next.w && getSurfaceY(next, px) > getSurfaceY(platform, px) + 2 && elapsed >= nextJump) {
            input.down = input.jump = true;
            engine.queueJumpInput();
            nextJump = elapsed + 0.65;
            desiredX = next.x + next.w / 2;
            airTransfer = { type: 'drop', platform: next, x: desiredX, until: elapsed + 3 };
          }
          // A knockback can leave the player underneath a one-way ramp. Use the
          // normal jump input to remount it; never force a surface snap.
          if (link.type === 'ramp-up' && next.shape === 'slope' && px >= next.x && px <= next.x + next.w && player.y + player.h > getSurfaceY(next, px) + 10 && player.grounded && elapsed >= nextJump) {
            input.jump = true;
            engine.queueJumpInput();
            nextJump = elapsed + 0.8;
            desiredX = next.x + next.w / 2;
          }
        }
      }
    }
    if (!casting && melee && engaging && target?.data.behavior === 'flyer' && Math.abs(dx) < 75 &&
        player.grounded && !player.climbing && !airTransfer && elapsed >= nextJump &&
        !withinWeaponReach && target.y + target.h < player.y + player.h) {
      input.jump = true;
      engine.queueJumpInput();
      nextJump = elapsed + 0.8;
    }
    if (player.climbing) {
      const activeClimbable = engine.runtime.climbables.find((entry) => entry.id === player.climbableId);
      if (activeClimbable && (!climbCommand || climbCommand.id !== activeClimbable.id)) {
        const endpoints = [activeClimbable.topPlatformIndex, activeClimbable.bottomPlatformIndex]
          .map((index) => engine.runtime.platforms[index]).filter(Boolean);
        endpoints.sort((a, b) => physicalRoute(a.index, desiredPlatform.index, px, desiredX).seconds - physicalRoute(b.index, desiredPlatform.index, px, desiredX).seconds ||
          Math.abs(getSurfaceY(a, px) - player.y - player.h) - Math.abs(getSurfaceY(b, px) - player.y - player.h));
        climbDestination = endpoints[0] || desiredPlatform;
        climbCommand = { id: activeClimbable.id, up: climbDestination.index === activeClimbable.topPlatformIndex, destination: climbDestination };
      }
      // Hold the commanded direction through the endpoint until the runtime
      // actually dismounts. Comparing feet against the endpoint flips direction
      // one frame too early and traps the actor between overlapping ladders.
      input.up = climbCommand ? climbCommand.up : input.up;
      input.down = !input.up;
      moving = false;
    }
    if (moving) { input.left = px > desiredX + 7; input.right = px < desiredX - 7; }
    // React only to a visible, committed warning. Never move the actor directly.
    const warning = boss && boss.bossPendingAction;
    const zone = warning && warning.footprint;
    if (zone && !player.climbing && loadout.skillProfile !== 'beginner' && loadout.skillProfile !== 'first-ready' &&
      warning.profile.telegraph - boss.telegraph >= (loadout.skillProfile === 'optimized' ? 0.13 : 0.26)) {
      const threatened = geometry.hazardHits(zone, geometry.characterBody(player));
      if (zone.safe || threatened) {
        if (!zone.safe && zone.h <= 30) {
          if (boss.telegraph < 0.48 && player.grounded && elapsed >= nextJump) {
            input.jump = true;
            engine.queueJumpInput();
            nextJump = elapsed + 0.65;
          }
        } else {
          const center = zone.x + Number(zone.w || 0) / 2;
          const direction = zone.safe ? Math.sign(center - px) : Math.sign(px - center || 1);
          input.left = direction < 0 && (!zone.safe || px > center + 10);
          input.right = direction > 0 && (!zone.safe || px < center - 10);
        }
      }
    }
    if (moving && !engaging && player.grounded && !player.climbing && !airTransfer && player.mp > movementStats.maxMp * 0.5 && platform && platform.shape !== 'slope') {
      const direction = Math.sign(desiredX - px);
      for (const skill of loadout.mobilitySkills || []) {
        if (player.mp - skill.mpCost < loadout.attackMpReserve) continue;
        const facing = skill.movementEffect.direction === 'backward' ? -direction : direction;
        const application = movement.getSkillMovementApplicationPlan(skill, engine.state.skills[skill.id], { ...player, facing });
        const landingX = px + direction * application.distance;
        // Use only legal horizontal movement over verified continuous footing;
        // runtime costs, cooldowns, movement and collisions remain authoritative.
        if (Math.abs(desiredX - px) < application.distance + 40 || landingX < platform.x + player.w / 2 + 12 || landingX > platform.x + platform.w - player.w / 2 - 12) continue;
        player.facing = facing;
        if (engine.useSkill(skill.id, { silent: true, suppressCombatEmit: true })) { mobilityCasts += 1; break; }
      }
    }
    const progressPlatform = player.climbing && climbCommand ? climbCommand.destination : platform;
    const progressDestination = engaging && target ? desiredPlatform : goal;
    const progressKey = engaging && target ? `enemy:${target.uid}` : `route:${goal.id}`;
    const goalDistance = progressPlatform ? physicalRoute(progressPlatform.index, progressDestination.index, px, engaging && target ? desiredX : goal.x + goal.w / 2).seconds * routeStats.speed +
      (player.climbing ? Math.abs(player.y + player.h - getSurfaceY(progressPlatform, px)) : 0) : Infinity;
    const direction = Number(input.right) - Number(input.left);
    const reversed = direction * priorDirection === -1;
    priorDirection = direction;
    // Keep bounded samples as well as totals. A retry is an abandoned
    // route goal after eight seconds, not every repeated movement input.
    const trace = list => {
      if (list.length >= 12) return;
      const next = chosenLink ? engine.runtime.platforms[chosenLink.to] : airTransfer?.platform;
      list.push({ time: ROUND(elapsed), platform: platform?.id, goal: goal.id,
        destination: desiredPlatform.id, edge: chosenLink?.type || airTransfer?.type || '',
        next: next?.id, exitX: chosenLink?.exitX, x: ROUND(px), desiredX: ROUND(desiredX),
        direction, reversed, jump: input.jump, down: input.down, target: target?.id, mp: player.mp });
    };
    if (reversed) { diagnostics.reversals += 1; trace(diagnostics.turns); }
    if (progressGoalId !== progressKey || goalDistance < bestGoalDistance - 16 || inRange) {
      stalled = false;
      retryTarget = null;
      stuckTurns = 0;
      progressGoalId = progressKey;
      bestGoalDistance = goalDistance;
      lastProgressAt = elapsed;
    } else if (!inRange && elapsed - lastProgressAt > 3) {
      stuckSeconds += dt;
      diagnostics.stallFrames += 1;
      if (reversed) {
        diagnostics.stalledReversals += 1;
        stuckTurns += 1;
      }
      const id = platform?.id || 'air';
      diagnostics.byPlatform[id] = (diagnostics.byPlatform[id] || 0) + 1;
      if (!stalled) trace(diagnostics.stalls);
      stalled = true;
      // Retry a different real route; never snap/teleport the player.
      if (elapsed - lastProgressAt > 8) {
        diagnostics.retries += 1;
        if (boss && loadout.driverProfile === 'commit-v2' && stuckTurns >= 2) retryTarget = target;
        trace(diagnostics.routeRetries);
        advanceRoute();
        stalled = false;
        lastProgressAt = elapsed;
      }
    }
    useTrainingConsumables(engine, loadout);
    // Count pursuit as combat only after the runtime establishes aggro (or the
    // player is already in weapon range). Merely approaching a pack is travel.
    const activeEngagement = (engaging || passingEncounter) && target && (inRange || target.aggroTargetKind && Number(target.aggroUntil || 0) > Date.now() / 1000);
    const atCombatPocket = arrivedAt !== null && player.grounded && platform && platform.id === goal.id;
    const navigationInput = !!(input.left || input.right || input.up || input.down || input.jump);
    const pendingLocalRespawn = !target && atCombatPocket && !navigationInput && engine.getWaveState(engine.state.mapId).pending.some((entry) => entry.spawnPlatformId === goal.id);
    return { phase: activeEngagement ? 'combat' : 'travel', target, pursuit: !!(activeEngagement && !inRange), outsideWeaponRange: !inRange,
      navigationInput, atCombatPocket, localEnemyAlive: !!target, pendingLocalRespawn,
      navigation: { platformId: platform && platform.id, goalId: goal.id, desiredX: ROUND(desiredX), left: input.left, right: input.right, up: input.up, down: input.down, climbing: player.climbing, climbDestination: climbDestination && climbDestination.id } };
  }
  return { drive, resetMeasurement: () => { diagnostics = emptyTrace(); priorDirection = 0; stalled = false; visited.clear(); completedGoalsInOrder = 0; routeCycles = 0; routeAdvances = 0; mobilityCasts = 0; stuckSeconds = 0; },
    summary: () => ({ ...(selectedRoute || {}), routeCycles, routeAdvances, mobilityCasts, routePlatformCount: route.length, visitedPlatformIds: [...visited], stuckSeconds: ROUND(stuckSeconds), diagnostics }) };
}

function findRecoveryPortal(data, fromMapId, destinationMapId) {
  const queue = [{ id: fromMapId, first: null }];
  const visited = new Set([fromMapId]);
  while (queue.length) {
    const current = queue.shift();
    if (current.id === destinationMapId) return current.first;
    const map = data.MAPS.find((entry) => entry.id === current.id);
    for (const portal of map && map.portals || []) {
      if (!portal.destinationMapId || portal.dungeonId || visited.has(portal.destinationMapId)) continue;
      visited.add(portal.destinationMapId);
      queue.push({ id: portal.destinationMapId, first: current.first || portal.id });
    }
  }
  return null;
}

// Install after warm-up so each outcome belongs to the measured window.
// One area release can hit multiple enemies. A shot in flight at the
// boundary can hit during measurement without a new wind-up.
function observeCompanionCombat(engine, downsByMember) {
  const report = {
    attempts: 0, rejected: 0, supportSkills: 0, buffs: 0, carriedIn: 0, starts: 0,
    interrupted: 0, missedAtRelease: 0, releases: 0, shots: 0, hits: 0, pending: 0
  };
  const pending = new Map();
  const actionFor = member => engine.pendingPartySkills?.get(member);
  for (const member of engine.state.party.members) {
    if (actionFor(member)) pending.set(member, actionFor(member));
  }
  report.carriedIn = pending.size;
  const interrupt = member => {
    if (pending.delete(member)) report.interrupted += 1;
  };
  const start = engine.usePartyMemberSkill.bind(engine);
  engine.usePartyMemberSkill = (member, ...args) => {
    const accepted = start(member, ...args);
    report.attempts += 1;
    if (!accepted) report.rejected += 1;
    else if (!actionFor(member)) report.supportSkills += 1;
    else {
      interrupt(member);
      pending.set(member, actionFor(member));
      report.starts += 1;
    }
    return accepted;
  };
  const advance = engine.advancePartySkill.bind(engine);
  engine.advancePartySkill = (member, dt) => {
    const action = pending.get(member);
    const result = advance(member, dt);
    if (action && action !== actionFor(member)) {
      pending.delete(member);
      if (result) {
        report.releases += 1;
        if (action.skill.targeting?.mode === 'projectile') report.shots += 1;
      } else if (action.remaining <= 0.000001) report.missedAtRelease += 1;
      else report.interrupted += 1;
    }
    return result;
  };
  const damage = engine.damageEnemy.bind(engine);
  engine.damageEnemy = (target, amount, source, ...args) => {
    const hit = damage(target, amount, source, ...args);
    if (hit && typeof source === 'string' && source.startsWith('partySkill:')) report.hits += 1;
    return hit;
  };
  // A revival and another defeat can occur between two samples of the
  // same down pose. Count hits here and keep sampling recovery time below.
  const hurt = engine.damagePartyMember.bind(engine);
  engine.damagePartyMember = (member, ...args) => {
    const alive = member?.hp > 0;
    const hit = hurt(member, ...args);
    if (hit && alive && member.hp <= 0) downsByMember[member.id] = (downsByMember[member.id] || 0) + 1;
    return hit;
  };
  const buff = engine.partyMemberBuff.bind(engine);
  engine.partyMemberBuff = (...args) => {
    const applied = buff(...args);
    if (applied) report.buffs += 1;
    return applied;
  };
  return {
    report,
    sample() {
      for (const [member, action] of pending) {
        if (action !== actionFor(member) || !engine.state.party.members.includes(member) ||
            action.runtime !== engine.runtime) interrupt(member);
      }
      report.pending = pending.size;
    }
  };
}

function runTrainingScenario(data, createEngine, options) {
  const encounter = options.bossId && data.BOSS_ENCOUNTERS.find((entry) => entry.id === options.bossId);
  if (options.bossId && !encounter) throw new Error('Unknown boss ' + options.bossId);
  const map = data.MAPS.find((entry) => entry.id === (encounter ? encounter.mapId : options.mapId));
  if (!map || !encounter && !getPublicTrainingMaps(data).includes(map)) throw new Error(`Not a public training field: ${options.mapId}`);
  const level = Number(options.level);
  if (!Number.isInteger(level) || level < map.levelRange[0] || level > map.levelRange[1]) throw new Error(`Level ${level} outside ${map.id} range`);
  const warmupSeconds = encounter || options.starter ? 0 : options.warmupSeconds ?? TRAINING_PROTOCOL.warmupSeconds;
  const measuredSeconds = options.measuredSeconds ?? (encounter ? 900 : options.starter ? 360 : TRAINING_PROTOCOL.measuredSeconds);
  const fps = options.fps ?? TRAINING_PROTOCOL.fps;
  if (![30, 60, 120].includes(fps)) throw new Error('Training FPS must be 30, 60 or 120');
  if (!Number.isFinite(warmupSeconds) || warmupSeconds < 0 || !Number.isFinite(measuredSeconds) || measuredSeconds <= 0) throw new Error('Training windows must have nonnegative warmup and positive measured duration');
  const seed = Number(options.seed ?? TRAINING_SEEDS[0]) >>> 0;
  const classId = options.classId || 'fighter';
  const party = !!options.party;
  if (options.starter && (party || encounter)) throw new Error('Starter runs require a solo field.');
  let randomState = seed;
  let clockMs = BASE_TIME;
  const originalRandom = Math.random;
  const originalNow = Date.now;
  const performanceClock = globalThis.performance;
  const originalPerformanceNow = performanceClock && Object.getOwnPropertyDescriptor(performanceClock, 'now');
  try {
    Date.now = () => clockMs;
    if (performanceClock) Object.defineProperty(performanceClock, 'now', { configurable: true, value: () => clockMs - BASE_TIME });
    Math.random = () => { randomState = (Math.imul(randomState, 1664525) + 1013904223) >>> 0; return randomState / 4294967296; };
    const engine = createEngine(null, data);
    engine.playAudioCue = () => true;
    const loadout = prepareTrainingPlayer(data, engine, classId, level, options);
    if (party) {
      engine.state.party.members = ['archer', 'mage', 'fighter'].filter((id) => id !== loadout.baseId).map((id, slot) => ({ id: `training-${id}`, classId: id, name: id, level, slot }));
    }
    if (encounter) engine.enterBossEncounter(encounter.id, { silent: true });
    else engine.changeMap(map.id, { silent: true });
    const boss = encounter ? engine.getActiveBossEncounterEnemy() : null;
    if (encounter && !boss) throw new Error('Boss failed to spawn: ' + encounter.id);
    const selectedRoute = boss ? { scope: 'boss', platformIds: [boss.groundedPlatformId] } : selectTrainingRoute(map, engine.runtime, options);
    const controller = createTrainingController(engine, classId, loadout, null, selectedRoute, boss);
    let recoveryController = null;
    let recoveryPortal = null;
    let recoveryMapId = '';
    let measuring = false;
    const totals = {};
    const casts = {};
    const cast = engine.recordCombatSkillCast.bind(engine);
    engine.recordCombatSkillCast = (id) => {
      if (measuring) casts[id] = (casts[id] || 0) + 1;
      return cast(id);
    };
    const payoffs = { spends: 0, amount: 0, empty: 0, weakPointHits: 0, executionHits: 0, executionBonus: 0, trapExplosions: 0 };
    const spend = engine.spendClassResource.bind(engine);
    engine.spendClassResource = (amount) => {
      const used = spend(amount);
      if (measuring) {
        if (used > 0) payoffs.spends += 1;
        else payoffs.empty += 1;
        payoffs.amount += used;
      }
      return used;
    };
    const projectileHit = engine.handleSkillProjectileHit.bind(engine);
    engine.handleSkillProjectileHit = (shot, enemy, ...args) => {
      if (measuring && shot.sourceSkillId === 'sniper_execution_shot') {
        payoffs.executionHits += 1;
        if (enemy.hp <= enemy.maxHp * 0.35) payoffs.executionBonus += 1;
      }
      if (measuring && shot.sourceSkillId === 'sniper_one_perfect_shot' && enemy.weakPoint > 0) payoffs.weakPointHits += 1;
      return projectileHit(shot, enemy, ...args);
    };
    const trigger = engine.triggerSkillObject.bind(engine);
    engine.triggerSkillObject = (object, target, forced, ...args) => {
      const result = trigger(object, target, forced, ...args);
      if (measuring && forced && result > 0) payoffs.trapExplosions += 1;
      return result;
    };
    const lootKinds = {};
    const collectedItems = {};
    const usefulLoot = { equipmentCollected: 0, equippableEquipment: 0, potentialEquipmentResale: 0, materialUnits: 0, consumableUnits: 0, cardUnits: 0 };
    const killsByEnemy = {};
    const killsByGroup = {};
    const metric = engine.recordCombatMetric.bind(engine);
    engine.recordCombatMetric = (kind, amount) => {
      if (measuring) totals[kind] = (totals[kind] || 0) + Math.max(0, Number(amount || 0));
      return metric(kind, amount);
    };
    const pickup = engine.recordCombatLootPickup.bind(engine);
    engine.recordCombatLootPickup = (kind, quantity) => {
      if (measuring) lootKinds[kind] = (lootKinds[kind] || 0) + Math.max(1, Number(quantity || 1));
      return pickup(kind, quantity);
    };
    const lootItem = engine.lootItem.bind(engine);
    engine.lootItem = (uid, settings) => {
      const drop = engine.findCurrentMapLootDropByUid(uid);
      const admission = drop ? engine.getLootDropInventoryAdmission(drop) : null;
      const result = lootItem(uid, settings);
      if (measuring && result && drop && admission) {
        const id = admission.materialId || admission.consumableId || admission.cardId || drop.item.id || admission.kind;
        const key = `${admission.kind}:${id}`;
        collectedItems[key] = (collectedItems[key] || 0) + Math.max(1, Number(admission.quantity || 1));
        Object.entries(assessTrainingLoot(engine, admission, drop.item)).forEach(([name, value]) => { usefulLoot[name] += value; });
      }
      return result;
    };
    const killed = engine.recordCombatKill.bind(engine);
    engine.recordCombatKill = (enemy) => {
      if (measuring) {
        killsByEnemy[enemy.id] = (killsByEnemy[enemy.id] || 0) + 1;
        killsByGroup[enemy.spawnGroupId || 'ungrouped'] = (killsByGroup[enemy.spawnGroupId || 'ungrouped'] || 0) + 1;
      }
      return killed(enemy);
    };
    const resolveAttack = engine.resolveEnemyPendingAttack.bind(engine);
    let enemyHealing = 0;
    let healingPulses = 0;
    engine.resolveEnemyPendingAttack = (enemy, characters) => {
      const recipients = enemy.pendingAttack && enemy.pendingAttack.kind === 'heal' && Number(enemy.telegraph || 0) <= 0
        ? new Map(enemy.pendingAttack.recipients.map((recipient) => [recipient, recipient.hp])) : null;
      const result = resolveAttack(enemy, characters);
      if (measuring && recipients && enemy.lastAttackOutcome === 'healed') {
        healingPulses += 1;
        recipients.forEach((hp, recipient) => { enemyHealing += Math.max(0, recipient.hp - hp); });
      }
      return result;
    };
    const phases = { combat: 0, travel: 0, respawnWaiting: 0, idle: 0, recovery: 0 };
    const rawMotion = { movingSeconds: 0, engagedPursuitSeconds: 0, outsideWeaponRangeSeconds: 0 };
    const measuredFrames = Math.round(measuredSeconds * fps);
    const warmupFrames = Math.round(warmupSeconds * fps);
    let partyXpBaseline = 0;
    let companionObserver;
    let partyDownMemberSeconds = 0;
    const partyDownsByMember = {};
    const partyDownSecondsByMember = {};
    let invalidCoordinates = 0;
    const samples = [];
    let duration = measuredSeconds;
    let firstBossContact = null;
    // Level conversion is disabled to hold stats fixed. Time the first
    // threshold from spawn, including warmup, before potions can run out.
    const nextLevelXp = engine.getLevelXp(level);
    const canLevel = !(Number(data.LEVEL_CAP) > 0 && level >= Number(data.LEVEL_CAP));
    let firstLevelSeconds = null;
    let minimumHp = engine.state.player.hp;
    for (let frame = 0; frame < warmupFrames + measuredFrames; frame += 1) {
      const elapsed = frame / fps;
      clockMs = BASE_TIME + frame * 1000 / fps;
      if (frame === warmupFrames) {
        measuring = true;
        controller.resetMeasurement();
        if (party) companionObserver = observeCompanionCombat(engine, partyDownsByMember);
        partyXpBaseline = engine.getActivePrototypePartyMembers().reduce((sum, member) => sum + Number(member.sharedXp || 0), 0);
      }
      const before = { x: engine.state.player.x, y: engine.state.player.y };
      let control;
      if (engine.state.mapId === map.id) control = controller.drive(elapsed, 1 / fps);
      else {
        if (recoveryMapId !== engine.state.mapId) {
          recoveryMapId = engine.state.mapId;
          const portalId = findRecoveryPortal(data, recoveryMapId, map.id);
          recoveryPortal = engine.runtime.portals.find((portal) => portal.id === portalId);
          recoveryController = recoveryPortal ? createTrainingController(engine, classId, loadout, recoveryPortal) : null;
        }
        control = recoveryController ? recoveryController.drive(elapsed, 1 / fps) : {};
        control.phase = 'recovery';
        if (!recoveryController) Object.keys(engine.input).forEach((id) => { engine.input[id] = false; });
        // Portal use is only attempted at its real activation zone; production
        // eligibility still applies. No map teleport or reset after death.
        if (recoveryPortal && engine.state.player.activePortalId === recoveryPortal.id) engine.usePortal(recoveryPortal.id);
      }
      if (measuring && control.pursuit) rawMotion.engagedPursuitSeconds += 1 / fps;
      if (measuring && control.outsideWeaponRange) rawMotion.outsideWeaponRangeSeconds += 1 / fps;
      engine.frameId += 1;
      engine.invalidateFrameStatsCache();
      engine.update(1 / fps);
      companionObserver?.sample();
      if (!boss && canLevel && firstLevelSeconds == null && engine.state.player.xp >= nextLevelXp) {
        firstLevelSeconds = ROUND(elapsed + 1 / fps);
      }
      if (measuring) minimumHp = Math.min(minimumHp, engine.state.player.hp);
      if (boss && boss.hp < boss.maxHp && firstBossContact === null) firstBossContact = ROUND(elapsed);
      const moving = Math.hypot(engine.state.player.x - before.x, engine.state.player.y - before.y) > 0.1;
      const phase = classifyTrainingPhase({ ...control, moving, hasRoute: control.phase !== 'idle', combat: control.phase === 'combat', recovery: control.phase === 'recovery' });
      if (measuring) phases[phase] += 1 / fps;
      if (measuring && moving) rawMotion.movingSeconds += 1 / fps;
      if (![engine.state.player.x, engine.state.player.y, ...engine.enemies.flatMap((enemy) => [enemy.x, enemy.y])].every(Number.isFinite)) invalidCoordinates += 1;
      engine.getActivePrototypePartyMembers().forEach((member) => {
        if (member.mode === 'down' && measuring) {
          partyDownMemberSeconds += 1 / fps;
          partyDownSecondsByMember[member.id] = (partyDownSecondsByMember[member.id] || 0) + 1 / fps;
        }
      });
      if (frame % (fps * 30) === 0) samples.push({ seconds: ROUND(elapsed), mapId: engine.state.mapId, x: ROUND(engine.state.player.x), y: ROUND(engine.state.player.y), hp: ROUND(engine.state.player.hp), kills: totals.kill || 0, phase, navigation: control.navigation });
      if ((loadout.starter && firstLevelSeconds != null) ||
          (boss && (boss.hp <= 0 || totals.death || engine.state.mapId !== map.id))) {
        duration = (frame + 1) / fps;
        break;
      }
    }
    const partyXp = engine.getActivePrototypePartyMembers().reduce((sum, member) => sum + Number(member.sharedXp || 0), 0) - partyXpBaseline;
    const minutes = duration / 60;
    const outcome = !boss ? null : boss.hp <= 0 ? 'clear' : totals.death ? 'death' : engine.state.mapId !== map.id ? 'exit' : 'timeout';
    return {
      evidenceKind: 'observed-engine', mapId: map.id, classId, party, level, seed, routeScope: selectedRoute.scope,
      warmupSeconds, measuredSeconds: ROUND(duration), fps, loadout, minimumHp, casts, payoffs,
      encounter: boss ? { id: encounter.id, outcome, limitSeconds: measuredSeconds, firstBossContact,
        level: boss.level, maxHp: boss.maxHp, remainingHp: Math.max(0, boss.hp), affixes: boss.eliteAffixIds.slice(),
        clearSeconds: outcome === 'clear' ? ROUND(duration) : null, actions: boss.bossActionIndex } : null,
      currencyPerMinute: ROUND((totals.currency || 0) / minutes),
      netCurrencyPerMinute: ROUND(((totals.currency || 0) - (totals.potionCost || 0)) / minutes),
      firstLevelSeconds,
      levelMinutesAtObservedRate: !boss && canLevel && totals.xp > 0 ? ROUND(nextLevelXp * minutes / totals.xp) : null,
      population: getMapSpawnPopulation(map, party ? 3 : 1),
      totals, killsByEnemy, killsByGroup, lootKinds, collectedItems,
      partyDeaths: Object.values(partyDownsByMember).reduce((total, count) => total + count, 0),
      partyDownMemberSeconds: ROUND(partyDownMemberSeconds), partyDownsByMember,
      partyDownSecondsByMember: Object.fromEntries(Object.entries(partyDownSecondsByMember).map(([id, seconds]) => [id, ROUND(seconds)])),
      enemyHealing, healingPulses,
      leaderXpPerMinute: ROUND((totals.xp || 0) / minutes),
      companionXpCredits: partyXp,
      companionCombat: companionObserver?.report || null,
      aggregateXpCreditsPerMinute: ROUND(((totals.xp || 0) + partyXp) / minutes),
      killsPerMinute: ROUND((totals.kill || 0) / minutes),
      damageTakenPerMinute: ROUND((totals.damageTaken || 0) / minutes),
      leaderDamageTakenPerMinute: ROUND((totals.damageTaken || 0) / minutes),
      consumableCostPerMinute: ROUND((totals.potionCost || 0) / minutes),
      phases: Object.fromEntries(Object.entries(phases).map(([key, value]) => [key, ROUND(value)])),
      rawMotion: Object.fromEntries(Object.entries(rawMotion).map(([key, value]) => [key, ROUND(value)])),
      travelPercent: ROUND(phases.travel / duration * 100),
      respawnWaitingPercent: ROUND(phases.respawnWaiting / duration * 100),
      recoveryPercent: ROUND(phases.recovery / duration * 100),
      route: controller.summary(), usefulLoot, invalidCoordinates, samples,
      finalMapId: engine.state.mapId,
      limitations: [
        'Deterministic input bot; imperfect route/combat choices can limit observed throughput. Route coverage and stuck time are reported.',
        ...(options.starter ? [] : [
          'Campaign access assumes earlier field goals and legally available dungeon clears. A simulated placement beyond that route is diagnostic.',
          loadout.equipmentProfile === 'receipts-v1'
            ? 'Prices are for delivered gear before upgrades. The chosen upgrade preset is a snapshot and does not include enhancement costs.'
            : 'Catalog control uses raw item stats and can include unavailable offers. Replay only for historical comparisons.'
        ]),
        'Level, gear and mastery stay fixed. Earned XP counts without converting to level-ups. No manual rewards, coupons, account bonuses or admin boosts.',
        boss ? 'One attempt beginning at arena entry and ending on clear, defeat, exit or timeout. No automatic retry.' : 'Death uses town recovery and the bot walks through eligible portals back to the field. All return time counts against throughput.',
        'Travel excludes active local-pack pursuit, which is reported separately along with raw moving time and time outside weapon reach.',
        'Respawn waiting requires a stationary player at the current pocket, no nearby live target, and an actual pending replacement on that platform; walking between pockets remains travel.',
        'Damage taken is production leader damage telemetry, including absorbed damage; it is not combined party HP loss.',
        'Equippable loot passes the real class/level rules but is not necessarily an upgrade. Potential equipment resale is an appraisal only; no items are sold and it is not earned currency or net profit.',
        ...(party ? ['The two complementary base class companions use authored AI stats and skill ranks. Companion XP credits are reported separately.',
          'Starts plus carried wind-ups reconcile to interruptions, release misses, releases and pending actions. Hits count damaged targets including area or earlier projectiles.',
          'Companion down counts record lethal hits during measurement, including same-frame revivals and defeats. Down member-seconds sum each companion time in the real down state, including ongoing recovery from warmup; two companions down together contribute two member-seconds per second.'] : [])
      ]
    };
  } finally {
    Math.random = originalRandom;
    Date.now = originalNow;
    if (performanceClock) {
      if (originalPerformanceNow) Object.defineProperty(performanceClock, 'now', originalPerformanceNow);
      else delete performanceClock.now;
    }
  }
}

function summarizeTrainingRuns(runs) {
  const grouped = new Map();
  runs.forEach((run) => {
    const key = JSON.stringify([run.routeScope || 'full', run.level, run.mapId, run.party, run.classId, getTrainingProfile(run.loadout)]);
    if (!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push(run);
  });
  const rows = [...grouped.values()].map((entries) => {
    const first = entries[0];
    const mean = (key) => ROUND(entries.reduce((sum, run) => sum + run[key], 0) / entries.length);
    const seedSet = new Set(entries.map((run) => run.seed));
    const tenSeeds = entries.length === COMBAT_SEEDS.length && COMBAT_SEEDS.every((seed) => seedSet.has(seed));
    const reachable = entries.every(run => run.loadout?.mapReachable !== false);
    const incomplete = run => run.route.fallback || run.route.missingPlatformIds?.length ||
      !run.route.routePlatformCount || run.route.visitedPlatformIds.length < run.route.routePlatformCount;
    const controllerEligible = !first.encounter && entries.every(run =>
      run.warmupSeconds === 60 && run.measuredSeconds === 300 && run.fps === first.fps &&
      run.invalidCoordinates === 0 && !run.route.fallback && !run.route.missingPlatformIds?.length &&
      run.route.routePlatformCount > 0 && run.route.visitedPlatformIds.length >= run.route.routePlatformCount * 0.75 &&
      run.route.stuckSeconds <= 18) &&
      (tenSeeds || entries.length === TRAINING_SEEDS.length && TRAINING_SEEDS.every(seed => seedSet.has(seed)));
    const eligibleForAcceptance = controllerEligible && reachable;
    const clears = entries.filter((run) => run.encounter?.outcome === 'clear').map((run) => run.encounter.clearSeconds).sort((a, b) => a - b);
    const mid = Math.floor(clears.length / 2);
    // Unfinished trials are slower than the observation limit. Dropping
    // them from the median would favor classes with frequent timeouts.
    const levelTimes = entries.map(run => run.firstLevelSeconds ?? Infinity).sort((a, b) => a - b);
    const middle = Math.floor(levelTimes.length / 2);
    const medianSeconds = (levelTimes[middle] + levelTimes[levelTimes.length - 1 - middle]) / 2;
    const boss = first.encounter ? {
      id: first.encounter.id, clears: clears.length,
      timeouts: entries.filter((run) => run.encounter.outcome === 'timeout').length,
      exits: entries.filter((run) => run.encounter.outcome === 'exit').length,
      noContact: entries.filter((run) => run.encounter.firstBossContact === null).length,
      medianClearSeconds: clears.length ? ROUND((clears[mid] + clears[clears.length - mid - 1]) / 2) : null
    } : null;
    return { mapId: first.mapId, level: first.level, classId: first.classId, party: first.party, routeScope: first.routeScope || 'full', seeds: entries.length, tenSeeds, controllerEligible, eligibleForAcceptance, reachable, boss,
      firstLevel: { reached: levelTimes.filter(Number.isFinite).length, medianSeconds: Number.isFinite(medianSeconds) ? ROUND(medianSeconds) : null },
      seedIds: [...seedSet].sort((a, b) => a - b),
      incompleteRoutes: entries.filter(incomplete).length,
      stallsOverLimit: entries.filter(run => run.route.stuckSeconds > 18).length,
      worstStallSeconds: Math.max(...entries.map(run => run.route.stuckSeconds)),
      equipmentSpent: first.loadout?.equipmentSpent ?? null,
      profile: getTrainingProfile(first.loadout), currencyPerMinute: mean('currencyPerMinute'), netCurrencyPerMinute: mean('netCurrencyPerMinute'),
      leaderXpPerMinute: mean('leaderXpPerMinute'), aggregateXpCreditsPerMinute: mean('aggregateXpCreditsPerMinute'), killsPerMinute: mean('killsPerMinute'),
      travelPercent: mean('travelPercent'), respawnWaitingPercent: mean('respawnWaitingPercent'), recoveryPercent: mean('recoveryPercent'),
      damageTakenPerMinute: mean('damageTakenPerMinute'), consumableCostPerMinute: mean('consumableCostPerMinute'),
      deaths: entries.reduce((sum, run) => sum + Number(run.totals.death || 0), 0),
      companionCombat: first.party && entries.every(run => run.companionCombat)
        ? Object.fromEntries(Object.keys(first.companionCombat).map(key => [key,
          entries.reduce((sum, run) => sum + run.companionCombat[key], 0)]))
        : null,
      companionDowns: entries.reduce((sum, run) => sum + Number(run.partyDeaths || 0), 0),
      companionDownMemberSeconds: ROUND(entries.reduce((sum, run) => sum + Number(run.partyDownMemberSeconds || 0), 0) / entries.length),
      visitedPlatformCount: ROUND(entries.reduce((sum, run) => sum + run.route.visitedPlatformIds.length, 0) / entries.length),
      routePlatformCount: first.route.routePlatformCount,
      stuckSeconds: ROUND(entries.reduce((sum, run) => sum + run.route.stuckSeconds, 0) / entries.length)
    };
  });
  return rows.map((row) => {
    if (row.boss) return row;
    const peers = rows.filter((peer) => peer.level === row.level && peer.classId === row.classId && peer.party === row.party && peer.routeScope === row.routeScope && JSON.stringify(peer.profile) === JSON.stringify(row.profile));
    const sorted = peers.map((peer) => peer.leaderXpPerMinute).sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);
    const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
    return { ...row, cohortMapCount: peers.length, cohortMedianXpPerMinute: median, deviationFromCohortMedianPercent: median ? ROUND((row.leaderXpPerMinute / median - 1) * 100) : null,
      pacingWithinTarget: row.travelPercent <= 30 && row.respawnWaitingPercent <= 10,
      acceptanceNote: !row.reachable ? 'Simulated placement only. The current job or level cannot reach this field by campaign portals.' : row.eligibleForAcceptance ? 'Measured route coverage and sample protocol sufficient for review; class/map balance still requires cohort judgment.' : 'Diagnostic only: incomplete route coverage, bot stalls, fewer than three seeds or nonstandard sample duration.' };
  });
}

function summarizeClassBalance(data, rows) {
  // Normalize inside each same-level map before weighting maps equally. A late
  // map's much larger XP awards should never drown out the starter comparison.
  const cohorts = new Map();
  for (const row of rows) {
    if (row.boss || !row.tenSeeds || row.mapId === 'endlessRift') continue;
    const key = JSON.stringify([row.level, row.mapId, row.party, row.routeScope, row.profile]);
    if (!cohorts.has(key)) cohorts.set(key, []);
    cohorts.get(key).push(row);
  }
  const groups = new Map();
  for (const cohort of cohorts.values()) {
    const expected = getEligibleTrainingClasses(data, cohort[0].level);
    if (cohort.length !== expected.length || expected.some((id) => !cohort.some((row) => row.classId === id))) continue;
    const rates = cohort.map((row) => row.leaderXpPerMinute).sort((a, b) => a - b);
    const mid = Math.floor(rates.length / 2);
    const reference = (rates[mid] + rates[rates.length - 1 - mid]) / 2;
    if (!reference) continue;
    for (const row of cohort) {
      const key = JSON.stringify([row.classId, row.party, row.routeScope, row.profile]);
      if (!groups.has(key)) groups.set(key, { classId: row.classId, party: row.party, routeScope: row.routeScope, profile: row.profile, maps: [] });
      groups.get(key).maps.push({ mapId: row.mapId, level: row.level, ratio: row.leaderXpPerMinute / reference,
        eligible: cohort.every((entry) => entry.eligibleForAcceptance) });
    }
  }
  return Array.from(groups.values(), (group) => {
    const deviationPercent = ROUND((group.maps.reduce((sum, map) => sum + map.ratio, 0) / group.maps.length - 1) * 100);
    const diagnostic = new Set(group.maps.map((map) => map.mapId)).size < 2 || !group.maps.every((map) => map.eligible);
    return { ...group, deviationPercent, status: diagnostic ? 'diagnostic' : Math.abs(deviationPercent) <= 15 ? 'within-target' : 'review' };
  });
}

module.exports = { createTrainingController, tryTrainingCleave, continueTrainingDrop, getTrainingProfile, TRAINING_PROTOCOL, TRAINING_SEEDS, getPublicTrainingMaps, getEligibleTrainingClasses, getTrainingCohorts, prepareTrainingPlayer, useTrainingConsumables, assessTrainingLoot, classifyTrainingPhase, selectTrainingRoute, getTrainingLinkLandingX, getTrainingRampDirection, isTrainingDropTraversable, prepareTrainingDropLink, findTrainingRoute, runTrainingScenario, summarizeTrainingRuns, summarizeClassBalance };
