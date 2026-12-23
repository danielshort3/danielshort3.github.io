'use strict';

// Test-only inputs. No controller is bundled in the game.
const skills = require('../../js/games/project-starfall/engine/skills.js');

const { DAMAGE_FLOOR_BASE_PERCENT, DAMAGE_FLOOR_MAX_PERCENT } = require('../../js/games/project-starfall/engine/combat-formulas.js');

const COMBAT_SEEDS = Object.freeze([0x51a7f411, 0x1c0ffee, 0x6d2b79f5, 0x3cab42, 0x125aa34, 0x3e271a, 0x6092171, 0x9e3779b9, 0x82da8b, 0x551204]);
const COMBAT_PROFILES = Object.freeze({
  skillProfile: ['beginner', 'competent', 'optimized', 'first-ready'],
  gearProfile: ['ordinary', 'upgraded', 'optimized'],
  supplyProfile: ['realistic', 'benchmark'],
  difficulty: ['adventure', 'veteran', 'ascendant']
});

function getCombatProfile(options = {}) {
  if (options.starter) {
    const difficulty = options.difficulty ?? 'veteran';
    if (!COMBAT_PROFILES.difficulty.includes(difficulty)) throw new Error('Unsupported difficulty: ' + difficulty);
    return { starter: true, skillProfile: 'beginner', gearProfile: 'starter', supplyProfile: 'starter', difficulty };
  }
  const result = {};
  for (const [key, values] of Object.entries(COMBAT_PROFILES)) {
    const value = options[key] ?? ({ skillProfile: 'competent', gearProfile: 'ordinary', supplyProfile: 'benchmark', difficulty: 'veteran' })[key];
    if (!values.includes(value)) throw new Error('Unsupported ' + key + ': ' + value);
    result[key] = value;
  }
  return result;
}

function rankCombatBuild(data, engine, rotation, rankProfile = 'tiers-v1') {
  const { player } = engine.state;
  const accessible = skills.getClassSkills(engine.state, { data });
  const byId = new Map(accessible.map((skill) => [skill.id, skill]));
  // The historical late-field comparison bought 15 base mastery ranks.
  // Preserve that split, then either leave the excess advanced points in
  // the real pool (bank) or allow later priorities to spend them (spend).
  // No synthetic rank or refund. Both paths still go through rankSkill.
  const mastery = skill => skill.passiveStats?.damageFloor > 0 && Object.keys(skill.passiveStats).length === 1;
  const base = accessible.find(skill => mastery(skill) && skill.owner === player.classId);
  const cap = DAMAGE_FLOOR_MAX_PERCENT - DAMAGE_FLOOR_BASE_PERCENT;
  let reserved = 0;
  // Reserve the scarce base points for the chosen branch before filling passives.
  // Discover alternatives through the same prerequisite tests as rankSkill.
  function invest(id, goal, path = []) {
    const skill = byId.get(id);
    if (!skill || path.includes(id) || engine.state.skills[id] >= goal) return;
    const pool = skills.getSkillPoolId(engine.state, skill);
    const advanced = pool === 'advancedSkillPoints';
    const canInvest = () => player[pool] > (advanced ? reserved : 0);
    if (!canInvest()) return;
    if (!skills.skillUnlocked(engine.state, skill)) {
      for (const requirement of skill.prerequisites) {
        if (skills.prerequisiteMet(engine.state, requirement) || skills.skillUnlocked(engine.state, skill)) continue;
        if (requirement.any && skill.prerequisites.some((p) => p.any && skills.prerequisiteMet(engine.state, p))) continue;
        const candidates = requirement.anyOf || [requirement.skillId];
        const choice = rotation.find((candidate) => candidates.includes(candidate)) || candidates[0];
        invest(choice, requirement.rank || 1, path.concat(id));
      }
    }
    let target = Math.min(goal, skill.maxRank);
    if (rankProfile !== 'tiers-v1' && advanced && base && mastery(skill)) {
      const room = cap - Math.min(15, base.maxRank) * base.passiveStats.damageFloor;
      const limit = Math.max(0, Math.ceil(room / skill.passiveStats.damageFloor));
      if (rankProfile === 'bank-v1' && skills.skillUnlocked(engine.state, skill)) {
        reserved = Math.max(reserved, Math.min(player[pool], target - limit));
      }
      target = Math.min(target, limit);
    }
    while (canInvest() && engine.state.skills[id] < target && skills.skillUnlocked(engine.state, skill)) {
      if (!engine.rankSkill(id)) break;
    }
  }
  const priorities = [...new Set([
    ...accessible.filter((s) => s.primaryTraining).map((s) => s.id),
    ...rotation, ...accessible.map((s) => s.id)
  ])];
  for (const rank of [1, 3, 5, 10, 15, 20]) for (const id of priorities) invest(id, rank);
  return accessible;
}

function getCombatRotation(classId, primary, rotation, profile) {
  if (profile === 'first-ready') return rotation;
  if (profile === 'beginner') return [primary];
  const extra = {
    fighter: ['fighter_guard'], mage: ['mage_mana_shield'],
    guardian: ['guardian_oath_barrier'], duelist: ['fighter_guard'],
    fireMage: ['mage_mana_shield'], runeMage: ['mage_mana_shield'], stormMage: ['mage_mana_shield']
  };
  const ordered = {
    duelist: ['duelist_rallying_flourish', 'fighter_momentum_burst', 'fighter_ground_slam', 'fighter_power_break'],
    guardian: ['guardian_retaliation_wave', 'guardian_verdict'],
    berserker: ['berserker_last_stand', 'berserker_crimson_recovery'],
    stormMage: ['storm_mage_stormfront', 'mage_energy_release', 'mage_spell_mark'],
    sniper: ['sniper_eagle_eye', 'sniper_execution_shot', 'sniper_one_perfect_shot', 'sniper_weak_point_mark'],
    beastArcher: ['beast_archer_pack_call', 'archer_focused_volley'],
    runeMage: ['rune_mage_rune_circle', 'rune_mage_rune_detonation', 'rune_mage_grand_inscription']
  };
  return [...new Set([...(extra[classId] || []), ...(ordered[classId] || []), ...rotation, primary])];
}

function shouldCast(engine, loadout, id, target, dx, dy) {
  if (id === 'fire_mage_heat_vent' && Math.hypot(Math.abs(dx) - 138, dy) > 150 + Number(engine.state.skills[id] || 0) * 3) return false;
  const { skillProfile, classId } = loadout;
  if (skillProfile === 'first-ready' || skillProfile === 'beginner') return true;
  const player = engine.state.player;
  const hp = player.hp / engine.getStats().maxHp;
  const resource = player.resource;
  const optimized = skillProfile === 'optimized';
  const boss = engine.isBossSkillTarget(target);
  const targetHp = target.hp / target.maxHp;
  const marked = target.marked > 0;
  switch (id) {
    case 'mage_mana_shield': return hp < 0.72 && player.mp > 2 * loadout.attackMpReserve;
    case 'fighter_guard': return hp < 0.72;
    case 'fighter_momentum_burst':
      if (classId === 'duelist') {
        const state = player.classMechanics;
        return state.duelistTempoExpiresAt > Date.now() / 1000 && state.duelistTempo >= (boss && optimized ? 4 : 2);
      }
      return resource >= 45;
    case 'fighter_power_break': return boss || target.elite || targetHp > 0.5;
    case 'mage_energy_release': return resource >= 40 && (marked || classId === 'stormMage' || !optimized && resource >= 90);
    case 'archer_focused_volley': return marked && resource >= 40;
    case 'archer_marked_shot': return !marked;
    case 'guardian_oath_barrier': return hp < 0.6 && !player.shield && resource >= 45;
    case 'guardian_impact_guard': return !player.shield;
    case 'guardian_retaliation_wave': return resource >= 45 && (!boss || resource < 90);
    case 'guardian_verdict': return resource >= (boss ? 90 : 45);
    case 'berserker_last_stand': return hp < 0.45 || boss && hp < 0.7 && resource >= 70;
    case 'berserker_crimson_recovery': return hp < 0.75;
    case 'fire_mage_inferno_burst': return target.burning > 0 && resource >= 55;
    case 'fire_mage_heat_vent': return resource >= 25 && (!target.burning || resource >= 80);
    case 'fire_mage_wildfire': return target.burning > 0;
    case 'rune_mage_rune_detonation': return (target.runeLinked > 0 || marked) && resource >= 40;
    case 'sniper_execution_shot': return targetHp <= 0.35;
    case 'sniper_one_perfect_shot': return target.weakPoint > 0 && resource >= 50;
    case 'sniper_weak_point_mark': return !target.weakPoint;
    case 'trapper_detonate': return resource >= 40 && engine.getActiveTraps(Date.now() / 1000)
      .some((object) => engine.findEnemiesNear(object.x, object.y, object.r + 60, { limit: 1 }).length);
    case 'beast_archer_pack_call': return resource >= 40 && (hp < 0.82 || player.mp < engine.getStats().maxMp * 0.6);
    default: return true;
  }
}

function attemptCombatSkill(engine, loadout, target, dx, dy) {
  const player = engine.state.player;
  if (engine.pendingSkillActions?.length) return true;
  for (const id of loadout.rotation) {
    if (!(engine.state.skills[id] > 0) || player.skillCooldowns[id] > Date.now() / 1000) continue;
    if (!shouldCast(engine, loadout, id, target, dx, dy)) continue;
    if (engine.useSkill(id, { silent: true, suppressCombatEmit: true })) return true;
  }
  return false;
}

module.exports = { COMBAT_SEEDS, COMBAT_PROFILES, getCombatProfile, rankCombatBuild, getCombatRotation, shouldCast, attemptCombatSkill };
