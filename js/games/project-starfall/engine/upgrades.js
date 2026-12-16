(function initProjectStarfallEngineUpgrades(global) {
  'use strict';

  const CoreIds = (typeof require === 'function' ? require('../core/ids.js') : null) || global.ProjectStarfallCore || {};
  const normalizeId = CoreIds.normalizeId || function normalizeIdFallback(value) {
    return String(value || '').trim();
  };

  function getUpgradeRangeIndex(upgradeLevel) {
    const level = Number(upgradeLevel) || 0;
    if (level <= 5) return 0;
    if (level <= 10) return 1;
    if (level <= 15) return 2;
    return 3;
  }

  function getUpgradeDustCost(upgradeLevel, data) {
    const rangeIndex = getUpgradeRangeIndex(upgradeLevel);
    const sourceData = data || {};
    const costs = Array.isArray(sourceData.UPGRADE_DUST_COST_BY_RANGE) ? sourceData.UPGRADE_DUST_COST_BY_RANGE : [];
    return Math.max(1, Math.floor(Number(costs[rangeIndex]) || (1 + Math.floor((Number(upgradeLevel) || 0) / 4))));
  }

  function getUpgradeFailureSalvageDust(cost) {
    return Math.max(1, Math.floor(Math.max(1, Number(cost || 1)) / 2));
  }

  function getUpgradeAideDefinition(aideId, data) {
    const id = normalizeId(aideId);
    const sourceData = data || {};
    return (sourceData.UPGRADE_AIDES || []).find((aide) => normalizeId(aide && (aide.id || aide.materialId)) === id) || null;
  }

  function normalizeUpgradeAideIds(aideIds, data) {
    const selected = Array.isArray(aideIds) ? aideIds : Object.values(aideIds || {});
    const byType = {};
    selected.forEach((aideId) => {
      const aide = getUpgradeAideDefinition(aideId, data);
      if (aide && aide.type && !byType[aide.type]) byType[aide.type] = aide.materialId || aide.id;
    });
    return Object.values(byType);
  }

  function getUpgradeAides(aideIds, data) {
    return normalizeUpgradeAideIds(aideIds, data)
      .map((aideId) => getUpgradeAideDefinition(aideId, data))
      .filter(Boolean);
  }

  function getUpgradeSuccessBonus(aides) {
    return (aides || []).reduce((sum, aide) => sum + Math.max(0, Number(aide.successBonus || 0)), 0);
  }

  function getUpgradeEnhancementBonus(aides) {
    return (aides || []).reduce((sum, aide) => sum + Math.max(0, Math.floor(Number(aide.successUpgradeBonus || 0) || 0)), 0);
  }

  function hasUpgradeDestroyProtection(aides) {
    return (aides || []).some((aide) => !!aide.protectsDestroy);
  }

  function getModifiedUpgradeOutcomes(upgradeLevel, aideIds, data) {
    const rangeIndex = getUpgradeRangeIndex(upgradeLevel);
    const sourceData = data || {};
    const aides = getUpgradeAides(aideIds, sourceData);
    const outcomes = (sourceData.UPGRADE_OUTCOMES || []).map((outcome) => Object.assign({}, outcome, {
      weight: Math.max(0, Number(outcome.weightByRange && outcome.weightByRange[rangeIndex]) || 0)
    }));
    const totalWeight = outcomes.reduce((sum, outcome) => sum + outcome.weight, 0);
    const successBonusWeight = totalWeight * getUpgradeSuccessBonus(aides) / 100;
    if (successBonusWeight > 0) {
      const success = outcomes.find((outcome) => outcome.id === 'success');
      const penalties = outcomes.filter((outcome) => outcome.id !== 'success' && outcome.weight > 0);
      const penaltyTotal = penalties.reduce((sum, outcome) => sum + outcome.weight, 0);
      const applied = Math.min(successBonusWeight, penaltyTotal);
      if (success && applied > 0 && penaltyTotal > 0) {
        success.weight += applied;
        penalties.forEach((outcome) => {
          outcome.weight = Math.max(0, outcome.weight - applied * (outcome.weight / penaltyTotal));
        });
      }
    }
    return outcomes.filter((outcome) => outcome.weight > 0);
  }

  function upgradeHasDestroyChance(upgradeLevel, aideIds, data) {
    return getModifiedUpgradeOutcomes(upgradeLevel, aideIds, data)
      .some((outcome) => outcome.id === 'destroy' && Number(outcome.weight || 0) > 0);
  }

  // Use the same plan for previews and commits. Pity belongs to this item at this rank.
  function createUpgradePlan(item, aideIds, data, highRisk) {
    const level = Math.max(0, Math.floor(Number(item && item.upgrade) || 0));
    const rangeIndex = getUpgradeRangeIndex(level);
    const remaining = data.MAX_GEAR_UPGRADE - level;
    if (remaining <= 0) return { maxed: true, rangeIndex, cost: 0, outcomes: [], aides: [], successLevels: 0 };
    const canRisk = upgradeHasDestroyChance(level, [], data);
    const risky = highRisk === true && canRisk;
    const failures = Number(item && item.upgradeFailureRank) === level
      ? Math.min(5, Math.max(0, Math.floor(Number(item.upgradeFailures) || 0))) : 0;
    const guaranteed = level < 5 || (!risky && failures >= 5);
    const baseGain = risky ? 2 : 1;
    const aides = getUpgradeAides(aideIds, data).filter((aide) =>
      (!aide.protectsDestroy || risky) && (!aide.successBonus || !guaranteed) &&
      (!aide.successUpgradeBonus || remaining > baseGain));
    const weights = getModifiedUpgradeOutcomes(level, [], data);
    const weight = (id) => (weights.find((outcome) => outcome.id === id) || {}).weight || 0;
    const destroy = risky ? weight('destroy') : 0;
    const success = guaranteed ? 100 : Math.min(100 - destroy, weight('success') + getUpgradeSuccessBonus(aides) + (risky ? 15 : 0));
    const chance = { success, fail: 100 - success - destroy, destroy };
    const floor = Math.min(15, Math.floor(level / 5) * 5);
    const failLevel = risky ? Math.max(floor, level - 1) : level;
    const protectedGear = hasUpgradeDestroyProtection(aides);
    const cost = getUpgradeDustCost(level, data);
    const successLevels = Math.min(remaining, baseGain + getUpgradeEnhancementBonus(aides));
    const outcomes = data.UPGRADE_OUTCOMES.filter((outcome) => chance[outcome.id] > 0)
      .map((outcome) => Object.assign({}, outcome, {
        weight: chance[outcome.id], chance: chance[outcome.id],
        label: outcome.id === 'destroy' && protectedGear ? 'Protected' : outcome.label,
        resultLevel: outcome.id === 'success' ? level + successLevels
          : outcome.id === 'destroy' && !protectedGear ? null : failLevel
      }));
    return {
      maxed: false, canRisk, highRisk: risky, guaranteed, failures, floor, failLevel, successLevels,
      rangeIndex, cost, salvageDust: getUpgradeFailureSalvageDust(cost), aides, outcomes
    };
  }

  const api = {
    createUpgradePlan,
    getUpgradeRangeIndex,
    getUpgradeDustCost,
    getUpgradeFailureSalvageDust,
    getUpgradeAideDefinition,
    normalizeUpgradeAideIds,
    getUpgradeAides,
    getUpgradeSuccessBonus,
    getUpgradeEnhancementBonus,
    hasUpgradeDestroyProtection,
    getModifiedUpgradeOutcomes,
    upgradeHasDestroyChance
  };

  const modules = global.ProjectStarfallEngineModules || {};
  modules.upgrades = Object.assign({}, modules.upgrades || {}, api);
  global.ProjectStarfallEngineModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
