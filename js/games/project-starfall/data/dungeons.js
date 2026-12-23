(function initProjectStarfallDataDungeons(global) {
  'use strict';

  const DUNGEONS = Object.freeze([
    Object.freeze({
      id: 'bramble_depths',
      name: 'Bramble Depths',
      summary: 'Defeat Brambleking to finish. The canopy bonus is optional.',
      focus: Object.freeze({ id: 'clear_adds', name: 'Clear the canopy', goal: 5, summary: 'Defeat 5 adds before Brambleking falls.' }),
      mapId: 'brambleDepths',
      levelRequirement: 25,
      recommendedPartySize: 4,
      bossId: 'brambleking',
      requiresAdvancedClass: true,
      rewards: Object.freeze({ xp: 360, currency: 180, materials: Object.freeze({ upgradeDust: 5, gelDrop: 2 }) })
    }),
    Object.freeze({
      id: 'emberjaw_lair',
      name: 'Emberjaw Lair',
      summary: 'Watch the furnace vents as the golem heats up.',
      focus: Object.freeze({ id: 'spatial_control', name: 'Cool the furnace', goal: 2, summary: 'Answer 2 furnace vent calls.' }),
      mapId: 'emberjawLair',
      levelRequirement: 25,
      recommendedPartySize: 4,
      bossId: 'emberjawGolem',
      requiresAdvancedClass: true,
      rewards: Object.freeze({ xp: 420, currency: 220, materials: Object.freeze({ upgradeDust: 6, upgradeCatalyst: 1 }) })
    }),
    Object.freeze({
      id: 'gearworks_vault',
      name: 'Gearworks Vault',
      summary: 'Quarry Colossus clears the Vault. Clockwork Titan is optional until reset. For the bonus, break either boss twice or each once before the clear.',
      focus: Object.freeze({ id: 'break_boss', name: 'Crack the plating', goal: 2, summary: 'Trigger 2 boss breaks across the vault.' }),
      mapId: 'gearworksVault',
      levelRequirement: 35,
      recommendedPartySize: 4,
      bossId: 'quarryColossus',
      bossIds: Object.freeze(['clockworkTitan', 'quarryColossus']),
      requiresAdvancedClass: true,
      rewards: Object.freeze({ xp: 620, currency: 320, materials: Object.freeze({ upgradeDust: 8, upgradeCatalyst: 3 }) })
    }),
    Object.freeze({
      id: 'rimewarden_sanctum',
      name: 'Rimewarden Sanctum',
      focus: Object.freeze({ id: 'swift_clear', name: 'Outrun the whiteout', goal: 240, summary: 'Defeat Rimewarden within 4 minutes.' }),
      summary: 'A Frostfen dungeon built around slick footing, frost flyers, and Rimewarden arena control.',
      mapId: 'rimewardenSanctum',
      levelRequirement: 58,
      recommendedPartySize: 4,
      bossId: 'rimewarden',
      requiresAdvancedClass: true,
      rewards: Object.freeze({ xp: 760, currency: 380, materials: Object.freeze({ upgradeDust: 9, upgradeCatalyst: 3, refinementCore: 1 }) })
    })
  ]);

  const api = {
    DUNGEONS
  };

  const modules = global.ProjectStarfallDataModules || {};
  modules.dungeons = Object.assign({}, modules.dungeons || {}, api);
  global.ProjectStarfallDataModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
