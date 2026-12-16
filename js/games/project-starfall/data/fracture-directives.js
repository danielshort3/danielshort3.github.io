(function initProjectStarfallDataFractureDirectives(global) {
  'use strict';

  const FRACTURE_DIRECTIVE_SEASON_ID = 'beta_foundations';
  const FRACTURE_DIRECTIVE_MAX_STABILIZATION = 3;
  const FRACTURE_DIRECTIVE_REWARDS = Object.freeze({
    currency: 300,
    starTokens: 180,
    materials: Object.freeze({
      upgradeDust: 10,
      upgradeCatalyst: 1
    })
  });
  const GREENROOT_ATLAS_ROUTE = Object.freeze([
    'greenrootMeadow',
    'thornpathThicket',
    'banditRidgeCamp',
    'brambleDepths'
  ]);
  const GREENROOT_STABILIZATION = Object.freeze({
    kind: 'atlasVisual',
    visualOnly: true,
    maxSeals: FRACTURE_DIRECTIVE_MAX_STABILIZATION,
    label: 'Greenroot relay stabilization'
  });

  function expedition(id, name, summary, playstyle, areaId, routeId, minLevel, estimatedMinutes, objectives) {
    const mapIds = Object.freeze([...new Set(objectives.map((objective) => objective.mapId))]);
    return Object.freeze({
      id, name, summary, playstyle, areaId, routeId, minLevel, estimatedMinutes, mapIds,
      stageMinutes: playstyle === 'forgeHunt' ? '10–14' : '15–17',
      seasonId: FRACTURE_DIRECTIVE_SEASON_ID,
      requiredMapIds: mapIds,
      requiredDungeonIds: Object.freeze(objectives.map((objective) => objective.dungeonId).filter(Boolean)),
      objectives: Object.freeze(objectives.map((objective) => Object.freeze({
        ...objective, id: `directive_${id}_${objective.mapId}_${objective.type}`
      }))),
      rewards: FRACTURE_DIRECTIVE_REWARDS,
      stabilization: Object.freeze({
        ...GREENROOT_STABILIZATION,
        label: `${name.split(' ')[0]} relay stabilization`
      })
    });
  }

  const FRACTURE_DIRECTIVES = Object.freeze([
    Object.freeze({
      id: 'greenroot_relay_survey',
      seasonId: FRACTURE_DIRECTIVE_SEASON_ID,
      name: 'Greenroot Relay Survey',
      summary: 'Recalibrate the forest relay by reading enemy pressure across each surviving Greenroot approach.',
      playstyle: 'fieldSurvey',
      areaId: 'greenroot',
      routeId: 'forest',
      minLevel: 25,
      estimatedMinutes: 75.6,
      mapIds: GREENROOT_ATLAS_ROUTE,
      requiredMapIds: Object.freeze(['greenrootMeadow', 'thornpathThicket', 'banditRidgeCamp']),
      objectives: Object.freeze([
        Object.freeze({ id: 'directive_greenroot_meadow_survey', type: 'defeat', mapId: 'greenrootMeadow', count: 72, label: 'Defeat 72 enemies in Starfall Verge' }),
        Object.freeze({ id: 'directive_greenroot_thornpath_survey', type: 'defeat', mapId: 'thornpathThicket', count: 72, label: 'Defeat 72 enemies in Thornpath Thicket' }),
        Object.freeze({ id: 'directive_greenroot_ridge_survey', type: 'defeat', mapId: 'banditRidgeCamp', count: 72, label: 'Defeat 72 enemies in Bandit Ridge Camp' })
      ]),
      rewards: FRACTURE_DIRECTIVE_REWARDS,
      stabilization: GREENROOT_STABILIZATION
    }),
    Object.freeze({
      id: 'greenroot_echo_breach',
      seasonId: FRACTURE_DIRECTIVE_SEASON_ID,
      name: 'Bramble Echo Breach',
      summary: 'Break repeated Brambleking echoes so the relay can learn and seal the crown resonance.',
      playstyle: 'bossBreach',
      areaId: 'greenroot',
      routeId: 'forest',
      minLevel: 25,
      estimatedMinutes: 70,
      mapIds: GREENROOT_ATLAS_ROUTE,
      requiredMapIds: Object.freeze(['brambleDepths']),
      objectives: Object.freeze([
        Object.freeze({ id: 'directive_greenroot_bramble_breach', type: 'defeatBoss', bossId: 'brambleking', count: 7, label: 'Defeat 7 Brambleking echoes' })
      ]),
      rewards: FRACTURE_DIRECTIVE_REWARDS,
      stabilization: GREENROOT_STABILIZATION
    }),
    Object.freeze({
      id: 'greenroot_expedition_relay',
      seasonId: FRACTURE_DIRECTIVE_SEASON_ID,
      name: 'Bramble Depths Relay',
      summary: 'Escort five calibration runs through Bramble Depths and reopen its fractured expedition lane.',
      playstyle: 'dungeonExpedition',
      areaId: 'greenroot',
      routeId: 'forest',
      minLevel: 25,
      estimatedMinutes: 75,
      mapIds: GREENROOT_ATLAS_ROUTE,
      requiredMapIds: Object.freeze(['brambleDepths']),
      requiredDungeonIds: Object.freeze(['bramble_depths']),
      objectives: Object.freeze([
        Object.freeze({ id: 'directive_greenroot_depths_relay', type: 'dungeonComplete', dungeonId: 'bramble_depths', count: 5, label: 'Clear Bramble Depths 5 times' })
      ]),
      rewards: FRACTURE_DIRECTIVE_REWARDS,
      stabilization: GREENROOT_STABILIZATION
    }),
    expedition('rustcoil_salvage', 'Rustcoil Salvage', 'Clear both patrols, then raid Gearworks Vault. Each patrol and vault clear saves separately.',
      'salvage', 'rustcoil', 'ruins', 35, 76.5, [
        { type: 'defeat', mapId: 'rustcoilRuins', count: 45, label: 'Defeat 45 enemies in Rustcoil Ruins' },
        { type: 'defeat', mapId: 'orebackQuarry', count: 45, label: 'Defeat 45 enemies in Oreback Quarry' },
        { type: 'dungeonComplete', mapId: 'gearworksVault', dungeonId: 'gearworks_vault', count: 3, label: 'Clear Gearworks Vault 3 times' }
      ]),
    expedition('cinder_forge', 'Cinder Forge', 'Hunt the Hollow patrol, then bring down the golem in Emberjaw Lair.',
      'forgeHunt', 'cinder', 'cinder', 35, 74, [
        { type: 'defeat', mapId: 'cinderHollow', count: 40, label: 'Defeat 40 enemies in Cinder Hollow' },
        { type: 'defeatBoss', mapId: 'emberjawLair', bossId: 'emberjawGolem', count: 6, label: 'Defeat the Emberjaw Golem 6 times' }
      ]),
    expedition('frostfen_beacons', 'Frostfen Beacons', 'Visit three mountain beacons, clear each pass and reach the Sanctum.',
      'exploration', 'frostfen', 'frostfen', 58, 65.25, [
        { type: 'travel', mapId: 'ashglassPass', count: 1, label: 'Visit Ashglass Pass' },
        { type: 'defeat', mapId: 'ashglassPass', count: 45, label: 'Defeat 45 enemies in Ashglass Pass' },
        { type: 'travel', mapId: 'frostfenOutskirts', count: 1, label: 'Visit Frostfen Outskirts' },
        { type: 'defeat', mapId: 'frostfenOutskirts', count: 45, label: 'Defeat 45 enemies in Frostfen Outskirts' },
        { type: 'travel', mapId: 'glacierSpine', count: 1, label: 'Reach Glacier Spine' },
        { type: 'defeat', mapId: 'glacierSpine', count: 45, label: 'Defeat 45 enemies on Glacier Spine' },
        { type: 'dungeonComplete', mapId: 'rimewardenSanctum', dungeonId: 'rimewarden_sanctum', count: 1, label: 'Clear Rimewarden Sanctum' }
      ])
  ]);

  const api = {
    FRACTURE_DIRECTIVE_SEASON_ID,
    FRACTURE_DIRECTIVE_MAX_STABILIZATION,
    FRACTURE_DIRECTIVE_REWARDS,
    FRACTURE_DIRECTIVES
  };

  const modules = global.ProjectStarfallDataModules || {};
  modules.fractureDirectives = Object.assign({}, modules.fractureDirectives || {}, api);
  global.ProjectStarfallDataModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
