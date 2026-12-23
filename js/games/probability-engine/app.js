(() => {
  "use strict";

  const PE = window.ProbabilityEngine = window.ProbabilityEngine || {};
  const {
    SAVE_KEY,
    AUTOSAVE_MS,
    TICK_MS,
    LIVE_UI_REFRESH_MS,
    DECK_TEST_SAMPLES,
    MIN_DECK_SIZE,
    MAX_DECK_SIZE,
    PITY_LIMIT,
    BASE_STARTING_CASH,
    Big,
    RARITY_ORDER,
    RARITY_SCORE,
    SYMBOLS,
    PACK_RARITY_SYMBOLS,
    UPGRADE_DEFS,
    INGREDIENTS,
    BUFFS,
    RECIPES,
    SKILL_TREE
  } = PE;

  if (!Big || !SYMBOLS || !UPGRADE_DEFS || !RECIPES || !SKILL_TREE) {
    throw new Error("Probability Engine dependencies missing. Check script load order.");
  }

const dom = {
  body: document.body,
  stats: document.getElementById("stats"),
  moreStats: document.getElementById("more-stats"),
  reserveNotice: document.getElementById("reserve-notice"),
  recoveryButton: document.getElementById("recovery-spin-button"),
  workspaceTablist: document.querySelector(".workspace-tabs"),
  workspaceTabs: Array.from(document.querySelectorAll("[data-workspace-tab]")),
  workspacePanels: Array.from(document.querySelectorAll("[data-workspace-panel]")),
  selectedMachineTitle: document.getElementById("selected-machine-title"),
  eraText: document.getElementById("era-text"),
  spinButton: document.getElementById("spin-button"),
  autoButton: document.getElementById("auto-button"),
  buyMachineButton: document.getElementById("buy-machine-button"),
  gridWrapper: document.getElementById("grid-wrapper"),
  slotGrid: document.getElementById("slot-grid"),
  particles: document.getElementById("particles"),
  lockRow: document.getElementById("lock-row"),
  machineMeta: document.getElementById("machine-meta"),
  spinOutcomeTitle: document.getElementById("spin-outcome-title"),
  spinOutcomeDetail: document.getElementById("spin-outcome-detail"),
  spinResultStatus: document.getElementById("spin-result-status"),
  machineList: document.getElementById("machine-list"),
  deckList: document.getElementById("deck-list"),
  testDeck: document.getElementById("test-deck"),
  testRemove: document.getElementById("test-remove"),
  testAdd: document.getElementById("test-add"),
  testStatus: document.getElementById("test-status"),
  testResults: document.getElementById("test-results"),
  applyDeck: document.getElementById("apply-deck"),
  deckSummary: document.getElementById("deck-summary"),
  inventoryList: document.getElementById("inventory-list"),
  packCost: document.getElementById("pack-cost"),
  packOdds: document.getElementById("pack-odds"),
  packPreview: document.getElementById("pack-preview"),
  buyPackButton: document.getElementById("buy-pack-button"),
  upgradeList: document.getElementById("upgrade-list"),
  recipeList: document.getElementById("recipe-list"),
  ingredientShop: document.getElementById("ingredient-shop"),
  buffList: document.getElementById("buff-list"),
  prestigeGain: document.getElementById("prestige-gain"),
  prestigeButton: document.getElementById("prestige-button"),
  skillTree: document.getElementById("skill-tree"),
  eventLog: document.getElementById("event-log"),
  exportSaveButton: document.getElementById("export-save-button"),
  importSaveButton: document.getElementById("import-save-button"),
  importSaveInput: document.getElementById("import-save-input"),
  resetSaveButton: document.getElementById("reset-save-button"),
  saveStatus: document.getElementById("save-status"),
  offlineModal: document.getElementById("offline-modal"),
  offlineSummary: document.getElementById("offline-summary"),
  claimOfflineButton: document.getElementById("claim-offline-button")
};
let lastLiveUiRenderAt = 0;
let deckTest = null;
let replacingSave = false;
let lastFocusedBeforeOffline = null;
const reducedMotionQuery = typeof window.matchMedia === "function"
  ? window.matchMedia("(prefers-reduced-motion: reduce)")
  : { matches: false };

function prefersReducedMotion() {
  return Boolean(reducedMotionQuery.matches);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function randomInt(maxExclusive, random = Math.random) {
  return Math.floor(random() * maxExclusive);
}

function chooseWeighted(items) {
  const total = items.reduce((sum, item) => sum + item.weight, 0);
  if (total <= 0) {
    return items[0].value;
  }
  let target = Math.random() * total;
  for (const item of items) {
    target -= item.weight;
    if (target <= 0) {
      return item.value;
    }
  }
  return items[items.length - 1].value;
}

function formatBig(value, decimals = 2) {
  const big = Big.from(value);
  if (big.isZero()) {
    return "0";
  }
  const abs = big.abs();
  if (abs.e < 6) {
    const number = big.toNumber();
    if (Number.isFinite(number)) {
      const rounded = number.toLocaleString(undefined, {
        minimumFractionDigits: 0,
        maximumFractionDigits: 2
      });
      return rounded;
    }
  }
  return `${big.m.toFixed(decimals)}e${big.e}`;
}

function formatPercent(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`;
}

function formatSeconds(totalSeconds) {
  const seconds = Math.max(0, Math.floor(totalSeconds));
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  if (h > 0) {
    return `${h}h ${m}m ${s}s`;
  }
  if (m > 0) {
    return `${m}m ${s}s`;
  }
  return `${s}s`;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function getSymbolById(id) {
  return SYMBOLS[id];
}

function rarityClass(rarity) {
  return `rarity-${rarity.toLowerCase()}`;
}

function rarityScore(symbolId) {
  const symbol = getSymbolById(symbolId);
  return RARITY_SCORE[symbol.rarity] || 0;
}

function createDeckPreset(machineIndex) {
  if (machineIndex === 1) {
    return [
      "sheep", "sheep", "sprout", "sprout", "farmer",
      "coin", "coin", "gear", "wolf", "battery"
    ];
  }
  if (machineIndex === 2) {
    return [
      "gear", "gear", "battery", "battery", "magnet",
      "coin", "coal", "diamond", "reactor", "wolf"
    ];
  }
  return [
    "coal", "coal", "coin", "coin", "sheep",
    "sprout", "gear", "gear", "wolf", "battery"
  ];
}

function createStartingInventory() {
  return {
    coal: 3,
    coin: 3,
    sheep: 2,
    sprout: 2,
    gear: 2,
    battery: 1,
    wolf: 1,
    magnet: 1,
    farmer: 1,
    bomb: 1,
    diamond: 0,
    reactor: 0,
    chronos: 0,
    oracle: 0,
    singularity: 0
  };
}

function createMachineState(index, owned) {
  return {
    id: index,
    name: `Machine ${index + 1}`,
    owned,
    deck: createDeckPreset(index),
    grid: [],
    spinning: false,
    spinTimer: null,
    lastSpinAt: 0,
    lastReward: Big.zero(),
    averageWin: Big.from(9),
    patrons: index + 1,
    badLuck: 0,
    jackpotReady: false,
    lockedCols: [false, false, false, false],
    totalEarned: Big.zero(),
    totalSynergies: 0,
    lastOutcome: null
  };
}

function getOwnedMachineCount(state) {
  return state.machines.filter((machine) => machine.owned).length;
}

function getGridSize(state) {
  return state.skillTree.grid4 ? 4 : 3;
}

function ensureGrid(state, machine) {
  const size = getGridSize(state);
  const total = size * size;
  if (machine.grid.length !== total) {
    machine.grid = new Array(total).fill(machine.deck[0] || "coin");
  }
}

function startingCashAmount(state) {
  return Big.from(BASE_STARTING_CASH).mul(state.skillTree.startingCash ? 1.1 : 1);
}

function createInitialState(options = {}) {
  const machines = [
    createMachineState(0, true),
    createMachineState(1, false),
    createMachineState(2, false)
  ];

  const state = {
    version: 1,
    wallet: startingCashAmount({ skillTree: options.skillTree || { startingCash: false } }),
    influence: Big.zero(),
    shards: Big.zero(),
    chips: options.chips || 0,
    lifetimeCash: options.lifetimeCash ? Big.from(options.lifetimeCash) : Big.zero(),
    runCash: Big.zero(),
    totalSpins: 0,
    avgWin: Big.from(12),
    entropy: 0,
    autoSpin: false,
    selectedMachine: 0,
    upgrades: {
      spinSpeed: 0,
      luck: 0,
      autoRate: 0
    },
    ingredients: {
      copper: 0,
      herb: 0,
      neon: 0
    },
    buffs: {
      liquidLuckEnd: 0,
      overclockEnd: 0
    },
    skillTree: {
      startingCash: false,
      symbolLocking: false,
      grid4: false,
      ...(options.skillTree || {})
    },
    inventory: {
      ...createStartingInventory(),
      ...(options.legendaryInventory || {})
    },
    packPurchases: 0,
    logs: [],
    offline: {
      pendingGain: Big.zero(),
      awaySeconds: 0
    },
    lastTick: Date.now(),
    lastSave: Date.now(),
    machinePurchaseProgress: 1,
    machines
  };

  for (const machine of state.machines) {
    ensureGrid(state, machine);
    machine.grid = generateRandomGrid(state, machine, false);
  }

  return state;
}

function serializeMachine(machine) {
  return {
    id: machine.id,
    name: machine.name,
    owned: machine.owned,
    deck: machine.deck,
    grid: machine.grid,
    lastSpinAt: machine.lastSpinAt,
    lastReward: machine.lastReward.toArray(),
    averageWin: machine.averageWin.toArray(),
    patrons: machine.patrons,
    badLuck: machine.badLuck,
    jackpotReady: machine.jackpotReady,
    lockedCols: machine.lockedCols,
    totalEarned: machine.totalEarned.toArray(),
    totalSynergies: machine.totalSynergies,
    lastOutcome: machine.lastOutcome
  };
}

function deserializeMachine(raw, fallback) {
  const machine = {
    ...fallback,
    ...raw,
    id: fallback.id,
    name: fallback.name,
    links: null,
    deck: Array.isArray(raw.deck) ? raw.deck.filter((id) => Object.hasOwn(SYMBOLS, id)) : fallback.deck,
    grid: Array.isArray(raw.grid) ? raw.grid.filter((id) => Object.hasOwn(SYMBOLS, id)) : fallback.grid,
    lastReward: Big.from(raw.lastReward || fallback.lastReward),
    averageWin: Big.from(raw.averageWin || fallback.averageWin),
    totalEarned: Big.from(raw.totalEarned || fallback.totalEarned),
    lastOutcome: raw.lastOutcome && typeof raw.lastOutcome === "object"
      ? {
        synergyTotal: Number.isFinite(Number(raw.lastOutcome.synergyTotal))
          ? Math.max(0, Number(raw.lastOutcome.synergyTotal))
          : 0,
        topSynergies: String(raw.lastOutcome.topSynergies || "").slice(0, 300),
        jackpotActive: Boolean(raw.lastOutcome.jackpotActive)
      }
      : null,
    spinning: false,
    spinTimer: null
  };
  return machine;
}

function buildSavePayload(state) {
  return {
    version: state.version,
    wallet: state.wallet.toArray(),
    influence: state.influence.toArray(),
    shards: state.shards.toArray(),
    chips: state.chips,
    lifetimeCash: state.lifetimeCash.toArray(),
    runCash: state.runCash.toArray(),
    totalSpins: state.totalSpins,
    avgWin: state.avgWin.toArray(),
    entropy: state.entropy,
    autoSpin: state.autoSpin,
    selectedMachine: state.selectedMachine,
    upgrades: state.upgrades,
    ingredients: state.ingredients,
    buffs: state.buffs,
    skillTree: state.skillTree,
    inventory: state.inventory,
    packPurchases: state.packPurchases,
    logs: state.logs.slice(0, 60),
    machinePurchaseProgress: state.machinePurchaseProgress,
    machines: state.machines.map(serializeMachine),
    timestamp: Date.now()
  };
}

function saveGame(state) {
  if (replacingSave) return;
  try {
    const payload = buildSavePayload(state);
    localStorage.setItem(SAVE_KEY, JSON.stringify(payload));
    state.lastSave = Date.now();
  } catch (error) {
    console.error("Save failed", error);
  }
}

function loadGame() {
  const rawValue = localStorage.getItem(SAVE_KEY);
  if (!rawValue) {
    return createInitialState();
  }

  try {
    const parsed = JSON.parse(rawValue);
    const fallback = createInitialState();
    const state = {
      ...fallback,
      version: parsed.version || fallback.version,
      wallet: Big.from(parsed.wallet || fallback.wallet),
      influence: Big.from(parsed.influence || fallback.influence),
      shards: Big.from(parsed.shards || fallback.shards),
      chips: Number(parsed.chips || 0),
      lifetimeCash: Big.from(parsed.lifetimeCash || fallback.lifetimeCash),
      runCash: Big.from(parsed.runCash || fallback.runCash),
      totalSpins: Number(parsed.totalSpins || 0),
      avgWin: Big.from(parsed.avgWin || fallback.avgWin),
      entropy: Number(parsed.entropy || 0),
      autoSpin: Boolean(parsed.autoSpin),
      selectedMachine: Number(parsed.selectedMachine || 0),
      upgrades: {
        ...fallback.upgrades,
        ...(parsed.upgrades || {})
      },
      ingredients: {
        ...fallback.ingredients,
        ...(parsed.ingredients || {})
      },
      buffs: {
        ...fallback.buffs,
        ...(parsed.buffs || {})
      },
      skillTree: {
        ...fallback.skillTree,
        ...(parsed.skillTree || {})
      },
      inventory: {
        ...fallback.inventory,
        ...(parsed.inventory || {})
      },
      packPurchases: Number(parsed.packPurchases || 0),
      logs: Array.isArray(parsed.logs)
        ? parsed.logs.slice(0, 60).map((entry) => ({
          message: String(entry && entry.message ? entry.message : "").slice(0, 500),
          tone: ["good", "warn", "bad"].includes(entry && entry.tone) ? entry.tone : "warn"
        }))
        : [],
      machinePurchaseProgress: Number(parsed.machinePurchaseProgress || 1),
      machines: fallback.machines,
      offline: {
        pendingGain: Big.zero(),
        awaySeconds: 0
      }
    };

    if (Array.isArray(parsed.machines)) {
      for (let i = 0; i < state.machines.length; i += 1) {
        const fallbackMachine = state.machines[i];
        const rawMachine = parsed.machines[i];
        if (rawMachine) {
          state.machines[i] = deserializeMachine(rawMachine, fallbackMachine);
        }
      }
    }

    state.machines[0].owned = true;
    if (!state.machines[state.selectedMachine]?.owned) state.selectedMachine = 0;
    for (const machine of state.machines) {
      ensureGrid(state, machine);
    }

    const awaySeconds = Math.max(0, Math.floor((Date.now() - Number(parsed.timestamp || Date.now())) / 1000));
    state.offline = {
      pendingGain: estimateOfflineGain(state, awaySeconds),
      awaySeconds
    };

    state.lastTick = Date.now();
    return state;
  } catch (error) {
    console.error("Load failed", error);
    return createInitialState();
  }
}

function getUpgradeCost(type, state) {
  const definition = UPGRADE_DEFS[type];
  const level = state.upgrades[type] || 0;
  return Big.from(definition.base).mul(Big.from(definition.growth).pow(level));
}

function getPackCost(state) {
  return Big.from(34).mul(Big.from(1.17).pow(state.packPurchases));
}

function getMachineCost(index) {
  if (index === 1) {
    return Big.from(850);
  }
  if (index === 2) {
    return Big.from(19000);
  }
  return Big.zero();
}

function getSpinCost(state, machineIndex) {
  const size = getGridSize(state);
  const base = 5 + machineIndex * 2;
  const scale = size === 4 ? 1.7 : 1;
  return Big.from(base * scale);
}

// Machine 1 is always owned and has the lowest price in both grid sizes.
function canPurchase(state, cost) {
  return state.wallet.gte(cost.add(getSpinCost(state, 0)));
}

function needsRecovery(state) {
  return state.wallet.lt(getSpinCost(state, 0)) && !state.offline.pendingGain.gt(0)
    && !state.machines.some((machine) => machine.spinning);
}

function getSpinDelayMs(state) {
  const level = state.upgrades.spinSpeed || 0;
  const overclockMult = isBuffActive(state, "overclock") ? 0.7 : 1;
  const delay = 1150 * Math.pow(0.86, level) * overclockMult;
  return Math.max(130, Math.floor(delay));
}

function getAutoSpinIntervalMs(state) {
  const level = state.upgrades.autoRate || 0;
  const overclockMult = isBuffActive(state, "overclock") ? 0.75 : 1;
  const interval = 1050 * Math.pow(0.9, level) * overclockMult;
  return Math.max(220, Math.floor(interval));
}

function getLuckBias(state) {
  const base = 0.05 + (state.upgrades.luck || 0) * 0.04;
  const buff = isBuffActive(state, "liquidLuck") ? 0.15 : 0;
  return clamp(base + buff, 0, 0.85);
}

function getSynergyChance(state) {
  const base = 0.72 + (state.upgrades.luck || 0) * 0.02;
  const buff = isBuffActive(state, "liquidLuck") ? 0.2 : 0;
  const entropyPenalty = state.entropy * 0.09;
  return clamp(base + buff - entropyPenalty, 0.35, 0.98);
}

function isBuffActive(state, buffId) {
  const endKey = `${buffId}End`;
  return Number(state.buffs[endKey] || 0) > (state.sampleTime ?? Date.now());
}

function getBigWinThreshold(state, machine) {
  const base = Big.from(36 + machine.id * 14);
  const sizeBoost = getGridSize(state) === 4 ? 1.45 : 1;
  return base.mul(sizeBoost);
}

function advanceJackpot(state, machine, reward) {
  machine.badLuck = reward.gte(getBigWinThreshold(state, machine)) ? 0 : machine.badLuck + 1;
  if (machine.badLuck >= PITY_LIMIT) {
    machine.badLuck = 0;
    machine.jackpotReady = true;
  }
}

function getNeighbors(index, size) {
  const row = Math.floor(index / size);
  const col = index % size;
  const neighbors = [];
  if (row > 0) {
    neighbors.push(index - size);
  }
  if (row < size - 1) {
    neighbors.push(index + size);
  }
  if (col > 0) {
    neighbors.push(index - 1);
  }
  if (col < size - 1) {
    neighbors.push(index + 1);
  }
  return neighbors;
}

function drawFromDeck(state, machine, random) {
  if (machine.deck.length === 0) {
    return "coin";
  }
  const luckBias = getLuckBias(state);
  let selected = machine.deck[randomInt(machine.deck.length, random)];
  const checks = 1 + Math.floor(luckBias * 3);
  for (let i = 0; i < checks; i += 1) {
    const alternate = machine.deck[randomInt(machine.deck.length, random)];
    if (random() < luckBias && rarityScore(alternate) > rarityScore(selected)) {
      selected = alternate;
    }
  }
  return selected;
}

function generateRandomGrid(state, machine, jackpotActive, random = Math.random) {
  const size = getGridSize(state);
  const total = size * size;
  const grid = new Array(total);
  for (let i = 0; i < total; i += 1) {
    const col = i % size;
    const canLock = state.skillTree.symbolLocking && machine.lockedCols[col];
    if (canLock && machine.grid[i]) {
      grid[i] = machine.grid[i];
    } else {
      grid[i] = drawFromDeck(state, machine, random);
    }
  }

  if (jackpotActive) {
    const jackpotOptions = machine.deck.filter((id) => rarityScore(id) >= 2);
    const guaranteedSymbol = jackpotOptions.length > 0
      ? jackpotOptions[randomInt(jackpotOptions.length, random)]
      : "diamond";
    const replacements = Math.max(2, Math.floor(size / 2) + 1);
    for (let i = 0; i < replacements; i += 1) {
      grid[randomInt(total, random)] = guaranteedSymbol;
    }
  }

  return grid;
}

function createSynergyCounter() {
  return {
    records: {},
    total: 0,
    add(key, label, amount = 1) {
      if (!this.records[key]) {
        this.records[key] = {
          label,
          count: 0
        };
      }
      this.records[key].count += amount;
      this.total += amount;
    }
  };
}

function evaluateGrid(state, machine, grid, jackpotActive, random = Math.random, links = null) {
  const size = getGridSize(state);
  const chance = getSynergyChance(state);
  const triggers = (multiplier) => random() < clamp(chance * multiplier, 0, 1);
  const cells = grid.map((symbolId) => ({
    id: symbolId,
    removed: false,
    bombTriggered: false
  }));
  const synergies = createSynergyCounter();
  let bonus = 0;
  let bombExplosion = false;

  for (let i = 0; i < cells.length; i += 1) {
    const cell = cells[i];
    if (cell.removed) {
      continue;
    }
    const symbol = getSymbolById(cell.id);
    const neighbors = getNeighbors(i, size);

    if (symbol.id === "wolf") {
      for (const neighborIndex of neighbors) {
        const neighbor = cells[neighborIndex];
        if (neighbor.removed || neighbor.id !== "sheep") {
          continue;
        }
        if (triggers(1.02)) {
          neighbor.removed = true;
          links?.push([i, neighborIndex]);
          bonus += 12;
          synergies.add("wolf_sheep", "Wolf devoured Sheep", 1);
        }
      }
    }

    if (symbol.id === "farmer") {
      for (const neighborIndex of neighbors) {
        const neighbor = cells[neighborIndex];
        if (neighbor.removed || neighbor.id !== "sprout") {
          continue;
        }
        if (triggers(1.02)) {
          neighbor.removed = true;
          links?.push([i, neighborIndex]);
          bonus += 9;
          synergies.add("farmer_sprout", "Farmer harvested Sprout", 1);
        }
      }
    }

    if (symbol.id === "singularity") {
      for (const neighborIndex of neighbors) {
        const neighbor = cells[neighborIndex];
        if (neighbor.removed) {
          continue;
        }
        const target = getSymbolById(neighbor.id);
        if (target.rarity !== "Common") {
          continue;
        }
        if (triggers(1.1)) {
          neighbor.removed = true;
          links?.push([i, neighborIndex]);
          bonus += 20;
          synergies.add("singularity_consume", "Singularity consumed Common", 1);
        }
      }
    }

    if (symbol.id === "bomb" && !cell.bombTriggered) {
      const targets = [];
      for (const neighborIndex of neighbors) {
        const neighbor = cells[neighborIndex];
        if (neighbor.removed) {
          continue;
        }
        const targetSymbol = getSymbolById(neighbor.id);
        if (targetSymbol.rarity === "Legendary" || targetSymbol.id === "bomb") {
          continue;
        }
        targets.push(neighborIndex);
      }
      if (targets.length > 0 && triggers(1.06)) {
        cell.bombTriggered = true;
        bombExplosion = true;
        let blastValue = 0;
        for (const targetIndex of targets) {
          if (!cells[targetIndex].removed) {
            cells[targetIndex].removed = true;
            links?.push([i, targetIndex]);
            blastValue += getSymbolById(cells[targetIndex].id).value * 1.5 + 3;
          }
        }
        bonus += blastValue;
        synergies.add("bomb_blast", "Bomb blast chain", targets.length);
      }
    }
  }

  let payout = 0;
  for (let i = 0; i < cells.length; i += 1) {
    const cell = cells[i];
    if (cell.removed) {
      continue;
    }

    const symbol = getSymbolById(cell.id);
    let mult = 1;
    const neighbors = getNeighbors(i, size);

    for (const neighborIndex of neighbors) {
      const neighbor = cells[neighborIndex];
      if (neighbor.removed) {
        continue;
      }
      const neighborSymbol = getSymbolById(neighbor.id);

      const previous = synergies.total;
      if (symbol.id === "coal" && neighborSymbol.id === "gear" && triggers(0.98)) {
        mult += 0.35;
        synergies.add("coal_gear", "Coal + Gear", 1);
      }

      if (symbol.id === "coin" && neighborSymbol.id === "magnet" && triggers(0.98)) {
        mult += 0.45;
        synergies.add("coin_magnet", "Coin + Magnet", 1);
      }

      if (symbol.id === "diamond" && neighborSymbol.id === "magnet" && triggers(1.03)) {
        mult += 0.7;
        synergies.add("diamond_magnet", "Diamond resonance", 1);
      }

      if (symbol.id === "reactor" && neighborSymbol.id === "battery" && triggers(1.05)) {
        mult += 0.6;
        synergies.add("reactor_battery", "Reactor charged", 1);
      }

      if (symbol.id === "sheep" && neighborSymbol.id === "farmer" && triggers(0.96)) {
        mult += 0.32;
        synergies.add("sheep_farmer", "Farm loop", 1);
      }

      if (symbol.id === "oracle" && RARITY_SCORE[neighborSymbol.rarity] >= 2 && triggers(0.95)) {
        mult += 0.25;
        synergies.add("oracle_future", "Oracle foresight", 1);
      }

      if (symbol.id === "chronos" && neighborSymbol.tags.includes("Multiplier") && triggers(0.95)) {
        mult += 0.28;
        synergies.add("chronos_phase", "Chronos phase shift", 1);
      }
      if (synergies.total > previous) links?.push([i, neighborIndex]);
    }

    payout += symbol.value * mult;
  }

  let reward = Big.from(payout + bonus);
  const efficiency = synergies.total / Math.max(1, cells.length);
  reward = reward.mul(1 + efficiency * 0.95);

  if (jackpotActive) {
    reward = reward.mul(2.6).add(50);
  }

  if (isBuffActive(state, "liquidLuck")) {
    reward = reward.mul(1.08);
  }

  reward = reward.mul(Math.max(0.05, 1 - state.entropy));

  const influenceGain = reward.mul(machine.patrons * (0.008 + efficiency * 0.012));

  return {
    reward,
    influenceGain,
    synergies,
    bombExplosion,
    efficiency,
    jackpotActive
  };
}

function machineCanSpin(state, machineIndex) {
  const machine = state.machines[machineIndex];
  if (!machine || !machine.owned || machine.spinning) {
    return false;
  }
  if (machine.deck.length < MIN_DECK_SIZE) {
    return false;
  }
  const cost = getSpinCost(state, machineIndex);
  return state.wallet.gte(cost);
}

function runSpin(state, machineIndex, isAuto = false) {
  const machine = state.machines[machineIndex];
  if (!machine || !machine.owned || machine.spinning) {
    return;
  }

  if (machine.deck.length < MIN_DECK_SIZE) {
    if (!isAuto) {
      addLog(state, "Deck too small. Keep at least 10 symbols.", "warn");
    }
    return;
  }

  const cost = getSpinCost(state, machineIndex);
  if (!state.wallet.gte(cost)) {
    if (!isAuto) {
      addLog(state, "Insufficient Credits for spin cost.", "bad");
    }
    return;
  }

  state.wallet = state.wallet.sub(cost);
  machine.spinning = true;
  machine.lastSpinAt = Date.now();
  if (state.selectedMachine === machineIndex) {
    dom.spinResultStatus.textContent = `${machine.name} spinning.`;
    renderGrid(state);
    renderOutcomeSummary(state);
  }
  renderLiveUi(state, true);

  const jackpotNow = machine.jackpotReady;
  machine.jackpotReady = false;

  machine.spinTimer = setTimeout(() => {
    const finalGrid = generateRandomGrid(state, machine, jackpotNow);
    machine.grid = finalGrid;
    const links = [];
    const result = evaluateGrid(state, machine, finalGrid, jackpotNow, Math.random, links);
    machine.links = links;
    machine.spinning = false;

    machine.lastReward = result.reward;
    machine.averageWin = machine.averageWin.mul(0.88).add(result.reward.mul(0.12));
    machine.totalEarned = machine.totalEarned.add(result.reward);
    machine.totalSynergies += result.synergies.total;

    state.wallet = state.wallet.add(result.reward);
    state.influence = state.influence.add(result.influenceGain);
    state.runCash = state.runCash.add(result.reward);
    state.lifetimeCash = state.lifetimeCash.add(result.reward);
    state.avgWin = state.avgWin.mul(0.92).add(result.reward.mul(0.08));
    state.totalSpins += 1;

    if (result.efficiency > 0.1) {
      state.entropy = Math.max(0, state.entropy - result.efficiency * 0.0012);
    }

    advanceJackpot(state, machine, result.reward);
    if (machine.jackpotReady) {
      addLog(state, `${machine.name} entered Jackpot Mode.`, "good");
    }

    const topSynergies = Object.values(result.synergies.records)
      .sort((a, b) => b.count - a.count)
      .slice(0, 2)
      .map((entry) => `${entry.label} x${entry.count}`)
      .join(", ");

    machine.lastOutcome = {
      synergyTotal: result.synergies.total,
      topSynergies,
      jackpotActive: result.jackpotActive
    };

    if (result.jackpotActive) {
      addLog(state, `${machine.name} hit Jackpot Mode for ${formatBig(result.reward)} Credits.`, "good");
    } else {
      addLog(
        state,
        `${machine.name} paid ${formatBig(result.reward)} (${result.synergies.total} synergies${topSynergies ? `: ${topSynergies}` : ""}).`,
        result.reward.gte(cost.mul(2.2)) ? "good" : "warn"
      );
    }

    if (state.selectedMachine === machineIndex) {
      if (result.jackpotActive) {
        spawnFloatingText("JACKPOT", "#ffd166");
        spawnParticles(20, "#ffd166");
      }
      if (result.bombExplosion) {
        triggerBoardShake();
        spawnParticles(18, "#ff8a3d");
      } else if (result.synergies.total > 0) {
        spawnParticles(9, "#6efacc");
      }
      const synergyMessage = result.synergies.total > 0
        ? `${result.synergies.total} synergy activations${topSynergies ? `: ${topSynergies}` : ""}`
        : "no synergy activations";
      dom.spinResultStatus.textContent = `${machine.name} paid ${formatBig(result.reward)} Credits with ${synergyMessage}.`;
    }

    renderSpinOutcomeUi(state, machine.id);
  }, prefersReducedMotion() ? 80 : getSpinDelayMs(state));
}

function getPackWeights(state) {
  const luckLevel = state.upgrades.luck || 0;
  const common = Math.max(20, 80 - luckLevel * 3);
  const rare = 15 + luckLevel * 2;
  const epic = 5 + luckLevel * 0.9;
  const legendary = Math.max(0, (luckLevel - 6) * 0.45);
  return {
    Common: common,
    Rare: rare,
    Epic: epic,
    Legendary: legendary
  };
}

function openSymbolPack(state) {
  const cost = getPackCost(state);
  if (!canPurchase(state, cost)) {
    addLog(state, "Keep enough Credits for one spin on Machine 1.", "warn");
    return;
  }

  state.wallet = state.wallet.sub(cost);
  state.packPurchases += 1;
  const weights = getPackWeights(state);
  const gains = [];

  for (let i = 0; i < 3; i += 1) {
    const rarity = chooseWeighted([
      { value: "Common", weight: weights.Common },
      { value: "Rare", weight: weights.Rare },
      { value: "Epic", weight: weights.Epic },
      { value: "Legendary", weight: weights.Legendary }
    ]);
    const pool = PACK_RARITY_SYMBOLS[rarity];
    const symbolId = pool[randomInt(pool.length)];
    state.inventory[symbolId] = (state.inventory[symbolId] || 0) + 1;
    gains.push(symbolId);
  }

  const summary = gains.map((id) => getSymbolById(id).name).join(", ");
  dom.packPreview.textContent = `Pack opened: ${summary}`;

  if (gains.some((id) => getSymbolById(id).rarity === "Legendary")) {
    addLog(state, `Pack spike: ${summary}`, "good");
    spawnFloatingText("LEGENDARY", "#ffbe55");
    spawnParticles(16, "#ffbe55");
  } else {
    addLog(state, `Pack opened: ${summary}`, "warn");
  }

  saveGame(state);
  renderAll(state);
}

function buyUpgrade(state, upgradeId) {
  const cost = getUpgradeCost(upgradeId, state);
  if (!canPurchase(state, cost)) {
    addLog(state, "Keep enough Credits for one spin on Machine 1.", "warn");
    return;
  }

  state.wallet = state.wallet.sub(cost);
  state.upgrades[upgradeId] += 1;
  addLog(state, `${UPGRADE_DEFS[upgradeId].label} upgraded to Lv.${state.upgrades[upgradeId]}.`, "good");
  saveGame(state);
  renderAll(state);
}

function buyMachine(state, machineIndex) {
  const machine = state.machines[machineIndex];
  if (!machine || machine.owned) {
    return;
  }

  if (machineIndex > 0 && !state.machines[machineIndex - 1].owned) {
    addLog(state, "Previous machine must be purchased first.", "warn");
    return;
  }

  const cost = getMachineCost(machineIndex);
  if (!canPurchase(state, cost)) {
    addLog(state, "Keep enough Credits for one spin on Machine 1.", "warn");
    return;
  }

  state.wallet = state.wallet.sub(cost);
  machine.owned = true;
  machine.deck = createDeckPreset(machineIndex);
  ensureGrid(state, machine);
  machine.grid = generateRandomGrid(state, machine, false);
  machine.patrons = machineIndex + 1;
  state.machinePurchaseProgress = Math.max(state.machinePurchaseProgress, machineIndex + 1);
  addLog(state, `${machine.name} purchased.`, "good");
  saveGame(state);
  renderAll(state);
}

function equipSymbol(state, symbolId) {
  const machine = state.machines[state.selectedMachine];
  if (!machine || !machine.owned) {
    return;
  }

  if ((state.inventory[symbolId] || 0) <= 0) {
    return;
  }

  if (machine.deck.length >= MAX_DECK_SIZE) {
    addLog(state, `Deck cap reached (${MAX_DECK_SIZE}).`, "warn");
    return;
  }

  state.inventory[symbolId] -= 1;
  machine.deck.push(symbolId);
  addLog(state, `${getSymbolById(symbolId).name} added to ${machine.name} deck.`, "good");
  renderAll(state);
}

function unequipSymbol(state, symbolId) {
  const machine = state.machines[state.selectedMachine];
  if (!machine || !machine.owned) {
    return;
  }

  if (machine.deck.length <= MIN_DECK_SIZE) {
    addLog(state, `Deck must stay at ${MIN_DECK_SIZE} symbols minimum.`, "warn");
    return;
  }

  const index = machine.deck.indexOf(symbolId);
  if (index === -1) {
    return;
  }

  machine.deck.splice(index, 1);
  state.inventory[symbolId] = (state.inventory[symbolId] || 0) + 1;
  addLog(state, `${getSymbolById(symbolId).name} removed from deck.`, "warn");
  renderAll(state);
}

function totalOwnedSymbolCount(state, symbolId) {
  let count = state.inventory[symbolId] || 0;
  for (const machine of state.machines) {
    if (!machine.owned) {
      continue;
    }
    for (const item of machine.deck) {
      if (item === symbolId) {
        count += 1;
      }
    }
  }
  return count;
}

function getShardYield(symbolId) {
  const rarity = getSymbolById(symbolId).rarity;
  if (rarity === "Legendary") {
    return 120;
  }
  if (rarity === "Epic") {
    return 42;
  }
  if (rarity === "Rare") {
    return 16;
  }
  return 5;
}

function scrapSymbol(state, symbolId) {
  const invCount = state.inventory[symbolId] || 0;
  if (invCount <= 0) {
    return;
  }
  if (totalOwnedSymbolCount(state, symbolId) <= 1) {
    addLog(state, "Cannot scrap final copy of a symbol.", "warn");
    return;
  }

  state.inventory[symbolId] -= 1;
  const shardGain = Big.from(getShardYield(symbolId));
  state.shards = state.shards.add(shardGain);
  addLog(state, `Scrapped ${getSymbolById(symbolId).name} for ${formatBig(shardGain)} Shards.`, "good");
  renderAll(state);
}

function craftRecipe(state, recipeId) {
  const recipe = RECIPES.find((item) => item.id === recipeId);
  if (!recipe) {
    return;
  }

  if (!state.shards.gte(recipe.costShards)) {
    addLog(state, "Not enough Shards for fusion.", "bad");
    return;
  }

  for (const [symbolId, amount] of Object.entries(recipe.parts)) {
    if ((state.inventory[symbolId] || 0) < amount) {
      addLog(state, `Missing ${amount}x ${getSymbolById(symbolId).name} for fusion.`, "bad");
      return;
    }
  }

  state.shards = state.shards.sub(recipe.costShards);
  for (const [symbolId, amount] of Object.entries(recipe.parts)) {
    state.inventory[symbolId] -= amount;
  }
  state.inventory[recipe.output] = (state.inventory[recipe.output] || 0) + recipe.amount;
  addLog(state, `Fusion complete: ${getSymbolById(recipe.output).name} crafted.`, "good");
  spawnParticles(14, "#c27bff");
  renderAll(state);
}

function buyIngredient(state, ingredientId) {
  const def = INGREDIENTS[ingredientId];
  if (!def) {
    return;
  }
  const cost = Big.from(def.cost);
  if (!state.influence.gte(cost)) {
    addLog(state, "Not enough Influence for ingredient.", "bad");
    return;
  }
  state.influence = state.influence.sub(cost);
  state.ingredients[ingredientId] += 1;
  addLog(state, `Bought ${def.label}.`, "warn");
  renderAll(state);
}

function mixBuff(state, buffId) {
  const buff = BUFFS[buffId];
  if (!buff) {
    return;
  }

  for (const [ingredientId, amount] of Object.entries(buff.requirements)) {
    if ((state.ingredients[ingredientId] || 0) < amount) {
      addLog(state, `Missing ${amount}x ${INGREDIENTS[ingredientId].label}.`, "bad");
      return;
    }
  }

  for (const [ingredientId, amount] of Object.entries(buff.requirements)) {
    state.ingredients[ingredientId] -= amount;
  }

  const key = `${buffId}End`;
  const now = Date.now();
  const baseTime = Math.max(now, state.buffs[key] || 0);
  state.buffs[key] = baseTime + buff.durationMs;
  addLog(state, `${buff.label} mixed. ${buff.effect}.`, "good");
  spawnFloatingText(buff.label, "#68ffb2");
  renderAll(state);
}

function estimatePrestigeGain(state) {
  const runLog = state.runCash.log10();
  if (!Number.isFinite(runLog) || runLog < 0) {
    return 0;
  }
  const estimated = Math.pow(10, runLog / 3);
  if (!Number.isFinite(estimated)) {
    return 1000000000;
  }
  return Math.floor(estimated);
}

function collectLegendaryInventory(state) {
  const result = {};
  for (const symbolId of Object.keys(SYMBOLS)) {
    const symbol = getSymbolById(symbolId);
    if (symbol.rarity !== "Legendary") {
      continue;
    }
    const count = totalOwnedSymbolCount(state, symbolId);
    if (count > 0) {
      result[symbolId] = count;
    }
  }
  return result;
}

function prestige(state) {
  const gain = estimatePrestigeGain(state);
  if (gain < 1) {
    addLog(state, "Run needs more cash flow before prestige is worthwhile.", "warn");
    return state;
  }

  const legendaryInventory = collectLegendaryInventory(state);
  const nextState = createInitialState({
    chips: state.chips + gain,
    skillTree: { ...state.skillTree },
    legendaryInventory,
    lifetimeCash: state.lifetimeCash
  });

  addLog(nextState, `System rebooted. +${gain} Chips secured.`, "good");
  saveGame(nextState);
  return nextState;
}

function buySkillNode(state, nodeId) {
  const node = SKILL_TREE[nodeId];
  if (!node) {
    return;
  }
  if (state.skillTree[nodeId]) {
    return;
  }
  if (node.requires && !state.skillTree[node.requires]) {
    addLog(state, "Required node not unlocked yet.", "warn");
    return;
  }
  if (state.chips < node.cost) {
    addLog(state, "Not enough Chips for node unlock.", "bad");
    return;
  }

  state.chips -= node.cost;
  state.skillTree[nodeId] = true;

  if (nodeId === "grid4") {
    for (const machine of state.machines) {
      ensureGrid(state, machine);
      machine.grid = generateRandomGrid(state, machine, false);
      machine.links = null;
    }
  }

  addLog(state, `${node.label} unlocked.`, "good");
  saveGame(state);
  renderAll(state);
}

function estimateOfflineGain(state, awaySeconds) {
  if (awaySeconds < 15) {
    return Big.zero();
  }

  const spinEverySec = getAutoSpinIntervalMs(state) / 1000;
  const estimatedSpins = awaySeconds / Math.max(0.2, spinEverySec);
  const machineCount = getOwnedMachineCount(state);
  const autoFactor = state.autoSpin ? 1 : 0.35;
  const entropyPenalty = Math.max(0.1, 1 - state.entropy * 0.7);

  if (estimatedSpins <= 0 || machineCount <= 0) {
    return Big.zero();
  }

  return state.avgWin
    .mul(estimatedSpins)
    .mul(machineCount)
    .mul(autoFactor)
    .mul(entropyPenalty);
}

function addLog(state, message, tone = "warn") {
  state.logs.unshift({
    message,
    tone,
    at: Date.now()
  });
  if (state.logs.length > 80) {
    state.logs.length = 80;
  }
}

function updateEra(state) {
  const log = state.lifetimeCash.log10();
  let era = "mechanical";
  let label = "Mechanical Basement Rig";
  if (log >= 9) {
    era = "quantum";
    label = "Quantum Probability Core";
  } else if (log >= 5) {
    era = "cyber";
    label = "Neon Casino Mainframe";
  }
  dom.body.setAttribute("data-era", era);
  dom.eraText.textContent = label;
}

function spawnParticles(count, color) {
  if (prefersReducedMotion()) {
    return;
  }
  const rect = dom.gridWrapper.getBoundingClientRect();
  for (let i = 0; i < count; i += 1) {
    const particle = document.createElement("div");
    particle.className = "particle";
    particle.style.background = color;
    particle.style.left = `${Math.random() * rect.width}px`;
    particle.style.top = `${Math.random() * rect.height}px`;
    particle.style.setProperty("--dx", `${(Math.random() - 0.5) * 180}px`);
    particle.style.setProperty("--dy", `${(Math.random() - 0.5) * 180}px`);
    dom.particles.appendChild(particle);
    setTimeout(() => particle.remove(), 650);
  }
}

function spawnFloatingText(text, color) {
  if (prefersReducedMotion()) {
    return;
  }
  const label = document.createElement("div");
  label.className = "floater";
  label.textContent = text;
  label.style.color = color;
  dom.particles.appendChild(label);
  setTimeout(() => label.remove(), 920);
}

function triggerBoardShake() {
  if (prefersReducedMotion()) {
    return;
  }
  dom.gridWrapper.classList.remove("shake");
  void dom.gridWrapper.offsetWidth;
  dom.gridWrapper.classList.add("shake");
}

function renderStats(state) {
  const entries = [
    ["Credits", formatBig(state.wallet)],
    ["Influence", formatBig(state.influence)],
    ["Shards", formatBig(state.shards)],
    ["Chips", `${Math.floor(state.chips)}`],
    ["Entropy", formatPercent(state.entropy, 2)],
    ["Run Cash", formatBig(state.runCash)],
    ["Lifetime Cash", formatBig(state.lifetimeCash)],
    ["Total Spins", state.totalSpins.toLocaleString()]
  ];

  const renderEntry = ([label, value]) => `
    <div class="stat">
      <div class="label">${label}</div>
      <div class="value">${value}</div>
    </div>
  `;
  dom.stats.innerHTML = entries.slice(0, 4).map(renderEntry).join("");
  dom.moreStats.innerHTML = entries.slice(4).map(renderEntry).join("");
}

function symbolArt(symbol) {
  return `<img class="symbol-art" src="/img/games/probability-engine/symbols/${symbol.id}.webp" alt="" width="80" height="80" draggable="false">`;
}

function renderGrid(state, settled = false) {
  const machine = state.machines[state.selectedMachine];
  if (!machine || !machine.owned) {
    dom.slotGrid.innerHTML = "";
    return;
  }

  const size = getGridSize(state);
  dom.slotGrid.style.gridTemplateColumns = `repeat(${size}, minmax(0, 1fr))`;

  dom.slotGrid.dataset.size = size;
  dom.slotGrid.classList.toggle("settled", settled);
  const joins = machine.grid.map(() => []);
  if (!machine.spinning) {
    for (const [from, to] of machine.links || []) {
      joins[from].push(to - from);
      joins[to].push(from - to);
    }
  }
  const direction = { 1: "right", "-1": "left", [size]: "down", [-size]: "up" };
  dom.slotGrid.innerHTML = machine.grid.map((symbolId, index) => {
    const symbol = getSymbolById(symbolId);
    const locked = state.skillTree.symbolLocking && machine.lockedCols[index % size];
    const spinClass = locked ? "locked" : machine.spinning ? "spinning" : "";
    const edges = joins[index].map((delta) => `<i class="join join-${direction[delta]}" aria-hidden="true"></i>`).join("");
    return `
      <div class="symbol-cell ${rarityClass(symbol.rarity)} ${spinClass} ${edges ? "linked" : ""}" style="--reel:${index % size}">
        <div class="reel-window">${symbolArt(symbol)}</div>
        <div class="name">${symbol.name} <span class="value">+${symbol.value}</span></div>
        ${edges}
      </div>
    `;
  }).join("");
}

function renderLockControls(state) {
  const machine = state.machines[state.selectedMachine];
  if (!state.skillTree.symbolLocking || !machine || !machine.owned) {
    dom.lockRow.innerHTML = "";
    return;
  }

  const size = getGridSize(state);
  const buttons = [];
  for (let col = 0; col < size; col += 1) {
    const active = machine.lockedCols[col] ? "active" : "";
    buttons.push(`<button type="button" class="${active}" data-action="toggle-lock" data-col="${col}">Col ${col + 1} ${machine.lockedCols[col] ? "Locked" : "Unlocked"}</button>`);
  }
  dom.lockRow.innerHTML = buttons.join("");
}

function renderMachineMeta(state) {
  const machine = state.machines[state.selectedMachine];
  if (!machine || !machine.owned) {
    dom.machineMeta.innerHTML = "";
    return;
  }

  const spinCost = getSpinCost(state, machine.id);
  const autoInterval = getAutoSpinIntervalMs(state) / 1000;
  const delay = getSpinDelayMs(state) / 1000;
  const pity = machine.jackpotReady ? "Primed" : `${machine.badLuck}/${PITY_LIMIT}`;

  dom.machineMeta.innerHTML = `
    <div class="meta-item">Spin Cost<strong>${formatBig(spinCost)}</strong></div>
    <div class="meta-item">Last Reward<strong>${formatBig(machine.lastReward)}</strong></div>
    <div class="meta-item">Patrons<strong>${machine.patrons}</strong></div>
    <div class="meta-item">Pity Meter<strong>${pity}</strong></div>
    <div class="meta-item">Spin Delay<strong>${delay.toFixed(2)}s</strong></div>
    <div class="meta-item">Auto Interval<strong>${autoInterval.toFixed(2)}s</strong></div>
    <div class="meta-item">Deck Size<strong>${machine.deck.length}</strong></div>
    <div class="meta-item">Machine Earned<strong>${formatBig(machine.totalEarned)}</strong></div>
  `;
}

function renderOutcomeSummary(state) {
  const machine = state.machines[state.selectedMachine];
  if (!machine || !machine.owned) {
    dom.spinOutcomeTitle.textContent = "Machine unavailable";
    dom.spinOutcomeDetail.textContent = "Select an owned machine to inspect its latest result.";
    return;
  }

  if (machine.spinning) {
    dom.spinOutcomeTitle.textContent = `${machine.name} is spinning`;
    dom.spinOutcomeDetail.textContent = "The final payout and activated synergies will appear when the reels settle.";
    return;
  }

  if (!machine.lastOutcome) {
    dom.spinOutcomeTitle.textContent = "Ready for the first spin";
    dom.spinOutcomeDetail.textContent = "Watch for linked neighbors. A Wolf can eat an adjacent Sheep for a 12-credit bonus. Try a new combination in Deck.";
    return;
  }

  const outcome = machine.lastOutcome;
  dom.spinOutcomeTitle.textContent = `${formatBig(machine.lastReward)} Credits paid`;
  if (outcome.jackpotActive) {
    dom.spinOutcomeDetail.textContent = outcome.topSynergies
      ? `Jackpot Mode resolved with ${outcome.synergyTotal} synergy activations: ${outcome.topSynergies}.`
      : "Jackpot Mode supplied the enhanced payout; no additional synergy activated.";
    return;
  }

  dom.spinOutcomeDetail.textContent = outcome.synergyTotal > 0
    ? `${outcome.synergyTotal} synergy activations contributed to the payout: ${outcome.topSynergies || "multiple symbol interactions"}.`
    : "No synergy activated; this payout came from symbol values and current machine modifiers.";
}

function renderMachineList(state) {
  dom.machineList.innerHTML = state.machines.map((machine, index) => {
    if (machine.owned) {
      const selectedClass = index === state.selectedMachine ? "selected" : "";
      return `
        <div class="machine-card ${selectedClass}">
          <div class="line"><strong>${machine.name}</strong><span class="pill">Owned</span></div>
          <div class="line"><span>Deck</span><span>${machine.deck.length}</span></div>
          <div class="line"><span>Patrons</span><span>${machine.patrons}</span></div>
          <div class="line"><span>Avg Win</span><span>${formatBig(machine.averageWin)}</span></div>
          <div class="line"><span>Jackpot</span><span>${machine.jackpotReady ? "Primed" : `${machine.badLuck}/${PITY_LIMIT}`}</span></div>
          <button type="button" data-action="select-machine" data-machine="${index}">Manage</button>
        </div>
      `;
    }

    const previousOwned = index === 0 || state.machines[index - 1].owned;
    const cost = getMachineCost(index);
    return `
      <div class="machine-card">
        <div class="line"><strong>${machine.name}</strong><span class="pill">Locked</span></div>
        <div class="line"><span>Purchase Cost</span><span>${formatBig(cost)}</span></div>
        <div class="line"><span>Requirement</span><span>${previousOwned ? "Ready" : "Buy prior machine"}</span></div>
        <button type="button" data-action="buy-machine" data-machine="${index}" ${previousOwned && canPurchase(state, cost) ? "" : "disabled"}>Buy</button>
      </div>
    `;
  }).join("");
}

function symbolCountMap(list) {
  const map = new Map();
  for (const symbolId of list) {
    map.set(symbolId, (map.get(symbolId) || 0) + 1);
  }
  return map;
}

function symbolSort(a, b) {
  const rarityDelta = RARITY_SCORE[getSymbolById(b).rarity] - RARITY_SCORE[getSymbolById(a).rarity];
  if (rarityDelta !== 0) {
    return rarityDelta;
  }
  return getSymbolById(a).name.localeCompare(getSymbolById(b).name);
}

// Restart the local random stream for each pair. Different numbers of triggers
// in one pair cannot shift the draws for the following pair or live play.
function trialRandom(index) {
  let seed = 0x1309ab83 ^ index;
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function proposedDeck(state, remove, add) {
  const deck = state.machines[state.selectedMachine].deck.slice();
  if (remove) {
    const index = deck.indexOf(remove);
    if (index < 0) return null;
    deck.splice(index, 1);
  }
  if (add) {
    if (!(state.inventory[add] > 0) || !Object.hasOwn(SYMBOLS, add)) return null;
    deck.push(add);
  }
  if (deck.length < MIN_DECK_SIZE || deck.length > MAX_DECK_SIZE) return null;
  return deck;
}

function createDeckTest(state, deck) {
  const machine = state.machines[state.selectedMachine];
  const snapshot = {
    upgrades: { ...state.upgrades },
    skillTree: { ...state.skillTree },
    buffs: { ...state.buffs },
    entropy: state.entropy,
    sampleTime: Date.now()
  };
  const track = (symbols) => ({
    deck: symbols.slice(),
    id: machine.id,
    grid: machine.grid.slice(),
    lockedCols: machine.lockedCols.slice(),
    patrons: machine.patrons,
    badLuck: machine.badLuck,
    jackpotReady: machine.jackpotReady,
    net: 0,
    squares: 0,
    hits: 0,
    frequencies: new Map()
  });
  return {
    snapshot,
    cost: getSpinCost(snapshot, machine.id).toNumber(),
    current: track(machine.deck),
    proposed: track(deck),
    count: 0,
    batchStart: 0,
    batchMeans: []
  };
}

function runDeckTrial(test, machine, index) {
  const random = trialRandom(index);
  const jackpot = machine.jackpotReady;
  machine.jackpotReady = false;
  machine.grid = generateRandomGrid(test.snapshot, machine, jackpot, random);
  const outcome = evaluateGrid(test.snapshot, machine, machine.grid, jackpot, random);
  advanceJackpot(test.snapshot, machine, outcome.reward);
  const net = outcome.reward.toNumber() - test.cost;
  machine.net += net;
  machine.squares += net * net;
  if (outcome.synergies.total) machine.hits += 1;
  for (const record of Object.values(outcome.synergies.records)) {
    machine.frequencies.set(record.label, (machine.frequencies.get(record.label) || 0) + 1);
  }
}

function runDeckBatch(test) {
  // Use contiguous batches to account for the jackpot cycle in the comparison.
  const size = 100;
  for (let i = 0; i < size; i += 1) {
    runDeckTrial(test, test.current, test.count);
    runDeckTrial(test, test.proposed, test.count);
    test.count += 1;
  }
  const difference = test.proposed.net - test.current.net;
  test.batchMeans.push((difference - test.batchStart) / size);
  test.batchStart = difference;
}

function reportDeckTest(test) {
  const { current, proposed, count, batchMeans } = test;
  const delta = (proposed.net - current.net) / count;
  const variance = batchMeans.reduce((sum, value) => sum + (value - delta) ** 2, 0) / (batchMeans.length - 1);
  const margin = 1.96 * Math.sqrt(variance / batchMeans.length);
  const mean = (machine) => machine.net / count;
  const volatility = (machine) => Math.sqrt(Math.max(0, machine.squares / count - mean(machine) ** 2));
  const row = (label, format) => `<tr><th scope="row">${label}</th><td>${format(current)}</td><td>${format(proposed)}</td></tr>`;
  const synergies = new Set([...current.frequencies.keys(), ...proposed.frequencies.keys()]);
  const rates = [...synergies].map((label) => row(label, (m) => formatPercent((m.frequencies.get(label) || 0) / count)));
  dom.testResults.innerHTML = `
    <table>
      <thead><tr><th scope="col">Per spin</th><th scope="col">Current</th><th scope="col">Proposed</th></tr></thead>
      <tbody>
        ${row("Net credits", (m) => mean(m).toFixed(2))}
        ${row("Volatility", (m) => volatility(m).toFixed(2))}
        ${row("Any synergy", (m) => formatPercent(m.hits / count))}
        ${rates.join("")}
      </tbody>
    </table>
    <p class="small">Net subtracts ${test.cost} credits per spin. Volatility is the standard deviation in credits. Each synergy counts once per spin, even when it triggers twice.</p>`;
  const verdict = Math.abs(delta) <= margin || Math.abs(delta) < 0.005
    ? "Too close to call"
    : delta > 0 ? "Higher estimated net" : "Lower estimated net";
  dom.testStatus.textContent = `${verdict} after 10,000 spins per deck. Change ${delta > 0 ? "+" : ""}${delta.toFixed(2)} ± ${margin.toFixed(2)} credits per spin (approx. 95% margin).`;
  dom.applyDeck.hidden = false;
}

function resetDeckTest(state) {
  deckTest = null;
  dom.testResults.replaceChildren();
  dom.applyDeck.hidden = true;
  const remove = dom.testRemove.value;
  const add = dom.testAdd.value;
  const valid = remove !== add && proposedDeck(state, remove, add);
  dom.testDeck.disabled = !valid;
  dom.testStatus.textContent = valid ? "" : remove === add
    ? "Choose a symbol to add, remove or swap."
    : `Keep between ${MIN_DECK_SIZE} and ${MAX_DECK_SIZE} symbols. Try a swap.`;
}

function startDeckTest(state) {
  const add = dom.testAdd.value;
  const remove = dom.testRemove.value;
  const deck = proposedDeck(state, remove, add);
  if (!deck || remove === add) return;
  const test = createDeckTest(state, deck);
  deckTest = test;
  dom.testDeck.disabled = true;
  dom.applyDeck.hidden = true;
  dom.testResults.replaceChildren();
  dom.testStatus.textContent = "Testing 10,000 matched spins per deck…";
  function step() {
    if (test !== deckTest || !dom.testDeck.isConnected) return;
    const stop = performance.now() + 8;
    do {
      runDeckBatch(test);
    } while (test.count < DECK_TEST_SAMPLES && performance.now() < stop);
    if (test.count < DECK_TEST_SAMPLES) {
      window.setTimeout(step, 0);
    } else {
      dom.testDeck.disabled = false;
      reportDeckTest(test);
    }
  }
  window.setTimeout(step, 0);
}

function applyDeckTest(state) {
  const machine = state.machines[state.selectedMachine];
  const add = dom.testAdd.value;
  const remove = dom.testRemove.value;
  const deck = proposedDeck(state, remove, add);
  if (!deckTest || deckTest.count !== DECK_TEST_SAMPLES || !deck ||
      machine.id !== deckTest.current.id || deck.join() !== deckTest.proposed.deck.join()) return;
  if (remove) state.inventory[remove] = (state.inventory[remove] || 0) + 1;
  if (add) state.inventory[add] -= 1;
  machine.deck = deck;
  addLog(state, `Applied the tested deck to ${machine.name}.`, "good");
  saveGame(state);
  renderAll(state);
  dom.testStatus.textContent = `Applied the tested deck to ${machine.name}.`;
  dom.testAdd.focus();
}

function renderDeck(state) {
  const machine = state.machines[state.selectedMachine];
  const counts = symbolCountMap(machine.deck);
  const symbols = [...counts.keys()].sort(symbolSort);
  const available = Object.keys(SYMBOLS).filter((id) => state.inventory[id] > 0).sort(symbolSort);
  const options = (ids) => ['<option value="">None</option>', ...ids.map((id) =>
    `<option value="${id}">${SYMBOLS[id].name}</option>`)].join("");
  dom.testRemove.innerHTML = options(symbols);
  dom.testAdd.innerHTML = options(available);
  if (available.length && machine.deck.length < MAX_DECK_SIZE) {
    dom.testAdd.value = available.includes("sheep") ? "sheep" : available[0];
  } else if (machine.deck.length > MIN_DECK_SIZE) {
    dom.testRemove.value = symbols[0];
  }
  resetDeckTest(state);
  dom.deckSummary.textContent = `${machine.name} · ${machine.deck.length} symbols · Allowed range ${MIN_DECK_SIZE}–${MAX_DECK_SIZE}`;
  dom.deckList.innerHTML = symbols.map((symbolId) => {
    const symbol = getSymbolById(symbolId);
    const canRemove = machine.deck.length > MIN_DECK_SIZE;
    return `
      <div class="list-row ${rarityClass(symbol.rarity)}">
        ${symbolArt(symbol)}
        <div class="meta">
          <strong>${symbol.name} ×${counts.get(symbolId)}</strong>
          <small>${symbol.rarity} · Value ${symbol.value}</small>
          <small>${symbol.effect}</small>
        </div>
        <div class="actions">
          <button type="button" data-action="unequip" data-symbol="${symbolId}" aria-label="Remove ${symbol.name} from deck" ${canRemove ? "" : "disabled"}>− Deck</button>
        </div>
      </div>
    `;
  }).join("");

  const deckFull = machine.deck.length >= MAX_DECK_SIZE;
  dom.inventoryList.innerHTML = available.map((symbolId) => {
    const symbol = getSymbolById(symbolId);
    const scrapAllowed = totalOwnedSymbolCount(state, symbolId) > 1;
    const scrapYield = getShardYield(symbolId);
    return `
      <div class="list-row ${rarityClass(symbol.rarity)}">
        ${symbolArt(symbol)}
        <div class="meta">
          <strong>${symbol.name} ×${Number(state.inventory[symbolId])}</strong>
          <small>${symbol.rarity} · Value ${symbol.value}</small>
          <small>${symbol.effect}</small>
        </div>
        <div class="actions">
          <button type="button" data-action="equip" data-symbol="${symbolId}" aria-label="Add ${symbol.name} to deck" ${deckFull ? "disabled" : ""}>+ Deck</button>
          <button type="button" data-action="scrap" data-symbol="${symbolId}" aria-label="Scrap ${symbol.name} for ${scrapYield} shards" ${scrapAllowed ? "" : "disabled"}>Scrap +${scrapYield}</button>
        </div>
      </div>
    `;
  }).join("") || "<p class='small'>Inventory empty.</p>";
}

function renderShop(state) {
  const packCost = getPackCost(state);
  const weights = getPackWeights(state);
  dom.packCost.textContent = `${formatBig(packCost)} Credits`;
  dom.packOdds.textContent = `Odds: Common ${weights.Common.toFixed(1)} | Rare ${weights.Rare.toFixed(1)} | Epic ${weights.Epic.toFixed(1)} | Legendary ${weights.Legendary.toFixed(1)}`;
  dom.buyPackButton.disabled = !canPurchase(state, packCost);
  dom.reserveNotice.textContent = `Purchases keep ${formatBig(getSpinCost(state, 0))} credits available for a spin on Machine 1.`;

  dom.upgradeList.innerHTML = Object.entries(UPGRADE_DEFS).map(([id, def]) => {
    const level = state.upgrades[id] || 0;
    const cost = getUpgradeCost(id, state);
    return `
      <div class="upgrade-row">
        <div class="line">
          <span>${def.label} Lv.${level}</span>
          <span class="cost">${formatBig(cost)}</span>
        </div>
        <p class="small">${def.description}</p>
        <button type="button" data-action="upgrade" data-upgrade="${id}" ${canPurchase(state, cost) ? "" : "disabled"}>Upgrade</button>
      </div>
    `;
  }).join("");
}

function refreshPurchases(state) {
  dom.buyPackButton.disabled = !canPurchase(state, getPackCost(state));
  for (const button of dom.upgradeList.querySelectorAll("[data-upgrade]")) {
    button.disabled = !canPurchase(state, getUpgradeCost(button.dataset.upgrade, state));
  }
}

function renderRecipes(state) {
  dom.recipeList.innerHTML = RECIPES.map((recipe) => {
    const outputSymbol = getSymbolById(recipe.output);
    const ingredients = Object.entries(recipe.parts)
      .map(([id, amount]) => `${amount}x ${getSymbolById(id).name}`)
      .join(" + ");
    const canCraft = state.shards.gte(recipe.costShards)
      && Object.entries(recipe.parts).every(([id, amount]) => (state.inventory[id] || 0) >= amount);

    return `
      <div class="recipe-row ${rarityClass(outputSymbol.rarity)}">
        <div class="line">
          <span>${outputSymbol.name}</span>
          <span class="cost">${recipe.costShards} Shards</span>
        </div>
        <p class="small">${ingredients}</p>
        <button type="button" data-action="craft" data-recipe="${recipe.id}" ${canCraft ? "" : "disabled"}>Fuse</button>
      </div>
    `;
  }).join("");
}

function renderIngredients(state) {
  dom.ingredientShop.innerHTML = Object.entries(INGREDIENTS).map(([id, ingredient]) => {
    const cost = Big.from(ingredient.cost);
    return `
      <div class="ing-row">
        <div class="line">
          <span>${ingredient.label} x${state.ingredients[id]}</span>
          <span class="cost">${ingredient.cost} Influence</span>
        </div>
        <button type="button" data-action="buy-ingredient" data-ingredient="${id}" ${state.influence.gte(cost) ? "" : "disabled"}>Buy</button>
      </div>
    `;
  }).join("");

  dom.buffList.innerHTML = Object.entries(BUFFS).map(([id, buff]) => {
    const key = `${id}End`;
    const remainingMs = Math.max(0, (state.buffs[key] || 0) - Date.now());
    const requires = Object.entries(buff.requirements)
      .map(([ingredientId, amount]) => `${amount} ${INGREDIENTS[ingredientId].label}`)
      .join(" + ");
    const canMix = Object.entries(buff.requirements)
      .every(([ingredientId, amount]) => (state.ingredients[ingredientId] || 0) >= amount);
    return `
      <div class="buff-row">
        <div class="line">
          <span>${buff.label}</span>
          <span class="pill">${remainingMs > 0 ? `${formatSeconds(remainingMs / 1000)} left` : "Inactive"}</span>
        </div>
        <p class="small">${requires}</p>
        <p class="small">${buff.effect}</p>
        <button type="button" data-action="mix" data-buff="${id}" ${canMix ? "" : "disabled"}>Mix</button>
      </div>
    `;
  }).join("");
}

function renderPrestige(state) {
  const gain = estimatePrestigeGain(state);
  dom.prestigeGain.textContent = `${gain} Chips`;
  dom.prestigeButton.disabled = gain < 1;
}

function renderSkillTree(state) {
  dom.skillTree.innerHTML = Object.entries(SKILL_TREE).map(([id, node]) => {
    const unlocked = state.skillTree[id];
    const requirementMet = !node.requires || state.skillTree[node.requires];
    const canBuy = !unlocked && requirementMet && state.chips >= node.cost;
    const classes = ["skill-node"];
    if (unlocked) {
      classes.push("active");
    }
    if (!unlocked && !requirementMet) {
      classes.push("locked");
    }
    return `
      <div class="${classes.join(" ")}">
        <div class="line">
          <strong>${node.label}</strong>
          <span class="cost">${node.cost} Chips</span>
        </div>
        <p class="small">${node.description}</p>
        <button type="button" data-action="skill" data-skill="${id}" ${canBuy ? "" : "disabled"}>${unlocked ? "Unlocked" : "Unlock"}</button>
      </div>
    `;
  }).join("");
}

function renderEventLog(state) {
  dom.eventLog.innerHTML = state.logs.slice(0, 30).map((entry) => `
    <div class="log-line ${["good", "warn", "bad"].includes(entry.tone) ? entry.tone : "warn"}">${escapeHtml(entry.message)}</div>
  `).join("");
}

function renderButtons(state) {
  const spinCost = getSpinCost(state, state.selectedMachine);
  dom.spinButton.disabled = !machineCanSpin(state, state.selectedMachine);
  dom.recoveryButton.hidden = !needsRecovery(state);
  dom.spinButton.textContent = `Spin (${formatBig(spinCost)})`;
  dom.autoButton.textContent = `Auto: ${state.autoSpin ? "On" : "Off"}`;
  dom.autoButton.setAttribute("aria-pressed", String(state.autoSpin));

  const nextIndex = state.machines.findIndex((item) => !item.owned);
  if (nextIndex === -1) {
    dom.buyMachineButton.disabled = true;
    dom.buyMachineButton.textContent = "All Machines Owned";
  } else {
    const nextCost = getMachineCost(nextIndex);
    dom.buyMachineButton.disabled = !canPurchase(state, nextCost);
    dom.buyMachineButton.textContent = `Buy ${state.machines[nextIndex].name} (${formatBig(nextCost)})`;
  }
}

function renderSelectedMachineTitle(state) {
  const machine = state.machines[state.selectedMachine];
  dom.selectedMachineTitle.textContent = machine ? machine.name : "Machine";
}

function renderLiveUi(state, force = false) {
  const now = Date.now();
  if (!force && now - lastLiveUiRenderAt < LIVE_UI_REFRESH_MS) {
    return;
  }
  lastLiveUiRenderAt = now;
  updateEra(state);
  renderStats(state);
  renderSelectedMachineTitle(state);
  renderMachineMeta(state);
  renderPrestige(state);
  renderButtons(state);
}

function renderSpinOutcomeUi(state, machineIndex) {
  renderLiveUi(state, true);
  renderMachineList(state);
  refreshPurchases(state);
  renderEventLog(state);
  if (state.selectedMachine === machineIndex) {
    renderGrid(state, true);
    renderLockControls(state);
    renderOutcomeSummary(state);
  }
}

function renderAll(state) {
  renderLiveUi(state, true);
  renderGrid(state);
  renderLockControls(state);
  renderOutcomeSummary(state);
  renderMachineList(state);
  renderDeck(state);
  renderShop(state);
  renderRecipes(state);
  renderIngredients(state);
  renderSkillTree(state);
  renderEventLog(state);
}

function stepSimulation(state) {
  const now = Date.now();
  const dt = Math.max(0, (now - state.lastTick) / 1000);
  state.lastTick = now;

  const entropyGrowth = 0.00001 + getOwnedMachineCount(state) * 0.000002;
  state.entropy = clamp(state.entropy + entropyGrowth * dt, 0, 0.92);

  for (const machine of state.machines) {
    if (!machine.owned) {
      continue;
    }
    if (Math.random() < dt * 0.35) {
      machine.patrons = clamp(machine.patrons + (Math.random() < 0.5 ? -1 : 1), 1, 8);
    }
    const passiveInfluence = Big.from(machine.patrons * dt * 0.0026);
    state.influence = state.influence.add(passiveInfluence);
  }

  if (state.autoSpin) {
    const interval = getAutoSpinIntervalMs(state);
    for (const machine of state.machines) {
      if (!machine.owned || machine.spinning) {
        continue;
      }
      if (Date.now() - machine.lastSpinAt >= interval) {
        runSpin(state, machine.id, true);
      }
    }
  }

  renderLiveUi(state);
}

function activateWorkspace(name, focusTab = false) {
  const selectedTab = dom.workspaceTabs.find((tab) => tab.dataset.workspaceTab === name);
  const selectedPanel = dom.workspacePanels.find((panel) => panel.dataset.workspacePanel === name);
  if (!selectedTab || !selectedPanel) {
    return;
  }

  for (const tab of dom.workspaceTabs) {
    const selected = tab === selectedTab;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  for (const panel of dom.workspacePanels) {
    panel.hidden = panel !== selectedPanel;
  }

  if (focusTab) {
    selectedTab.focus();
  }
}

const offlineModalAccessibility = window.createModalAccessibility(dom.offlineModal);
const offlineModalPlaceholder = document.createComment("probability-engine-offline-modal");
let offlineModalDisposed = false;

function restoreOfflineModal() {
  if (offlineModalPlaceholder.parentNode) offlineModalPlaceholder.replaceWith(dom.offlineModal);
}

function disposeOfflineModal() {
  offlineModalDisposed = true;
  offlineModalAccessibility.dispose();
  dom.offlineModal.classList.add("hidden");
  restoreOfflineModal();
  lastFocusedBeforeOffline = null;
}

window.SiteRoutes?.addCleanup(disposeOfflineModal);

function openOfflineModal() {
  if (offlineModalDisposed || dom.offlineModal.classList.contains("active")) return;
  lastFocusedBeforeOffline = document.activeElement instanceof HTMLElement
    ? document.activeElement
    : null;
  // Keep the dialog outside the game's clipped, animated content viewport.
  dom.offlineModal.before(offlineModalPlaceholder);
  document.body.appendChild(dom.offlineModal);
  dom.offlineModal.classList.remove("hidden");
  offlineModalAccessibility.show();
  dom.claimOfflineButton.focus({ preventScroll: true });
  offlineModalAccessibility.isolateBackground();
}

function closeOfflineModal() {
  if (offlineModalDisposed) return;
  offlineModalAccessibility.hide({
    onFinish: () => {
      dom.offlineModal.classList.add("hidden");
      restoreOfflineModal();
      if (lastFocusedBeforeOffline?.isConnected) lastFocusedBeforeOffline.focus({ preventScroll: true });
      lastFocusedBeforeOffline = null;
    }
  });
}

function validateImportedSave(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error("The selected file is not a Probability Engine save.");
  }
  if (Number(payload.version) !== 1) {
    throw new Error("This save version is not supported.");
  }
  if (!Array.isArray(payload.wallet) || !Array.isArray(payload.machines)) {
    throw new Error("The save is missing required game state.");
  }
}

function exportSave(state) {
  saveGame(state);
  const payload = buildSavePayload(state);
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  const date = new Date().toISOString().slice(0, 10);
  const objectUrl = URL.createObjectURL(blob);
  link.href = objectUrl;
  link.download = `probability-engine-save-${date}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
  dom.saveStatus.textContent = "Save exported.";
}

function bindFullscreen() {
  const game = document.getElementById("engine-playground");
  const button = document.getElementById("engine-fullscreen");
  const original = game.parentElement;
  const dialog = document.createElement("dialog");
  dialog.className = "app-shell engine-expanded";
  dialog.setAttribute("aria-label", "Probability Engine");
  function update() {
    const active = document.fullscreenElement === game || dialog.open;
    button.textContent = active ? "Exit fullscreen" : "Fullscreen";
    button.setAttribute("aria-pressed", String(active));
  }
  function restore() {
    if (!dialog.isConnected) return;
    original.append(game);
    dialog.remove();
    update();
    button.focus({ preventScroll: true });
  }
  dialog.addEventListener("close", restore);
  document.addEventListener("fullscreenchange", update);
  button.addEventListener("click", async () => {
    if (dialog.open) {
      dialog.close();
      return;
    }
    if (document.fullscreenElement === game) {
      await document.exitFullscreen();
      return;
    }
    try {
      await game.requestFullscreen();
    } catch {
      // Browsers without native element fullscreen still get a modal play area.
      if (!game.isConnected) return;
      original.append(dialog);
      dialog.append(game);
      dialog.showModal();
      button.focus();
    }
    update();
  });
  window.SiteRoutes?.addCleanup(() => {
    deckTest = null;
    document.removeEventListener("fullscreenchange", update);
    if (dialog.open) dialog.close();
    restore();
    if (document.fullscreenElement === game) document.exitFullscreen().catch(() => {});
  });
}

function bindEvents(stateRef) {
  bindFullscreen();
  dom.testRemove.addEventListener("change", () => resetDeckTest(stateRef.current));
  dom.testAdd.addEventListener("change", () => resetDeckTest(stateRef.current));
  dom.testDeck.addEventListener("click", () => startDeckTest(stateRef.current));
  dom.applyDeck.addEventListener("click", () => applyDeckTest(stateRef.current));
  dom.recoveryButton.addEventListener("click", () => {
    const state = stateRef.current;
    if (!needsRecovery(state)) return;
    state.selectedMachine = 0;
    state.wallet = getSpinCost(state, 0);
    addLog(state, "Machine 1 received a recovery spin.", "good");
    renderAll(state);
    runSpin(state, 0);
    dom.autoButton.focus();
  });
  dom.workspaceTablist.addEventListener("click", (event) => {
    const target = event.target instanceof Element
      ? event.target.closest("[data-workspace-tab]")
      : null;
    if (!(target instanceof HTMLButtonElement)) {
      return;
    }
    activateWorkspace(target.dataset.workspaceTab || "machine");
  });

  dom.workspaceTablist.addEventListener("keydown", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLButtonElement) || !target.dataset.workspaceTab) {
      return;
    }
    const currentIndex = dom.workspaceTabs.indexOf(target);
    let nextIndex = currentIndex;
    if (event.key === "ArrowRight") {
      nextIndex = (currentIndex + 1) % dom.workspaceTabs.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (currentIndex - 1 + dom.workspaceTabs.length) % dom.workspaceTabs.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = dom.workspaceTabs.length - 1;
    } else {
      return;
    }
    event.preventDefault();
    activateWorkspace(dom.workspaceTabs[nextIndex].dataset.workspaceTab || "machine", true);
  });

  dom.exportSaveButton.addEventListener("click", () => {
    exportSave(stateRef.current);
  });

  dom.importSaveButton.addEventListener("click", () => {
    dom.importSaveInput.value = "";
    dom.importSaveInput.click();
  });

  dom.importSaveInput.addEventListener("change", async () => {
    const [file] = dom.importSaveInput.files || [];
    if (!file) {
      return;
    }
    try {
      const payload = JSON.parse(await file.text());
      validateImportedSave(payload);
      localStorage.setItem(SAVE_KEY, JSON.stringify(payload));
      replacingSave = true;
      dom.saveStatus.textContent = "Save imported. Reloading the engine.";
      window.setTimeout(() => window.location.reload(), 350);
    } catch (error) {
      const message = error instanceof Error ? error.message : "The save could not be imported.";
      dom.saveStatus.textContent = `Import failed. ${message}`;
    }
  });

  dom.resetSaveButton.addEventListener("click", () => {
    const confirmed = window.confirm("Reset all Probability Engine progress? Export a save first if you may want it back.");
    if (!confirmed) {
      dom.saveStatus.textContent = "Reset canceled.";
      return;
    }
    localStorage.removeItem(SAVE_KEY);
    replacingSave = true;
    window.location.reload();
  });

  dom.offlineModal.addEventListener("keydown", (event) => {
    if (dom.offlineModal.classList.contains("hidden")) {
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      dom.claimOfflineButton.focus();
      return;
    }
    if (event.key === "Tab") {
      event.preventDefault();
      dom.claimOfflineButton.focus();
    }
  });

  dom.spinButton.addEventListener("click", () => {
    runSpin(stateRef.current, stateRef.current.selectedMachine, false);
    const stage = dom.spinButton.closest(".machine-stage");
    const clip = stage.closest(".personal-accordion__content");
    const limit = document.fullscreenElement || stage.closest("dialog") || !clip
      ? window.innerHeight : Math.min(window.innerHeight, clip.getBoundingClientRect().bottom);
    if (dom.spinOutcomeDetail.getBoundingClientRect().bottom > limit) {
      stage.scrollIntoView({ block: "start", behavior: prefersReducedMotion() ? "instant" : "smooth" });
    }
  });

  dom.autoButton.addEventListener("click", () => {
    stateRef.current.autoSpin = !stateRef.current.autoSpin;
    addLog(stateRef.current, `Auto-spin ${stateRef.current.autoSpin ? "enabled" : "disabled"}.`, "warn");
    renderAll(stateRef.current);
  });

  dom.buyMachineButton.addEventListener("click", () => {
    const nextIndex = stateRef.current.machines.findIndex((machine) => !machine.owned);
    if (nextIndex >= 0) {
      buyMachine(stateRef.current, nextIndex);
    }
  });

  dom.buyPackButton.addEventListener("click", () => {
    openSymbolPack(stateRef.current);
  });

  dom.machineList.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    const action = target.dataset.action;
    const machineIndex = Number(target.dataset.machine);
    if (!Number.isFinite(machineIndex)) {
      return;
    }
    if (action === "select-machine") {
      stateRef.current.selectedMachine = machineIndex;
      renderAll(stateRef.current);
      return;
    }
    if (action === "buy-machine") {
      buyMachine(stateRef.current, machineIndex);
    }
  });

  dom.deckList.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    const action = target.dataset.action;
    const symbolId = target.dataset.symbol;
    if (!symbolId) {
      return;
    }
    if (action === "unequip") {
      unequipSymbol(stateRef.current, symbolId);
    }
  });

  dom.inventoryList.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    const action = target.dataset.action;
    const symbolId = target.dataset.symbol;
    if (!symbolId) {
      return;
    }
    if (action === "equip") {
      equipSymbol(stateRef.current, symbolId);
    }
    if (action === "scrap") {
      scrapSymbol(stateRef.current, symbolId);
    }
  });

  dom.upgradeList.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    if (target.dataset.action !== "upgrade") {
      return;
    }
    const id = target.dataset.upgrade;
    if (!id) {
      return;
    }
    buyUpgrade(stateRef.current, id);
  });

  dom.recipeList.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    if (target.dataset.action !== "craft") {
      return;
    }
    const recipeId = target.dataset.recipe;
    if (!recipeId) {
      return;
    }
    craftRecipe(stateRef.current, recipeId);
  });

  dom.ingredientShop.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    if (target.dataset.action !== "buy-ingredient") {
      return;
    }
    const ingredientId = target.dataset.ingredient;
    if (!ingredientId) {
      return;
    }
    buyIngredient(stateRef.current, ingredientId);
  });

  dom.buffList.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    if (target.dataset.action !== "mix") {
      return;
    }
    const buffId = target.dataset.buff;
    if (!buffId) {
      return;
    }
    mixBuff(stateRef.current, buffId);
  });

  dom.skillTree.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    if (target.dataset.action !== "skill") {
      return;
    }
    const skillId = target.dataset.skill;
    if (!skillId) {
      return;
    }
    buySkillNode(stateRef.current, skillId);
  });

  dom.lockRow.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    if (target.dataset.action !== "toggle-lock") {
      return;
    }
    const col = Number(target.dataset.col);
    if (!Number.isFinite(col)) {
      return;
    }
    const machine = stateRef.current.machines[stateRef.current.selectedMachine];
    machine.lockedCols[col] = !machine.lockedCols[col];
    renderAll(stateRef.current);
  });

  dom.prestigeButton.addEventListener("click", () => {
    stateRef.current = prestige(stateRef.current);
    renderAll(stateRef.current);
  });

  dom.claimOfflineButton.addEventListener("click", () => {
    const state = stateRef.current;
    if (state.offline.pendingGain.gt(0)) {
      state.wallet = state.wallet.add(state.offline.pendingGain);
      state.runCash = state.runCash.add(state.offline.pendingGain);
      state.lifetimeCash = state.lifetimeCash.add(state.offline.pendingGain);
      addLog(state, `Offline haul claimed: ${formatBig(state.offline.pendingGain)} Credits.`, "good");
    }
    state.offline.pendingGain = Big.zero();
    state.offline.awaySeconds = 0;
    closeOfflineModal();
    renderAll(state);
  });

  window.addEventListener("beforeunload", () => {
    saveGame(stateRef.current);
  });
}

function initialize() {
  const stateRef = {
    current: loadGame()
  };

  if (stateRef.current.logs.length === 0) {
    addLog(stateRef.current, "Probability Engine online.", "good");
  }

  bindEvents(stateRef);
  renderAll(stateRef.current);
  activateWorkspace("machine");

  if (stateRef.current.offline.pendingGain.gt(0)) {
    dom.offlineSummary.textContent = `You were away for ${formatSeconds(stateRef.current.offline.awaySeconds)}. Estimated offline gain: ${formatBig(stateRef.current.offline.pendingGain)} Credits.`;
    openOfflineModal();
  }

  setInterval(() => {
    stepSimulation(stateRef.current);
  }, TICK_MS);

  setInterval(() => {
    saveGame(stateRef.current);
  }, AUTOSAVE_MS);
}

initialize();
})();
