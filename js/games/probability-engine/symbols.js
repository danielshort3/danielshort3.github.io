(() => {
  "use strict";

  const PE = window.ProbabilityEngine = window.ProbabilityEngine || {};

const RARITY_ORDER = ["Common", "Rare", "Epic", "Legendary"];
const RARITY_SCORE = {
  Common: 0,
  Rare: 1,
  Epic: 2,
  Legendary: 3
};

const SYMBOLS = {
  coal: {
    id: "coal",
    name: "Coal",
    effect: "Gains 35% per adjacent Gear.",
    value: 2,
    rarity: "Common",
    tags: ["Miner", "Ore"]
  },
  coin: {
    id: "coin",
    name: "Coin",
    effect: "Gains 45% per adjacent Magnet.",
    value: 3,
    rarity: "Common",
    tags: ["Currency"]
  },
  sheep: {
    id: "sheep",
    name: "Sheep",
    effect: "Gains 32% near a Farmer. A Wolf can consume it.",
    value: 4,
    rarity: "Common",
    tags: ["Consumable", "Animal"]
  },
  sprout: {
    id: "sprout",
    name: "Sprout",
    effect: "A neighboring Farmer can harvest this for 9.",
    value: 2,
    rarity: "Common",
    tags: ["Consumable", "Plant"]
  },
  gear: {
    id: "gear",
    name: "Gear",
    effect: "Boosts neighboring Coal by 35%.",
    value: 5,
    rarity: "Common",
    tags: ["Machine", "Metal"]
  },
  battery: {
    id: "battery",
    name: "Battery",
    effect: "Boosts neighboring Reactors by 60%.",
    value: 6,
    rarity: "Rare",
    tags: ["Energy"]
  },
  wolf: {
    id: "wolf",
    name: "Wolf",
    effect: "Consumes neighboring Sheep for 12 each.",
    value: 7,
    rarity: "Rare",
    tags: ["Predator"]
  },
  magnet: {
    id: "magnet",
    name: "Magnet",
    effect: "Boosts adjacent Coins by 45% and Diamonds by 70%.",
    value: 8,
    rarity: "Rare",
    tags: ["Multiplier", "Metal"]
  },
  farmer: {
    id: "farmer",
    name: "Farmer",
    effect: "Harvests Sprouts for 9 and boosts Sheep by 32%.",
    value: 7,
    rarity: "Rare",
    tags: ["Support"]
  },
  bomb: {
    id: "bomb",
    name: "Bomb",
    effect: "Clears eligible neighbors for 1.5× their value plus 3 each.",
    value: 5,
    rarity: "Rare",
    tags: ["Consumable", "Blast"]
  },
  diamond: {
    id: "diamond",
    name: "Diamond",
    effect: "Gains 70% per adjacent Magnet.",
    value: 18,
    rarity: "Epic",
    tags: ["Gem"]
  },
  reactor: {
    id: "reactor",
    name: "Reactor",
    effect: "Gains 60% per adjacent Battery.",
    value: 16,
    rarity: "Epic",
    tags: ["Multiplier", "Energy"]
  },
  chronos: {
    id: "chronos",
    name: "Chronos",
    effect: "Gains 28% per neighboring multiplier.",
    value: 14,
    rarity: "Epic",
    tags: ["Time"]
  },
  oracle: {
    id: "oracle",
    name: "Oracle",
    effect: "Gains 25% per adjacent Epic or Legendary symbol.",
    value: 24,
    rarity: "Legendary",
    tags: ["Legendary", "Multiplier"]
  },
  singularity: {
    id: "singularity",
    name: "Singularity",
    effect: "Consumes neighboring Common symbols for 20 each.",
    value: 30,
    rarity: "Legendary",
    tags: ["Legendary", "Predator"]
  }
};

const PACK_RARITY_SYMBOLS = {
  Common: ["coal", "coin", "sheep", "sprout", "gear"],
  Rare: ["battery", "wolf", "magnet", "farmer", "bomb"],
  Epic: ["diamond", "reactor", "chronos"],
  Legendary: ["oracle", "singularity"]
};

  PE.RARITY_ORDER = RARITY_ORDER;
  PE.RARITY_SCORE = RARITY_SCORE;
  PE.SYMBOLS = SYMBOLS;
  PE.PACK_RARITY_SYMBOLS = PACK_RARITY_SYMBOLS;
})();
