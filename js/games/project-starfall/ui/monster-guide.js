(function initProjectStarfallUiMonsterGuide(global) {
  'use strict';

  function getMonsterGuideRegionAction(region, options) {
    const source = region || {};
    const settings = options || {};
    const keepsSearchFocus = source.type === 'monster-guide-search' || source.type === 'monster-guide-search-clear';
    const blurSearch = !!settings.searchFocused && !keepsSearchFocus;
    if (source.type === 'monster-guide-search') {
      return { handled: true, phase: 'search', type: 'focusSearch', blurSearch: false };
    }
    if (source.type === 'monster-guide-search-clear') {
      return { handled: true, phase: 'search', type: 'clearSearch', blurSearch: false };
    }
    if (source.type === 'monster-guide-filter') {
      return {
        handled: true,
        phase: 'search',
        type: 'setFilter',
        filterId: source.filterId || 'all',
        blurSearch
      };
    }
    if (source.type === 'monster-guide-select') {
      return { handled: true, phase: 'selection', type: 'selectEnemy', enemyId: source.enemyId, blurSearch };
    }
    return { handled: false, phase: '', type: '', blurSearch };
  }

  function guideRate(chance) {
    const percent = Number(chance || 0) * 100;
    if (percent > 0 && percent < 0.0001) return '<0.0001%';
    return `${Number(percent.toFixed(4))}%`;
  }

  function getMonsterGuidePage(monster, query, position, rates) {
    const info = monster.dropInfo || {};
    const visible = (info.visibleRows || info.rows || []).filter(row => row.knownState !== 'hidden');
    const key = monster.id + '|' + query;
    const matched = row => query && (query === 'boss gear' ? row.tableId === 'bossSet' :
      String(row.displayLabel || row.label).toLowerCase().includes(query));
    const first = visible.findIndex(matched);
    const pages = Math.max(1, Math.ceil(visible.length / 8));
    const requested = position?.key === key ? position.page : Math.floor(first / 8);
    const page = Math.max(0, Math.min(pages - 1, requested));
    const start = page * 8;
    const rows = visible.slice(start, start + 8).map(row => {
      const set = row.tableId === 'bossSet';
      const from = rates?.chances?.[row.tableId];
      const rate = from == null ? row.chancePerKill : from * row.entryChance;
      const qty = row.quantityMin === row.quantityMax ? row.quantityMin : `${row.quantityMin}–${row.quantityMax}`;
      const amount = row.kind === 'currency' ? '1 pouch' : `×${qty}`;
      const odds = set ? 'Separate set roll' : row.oddsUnlocked ?
        `${guideRate(row.chancePerKill)} → ${guideRate(rate)}` : row.oddsHiddenReason || 'Odds locked';
      const found = row.obtainedCount ? `Found ${row.obtainedCount}` : row.rarityTier || row.rarity || '';
      return { row, label: row.displayLabel || row.label, found, amount, odds, match: !!matched(row) };
    });
    const catalog = monster.unlockState?.dropList;
    const boss = monster.category === 'boss';
    const unlock = boss ? '5 clears' : '25 kills';
    const count = visible.length ? `${start + 1}–${start + rows.length} of ${visible.length}` : 'No known drops';
    let summary = `Full catalog at ${unlock}. Found items appear early.`;
    if (catalog) {
      summary = monster.unlockState?.exactOdds && rates
        ? `Table hits per defeat · ${rates.base.toFixed(2)} base → ${rates.adjusted.toFixed(2)} adjusted`
        : `Odds at ${boss ? '10' : '50'} defeats · ultra-rare at ${boss ? '20' : '100'}`;
    }
    const coupon = rates?.coupon > 1 ? `${rates.coupon}× coupon` : 'no coupon';
    const reference = rates && monster.unlockState?.exactOdds
      ? `Lv ${rates.level} · this map · ${rates.affixes || 'no affixes'} · ${coupon}` : '';
    const setNote = rates?.set && monster.sighted
      ? (monster.unlockState?.exactOdds ? `Any set piece ${guideRate(rates.set.base)} → ${guideRate(rates.set.adjusted)}. ` : '') +
        'Farm and coupons do not boost set gear.' : '';
    return { key, page, pages, count, summary, reference, setNote, rows };
  }

  function getMonsterGuideMark(monster, farm, now) {
    const selected = farm?.enemyId === monster.id;
    const seconds = selected ? Math.max(0, Math.ceil(farm.bonusUntil - now)) : 0;
    const active = seconds > 0;
    const streak = Number(farm?.streak || 0);
    const elapsed = now - Number(farm?.lastDefeatAt || 0);
    const atRisk = selected && streak > 0 && elapsed > 60;
    const time = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
    const status = active ? `Mark ${time}` : 'Mark expired';
    const rule = !streak ? 'Target kills renew the mark for 15 min.' : atRisk ?
      'Next other kill resets streak. Target kill keeps it.' :
      `Other kills reset only after 60 s · ${Math.floor(Math.max(0, elapsed))} s elapsed.`;
    const text = selected ? `${status} · ${rule}` : streak ?
      'Switching targets resets your streak.' : 'Target kills renew a 15 min mark.';
    return { active, atRisk, text, action: active ? `Farm ${streak}` : 'Target Farm' };
  }

  function createMonsterGuideUiHelpers() {
    return Object.freeze({
      getMonsterGuideRegionAction,
      getMonsterGuidePage,
      getMonsterGuideMark
    });
  }

  const api = {
    createMonsterGuideUiHelpers,
    getMonsterGuideRegionAction,
    getMonsterGuidePage,
    getMonsterGuideMark
  };

  const modules = global.ProjectStarfallUiModules || {};
  modules.monsterGuide = Object.assign({}, modules.monsterGuide || {}, api);
  global.ProjectStarfallUiModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
