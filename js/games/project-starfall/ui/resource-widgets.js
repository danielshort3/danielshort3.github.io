(function initProjectStarfallUiResourceWidgets(global) {
  'use strict';

  const SKILL_PATH_HINTS = Object.freeze({
    fighter: Object.freeze([
      Object.freeze({ label: 'Leveling', summary: 'Chain Heavy Strike on one enemy, then spend Momentum with Momentum Burst.' }),
      Object.freeze({ label: 'Bossing', summary: 'Use Power Break to crack defenses, then stay close with Dash Slash.' })
    ]),
    mage: Object.freeze([
      Object.freeze({ label: 'Leveling', summary: 'Use Spell Mark before Energy Release for a wider, stronger blast.' }),
      Object.freeze({ label: 'Control', summary: 'Blink out of reach and cast Magic Bolt to rebuild Energy.' })
    ]),
    archer: Object.freeze([
      Object.freeze({ label: 'Leveling', summary: 'Build Focus with Quick Shot, then mark a target for Focused Volley.' }),
      Object.freeze({ label: 'Bossing', summary: 'Keep your distance with Roll Shot and renew the mark with Marked Shot.' })
    ]),
    guardian: Object.freeze([
      Object.freeze({ label: 'Survival', summary: 'Build Impact with Shield Bash and Impact Guard, then use Retaliation Wave.' }),
      Object.freeze({ label: 'Bossing', summary: "Retaliation Wave spends up to 45 Impact. Guardian's Verdict spends it all." })
    ]),
    berserker: Object.freeze([
      Object.freeze({ label: 'Leveling', summary: 'Build Rage with Blood Cleave and Rage Surge. Use Crimson Recovery to heal.' }),
      Object.freeze({ label: 'Burst', summary: 'Crimson Recovery spends up to 40 Rage. Last Stand spends all Rage.' })
    ]),
    duelist: Object.freeze([
      Object.freeze({ label: 'Tempo', summary: 'Repeat Quick Cut on one enemy, then spend Tempo with Momentum Burst.' }),
      Object.freeze({ label: 'Mobility', summary: 'Use Flash Step to stay in reach before the combo expires.' })
    ]),
    fireMage: Object.freeze([
      Object.freeze({ label: 'Burst', summary: 'Use Burning Mark first. Inferno Burst spends all Heat and hits burning enemies harder.' }),
      Object.freeze({ label: 'Mobbing', summary: 'Start a burn with Fireball, then use Wildfire to spread it.' })
    ]),
    runeMage: Object.freeze([
      Object.freeze({ label: 'Setup', summary: 'Set up enemies with Rune Mark or Ground Glyph, then trigger Rune Detonation.' }),
      Object.freeze({ label: 'Support', summary: 'Rune Detonation consumes links and marks, plus up to 40 Runic Energy.' })
    ]),
    stormMage: Object.freeze([
      Object.freeze({ label: 'Burst', summary: 'Build 40 Charge with Chain Bolt so Energy Release can arc to another enemy.' }),
      Object.freeze({ label: 'Mobbing', summary: 'Chain Bolt clears clusters; watch Charge' })
    ]),
    sniper: Object.freeze([
      Object.freeze({ label: 'Bossing', summary: 'Use Weak Point Mark, then land Execution Shot at 35% enemy HP or less.' }),
      Object.freeze({ label: 'Precision', summary: 'Hit a weak point with One Perfect Shot to spend all Aim.' })
    ]),
    trapper: Object.freeze([
      Object.freeze({ label: 'Control', summary: 'Place Snare Trap and Tripwire together. Detonate works even before they arm.' }),
      Object.freeze({ label: 'Mobbing', summary: 'Detonate can spend up to 40 Preparation for extra damage.' })
    ]),
    beastArcher: Object.freeze([
      Object.freeze({ label: 'Hybrid', summary: 'Build Bond with Companion Strike, then use Marked Shot and Focused Volley.' }),
      Object.freeze({ label: 'Sustain', summary: 'Pack Call spends up to 40 Bond for extra recovery.' })
    ])
  });

  const RESOURCE_WIDGET_META = Object.freeze({
    fighter: Object.freeze({ type: 'bar', label: 'Momentum', detail: 'Impact resource', segments: 5 }),
    mage: Object.freeze({ type: 'orb', label: 'Energy', detail: 'Spell resource', segments: 5 }),
    archer: Object.freeze({ type: 'pips', label: 'Focus', detail: 'Mark payoff', segments: 5 }),
    guardian: Object.freeze({ type: 'segments', label: 'Stored Impact', detail: 'Shield remaining', segments: 5 }),
    berserker: Object.freeze({ type: 'danger', label: 'Rage', detail: 'Low HP increases payoff', segments: 5 }),
    duelist: Object.freeze({ type: 'pips', label: 'Tempo', detail: 'Same-target rhythm', segments: 5 }),
    fireMage: Object.freeze({ type: 'heat', label: 'Heat', detail: 'Burning targets', segments: 5 }),
    runeMage: Object.freeze({ type: 'runes', label: 'Runic Energy', detail: 'Linked or marked targets', segments: 3 }),
    stormMage: Object.freeze({ type: 'charge', label: 'Charge', detail: 'Chain readiness', segments: 5 }),
    sniper: Object.freeze({ type: 'aim', label: 'Aim', detail: 'Weak-point pressure', segments: 3 }),
    trapper: Object.freeze({ type: 'traps', label: 'Preparation', detail: 'Armed traps', segments: 4 }),
    beastArcher: Object.freeze({ type: 'bond', label: 'Bond', detail: 'Companion readiness', segments: 4 })
  });

  function clampValue(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  function getSkillPathHints(owner) {
    return SKILL_PATH_HINTS[owner] || [];
  }

  function getResourceWidgetData(snapshot, options) {
    const settings = options || {};
    const clamp = settings.clamp || clampValue;
    const player = snapshot?.state?.player;
    if (!player?.classId) return null;
    const classId = player.advancedClassId || player.classId;
    const metaByClass = settings.resourceWidgetMeta || RESOURCE_WIDGET_META;
    const meta = metaByClass[classId] || metaByClass[player.classId] || metaByClass.fighter;
    const classData = snapshot.advancedData || snapshot.classData || {};
    const max = Math.max(1, Number(snapshot.stats?.secondaryResourceMax || 1));
    const value = clamp(Number(player.resource || 0), 0, max);
    const ratio = value / max;
    const time = settings.nowSeconds ?? Date.now() / 1000;
    const mechanics = player.classMechanics || {};
    const skills = snapshot.state.skills || {};
    const targetState = snapshot.resourceTargets;
    const targets = targetState?.classId === classId ? targetState.count : 0;
    const widget = {
      id: classId, type: meta.type, label: classData.resourceName || meta.label,
      color: classData.resourceColor || '#7bdff2',
      value, max, ratio, segments: meta.segments, filled: Math.floor(ratio * meta.segments),
      status: '', compactStatus: '', detail: meta.detail, active: false, danger: false, threshold: 0
    };
    // Thresholds indicate a fully funded bonus, not whether a skill can be
    // cast. Cooldowns, MP and unlocks are handled by the skill buttons.
    switch (classId) {
      case 'fighter': {
        const combo = mechanics.fighterComboExpiresAt > time && (!targetState || targets)
          ? clamp(mechanics.fighterComboStacks || 0, 0, 3) : 0;
        widget.status = `Combo ×${combo}`;
        widget.compactStatus = `×${combo}`;
        widget.detail = `Heavy Strike combo ${combo}/3`;
        widget.active = combo > 0;
        if (skills.fighter_momentum_burst) widget.threshold = 45 + 2 * skills.fighter_momentum_burst;
        break;
      }
      case 'mage':
      case 'archer': {
        const marked = targetState ? targets : Number(snapshot.markedEnemyCount || 0);
        widget.status = `${marked} marked`;
        widget.detail = `${marked} marked for ${classId === 'mage' ? 'Energy Release' : 'Focused Volley'}`;
        widget.active = marked > 0;
        if (classId === 'mage' && skills.mage_energy_release) widget.threshold = 45 + 3 * skills.mage_energy_release;
        if (classId === 'archer' && marked && skills.archer_focused_volley) widget.threshold = 40 + 2 * skills.archer_focused_volley;
        break;
      }
      case 'guardian': {
        const shield = Math.ceil(Math.max(0, player.shield || 0));
        widget.compactLabel = 'Impact';
        widget.status = `Shield ${shield}`;
        widget.detail = `${shield} shield remaining`;
        widget.active = shield > 0;
        if (skills.guardian_retaliation_wave) widget.threshold = 45;
        break;
      }
      case 'berserker': {
        const health = clamp(Number(player.hp || 0) / Math.max(1, Number(snapshot.stats?.maxHp || 1)), 0, 1);
        widget.status = `${Math.round(health * 100)}% HP`;
        widget.detail = `${widget.status} · Damage grows as HP falls`;
        widget.danger = health <= 0.35;
        if (skills.berserker_crimson_recovery) widget.threshold = 40;
        break;
      }
      case 'duelist': {
        const remaining = Math.max(0, (mechanics.duelistTempoExpiresAt || 0) - time);
        const tempo = remaining ? clamp(mechanics.duelistTempo || 0, 0, 5) : 0;
        widget.status = tempo ? `×${tempo} · ${Math.ceil(remaining)}s` : '×0';
        widget.detail = `${tempo}/5 Tempo stacks${tempo ? ' · ' + Math.ceil(remaining) + 's left' : ''}`;
        widget.active = tempo > 0;
        if (skills.fighter_momentum_burst) widget.threshold = 45 + 2 * skills.fighter_momentum_burst;
        break;
      }
      case 'fireMage':
        widget.status = `${targets} burning`;
        widget.detail = `${targets} burning · ${ratio === 1 ? 'Full Heat' : 'Build Heat for Inferno Burst'}`;
        widget.active = targets > 0;
        break;
      case 'runeMage':
        widget.compactLabel = 'Runes';
        widget.status = `${targets} primed`;
        widget.detail = `${targets} linked or marked for Rune Detonation`;
        widget.active = targets > 0;
        if (targets && skills.rune_mage_rune_detonation) widget.threshold = 40;
        break;
      case 'stormMage':
        if (skills.mage_energy_release) {
          widget.threshold = 40;
          widget.active = value >= widget.threshold;
          widget.status = widget.active ? 'Arc +1' : 'Arc at 40';
          widget.detail = widget.active ? 'Energy Release can arc to one more enemy' : 'Energy Release gains an arc at 40 Charge';
        } else {
          widget.status = 'Chain Bolt';
          widget.detail = 'Build Charge with Chain Bolt';
        }
        break;
      case 'sniper': {
        const executionTargets = skills.sniper_execution_shot && targetState?.executionTargets || 0;
        const weakPoints = `${targets} weak point${targets === 1 ? '' : 's'}`;
        widget.status = executionTargets ? 'Weak ≤35%' : weakPoints;
        widget.detail = `${weakPoints} exposed${executionTargets ? ' · ' + executionTargets + ' at 35% HP or less' : ''}`;
        widget.active = targets > 0;
        break;
      }
      case 'trapper': {
        let armed = 0;
        let total = 0;
        for (const object of player.activeSkillObjects || []) {
          if (object?.type !== 'trap' || !(object.charges > 0 && object.expiresAt > time)) continue;
          total += 1;
          if (object.armedAt <= time) armed += 1;
        }
        widget.compactLabel = 'Prep';
        widget.status = armed === total ? `${armed} armed` : `${armed}/${total} armed`;
        widget.detail = `${armed} armed · ${total} available to detonate`;
        widget.active = total > 0;
        if (total && skills.trapper_detonate) widget.threshold = 40;
        break;
      }
      case 'beastArcher': {
        const volleyTargets = targetState?.volleyTargets || 0;
        widget.status = volleyTargets ? `${volleyTargets} marked` : `Pack ×${targets}`;
        widget.detail = `${targets} pack-marked · ${volleyTargets} marked for Focused Volley`;
        widget.active = targets > 0 || volleyTargets > 0;
        if (volleyTargets && skills.archer_focused_volley) widget.threshold = 40 + 2 * skills.archer_focused_volley;
        else if (skills.beast_archer_pack_call) widget.threshold = 40;
        break;
      }
    }
    widget.funded = value >= (widget.threshold || max);
    return widget;
  }

  function getCanvasResourceWidgetMetadata(widget, x, y, w, h, options) {
    if (!widget) return null;
    const settings = options || {};
    const format = settings.formatAbbreviatedInteger || String;
    const capacity = format(Math.ceil(widget.max));
    const value = `${format(Math.floor(widget.value))}/${capacity}`;
    const compact = w < 195;
    const fontSize = compact ? 11 : 12;
    const padding = compact ? 4 : 6;
    const width = w - 2 * padding;
    // Keep the columns steady when the counter crosses a digit boundary.
    const valueW = Math.min(width * 0.37, Math.ceil((capacity.length * 2 + 1) * fontSize * 0.58));
    const labelBudget = width - valueW - 6;
    const compactName = widget.compactLabel && labelBudget < (widget.label.length + 10) * fontSize * 0.59;
    const label = compactName ? widget.compactLabel : widget.label;
    const status = compact && widget.compactStatus || widget.status;
    const text = { font: `750 ${fontSize}px system-ui`, y: y + (h - 3) / 2, baseline: 'middle', maxLines: 1 };
    const labelW = Math.min(labelBudget - 26, Math.ceil(label.length * fontSize * (widget.id === 'fighter' ? 0.72 : 0.59)));
    const statusW = labelBudget - labelW;
    const statusColor = widget.danger ? '#ffaba2' : widget.active
      ? widget.id === 'guardian' ? '#86e6f2' : '#ffda80' : '#b8cddc';
    const track = { x: x + padding, y: y + h - 3, w: width, h: 2, fill: 'rgba(216,244,255,0.21)' };
    const progress = { ...track, w: width * widget.ratio, fill: widget.color };
    const threshold = widget.threshold > 0 && widget.threshold < widget.max ? {
      x: track.x + width * widget.threshold / widget.max - 1,
      y: track.y - 1, w: 2, h: 4, fill: widget.funded ? '#ffda80' : '#e2f1fa'
    } : null;
    return {
      frame: {
        x, y, w, h, radius: 5,
        fill: widget.danger ? '#3b1e23' : '#0c2437',
        stroke: widget.danger ? '#f06a60' : widget.funded ? '#f2c45e' : 'rgba(171,216,244,0.34)'
      },
      labelText: { ...text, x: x + padding, value: label, color: '#e2f4ff', maxWidth: labelW },
      statusText: { ...text, x: x + padding + labelW + 3 + statusW / 2, value: status, color: statusColor, align: 'center', maxWidth: statusW },
      valueText: { ...text, x: x + w - padding, value, color: '#ffffff', align: 'right', maxWidth: valueW },
      track, progress, threshold
    };
  }

  function drawCanvasResourceWidget(ctx, widget, x, y, w, h, options) {
    const settings = options || {};
    const { drawRoundRect, drawFillRect, drawCanvasText } = settings;
    if (!widget || !drawRoundRect || !drawFillRect || !drawCanvasText) return false;
    const meta = getCanvasResourceWidgetMetadata(widget, x, y, w, h, settings);
    drawRoundRect(meta.frame);
    drawFillRect(meta.track);
    if (meta.progress.w > 0) drawFillRect(meta.progress);
    if (meta.threshold) drawFillRect(meta.threshold);
    drawCanvasText(meta.labelText);
    drawCanvasText(meta.statusText);
    drawCanvasText(meta.valueText);
    return true;
  }

  function createResourceWidgetUiHelpers(options) {
    const settings = options || {};
    return Object.freeze({
      getSkillPathHints,
      getResourceWidgetData(snapshot) {
        const helperOptions = {
          clamp: settings.clamp,
          resourceWidgetMeta: settings.resourceWidgetMeta
        };
        if (Object.prototype.hasOwnProperty.call(settings, 'nowSeconds')) {
          helperOptions.nowSeconds = settings.nowSeconds;
        } else if (typeof settings.getNowSeconds === 'function') {
          helperOptions.nowSeconds = settings.getNowSeconds();
        }
        return getResourceWidgetData(snapshot, helperOptions);
      },
      getCanvasResourceWidgetMetadata(widget, x, y, w, h) {
        return getCanvasResourceWidgetMetadata(widget, x, y, w, h, {
          formatAbbreviatedInteger: settings.formatAbbreviatedInteger
        });
      },
      drawCanvasResourceWidget(ctx, widget, x, y, w, h, drawOptions) {
        return drawCanvasResourceWidget(ctx, widget, x, y, w, h, Object.assign({}, drawOptions || {}, {
          formatAbbreviatedInteger: settings.formatAbbreviatedInteger
        }));
      }
    });
  }

  const api = {
    SKILL_PATH_HINTS,
    RESOURCE_WIDGET_META,
    createResourceWidgetUiHelpers,
    getSkillPathHints,
    getResourceWidgetData,
    getCanvasResourceWidgetMetadata,
    drawCanvasResourceWidget
  };

  const modules = global.ProjectStarfallUiModules || {};
  modules.resourceWidgets = Object.assign({}, modules.resourceWidgets || {}, api);
  global.ProjectStarfallUiModules = modules;

  if (typeof module === 'object' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
