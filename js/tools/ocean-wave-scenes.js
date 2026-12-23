(() => {
  'use strict';

  const KEY = 'ds-ocean-favorites-v1';
  const MAX_SCENES = 12;
  const radians = Math.PI * 2;
  const element = name => document.getElementById('ocean-wave-' + name);

  function setupFavorites(snapshot, restore) {
    const list = element('favorites');
    const name = element('favorite-name');
    const message = element('favorite-message');
    const save = element('save');
    const load = element('restore');
    const remove = element('forget');
    let scenes = [];
    const refresh = index => {
      list.replaceChildren(...scenes.map((scene, i) => new Option(scene.name, String(i))));
      if (scenes.length) list.selectedIndex = index;
      else list.add(new Option('No saved scenes yet'));
      remove.disabled = load.disabled = list.disabled = !scenes.length;
      remove.textContent = 'Remove';
    };
    try {
      const items = JSON.parse(localStorage.getItem(KEY) || '[]');
      if (!Array.isArray(items) || !items.every(item => typeof item?.name === 'string' && typeof item.view === 'string')) {
        throw Error('Invalid saved scenes');
      }
      scenes = items;
    } catch {
      save.disabled = true;
      message.textContent = 'Cannot read saved scenes. You can still copy a link.';
    }
    refresh(0);
    const commit = (next, index, text) => {
      try {
        localStorage.setItem(KEY, JSON.stringify(next));
        scenes = next;
        refresh(index);
        message.textContent = text;
        return true;
      } catch {
        message.textContent = 'Could not save this change. Check browser storage.';
        return false;
      }
    };
    list.addEventListener('change', () => {
      remove.textContent = 'Remove';
      message.textContent = '';
    });
    save.addEventListener('click', () => {
      const label = name.value.trim();
      if (!label || scenes.some(scene => scene.name === label)) {
        message.textContent = 'Enter a new name for this view.';
        name.focus();
        return;
      }
      if (scenes.length >= MAX_SCENES) {
        message.textContent = 'All 12 slots are full. Remove a scene to save another.';
        return;
      }
      if (commit([{ name: label, view: snapshot() }, ...scenes], 0, 'Saved ' + label + '.')) name.value = '';
    });
    name.addEventListener('keydown', event => {
      if (event.key === 'Enter') { event.preventDefault(); save.click(); }
    });
    load.addEventListener('click', () => {
      const scene = scenes[list.selectedIndex];
      if (!scene) return;
      restore(new URLSearchParams(scene.view));
      remove.textContent = 'Remove';
      message.textContent = 'Loaded ' + scene.name + '.';
    });
    remove.addEventListener('click', () => {
      if (remove.textContent === 'Remove') {
        remove.textContent = 'Confirm removal';
        return;
      }
      commit(scenes.filter((_, i) => i !== list.selectedIndex), 0, 'Scene removed.');
    });
    remove.addEventListener('blur', () => { remove.textContent = 'Remove'; });
  }

  // Project world positions through the same yaw, pitch and field of view as the water.
  function drawLife(ctx, view, t, state) {
    const { width, height } = ctx.canvas;
    let painted = false;
    const sy = Math.sin(view.yaw), cy = Math.cos(view.yaw);
    const sp = Math.sin(view.pitch), cp = Math.cos(view.pitch);
    const focus = height / (2 * Math.tan(view.fovY / 2));
    const light = (state.mood === 'dusk' ? 0.7 : 1) * (1 - 0.65 * (state.night || 0)) * (1 - 0.45 * (state.rain || 0));
    function at(x, y, z, draw) {
      const dx = x - view.x, dz = z - view.z, dy = y - view.height;
      const forward = dx * sy + dz * cy;
      const depth = forward * cp + dy * sp;
      if (depth < (state.submerged ? 1.2 : 10)) return;
      const scale = focus / depth;
      const u = width / 2 + (dx * cy - dz * sy) * scale;
      const v = height / 2 - (dy * cp - forward * sp) * scale;
      const margin = state.submerged ? 0.28 * scale : width * 0.2;
      if (u < -margin || u > width + margin || v < -margin || v > height + margin) return;
      painted = true;
      ctx.save();
      ctx.translate(u, v);
      ctx.scale(scale, scale);
      const visibility = state.submerged
        ? Math.min(0.95, (depth - 1.2) * 1.5) * Math.exp(-0.085 * depth) * Math.min(1, (16 - depth) * 0.25)
        : Math.min(0.88, (depth - 10) / 32);
      ctx.globalAlpha = visibility * light;
      draw();
      ctx.restore();
    }
    if (state.submerged) {
      // Advect two shoals in opposite directions. Only visit world cells
      // intersecting the clear water around the viewer. Turning the camera
      // leaves their paths in place, including the delayed turns of stragglers.
      const bed = state.sceneKind === 'cove' ? window.OceanWaveShaders?.getWaterDepth : null;
      for (let row = 0; row < 2; row++) {
        const heading = row ? -1 : 1;
        const originX = row ? 4.7 - t * 0.64 : (bed ? -8.6 : -2.4) + t * 0.51;
        const originZ = row ? 10.5 : 5.2;
        const col = Math.round((view.x - originX) / 22);
        const line = Math.round((view.z - originZ) / 20);
        for (let j = line - 1; j <= line + 1; j++) {
          for (let k = col - 1; k <= col + 1; k++) {
            const cx = originX + k * 22;
            const cz = originZ + j * 20;
            const dx = cx - view.x, dz = cz - view.z;
            if (dx * dx + dz * dz > 400 || dx * sy + dz * cy < -4) continue;
            const seed = j * 2.63 + k * 4.71 + row * 1.75;
            for (let i = 0; i < 9; i++) {
              const id = seed + i * 2.4;
              const beat = t * (10 + 1.6 * Math.sin(id)) + id;
              const turn = t * 0.39 + seed - i * 0.13;
              const x = cx + heading * (1.65 - i * 0.42) + Math.sin(id + t * 0.6) * 0.16;
              const z = cz + Math.sin(turn) * 0.98 + Math.cos(id) * 0.78;
              if ((x - view.x) ** 2 + (z - view.z) ** 2 > 16 ** 2) continue;
              const depth = bed ? bed(x, z, state.tideLevel) : 18;
              if (depth < 0.55) continue;
              const y = -Math.min(depth - 0.24, 0.9 + row * 1.35 + 0.24 * Math.sin(id) + 0.19 * Math.sin(turn * 1.65 + id));
              at(x, y, z, () => {
                const side = Math.cos(view.yaw + heading * 0.65 * Math.cos(turn));
                const size = 0.26 + 0.05 * Math.cos(id);
                const tail = -0.5 - 0.17 * Math.cos(beat);
                ctx.scale(heading * (side < 0 ? -1 : 1) * size, size);
                ctx.rotate(-0.13 * Math.cos(turn * 1.65 + id));
                ctx.scale(0.2 + 0.8 * Math.abs(side), 1);
                ctx.fillStyle = '#123e49';
                ctx.beginPath();
                ctx.moveTo(-0.36, -0.04);
                ctx.quadraticCurveTo(-0.17, -0.14, -0.04, -0.14);
                ctx.lineTo(-0.10, -0.22);
                ctx.lineTo(0.13, -0.145);
                ctx.quadraticCurveTo(0.36, -0.15, 0.49, 0.025);
                ctx.quadraticCurveTo(0.22, 0.21, -0.36, 0.035);
                ctx.lineTo(tail, 0.17);
                ctx.lineTo(tail + 0.09, 0);
                ctx.lineTo(tail, -0.16);
                ctx.fill();
                ctx.globalAlpha *= 0.42 + 0.22 * Math.sin(beat * 0.5);
                ctx.fillStyle = '#a1e4d4';
                ctx.beginPath();
                ctx.moveTo(-0.33, -0.015);
                ctx.quadraticCurveTo(0.14, -0.14, 0.39, 0.035);
                ctx.quadraticCurveTo(0.18, 0.17, -0.33, -0.015);
                ctx.fill();
                ctx.fillStyle = '#062933';
                ctx.fillRect(0.29, -0.043, 0.057, 0.057);
              });
            }
          }
        }
      }
      return painted;
    }
    const ink = state.mood === 'dusk' ? '#283445' : '#354c59';
    for (let i = 0; i < 5; i += 1) {
      const turn = t * 0.24 - i * 0.36;
      const phase = i * 2.1 + t * (1.1 + i * 0.056);
      const x = (t * 4.7 + 104) % 290 - 145 + 4 * i + Math.sin(phase * 0.5) * 2;
      const z = 64 + i * 5 + Math.sin(turn) * 13;
      at(x, 10 + i * 1.1 + Math.cos(turn * 0.8) * 2 + Math.sin(phase) * 0.55, z, () => {
        const flap = Math.max(0, Math.cos(phase));
        const wing = t * 15 + i;
        const tip = -0.09 + 0.43 * Math.sin(wing) * flap;
        const elbow = -0.2 + 0.21 * Math.sin(wing + 0.6) * flap;
        ctx.rotate(0.22 * Math.sin(turn) + 0.08 * Math.cos(phase));
        ctx.scale(0.86 + 0.14 * Math.sin(turn), 1);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 0.08;
        ctx.beginPath();
        ctx.moveTo(-0.81, tip);
        ctx.quadraticCurveTo(-0.3, elbow, 0, 0.02);
        ctx.quadraticCurveTo(0.4, elbow, 0.81, tip);
        ctx.stroke();
        ctx.fillStyle = '#e9e9df';
        ctx.fillRect(-0.11, -0.04, 0.28, 0.1);
      });
    }
    if (state.sceneKind !== 'ocean') return painted;
    for (let i = 0; i < 2; i += 1) {
      const z = 270 + 165 * i + Math.sin(t * 0.026 + i) * 25;
      const drift = ((t * 1.65 + 402 + i * 105) % 700 - 350) * (i ? -1 : 1);
      const roll = Math.sin(t * 0.83 + i * 3) + Math.sin(t * 1.24 + i) * 0.38;
      at(drift, roll * state.waveHeight * 0.3, z, () => {
        const billow = Math.min(1, state.wind / 10) * (0.72 + 0.28 * Math.sin(t * 2.1 + i));
        ctx.scale((i ? -1 : 1) * (cy < 0 ? -1 : 1), 1);
        ctx.save();
        ctx.rotate(roll * Math.min(0.1, 0.025 + state.waveHeight * 0.03));
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.moveTo(-5, -1.2);
        ctx.lineTo(5.1, -1.2);
        ctx.quadraticCurveTo(4.25, -0.19, 3.1, 0);
        ctx.lineTo(-3.7, 0);
        ctx.fill();
        ctx.fillRect(-0.2, -14, 0.28, 13);
        ctx.fillStyle = state.mood === 'golden' ? '#ffe2b6' : '#fff9e7';
        ctx.beginPath();
        ctx.moveTo(-0.55, -13.5);
        ctx.quadraticCurveTo(-3.8 - billow, -8, -4.8, -2.1);
        ctx.lineTo(-0.55, -2.1);
        ctx.fill();
        ctx.fillStyle = '#d1d9d8';
        ctx.beginPath();
        ctx.moveTo(0.25, -11.4);
        ctx.quadraticCurveTo(3.15 + billow, -7, 4.6, -2.1);
        ctx.lineTo(0.25, -2.1);
        ctx.fill();
        ctx.restore();
        ctx.globalAlpha *= 0.34;
        ctx.fillStyle = '#fff';
        for (let streak = 0; streak < 5; streak++) {
          const age = (t * 0.29 + streak * 0.2) % 1;
          ctx.fillRect(2 - age * 21, 0.2 + 0.18 * Math.sin(age * 11 + i), 4 * (1 - age), 0.35);
        }
      });
    }
    // Launch and re-entry spray stay at their respective impact points.
    const pass = Math.floor((t + 12) / 47);
    const dt = (t + 12) % 47 - 20 - 10 * Math.sin(pass * 7.41);
    if (dt < -0.3 || dt > 2.8 || state.waveHeight > 2.5) return painted;
    const startX = -12 + 14 * Math.sin(pass * 4.2);
    const z = 50 + 18 * Math.sin(pass * 2.8);
    const speed = 7.5 + Math.sin(pass);
    const lift = 6.5 + 0.7 * Math.cos(pass * 2.3);
    const landing = 2 * lift / 9.81;
    for (const impact of [0, landing]) {
      const age = dt - impact;
      if (age < 0 || age > 1.2) continue;
      at(startX + speed * impact, 0, z, () => {
        ctx.globalAlpha *= 0.8 * (1 - age / 1.2);
        ctx.fillStyle = '#e2f7f5';
        ctx.fillRect(-0.2 - age, -0.04, 0.4 + age * 2.6, 0.1);
        for (let i = 0; i < 21; i++) {
          const h = age * (3 + 1.85 * Math.sin(i * 17.8) - 4.905 * age);
          if (h > 0) ctx.fillRect(age * (1 + 2.2 * Math.sin(i * 12)), -h, 0.05, 0.09);
        }
      });
    }
    if (dt > landing + 0.22) return painted;
    const y = lift * dt - 4.905 * dt * dt;
    at(startX + speed * dt, y, z, () => {
      ctx.beginPath();
      ctx.rect(-5, -10, 10, 10 + y);
      ctx.clip();
      ctx.scale(cy < 0 ? -1 : 1, 1);
      ctx.rotate(-Math.atan2(lift - 9.81 * dt, speed));
      ctx.fillStyle = '#234659';
      ctx.beginPath();
      ctx.moveTo(-1.2, 0.18);
      ctx.quadraticCurveTo(-0.8, -0.12, -0.25, -0.22);
      ctx.lineTo(-0.35, -0.55);
      ctx.quadraticCurveTo(-0.04, -0.49, 0.09, -0.24);
      ctx.quadraticCurveTo(0.83, -0.3, 1.02, 0.02);
      ctx.lineTo(1.3, 0.14);
      ctx.quadraticCurveTo(0.86, 0.27, 0.32, 0.22);
      ctx.lineTo(-0.07, 0.5);
      ctx.lineTo(0.04, 0.18);
      ctx.quadraticCurveTo(-0.6, 0.05, -1.13, 0.3);
      const tail = 0.18 * Math.sin(dt * 8);
      ctx.lineTo(-1.56, 0.56 + tail);
      ctx.lineTo(-1.39, 0.21 + tail);
      ctx.lineTo(-1.63, -0.01 + tail);
      ctx.fill();
      ctx.fillStyle = '#91b0b9';
      ctx.beginPath();
      ctx.moveTo(0.98, 0.15);
      ctx.quadraticCurveTo(0.59, 0.05, 0.02, 0.16);
      ctx.quadraticCurveTo(0.52, 0.3, 0.98, 0.15);
      ctx.fill();
    });
    return painted;
  }

  function setupTides({ state, motion, onTide, visitShore }) {
    const stage = element('stage');
    const toggle = element('tides');
    const panel = element('tide-panel');
    if (!toggle || !panel) return null;
    const range = element('tide-phase');
    const period = element('tide-period');
    const level = element('tide-level');
    const badge = element('tide-badge');
    const marker = element('tide-marker');
    const help = element('tide-help');
    const stops = panel.querySelectorAll('[data-ocean-tide]');
    let nextRefresh = 0;
    let lastPhase = null;
    const setOpen = open => {
      panel.hidden = !open;
      toggle.setAttribute('aria-expanded', String(open));
      stage.classList.toggle('is-tide-open', open);
    };
    const close = (focus = false) => {
      setOpen(false);
      if (focus) toggle.focus({ preventScroll: true });
    };
    const refresh = (t = 0) => {
      if (t && t < nextRefresh) return;
      nextRefresh = t + 0.125;
      const phase = state.tidePhase;
      const meters = (state.tideLevel >= 0.005 ? '+' : '') + (Math.abs(state.tideLevel) < 0.005 ? 0 : state.tideLevel).toFixed(2) + ' m';
      const value = state.sceneKind === 'cove' ? meters : '';
      if (badge.textContent !== value) badge.textContent = value;
      if (!t) toggle.title = state.sceneKind === 'cove' ? 'Adjust the tide' : 'View tides in Quiet cove';
      if (panel.hidden) return;
      const direction = phase < 0.5 || phase > 99.5 ? 'Low' : Math.abs(phase - 50) < 0.5
        ? 'High' : phase < 50 ? 'Rising' : 'Falling';
      const text = direction + ' · ' + meters;
      // The moving marker has finer resolution than the controls and meter.
      if (level.textContent !== text) {
        level.textContent = text;
        range.setAttribute('aria-valuetext', text);
      }
      if (lastPhase !== phase) {
        lastPhase = phase;
        if (range.valueAsNumber !== Math.round(phase * 2) / 2) range.value = String(phase);
        marker.setAttribute('transform', 'translate(' + (6 + phase * 2.48) + ' ' + (26 - 20 * state.tideLevel) + ')');
        for (const stop of stops) {
          const pressed = String(Math.abs(phase - Number(stop.dataset.oceanTide)) < 0.25);
          if (stop.getAttribute('aria-pressed') !== pressed) stop.setAttribute('aria-pressed', pressed);
        }
      }
      const reduced = Boolean(motion?.matches);
      if (period.disabled !== reduced) period.disabled = reduced;
      if (period.value !== String(state.tidePeriod)) period.value = String(state.tidePeriod);
      let hint = 'Drag the curve or choose a phase. Heights are simulated.';
      if (period.disabled) hint = 'Manual tide only while reduced motion is on.';
      else if (state.tidePeriod) {
        const seconds = Math.ceil(((phase < 50 ? 50 : 100) - phase) * state.tidePeriod / 100);
        hint = state.paused ? 'Close Tides and press Play to resume.' : (phase < 50 ? 'High' : 'Low') + ' tide in '
          + Math.floor(seconds / 60) + ' min ' + String(seconds % 60).padStart(2, '0') + ' sec';
      }
      if (help.textContent !== hint) help.textContent = hint;
    };
    toggle.hidden = false;
    toggle.addEventListener('click', () => {
      if (!panel.hidden) return close();
      if (state.sceneKind !== 'cove') visitShore();
      setOpen(true);
      refresh();
    });
    element('tide-close').addEventListener('click', () => close(true));
    element('shore').addEventListener('click', () => { visitShore(); close(true); });
    range.addEventListener('input', () => onTide(range.valueAsNumber, 0));
    period.addEventListener('change', () => onTide(state.tidePhase, Number(period.value)));
    for (const stop of stops) stop.addEventListener('click', () => onTide(Number(stop.dataset.oceanTide), 0));
    const outside = event => {
      if (!panel.hidden && !panel.contains(event.target) && !toggle.contains(event.target)) close();
    };
    const escape = event => {
      if (event.key !== 'Escape' || panel.hidden) return;
      event.preventDefault();
      event.stopPropagation();
      close(true);
    };
    const rest = () => close();
    document.addEventListener('pointerdown', outside);
    document.addEventListener('focusin', outside);
    stage.addEventListener('keydown', escape, true);
    stage.addEventListener('ocean:rest', rest);
    return {
      refresh,
      dispose() {
        document.removeEventListener('pointerdown', outside);
        document.removeEventListener('focusin', outside);
        stage.removeEventListener('keydown', escape, true);
        stage.removeEventListener('ocean:rest', rest);
      }
    };
  }

  function create({ state, presets, motion, snapshot, restore, redraw, onWeather, onLighting, onTide, visitShore }) {
    const day = element('day-cycle'), weather = element('weather'), life = element('wildlife');
    const layer = element('life');
    const ctx = layer.getContext('2d');
    let paintedLife = false;
    const help = element('cycle-help');
    const hint = help.textContent;
    const skies = Object.values(presets).filter(sky => onTide || sky.mood !== 'moon');
    const interval = 240 / skies.length;
    const tides = onTide ? setupTides({ state, motion, onTide, visitShore }) : null;
    let seconds = 0, dayStart = 0, weatherStart = 0, lastChange = -1;
    let wind = 0, waves = 0;
    const manualWeather = () => { weather.checked = false; state.front = 0; };
    const stop = () => { day.checked = false; manualWeather(); };
    const motionChanged = () => {
      if (motion?.matches) { stop(); life.checked = false; layer.hidden = true; }
      if (motion?.matches && state.tidePeriod) onTide(state.tidePhase, 0);
      tides?.refresh();
      day.disabled = weather.disabled = Boolean(motion?.matches);
      life.disabled = !ctx || day.disabled;
      help.textContent = day.disabled ? 'Automatic changes and sea life are off while reduced motion is enabled.' : hint;
    };
    motionChanged();
    setupFavorites(snapshot, params => { stop(); restore(params); });
    day.addEventListener('change', () => {
      dayStart = seconds - interval * skies.findIndex(sky => sky.mood === state.mood);
    });
    weather.addEventListener('change', () => {
      weatherStart = seconds;
      state.front = 0;
      wind = state.wind;
      waves = state.waveHeight;
    });
    life.addEventListener('change', () => {
      if (!life.checked) layer.hidden = true;
      if (life.checked && state.paused) redraw();
    });
    return {
      stop,
      motionChanged,
      refreshTide(t) { tides?.refresh(t); },
      manualWeather,
      manualLight() { day.checked = false; },
      tick(t) {
        seconds = t;
        if ((!day.checked && !weather.checked) || t - lastChange < 0.5) return;
        lastChange = t;
        if (day.checked) {
          const phase = (t - dayStart) / interval;
          const sky = skies[Math.floor(phase) % skies.length], next = skies[(Math.floor(phase) + 1) % skies.length];
          const blend = (1 - Math.cos(Math.PI * (phase % 1))) / 2;
          onLighting(blend < 0.5 ? sky.mood : next.mood, sky.sunElevationDeg + (next.sunElevationDeg - sky.sunElevationDeg) * blend);
        }
        if (weather.checked) {
          const phase = (t - weatherStart) % 180;
          const mix = (1 - Math.cos(phase / 180 * radians)) / 2;
          // A passing front brings a lull to rough seas, or a swell to calm water.
          const rough = wind >= 10 || waves >= 2;
          state.front = mix;
          const breeze = Math.round((wind + ((rough ? 3 : 12) - wind) * mix) * 10) / 10;
          const swell = Math.round((waves + ((rough ? 0.65 : 2.4) - waves) * mix) * 20) / 20;
          if (state.wind !== breeze || state.waveHeight !== swell) onWeather(breeze, swell);
        }
      },
      draw(view, t, width, height) {
        if (!life.checked || !ctx || !width || !height) return;
        if (layer.width !== width || layer.height !== height) { layer.width = width; layer.height = height; }
        // Don't clear or composite a screen-sized transparent canvas while
        // all the birds and boats are outside the camera's field of view.
        if (paintedLife) ctx.clearRect(0, 0, width, height);
        paintedLife = drawLife(ctx, view, t, state);
        if (layer.hidden === paintedLife) layer.hidden = !paintedLife;
      },
      dispose() {
        tides?.dispose();
      }
    };
  }

  window.OceanWaveScenes = { create };
})();
