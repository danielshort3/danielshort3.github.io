(() => {
  'use strict';

  const $ = (sel) => document.querySelector(sel);

  const stage = $('#ocean-wave-stage');
  const canvas = $('#ocean-wave-canvas');
  const windInput = $('#ocean-wave-wind');
  const windValue = $('#ocean-wave-wind-value');
  const heightInput = $('#ocean-wave-height');
  const heightValue = $('#ocean-wave-height-value');
  const lightInput = $('#ocean-wave-light');
  const lightValue = $('#ocean-wave-light-value');
  const qualityInput = $('#ocean-wave-quality');
  const sceneInput = $('#ocean-wave-scene');
  const skyInput = $('#ocean-wave-sky');
  const viewInput = $('#ocean-wave-view');
  const surfaceButton = $('#ocean-wave-surface');
  const viewHelp = $('#ocean-wave-view-help');
  const swellInput = $('#ocean-wave-swell');
  const floatInput = $('#ocean-wave-float');
  const toggleBtn = $('#ocean-wave-toggle');
  const resetBtn = $('#ocean-wave-reset');
  const resetCameraBtn = $('#ocean-wave-reset-camera');
  const randomizeBtn = $('#ocean-wave-randomize');
  const copyLinkBtn = $('#ocean-wave-copy-link');
  const statusEl = $('#ocean-wave-status');
  const summaryEl = $('#ocean-wave-summary');
  const presetButtons = Array.from(document.querySelectorAll('[data-ocean-preset]'));

  if (
    !stage || !canvas || !windInput || !heightInput || !lightInput || !qualityInput
    || !toggleBtn || !resetBtn || !resetCameraBtn || !randomizeBtn || !copyLinkBtn
    || !statusEl || !summaryEl
  ) return;

  let gl = null;
  let ctx = null;
  try {
    gl = canvas.getContext('webgl', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    if (!gl) ctx = canvas.getContext('2d', { alpha: false, desynchronized: true });
  } catch {}
  if (!gl && !ctx) {
    statusEl.textContent = 'Canvas unavailable in this browser.';
    stage.classList.add('has-render-error');
    toggleBtn.disabled = true;
    return;
  }
  let rendererAvailable = true;
  let bufferUnavailable = false;
  if (!gl) {
    const coveOption = sceneInput?.querySelector('option[value="cove"]');
    if (coveOption) coveOption.disabled = true;
  }

  const TAU = Math.PI * 2;
  const G = 9.81;
  const DEG = Math.PI / 180;
  const MAX_WAVE_HEIGHT = 5.5;
  const WIND_DIR = 86 * DEG;

  const DEFAULTS = {
    wind: 2.4,
    waveHeight: 0.65,
    sunElevationDeg: 6,
    qualityMode: 'auto',
    mood: 'dawn',
    sceneKind: 'ocean',
    swell: 'balanced',
    cameraYawDeg: 0,
    cameraPitchDeg: -6,
  };

  const PRESETS = {
    'calm-dawn': { wind: 2.4, waveHeight: 0.65, sunElevationDeg: 6, yawDeg: 0, pitchDeg: -6, mood: 'dawn' },
    'open-ocean-swell': { wind: 4.8, waveHeight: 0.95, sunElevationDeg: 42, yawDeg: -8, pitchDeg: -8, mood: 'daylight' },
    'golden-hour': { wind: 3.2, waveHeight: 0.8, sunElevationDeg: 7, yawDeg: 8, pitchDeg: -5, mood: 'golden' },
    dusk: { wind: 1.8, waveHeight: 0.55, sunElevationDeg: 5, yawDeg: -30, pitchDeg: -5, mood: 'dusk' },
    moon: { wind: 2.4, waveHeight: 0.65, sunElevationDeg: 12, yawDeg: 0, pitchDeg: -6, mood: 'moon' },
  };

  const QUALITY_PROFILES = {
    low: { label: 'Low', tier: 0, fps: 30, dprMax: 1, maxPixels: 720000, scale: 0.8, maxW: 1600, maxH: 1200 },
    medium: { label: 'Medium', tier: 1, fps: 30, dprMax: 1, maxPixels: 1500000, scale: 1, maxW: 2200, maxH: 1800 },
    high: { label: 'High', tier: 2, fps: 60, dprMax: 2, maxPixels: 4000000, scale: 1, maxW: 3200, maxH: 2560 },
    ultra: { label: 'Ultra', tier: 3, fps: 30, dprMax: 2, maxPixels: 8300000, scale: 1.5, maxW: 4096, maxH: 4096 },
  };
  const AUTO_DETAIL_PROFILES = [
    { ...QUALITY_PROFILES.medium, fps: 30 },
    { ...QUALITY_PROFILES.low, fps: 30 },
  ];
  const QUALITY_MODES = new Set(['auto', ...Object.keys(QUALITY_PROFILES)]);
  const normalizeQuality = value => {
    const migrated = value === 'battery' ? 'low' : value === 'quality' ? 'high' : value;
    return QUALITY_MODES.has(migrated) ? migrated : null;
  };
  const MOODS = ['dawn', 'daylight', 'golden', 'dusk', 'moon'];
  // Coverage, precipitation and sea mist vary independently during a front.
  const SKIES = { fair: [.12, 0, 0], clouds: [.68, 0, .08], fog: [.46, 0, 1], storm: [1, 1, .42] };
  const SKY_NAMES = new Set(Object.keys(SKIES));
  const DEFAULT_HORIZON = [.56, .62, .72];
  const SCENES = new Set(['ocean', 'cove']);
  const SWELL_STYLES = new Set(['balanced', 'long', 'chop']);
  const SWELL_PERIODS = { balanced: 9, long: 13, chop: 6 };
  const PREFERENCES_KEY = 'ocean-wave-preferences-v1';
  const LIGHT_TRANSITION_SECONDS = 6;

  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const lerp = (a, b, t) => a + (b - a) * t;

  const smoothstep = (edge0, edge1, x) => {
    const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
    return t * t * (3 - 2 * t);
  };

  const frac = (x) => x - Math.floor(x);

  const pseudo = (seed) => frac(Math.sin(seed * 127.1 + 311.7) * 43758.5453123);

  const BAYER4 = new Float32Array([0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5]);
  const NOISE_SIZE = 128;
  const NOISE_MASK = NOISE_SIZE - 1;
  const noiseTile = gl ? null : new Float32Array(NOISE_SIZE * NOISE_SIZE);

  const buildNoise = () => {
    let i = 0;
    for (let y = 0; y < NOISE_SIZE; y++) {
      for (let x = 0; x < NOISE_SIZE; x++, i++) {
        const v1 = pseudo(x * 12.9898 + y * 78.233);
        const v2 = pseudo(x * 39.3468 + y * 11.135 + 3.1);
        noiseTile[i] = (v1 + v2 * 0.5) / 1.5;
      }
    }
  };

  const sampleNoise = (x, y) => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const tx = x - xi;
    const ty = y - yi;
    const x0 = xi & NOISE_MASK;
    const y0 = yi & NOISE_MASK;
    const x1 = (x0 + 1) & NOISE_MASK;
    const y1 = (y0 + 1) & NOISE_MASK;
    const i00 = x0 + y0 * NOISE_SIZE;
    const i10 = x1 + y0 * NOISE_SIZE;
    const i01 = x0 + y1 * NOISE_SIZE;
    const i11 = x1 + y1 * NOISE_SIZE;
    const v00 = noiseTile[i00];
    const v10 = noiseTile[i10];
    const v01 = noiseTile[i01];
    const v11 = noiseTile[i11];
    const sx = tx * tx * (3 - 2 * tx);
    const sy = ty * ty * (3 - 2 * ty);
    const ax = lerp(v00, v10, sx);
    const bx = lerp(v01, v11, sx);
    return lerp(ax, bx, sy);
  };

  const fbmNoise = (x, y) => {
    let sum = 0;
    let amp = 0.65;
    let freq = 1;
    for (let i = 0; i < 3; i++) {
      sum += amp * sampleNoise(x * freq, y * freq);
      amp *= 0.5;
      freq *= 2.07;
    }
    return sum;
  };

  const state = {
    wind: DEFAULTS.wind,
    waveHeight: DEFAULTS.waveHeight,
    sunElevationDeg: DEFAULTS.sunElevationDeg,
    qualityMode: DEFAULTS.qualityMode,
    mood: DEFAULTS.mood,
    sceneKind: DEFAULTS.sceneKind,
    sky: 'fair',
    front: 0,
    night: 0,
    rain: 0,
    view: 'surface',
    submerged: false,
    tidePhase: 25,
    tidePeriod: 0,
    tideLevel: 0,
    swell: DEFAULTS.swell,
    floating: false,
    brightness: 1,
    paused: false,
  };

  const motionPreference = window.matchMedia?.('(prefers-reduced-motion: reduce)');
  let reducedMotion = Boolean(motionPreference?.matches);
  const touchDevice = window.matchMedia?.('(pointer: coarse)');
  if (reducedMotion) state.paused = true;
  if (!gl) {
    $('#ocean-wave-views').hidden = true;
    for (const button of presetButtons) if (button.dataset.oceanPreset === 'moon') button.hidden = true;
  }

  let imageData = null;
  let pixels = null;
  let width = 0;
  let height = 0;
  let waterMask = null;
  let worldX = null;
  let worldZ = null;
  let viewX = null;
  let viewY = null;
  let viewZ = null;
  let distance = null;
  let rowNorm = null;
  let rowSq = null;
  let colNorm = null;
  let colSq = null;
  let skyRowR = null;
  let skyRowG = null;
  let skyRowB = null;

  const camera = {
    x: 0,
    z: 0,
    height: 2.2,
    yaw: DEFAULTS.cameraYawDeg * DEG,
    pitch: DEFAULTS.cameraPitchDeg * DEG,
    minPitch: -65 * DEG,
    maxPitch: 65 * DEG,
    maxDistance: 260,
    fovY: 56 * DEG,
    tanHalfFovX: 1,
    tanHalfFovY: 1,
    cosYaw: 1,
    sinYaw: 0,
    cosPitch: 1,
    sinPitch: 0,
  };

  const light = {
    azimuth: 78 * DEG,
    dirX: 0,
    dirY: 1,
    dirZ: 0,
    sunU: 0.5,
    sunV: 0.22,
    sunVisible: false,
  };

  let waves = [];
  let rafId = 0;
  let stillId = 0;
  let lastFrame = null;
  let lastRefresh = null;
  let smoothSince = null;
  let missedRefreshes = 0;
  let fastPlayback = false;
  let retryFastAt = 0;
  let simTimeSec = 0;

  const setToggleIcon = (paused) => {
    const svg = toggleBtn.querySelector('svg');
    if (!svg) return;
    svg.innerHTML = paused
      ? '<path d="M9 6v12l10-6-10-6Z"></path>'
      : '<path d="M8 6v12M16 6v12"></path>';
  };

  const setStatus = (text) => {
    statusEl.textContent = text;
  };

  const fmt = (n, digits = 1) => Number(n).toFixed(digits);

  const getWindDescription = () => {
    if (state.wind < 1.5) return 'calm air';
    if (state.wind < 6) return 'light breeze';
    if (state.wind < 12) return 'fresh breeze';
    if (state.wind < 17) return 'strong wind';
    return 'gale-force wind';
  };

  const getWaveDescription = () => {
    if (state.waveHeight < 0.7) return 'gentle ripples';
    if (state.waveHeight < 1.8) return 'rolling swell';
    if (state.waveHeight < 3.3) return 'rough sea';
    return 'steep storm waves';
  };

  const getLightDescription = () => {
    if (state.sunElevationDeg < 15) return 'golden low-angle light';
    if (state.sunElevationDeg < 35) return 'low daylight';
    if (state.sunElevationDeg < 58) return 'clear daylight';
    return 'high overhead light';
  };

  const getQualityLabel = () => {
    return QUALITY_PROFILES[state.qualityMode]?.label || 'Auto';
  };

  const updateConditionSummary = () => {
    const yawDeg = Math.round(camera.yaw / DEG);
    const pitchDeg = Math.round(camera.pitch / DEG);
    summaryEl.textContent = `${state.sceneKind === 'cove' ? 'Quiet cove' : 'Open ocean'}, ${state.mood}. `
      + `${getWindDescription()} at ${fmt(state.wind, 1)} meters per second, `
      + `${getWaveDescription()} at ${fmt(state.waveHeight, 2)} meters, ${Math.round(state.brightness * 100)} percent brightness. `
      + `${state.swell === 'long' ? 'Long rollers' : state.swell === 'chop' ? 'Short chop' : 'Natural swell'}. `
      + `${state.floating ? 'Gentle floating enabled. ' : ''}`
      + (state.sceneKind === 'cove' ? `Tide ${fmt(state.tideLevel, 2)} meters relative to mean water level. ` : '')
      + (gl ? `Sky ${state.sky}. ${state.view === 'cinematic' ? 'Cinematic glide. ' : ''}` : '')
      + `Camera ${state.submerged ? 'depth' : 'height'} ${fmt(Math.abs(camera.height), 1)} meters, heading ${yawDeg} degrees, pitch ${pitchDeg} degrees. `
      + `Animation ${state.paused ? 'paused' : 'running'} in ${getQualityLabel()} mode.`;
  };

  const buildSceneUrl = () => {
    const url = new URL(window.location.href);
    url.searchParams.set('wind', fmt(state.wind, 1));
    url.searchParams.set('waves', fmt(state.waveHeight, 2));
    url.searchParams.set('sun', String(Math.round(state.sunElevationDeg)));
    url.searchParams.set('yaw', String(Math.round(camera.yaw / DEG)));
    url.searchParams.set('pitch', String(Math.round(camera.pitch / DEG)));
    url.searchParams.set('quality', state.qualityMode);
    url.searchParams.set('mood', state.mood);
    url.searchParams.set('scene', state.sceneKind);
    url.searchParams.set('sky', state.sky);
    url.searchParams.set('view', state.view);
    if (state.submerged) url.searchParams.set('depth', fmt(-camera.height, 2));
    else url.searchParams.delete('depth');
    if (state.sceneKind === 'cove') {
      url.searchParams.set('tide', fmt(state.tidePhase, 2));
      url.searchParams.set('tidePeriod', String(state.tidePeriod));
    } else {
      url.searchParams.delete('tide');
      url.searchParams.delete('tidePeriod');
    }
    url.searchParams.set('swell', state.swell);
    url.searchParams.set('float', state.floating ? '1' : '0');
    url.searchParams.set('brightness', fmt(state.brightness, 2));
    url.searchParams.set('cx', fmt(camera.x, 2));
    url.searchParams.set('cz', fmt(camera.z, 2));
    url.searchParams.set('alt', fmt(state.submerged ? surfaceHeight : camera.height, 2));
    return url;
  };

  let savedPreferences = '';
  const savePreferences = () => {
    const serialized = JSON.stringify({
      mood: state.mood, scene: state.sceneKind, wind: state.wind, waves: state.waveHeight,
      brightness: state.brightness, quality: state.qualityMode, sun: state.sunElevationDeg,
      swell: state.swell, floating: state.floating, sky: state.sky,
      tide: state.tidePhase, tidePeriod: state.tidePeriod,
    });
    if (serialized === savedPreferences) return;
    try {
      window.localStorage.setItem(PREFERENCES_KEY, serialized);
      savedPreferences = serialized;
    } catch {}
  };

  const replaceSceneUrl = () => {
    if (disposed) return;
    savePreferences();
    if (!window.history || typeof window.history.replaceState !== 'function') return;
    const url = buildSceneUrl();
    try {
      window.history.replaceState(window.history.state, '', `${url.pathname}${url.search}${url.hash}`);
    } catch {}
  };

  let sceneUrlTimeout = 0;
  const scheduleSceneUrlUpdate = () => {
    if (disposed) return;
    window.clearTimeout(sceneUrlTimeout);
    sceneUrlTimeout = window.setTimeout(replaceSceneUrl, 180);
  };

  const syncUI = () => {
    windValue.textContent = `${fmt(state.wind, 1)} m/s`;
    heightValue.textContent = `${fmt(state.waveHeight, 2)} m`;
    lightValue.textContent = `${Math.round(state.brightness * 100)}%`;
    windInput.setAttribute('aria-valuetext', `${fmt(state.wind, 1)} meters per second, ${getWindDescription()}`);
    heightInput.setAttribute('aria-valuetext', `${fmt(state.waveHeight, 2)} meters, ${getWaveDescription()}`);
    lightInput.setAttribute('aria-valuetext', `${Math.round(state.brightness * 100)} percent brightness`);
    qualityInput.value = state.qualityMode;
    if (sceneInput) sceneInput.value = state.sceneKind;
    if (swellInput) swellInput.value = state.swell;
    if (floatInput) floatInput.checked = state.floating;
    if (skyInput) skyInput.value = state.sky;
    if (viewInput) viewInput.value = state.view;
    if (surfaceButton) surfaceButton.hidden = !state.submerged;
    if (viewHelp) {
      viewHelp.hidden = state.view === 'surface';
      viewHelp.textContent = state.submerged
        ? 'Explore to swim or change depth. Tap Surface to return.'
        : 'The camera glides slowly while playing. Choose Explore for manual control.';
    }
    stage.dataset.oceanView = state.view;
    stage.dataset.oceanSkyMode = state.sky;
    stage.dataset.oceanSwell = state.swell;
    stage.dataset.oceanFloating = String(state.floating);
    toggleBtn.setAttribute('aria-pressed', state.paused ? 'true' : 'false');
    toggleBtn.setAttribute('aria-label', state.paused ? 'Play animation' : 'Pause animation');
    toggleBtn.title = state.paused ? 'Play animation' : 'Pause animation';
    setToggleIcon(state.paused);
    setStatus(pendingGpuCompilation ? 'Preparing detailed waves…' : rendererAvailable ? `${state.paused ? 'Paused' : 'Running'} - ${getQualityLabel()}`
      : bufferUnavailable ? 'Graphics memory is unavailable. Choose a lower quality.' : 'Live waves are unavailable on this device.');
    stage.dataset.oceanPaused = String(state.paused);
    scenes?.refreshTide?.();
    updateConditionSummary();
    publishConditions();
  };

  let lastAudioConditions = '';
  const publishConditions = (pose = camera) => {
    const cove = state.sceneKind === 'cove';
    const shore = cove ? window.OceanWaveShaders.getShoreProximity(pose.x, pose.z, state.tideLevel) : 0;
    const pan = cove ? window.OceanWaveShaders.shorePan(pose) : 0;
    const audible = cove && soundButton?.getAttribute('aria-pressed') === 'true';
    const wash = audible ? window.OceanWaveShaders.washStrength(pose.z, simTimeSec) : 0;
    const { wind, waveHeight, rain, submerged } = state;
    const signature = `${wind}:${waveHeight}:${Math.round(shore * 50)}:${Math.round(pan * 20)}:${Math.round(wash * 16)}:${Math.round(rain * 30)}:${submerged}`;
    if (signature === lastAudioConditions) return;
    lastAudioConditions = signature;
    const detail = { wind, waveHeight, shore, pan, rain, wash, submerged };
    for (const key of ['shore', 'pan', 'rain', 'wash', 'submerged']) {
      const name = 'ocean' + key[0].toUpperCase() + key.slice(1);
      if (stage.dataset[name] !== String(detail[key])) stage.dataset[name] = String(detail[key]);
    }
    stage.dispatchEvent(new CustomEvent('ocean:conditions', { detail }));
  };

  const updateLight = (renderCamera = camera) => {
    const elev = clamp(state.sunElevationDeg, 5, 85) * DEG;
    const cosElev = Math.cos(elev);
    light.dirX = Math.cos(light.azimuth) * cosElev;
    light.dirY = Math.sin(elev);
    light.dirZ = Math.sin(light.azimuth) * cosElev;

    const xYaw = light.dirX * renderCamera.cosYaw - light.dirZ * renderCamera.sinYaw;
    const zYaw = light.dirX * renderCamera.sinYaw + light.dirZ * renderCamera.cosYaw;

    const camY = light.dirY * renderCamera.cosPitch - zYaw * renderCamera.sinPitch;
    const camZ = light.dirY * renderCamera.sinPitch + zYaw * renderCamera.cosPitch;
    const camX = xYaw;

    if (!Number.isFinite(camX) || !Number.isFinite(camY) || !Number.isFinite(camZ) || camZ <= 0.02) {
      light.sunVisible = false;
      return;
    }

    const ndcX = (camX / camZ) / renderCamera.tanHalfFovX;
    const ndcY = (camY / camZ) / renderCamera.tanHalfFovY;
    light.sunU = ndcX * 0.5 + 0.5;
    light.sunV = -ndcY * 0.5 + 0.5;
    light.sunVisible = light.sunU > -0.2 && light.sunU < 1.2 && light.sunV > -0.2 && light.sunV < 1.2;
  };

  const wrapAngle = (rad) => {
    const wrapped = (rad + Math.PI) % TAU;
    return (wrapped < 0 ? wrapped + TAU : wrapped) - Math.PI;
  };

  const rebuildCameraRays = (renderCamera = camera) => {
    if (!width || !height) return;

    renderCamera.tanHalfFovY = Math.tan(renderCamera.fovY / 2);
    renderCamera.tanHalfFovX = renderCamera.tanHalfFovY * (width / height);
    renderCamera.cosPitch = Math.cos(renderCamera.pitch);
    renderCamera.sinPitch = Math.sin(renderCamera.pitch);
    renderCamera.cosYaw = Math.cos(renderCamera.yaw);
    renderCamera.sinYaw = Math.sin(renderCamera.yaw);

    if (gl) {
      updateLight(renderCamera);
      return;
    }
    if (!waterMask) return;

    const horizonCut = renderCamera.maxDistance;
    const camY = renderCamera.height;
    const eps = 1e-4;

    let p = 0;
    for (let y = 0; y < height; y++) {
      const ndcY = 1 - (2 * (y + 0.5)) / height;
      const ry = ndcY * renderCamera.tanHalfFovY;
      for (let x = 0; x < width; x++, p++) {
        const ndcX = (2 * (x + 0.5)) / width - 1;
        const rx = ndcX * renderCamera.tanHalfFovX;
        const rz = 1;
        const len = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1;
        const dx = rx / len;
        const dy = ry / len;
        const dz = rz / len;

        const dyP = dy * renderCamera.cosPitch + dz * renderCamera.sinPitch;
        const dzP = -dy * renderCamera.sinPitch + dz * renderCamera.cosPitch;
        const dxP = dx;

        const dxW = dxP * renderCamera.cosYaw + dzP * renderCamera.sinYaw;
        const dzW = -dxP * renderCamera.sinYaw + dzP * renderCamera.cosYaw;
        const dyW = dyP;

        if (dyW >= -eps) {
          waterMask[p] = 0;
          continue;
        }

        const t = camY / -dyW;
        if (t >= horizonCut) {
          waterMask[p] = 0;
          continue;
        }

        const wx = renderCamera.x + dxW * t;
        const wz = renderCamera.z + dzW * t;
        worldX[p] = wx;
        worldZ[p] = wz;
        distance[p] = t;
        waterMask[p] = 1;

        // Rotating the normalized ray preserves its length.
        viewX[p] = -dxW;
        viewY[p] = -dyW;
        viewZ[p] = -dzW;
      }
    }

    updateLight(renderCamera);
  };

  const buildWaves = () => {
    if (gl) return;
    const sea = clamp(state.wind / 20, 0, 1);
    const energy = lerp(0.2, 0.95, Math.pow(sea, 0.9));
    const speedScale = lerp(0.38, 0.85, sea);
    const windSpread = lerp(0.18, 0.85, sea);
    const swellSpread = lerp(0.05, 0.14, sea);
    const baseChop = lerp(0.06, 1.05, Math.pow(sea, 0.92));
    const peakLength = state.swell === 'long' ? 180 : state.swell === 'chop' ? 42 : lerp(70, 180, Math.pow(sea, 1.1));
    const maxLength = peakLength * 2.6;
    const minLength = peakLength * 0.12;
    const swellDir = WIND_DIR - lerp(0.55, 0.25, sea);

    const shortnessOf = (length) => {
      const span = Math.log(maxLength / minLength) || 1;
      return clamp(Math.log(maxLength / length) / span, 0, 1);
    };

    const spectralWeight = (length) => {
      const ratio = length / peakLength;
      const spread = lerp(0.95, 0.65, sea);
      return Math.exp(-Math.pow(Math.log(ratio) / spread, 2));
    };

    waves = [];

    const pushWave = (length, weight, direction, speedMul, chop, seed) => {
      const k = TAU / length;
      const omega = Math.sqrt(G * k) * speedScale * speedMul;
      const dirX = Math.cos(direction);
      const dirZ = Math.sin(direction);
      waves.push({
        kx: k * dirX,
        kz: k * dirZ,
        omega,
        phase: pseudo(seed) * TAU,
        amp: weight,
        chop,
        shortness: shortnessOf(length)
      });
    };

    const swellCount = 3;
    for (let i = 0; i < swellCount; i++) {
      const t = swellCount === 1 ? 0 : i / (swellCount - 1);
      const length = peakLength * lerp(2.6, 1.5, t) * lerp(1.05, 0.95, sea);
      const dirJitter = (pseudo(i + 2.1) - 0.5) * swellSpread;
      const weight = energy * lerp(0.34, 0.2, t) * lerp(0.95, 0.7, sea);
      pushWave(length, weight, swellDir + dirJitter, 0.82, baseChop * 0.2, i + 10.7);
    }

    const windCount = 6;
    for (let i = 0; i < windCount; i++) {
      const t = windCount === 1 ? 0 : i / (windCount - 1);
      const length = peakLength * lerp(1.2, 0.28, t);
      const dirJitter = (pseudo(i + 19.8) - 0.5) * windSpread * lerp(0.6, 1.3, t);
      const spectral = spectralWeight(length);
      const weight = energy * (0.12 + 0.32 * spectral) * lerp(0.85, 1.1, sea);
      const chop = baseChop * lerp(0.35, 1.05, t);
      const speedMul = lerp(0.9, 1.2, t);
      pushWave(length, weight, WIND_DIR + dirJitter, speedMul, chop, i + 29.3);
    }

    const chopCount = 3;
    for (let i = 0; i < chopCount; i++) {
      const t = chopCount === 1 ? 0 : i / (chopCount - 1);
      const length = peakLength * lerp(0.26, 0.12, t);
      const dirJitter = (pseudo(i + 38.6) - 0.5) * windSpread * 1.9;
      const spectral = spectralWeight(length);
      const weight = energy * (0.08 + 0.12 * spectral) * lerp(0.9, 1.1, sea);
      const chop = baseChop * lerp(1.05, 1.35, t);
      const speedMul = lerp(1.05, 1.28, t);
      pushWave(length, weight, WIND_DIR + dirJitter, speedMul, chop, i + 40.2);
    }
  };

  let gpuProgram = null;
  let gpuBuffer = null;
  let gpuUniforms = null;
  // Retain at most one alternate program. Both share the vertex buffer, FFT
  // fields and skies, so switching quality never restarts the sea clock.
  let gpuStandard = false;
  let alternateProgram = null;
  let alternateFailed = false;
  let pendingGpuCompilation = null;
  let contextLost = false;
  let canvasLimits = null;
  let adaptiveScale = 1;
  let adaptiveDetail = 0;
  let qualityProfileMode = state.qualityMode;
  let slowFrameCount = 0;
  let stalledFrames = 0;
  let fastFrameCount = 0;
  let lastQualityAdjustment = 0;
  let disposed = false;
  let pageSuspended = false;
  let displayedScene = null;
  let lastGpuTime = null;
  let waveTimeSec = 0;
  let spectrum = null;
  let environment = null;
  let emptyTexture = null;
  let detailTexture = null;
  let cloudTravel = 0;
  let lastAudioTime = -1;
  const soundButton = $('#ocean-wave-sound');
  let previousSky = null;
  let currentSky = null;
  let pendingSky = null;
  let skyTexturesChanged = false;
  let skyMix = 0;
  let skyReady = 0;
  let lastSpectrumTime = null;
  let lastSpectrumTier = -1;
  let lastSpectrumWind = null;
  let lastSpectrumHeight = null;
  let lastSpectrumSwell = null;
  let lastSpectrumScene = null;
  let lastSpectrumTide = null;
  let lastSpectrumX = null;
  let lastSpectrumZ = null;

  const skyRotation = (sky) => sky?.hasSun
    ? Math.PI / 2 - light.azimuth - Math.atan2(sky.sunDirection[0], sky.sunDirection[2]) : 0;

  const releaseOceanResources = () => {
    if (alternateProgram && !contextLost) gl.deleteProgram(alternateProgram.program);
    alternateProgram = null;
    alternateFailed = false;
    environment?.dispose();
    spectrum?.dispose();
    if (emptyTexture) gl.deleteTexture(emptyTexture);
    if (detailTexture) gl.deleteTexture(detailTexture);
    detailTexture = null;
    spectrum = null;
    environment = null;
    emptyTexture = null;
    previousSky = null;
    currentSky = null;
    pendingSky = null;
    skyMix = 0;
    skyReady = 0;
    lastSpectrumTime = null;
    lastSpectrumTier = -1;
  };
  const cancelGpuCompilation = () => {
    const compilation = pendingGpuCompilation;
    if (!compilation) return;
    pendingGpuCompilation = null;
    if (compilation.frame) window.cancelAnimationFrame(compilation.frame);
    compilation.shaders.splice(0).forEach(shader => gl.deleteShader(shader));
    if (compilation.program) gl.deleteProgram(compilation.program);
    stage.setAttribute('aria-busy', 'false');
  };

  const vertexSource = `
    attribute vec2 position;
    void main() {
      gl_Position = vec4(position, 0.0, 1.0);
    }
  `;

  const standardAvailable = Boolean(window.OceanWaveShaders.standardFragment);
  const useStandard = () => standardAvailable && state.qualityMode !== 'ultra';
  const uniformsFor = program => Object.fromEntries(
    ['resolution', 'time', 'wind', 'waveHeight', 'elevation', 'cameraAngle', 'cameraPosition', 'mood', 'brightness', 'sceneKind', 'renderQuality',
      'swellField', 'rippleField', 'spectralReady', 'spectralMipmaps', 'fieldLengths', 'environmentA', 'environmentB',
      'environmentScale', 'environmentRotation', 'environmentMix', 'environmentReady', 'sunDirection', 'solarStrength',
      'foamField', 'foamReady', 'foamMapping', 'swellStyle', 'fieldSizes', 'spectralLinear', 'foamSize',
      'solarRadiance', 'horizonLight', 'environmentEncoding', 'tideLevel', 'tideCycle', 'weather', 'night', 'detailMap', 'cloudDrift']
      .map(name => [name, gl.getUniformLocation(program, name)])
  );

  const failGpuSetup = (compilation) => {
    const ownsReadyProgram = compilation.installedProgram && gpuProgram === compilation.installedProgram;
    if (pendingGpuCompilation !== compilation && !ownsReadyProgram) return false;
    if (pendingGpuCompilation === compilation) cancelGpuCompilation();
    if (compilation.alternate && gpuProgram) {
      alternateFailed = true;
      if (gpuStandard && state.qualityMode === 'ultra') {
        state.qualityMode = 'high';
        environment?.select(state.mood, state.qualityMode);
        resize();
        syncUI();
        setStatus('Ultra is unavailable. Using High quality.');
      }
      return false;
    }
    releaseOceanResources();
    if (gpuBuffer) gl.deleteBuffer(gpuBuffer);
    if (gpuProgram) gl.deleteProgram(gpuProgram);
    gpuBuffer = null;
    gpuProgram = null;
    gpuUniforms = null;
    rendererAvailable = false;
    toggleBtn.disabled = true;
    stage.classList.add('has-render-error');
    stage.dataset.oceanRenderer = 'unavailable';
    stop();
    // The CSS horizon remains available if an older driver cannot compile.
    canvas.style.opacity = '0';
    setStatus('Live waves are unavailable on this device.');
    stage.dispatchEvent(new CustomEvent('ocean:renderer', { detail: { renderer: 'webgl', available: false } }));
    return false;
  };

  const finishGpuSetup = (compilation, asynchronous = false) => {
    if (pendingGpuCompilation !== compilation || contextLost || disposed) return false;
    try {
      // LINK_STATUS is queried only after the non-blocking completion signal,
      // or in the synchronous compatibility path when the extension is absent.
      if (!gl.getProgramParameter(compilation.program, gl.LINK_STATUS)) throw new Error('Renderer unavailable.');
      if (compilation.alternate) {
        alternateProgram = { program: compilation.program, uniforms: uniformsFor(compilation.program) };
        compilation.program = null;
        cancelGpuCompilation();
        if (asynchronous) {
          syncUI();
          if (state.paused) renderGpu(simTimeSec);
        }
        return true;
      }
      gpuStandard = compilation.standard;
      gpuProgram = compilation.program;
      // Keep failure cleanup tied to this exact program through the first
      // draw and UI transition, after the pending indicator has been cleared.
      compilation.installedProgram = gpuProgram;
      compilation.program = null;
      gpuBuffer = gl.createBuffer();
      if (!gpuBuffer) throw new Error('Renderer buffer unavailable.');
      gl.bindBuffer(gl.ARRAY_BUFFER, gpuBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.useProgram(gpuProgram);
      const position = gl.getAttribLocation(gpuProgram, 'position');
      gl.enableVertexAttribArray(position);
      gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
      gpuUniforms = uniformsFor(gpuProgram);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      emptyTexture = gl.createTexture();
      if (!emptyTexture) throw new Error('Renderer texture unavailable.');
      gl.bindTexture(gl.TEXTURE_2D, emptyTexture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      detailTexture = gl.createTexture();
      if (detailTexture) {
        gl.bindTexture(gl.TEXTURE_2D, detailTexture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 128, 128, 0, gl.RGBA, gl.UNSIGNED_BYTE, window.OceanWaveShaders.makeDetailMap());
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.generateMipmap(gl.TEXTURE_2D);
      }
      spectrum = window.OceanWaveSpectrum?.create(gl, { quality: state.qualityMode === 'auto' ? 'medium' : state.qualityMode });
      environment = window.OceanWaveEnvironment?.create(gl, { onChange: (sky) => {
        if (disposed || contextLost) return;
        if (sky === currentSky) {
          pendingSky = null;
          environment?.releaseUnused?.([previousSky, currentSky]);
          return;
        }
        skyTexturesChanged = true;
        if (state.qualityMode !== 'ultra' && sky.assetId && sky.assetId === currentSky?.assetId) {
          // A quality downgrade uses the same photograph. Replace it directly
          // so lowering quality can release the larger texture immediately.
          previousSky = sky;
          currentSky = sky;
          pendingSky = null;
          skyMix = 1;
          renderGpu(simTimeSec);
          return;
        }
        if (currentSky && skyMix < 1 && !state.paused && !motionPreference?.matches) {
          // Finish the visible fade before changing its destination. Rapid
          // choices therefore never replace half of the sky in one frame.
          pendingSky = sky;
          return;
        }
        previousSky = currentSky || sky;
        currentSky = sky;
        pendingSky = null;
        skyMix = state.paused || motionPreference?.matches ? 1 : 0;
        if (state.paused || motionPreference?.matches) skyReady = 1;
        stage.dataset.oceanSky = 'photographic';
        renderGpu(simTimeSec);
      } });
      environment?.select(state.mood, state.qualityMode);
      pendingGpuCompilation = null;
      compilation.shaders.splice(0).forEach(shader => gl.deleteShader(shader));
      stage.setAttribute('aria-busy', 'false');
      rendererAvailable = Boolean(width && height);
      canvas.style.opacity = rendererAvailable ? '' : '0';
      toggleBtn.disabled = !rendererAvailable;
      stage.classList.remove('has-render-error');
      stage.dataset.oceanRenderer = 'webgl';
      stage.dispatchEvent(new CustomEvent('ocean:renderer', { detail: { renderer: 'webgl', available: rendererAvailable } }));
      if (asynchronous) {
        rebuildCameraRays();
        renderGpu(simTimeSec);
        syncUI();
        start();
      }
      return true;
    } catch {
      return failGpuSetup(compilation);
    }
  };

  const setupGpu = () => {
    if (!gl || contextLost || disposed || pendingGpuCompilation) return false;
    const compilation = { program: null, shaders: [], frame: 0, standard: useStandard(), alternate: Boolean(gpuProgram) };
    pendingGpuCompilation = compilation;
    try {
      const precision = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
      const fragmentSource = compilation.standard ? window.OceanWaveShaders.standardFragment : window.OceanWaveShaders.fragment;
      let shaderFragment = precision && precision.precision > 0
        ? fragmentSource : fragmentSource.replace('precision highp float;', 'precision mediump float;');
      if (gl.getExtension('OES_texture_float_linear')) shaderFragment = '#define OCEAN_FLOAT_LINEAR\n' + shaderFragment;
      if (gl.getExtension('EXT_shader_texture_lod')) {
        shaderFragment = '#extension GL_EXT_shader_texture_lod : enable\n#define OCEAN_EXPLICIT_LOD\n' + shaderFragment;
      }
      if (gl.getExtension('OES_standard_derivatives')) {
        shaderFragment = '#extension GL_OES_standard_derivatives : enable\n#define OCEAN_DERIVATIVES\n' + shaderFragment;
      }
      const parallel = gl.getExtension('KHR_parallel_shader_compile');
      for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, shaderFragment]]) {
        const shader = gl.createShader(type);
        if (!shader) throw new Error('Shader unavailable.');
        compilation.shaders.push(shader);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
      }
      compilation.program = gl.createProgram();
      if (!compilation.program) throw new Error('Renderer unavailable.');
      compilation.shaders.forEach(shader => gl.attachShader(compilation.program, shader));
      gl.bindAttribLocation(compilation.program, 0, 'position');
      gl.linkProgram(compilation.program);
      if (!parallel) return finishGpuSetup(compilation);
      if (!compilation.alternate) {
        rendererAvailable = false;
        bufferUnavailable = false;
        canvas.style.opacity = '0';
        toggleBtn.disabled = false;
        stage.classList.remove('has-render-error');
        stage.classList.remove('has-buffer-error');
        stage.dataset.oceanRenderer = 'loading';
      }
      stage.setAttribute('aria-busy', 'true');
      syncUI();
      const poll = () => {
        compilation.frame = 0;
        if (pendingGpuCompilation !== compilation || disposed || contextLost) return;
        if (gl.getProgramParameter(compilation.program, parallel.COMPLETION_STATUS_KHR)) {
          finishGpuSetup(compilation, true);
        } else {
          compilation.frame = window.requestAnimationFrame(poll);
        }
      };
      compilation.frame = window.requestAnimationFrame(poll);
      return false;
    } catch {
      // Allocation errors still use the same cleanup and visible fallback as
      // an asynchronously reported link failure.
      return failGpuSetup(compilation);
    }
  };

  const renderGpu = (t) => {
    if (!gpuProgram || !gpuUniforms || contextLost || !rendererAvailable || !width || !height) return;
    if (gpuStandard !== useStandard()) {
      // The full program also covers lower tiers. If it was selected at boot,
      // don't compile another one just to finish a pending startup or recovery.
      if (!alternateProgram && !pendingGpuCompilation && !alternateFailed &&
        (gpuStandard || state.qualityMode === 'auto')) setupGpu();
      if (alternateProgram) {
        const previous = { program: gpuProgram, uniforms: gpuUniforms };
        gpuProgram = alternateProgram.program;
        gpuUniforms = alternateProgram.uniforms;
        gpuStandard = !gpuStandard;
        alternateProgram = previous;
      }
    }
    if (!displayedScene) {
      displayedScene = {
        wind: state.wind,
        waveHeight: state.waveHeight,
        elevation: state.sunElevationDeg,
        brightness: state.brightness,
        weather: [...SKIES[state.sky]],
        mood: MOODS.map((mood) => mood === state.mood ? 1 : 0),
      };
    }
    const elapsed = lastGpuTime === null ? 0 : Math.max(0, t - lastGpuTime);
    lastGpuTime = t;
    const immediate = state.paused || motionPreference?.matches;
    const blend = immediate ? 1 : 1 - Math.exp(-elapsed / 1.1);
    const lightBlend = immediate ? 1 : 1 - Math.exp(-elapsed / (LIGHT_TRANSITION_SECONDS / 3));
    displayedScene.wind = lerp(displayedScene.wind, state.wind, blend);
    displayedScene.waveHeight = lerp(displayedScene.waveHeight, state.waveHeight, blend);
    displayedScene.elevation = lerp(displayedScene.elevation, state.sunElevationDeg, lightBlend);
    displayedScene.brightness = lerp(displayedScene.brightness, state.brightness, blend);
    for (let index = 0; index < MOODS.length; index++) {
      displayedScene.mood[index] = lerp(displayedScene.mood[index], MOODS[index] === state.mood ? 1 : 0, lightBlend);
    }
    const weather = displayedScene.weather;
    const sky = SKIES[state.sky];
    const passingSky = sky === SKIES.storm ? SKIES.fair : SKIES.storm;
    for (let i = 0; i < 3; i++) {
      const target = lerp(sky[i], passingSky[i], state.front);
      weather[i] = Math.abs(target - weather[i]) < .0001 ? target : lerp(weather[i], target, lightBlend);
    }
    state.night = displayedScene.mood[4];
    state.rain = weather[1];
    cloudTravel += elapsed * (.65 + displayedScene.wind * .49 + weather[1] * 2.0);
    waveTimeSec += elapsed;
    // Rebuild the seeded spectrum only at meaningful wind changes; its height
    // and time still evolve continuously on the GPU between these steps.
    const spectralWind = Math.round(displayedScene.wind * 20) / 20;
    const quality = getQualityProfile();
    if (lastSpectrumTier !== quality.tier) {
      if (spectrum?.setQuality?.(['low', 'medium', 'high', 'ultra'][quality.tier])) lastSpectrumTime = null;
      lastSpectrumTier = quality.tier;
      stage.dataset.oceanSpectrum = String(spectrum?.fields[0].size || 0);
      stage.dataset.oceanFoamResolution = String(spectrum?.foam?.size || 0);
    }
    const tideLevel = state.sceneKind === 'cove' ? state.tideLevel : 0;
    // Every presented frame needs the matching wave phase. A separate 20 Hz
    // gate on a 30 Hz display repeated alternate wave fields at only 15 Hz.
    if (spectrum && (lastSpectrumTime !== waveTimeSec || lastSpectrumWind !== spectralWind
      || Math.abs(lastSpectrumHeight - displayedScene.waveHeight) > 0.005 || lastSpectrumSwell !== state.swell
      || lastSpectrumScene !== state.sceneKind || lastSpectrumX !== camera.x || lastSpectrumZ !== camera.z
      || (state.paused && tideLevel !== lastSpectrumTide))) {
      if (lastSpectrumTime === null || lastSpectrumScene !== state.sceneKind || lastSpectrumX !== camera.x
        || lastSpectrumZ !== camera.z || tideLevel !== lastSpectrumTide) {
        spectrum.setView?.(state.sceneKind, camera.x, camera.z, tideLevel);
      }
      spectrum.update(waveTimeSec, spectralWind, displayedScene.waveHeight, state.swell);
      lastSpectrumTime = waveTimeSec;
      lastSpectrumWind = spectralWind;
      lastSpectrumHeight = displayedScene.waveHeight;
      lastSpectrumSwell = state.swell;
      lastSpectrumScene = state.sceneKind;
      lastSpectrumTide = tideLevel;
      lastSpectrumX = camera.x;
      lastSpectrumZ = camera.z;
    }
    if (currentSky) {
      if (pendingSky && (immediate || skyMix >= 1)) {
        skyTexturesChanged = true;
        previousSky = currentSky;
        currentSky = pendingSky;
        pendingSky = null;
        skyMix = immediate ? 1 : 0;
      }
      skyMix = immediate ? 1 : Math.min(1, skyMix + elapsed / LIGHT_TRANSITION_SECONDS);
      skyReady = immediate ? 1 : Math.min(1, skyReady + elapsed / LIGHT_TRANSITION_SECONDS);
      if (skyMix >= 1 && previousSky !== currentSky) {
        previousSky = currentSky;
        skyTexturesChanged = true;
      }
    }
    if (skyTexturesChanged) {
      environment?.releaseUnused?.([previousSky, currentSky, pendingSky]);
      skyTexturesChanged = false;
    }
    if (stage.dataset.oceanSkyResolution !== (currentSky?.resolution || 'analytic')) {
      stage.dataset.oceanSkyResolution = currentSky?.resolution || 'analytic';
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.useProgram(gpuProgram);
    gl.bindBuffer(gl.ARRAY_BUFFER, gpuBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    const textures = [spectrum?.fields[0].texture, spectrum?.fields[1].texture, previousSky?.texture, currentSky?.texture, spectrum?.foam?.texture, detailTexture];
    textures.forEach((texture, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture || emptyTexture);
    });
    gl.uniform1i(gpuUniforms.swellField, 0);
    gl.uniform1i(gpuUniforms.rippleField, 1);
    gl.uniform1i(gpuUniforms.environmentA, 2);
    gl.uniform1i(gpuUniforms.environmentB, 3);
    gl.uniform1i(gpuUniforms.foamField, 4);
    gl.uniform1i(gpuUniforms.detailMap, 5);
    gl.uniform3f(gpuUniforms.weather, weather[0], weather[1], weather[2]);
    gl.uniform1f(gpuUniforms.night, state.night);
    gl.uniform2f(gpuUniforms.cloudDrift, cloudTravel * .92, cloudTravel * .39);
    gl.uniform2f(gpuUniforms.tideCycle, state.tidePhase / 100, state.tidePeriod);
    gl.uniform1f(gpuUniforms.foamReady, spectrum?.foam?.texture ? 1 : 0);
    gl.uniform3f(gpuUniforms.foamMapping, spectrum?.foam?.originX || 0, spectrum?.foam?.originZ || 0, spectrum?.foam?.length || 180);
    gl.uniform1f(gpuUniforms.spectralReady, spectrum ? 1 : 0);
    gl.uniform1f(gpuUniforms.spectralMipmaps, spectrum?.mipmapped ? 1 : 0);
    gl.uniform1f(gpuUniforms.spectralLinear, spectrum?.linear ? 1 : 0);
    gl.uniform2f(gpuUniforms.fieldSizes, spectrum?.fields[0].size || 128, spectrum?.fields[1].size || 128);
    gl.uniform1f(gpuUniforms.foamSize, spectrum?.foam?.size || 128);
    gl.uniform2f(gpuUniforms.fieldLengths, spectrum?.fields[0].length || 180, spectrum?.fields[1].length || 18);
    gl.uniform2f(gpuUniforms.environmentScale, previousSky?.textureScale || 1, currentSky?.textureScale || 1);
    gl.uniform2f(gpuUniforms.environmentEncoding, previousSky?.textureEncoding || 0, currentSky?.textureEncoding || 0);
    gl.uniform2f(gpuUniforms.environmentRotation, skyRotation(previousSky), skyRotation(currentSky));
    const skyBlend = smoothstep(0, 1, skyMix);
    gl.uniform1f(gpuUniforms.environmentMix, skyBlend);
    gl.uniform1f(gpuUniforms.environmentReady, skyReady);
    const horizonA = previousSky?.horizonLight || DEFAULT_HORIZON;
    const horizonB = currentSky?.horizonLight || DEFAULT_HORIZON;
    gl.uniform3f(gpuUniforms.horizonLight, lerp(horizonA[0], horizonB[0], skyBlend),
      lerp(horizonA[1], horizonB[1], skyBlend), lerp(horizonA[2], horizonB[2], skyBlend));
    const fallbackSolarHeight = Math.sin(displayedScene.elevation * DEG);
    const solarHeight = lerp(previousSky?.hasSun ? previousSky.sunDirection[1] : fallbackSolarHeight,
      currentSky?.hasSun ? currentSky.sunDirection[1] : fallbackSolarHeight, skyBlend);
    const solarHorizontal = Math.sqrt(1 - solarHeight * solarHeight);
    gl.uniform3f(gpuUniforms.sunDirection, Math.cos(light.azimuth) * solarHorizontal, solarHeight, Math.sin(light.azimuth) * solarHorizontal);
    const direct = 1 - .85 * weather[1] - .09 * weather[2];
    const sun = lerp(previousSky ? Number(previousSky.hasSun) : 1,
      currentSky ? Number(currentSky.hasSun) : 1, skyBlend);
    gl.uniform1f(gpuUniforms.solarStrength, lerp(sun,.12,state.night) * direct);
    const fallbackSun = displayedScene.mood[1] > .5 ? [950, 900, 780] : [650, 420, 210];
    const fromSun = previousSky?.sunRadiance || (previousSky && !previousSky.hasSun ? [0, 0, 0] : fallbackSun);
    const toSun = currentSky?.sunRadiance || (currentSky && !currentSky.hasSun ? [0, 0, 0] : fallbackSun);
    const moonlight = [19, 32, 51];
    gl.uniform3f(gpuUniforms.solarRadiance, ...fromSun.map((value, index) =>
      lerp(lerp(value, toSun[index], skyBlend),moonlight[index],state.night) * direct));
    gl.uniform1f(gpuUniforms.sceneKind, state.sceneKind === 'cove' ? 1 : 0);
    gl.uniform1f(gpuUniforms.renderQuality, quality.tier);
    gl.uniform1f(gpuUniforms.brightness, displayedScene.brightness);
    gl.uniform2f(gpuUniforms.resolution, width, height);
    gl.uniform1f(gpuUniforms.time, waveTimeSec);
    gl.uniform1f(gpuUniforms.tideLevel, tideLevel);
    gl.uniform1f(gpuUniforms.wind, displayedScene.wind);
    gl.uniform1f(gpuUniforms.waveHeight, displayedScene.waveHeight);
    gl.uniform1f(gpuUniforms.swellStyle, state.swell === 'long' ? 1 : state.swell === 'chop' ? 2 : 0);
    gl.uniform1f(gpuUniforms.elevation, displayedScene.elevation);
    const renderCamera = getRenderCamera(t);
    if (immediate || (t - lastAudioTime >= .12 && (Math.round(state.rain * 30) !== Math.round(Number(stage.dataset.oceanRain) * 30)
      || (state.sceneKind === 'cove' && soundButton?.getAttribute('aria-pressed') === 'true')))) {
      publishConditions(renderCamera);
      lastAudioTime = t;
    }
    scenes?.draw(renderCamera, t, width, height);
    gl.uniform2f(gpuUniforms.cameraAngle, renderCamera.yaw, renderCamera.pitch);
    gl.uniform3f(gpuUniforms.cameraPosition, renderCamera.x, renderCamera.height, renderCamera.z);
    gl.uniform4f(gpuUniforms.mood, displayedScene.mood[0], displayedScene.mood[1], displayedScene.mood[2], displayedScene.mood[3] + state.night);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };

  canvas.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    contextLost = true;
    cancelStill();
    cancelGpuCompilation();
    stage.dataset.oceanRenderer = 'unavailable';
    releaseOceanResources();
    rendererAvailable = false;
    toggleBtn.disabled = true;
    stage.classList.add('has-render-error');
    stop();
    canvas.style.opacity = '0';
    setStatus('Live waves are resting.');
    stage.dispatchEvent(new CustomEvent('ocean:renderer', { detail: { renderer: 'webgl', available: false } }));
  });

  canvas.addEventListener('webglcontextrestored', () => {
    if (disposed) return;
    contextLost = false;
    canvasLimits = null;
    gpuProgram = null;
    gpuBuffer = null;
    gpuUniforms = null;
    if (setupGpu()) {
      renderGpu(simTimeSec);
      syncUI();
      start();
    }
  });

  const getQualityProfile = () => {
    if (qualityProfileMode !== state.qualityMode) {
      qualityProfileMode = state.qualityMode;
      adaptiveScale = 1;
      adaptiveDetail = 0;
      slowFrameCount = 0;
      stalledFrames = 0;
      fastFrameCount = 0;
      lastQualityAdjustment = performance.now();
    }
    if (gl) {
      // Ultra can reduce resolution under sustained load while retaining its
      // visual features. Auto can also reduce costly reflection detail.
      return state.qualityMode === 'auto'
        ? AUTO_DETAIL_PROFILES[adaptiveDetail] : QUALITY_PROFILES[state.qualityMode];
    }
    // Keep the compatibility renderer usable on devices without WebGL.
    return { tier: 0, fps: 30, dprMax: 1, maxPixels: ['high', 'ultra'].includes(state.qualityMode) ? 75000 : 48000, scale: 0.5, maxW: 500, maxH: 500 };
  };

  // The limits are fixed for the life of the context. A mobile toolbar
  // changing height shouldn't force another round trip to the GPU.
  const getCanvasLimits = () => {
    if (canvasLimits) return canvasLimits;
    const viewport = gl?.getParameter(gl.MAX_VIEWPORT_DIMS);
    const buffer = gl?.getParameter(gl.MAX_RENDERBUFFER_SIZE);
    const limit = Number.isFinite(buffer) && buffer > 0 ? buffer : Infinity;
    canvasLimits = {
      width: viewport?.[0] > 0 ? Math.min(limit, viewport[0]) : limit,
      height: viewport?.[1] > 0 ? Math.min(limit, viewport[1]) : limit,
    };
    return canvasLimits;
  };

  const resize = () => {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const quality = getQualityProfile();

    const dpr = Math.min(quality.dprMax, window.devicePixelRatio || 1);
    const targetW = rect.width * dpr;
    const targetH = rect.height * dpr;

    const renderScale = quality.scale;
    const limits = getCanvasLimits();
    const maxW = Math.min(limits.width, quality.maxW);
    const maxH = Math.min(limits.height, quality.maxH);
    const aspectScale = Math.min(
      1,
      maxW / (targetW * renderScale),
      maxH / (targetH * renderScale),
      Math.sqrt(quality.maxPixels / (targetW * targetH * renderScale * renderScale))
    );
    const resolutionScale = state.qualityMode === 'auto' || state.qualityMode === 'ultra' ? adaptiveScale : 1;
    const nextW = Math.max(1, Math.round(targetW * renderScale * aspectScale * resolutionScale));
    const nextH = Math.max(1, Math.round(targetH * renderScale * aspectScale * resolutionScale));
    if (stage.dataset.oceanQuality !== state.qualityMode) stage.dataset.oceanQuality = state.qualityMode;
    if (stage.dataset.oceanDetail !== String(quality.tier)) stage.dataset.oceanDetail = String(quality.tier);
    if (stage.dataset.oceanRenderScale !== String(resolutionScale)) stage.dataset.oceanRenderScale = String(resolutionScale);
    if (width && height && nextW === canvas.width && nextH === canvas.height) return;

    width = nextW;
    height = nextH;
    if (canvas.width !== width || bufferUnavailable) canvas.width = width;
    if (canvas.height !== height || bufferUnavailable) canvas.height = height;
    if (!gl) stage.dataset.oceanResolution = `${width}x${height}`;

    if (gl) {
      // Drivers may allocate a smaller buffer than requested under memory
      // pressure. Shader coordinates must always match the actual GPU target.
      if (Number.isFinite(gl.drawingBufferWidth)) width = gl.drawingBufferWidth;
      if (Number.isFinite(gl.drawingBufferHeight)) height = gl.drawingBufferHeight;
      stage.dataset.oceanResolution = `${width}x${height}`;
      if (!width || !height) {
        rendererAvailable = false;
        bufferUnavailable = true;
        stage.classList.add('has-buffer-error');
        toggleBtn.disabled = true;
        canvas.style.opacity = '0';
        stop();
        setStatus('Graphics memory is unavailable. Choose a lower quality.');
        return;
      }
      const wasUnavailable = !rendererAvailable;
      if (!gpuProgram && !setupGpu()) return;
      bufferUnavailable = false;
      stage.classList.remove('has-buffer-error');
      rendererAvailable = true;
      toggleBtn.disabled = false;
      canvas.style.opacity = '';
      rebuildCameraRays();
      renderGpu(simTimeSec);
      if (wasUnavailable) start();
      return true;
    }
    stage.dataset.oceanRenderer = 'canvas';

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    imageData = ctx.createImageData(width, height);
    pixels = imageData.data;

    const count = width * height;
    waterMask = new Uint8Array(count);
    worldX = new Float32Array(count);
    worldZ = new Float32Array(count);
    viewX = new Float32Array(count);
    viewY = new Float32Array(count);
    viewZ = new Float32Array(count);
    distance = new Float32Array(count);

    rowNorm = new Float32Array(height);
    rowSq = new Float32Array(height);
    for (let y = 0; y < height; y++) {
      const t = height === 1 ? 0 : y / (height - 1);
      rowNorm[y] = t;
      const v = (t - 0.5) * 2;
      rowSq[y] = v * v;
    }

    colNorm = new Float32Array(width);
    colSq = new Float32Array(width);
    for (let x = 0; x < width; x++) {
      const t = width === 1 ? 0 : x / (width - 1);
      colNorm[x] = t;
      const u = (t - 0.5) * 2;
      colSq[x] = u * u;
    }

    skyRowR = new Float32Array(height);
    skyRowG = new Float32Array(height);
    skyRowB = new Float32Array(height);
    rebuildCameraRays();
    renderFrame(simTimeSec);
    return true;
  };

  let cameraDirty = false;
  let cameraController = null;
  let scenes = null;
  let surfaceHeight = 2.2;
  let surfacePitch = DEFAULTS.cameraPitchDeg * DEG;
  let glideStart = 0;
  const floatConditions = { waveHeight: state.waveHeight, period: 9, direction: WIND_DIR };
  let compatibilityFloatApplied = false;
  const getRenderCamera = (time) => {
    floatConditions.waveHeight = state.waveHeight;
    floatConditions.period = SWELL_PERIODS[state.swell];
    const pose = cameraController?.getRenderPose?.(time, floatConditions) || camera;
    if (state.submerged) return camera;
    if (state.view !== 'cinematic' || pose === camera || motionPreference?.matches) return pose;
    const t = time - glideStart;
    // Slowly truck along the shore and look into the bend. All offsets
    // originate at zero. Sharing a view never accumulates camera drift.
    const side = 6 * Math.sin(t * .031) + 1.8 * Math.sin(t * .063);
    const forward = 4.6 * (1 - Math.cos(t * .039));
    pose.x += side * Math.cos(camera.yaw) + forward * Math.sin(camera.yaw);
    pose.z += forward * Math.cos(camera.yaw) - side * Math.sin(camera.yaw);
    pose.height += (1 - Math.cos(t * .074)) * .9;
    pose.yaw += .37 * Math.sin(t * .038) - .12 * Math.sin(t * .021);
    pose.pitch = clamp(pose.pitch - .052 * Math.sin(t * .055),camera.minPitch,camera.maxPitch);
    constrainCameraPose(pose);
    return pose;
  };
  const markCameraDirty = () => {
    cameraDirty = true;
    publishConditions();
    if (state.paused) {
      cameraDirty = false;
      rebuildCameraRays();
      renderFrame(simTimeSec);
    }
  };
  const renderFrame = (t) => {
    if (gl) {
      renderGpu(t);
      return;
    }
    if (!imageData || !pixels) return;
    const renderCamera = getRenderCamera(t);
    scenes?.draw(renderCamera, t, width, height);
    // The compatibility canvas uses the same temporary pose without altering
    // the navigation camera or the position stored in a shared scene link.
    const floatApplied = renderCamera.height !== camera.height || renderCamera.pitch !== camera.pitch;
    if (floatApplied || compatibilityFloatApplied) rebuildCameraRays(renderCamera);
    compatibilityFloatApplied = floatApplied;

    const sea = clamp(state.wind / 20, 0, 1);
    const heightScale = clamp(state.waveHeight, 0, MAX_WAVE_HEIGHT);
    const heightNorm = MAX_WAVE_HEIGHT ? heightScale / MAX_WAVE_HEIGHT : 0;
    const elevNorm = clamp((state.sunElevationDeg - 5) / 70, 0, 1);
    const warmth = Math.pow(1 - elevNorm, 1.35);
    const sunIntensity = lerp(0.88, 1.3, 1 - elevNorm) * lerp(0.95, 1.08, sea);

    const dusk = state.mood === 'dusk';
    const golden = state.mood === 'golden';
    const skyTopR = dusk ? 69 : lerp(97, 87, elevNorm);
    const skyTopG = dusk ? 92 : lerp(166, 158, elevNorm);
    const skyTopB = dusk ? 135 : lerp(204, 199, elevNorm);

    let skyHorizonR = lerp(70, 174, elevNorm);
    let skyHorizonG = lerp(94, 208, elevNorm);
    let skyHorizonB = lerp(120, 232, elevNorm);
    const hazeBlend = clamp(warmth * (0.85 + sea * 0.2), 0, 1);

    skyHorizonR = lerp(skyHorizonR, 222, hazeBlend);
    skyHorizonG = lerp(skyHorizonG, 168, hazeBlend * 0.9);
    skyHorizonB = lerp(skyHorizonB, 124, hazeBlend * 0.7);
    if (dusk) {
      skyHorizonR = 150;
      skyHorizonG = 145;
      skyHorizonB = 184;
    } else if (!golden) {
      skyHorizonR = lerp(skyHorizonR, 190, 0.55);
      skyHorizonG = lerp(skyHorizonG, 212, 0.55);
      skyHorizonB = lerp(skyHorizonB, 220, 0.55);
    }

    const sunR = lerp(250, 255, 0.5) * (1 - warmth * 0.35);
    const sunG = lerp(244, 214, warmth);
    const sunB = lerp(232, 182, warmth);

    const cloudScale = lerp(2.0, 3.8, elevNorm) * lerp(0.95, 1.1, sea);
    const cloudStrength = lerp(0.14, 0.06, elevNorm) * lerp(0.95, 1.2, sea);
    const cloudDrift = t * lerp(0.006, 0.022, sea);

    for (let y = 0; y < height; y++) {
      const s = smoothstep(0.0, 0.8, rowNorm[y]);
      skyRowR[y] = lerp(skyTopR, skyHorizonR, s);
      skyRowG[y] = lerp(skyTopG, skyHorizonG, s);
      skyRowB[y] = lerp(skyTopB, skyHorizonB, s);
    }

    const maxD = camera.maxDistance;
    const lx = light.dirX;
    const ly = light.dirY;
    const lz = light.dirZ;
    const windX = Math.cos(WIND_DIR);
    const windZ = Math.sin(WIND_DIR);

    const baseWaterNearR = lerp(14, 18, sea);
    const baseWaterNearG = lerp(68, 76, sea);
    const baseWaterNearB = lerp(83, 91, sea);
    const baseWaterFarR = lerp(6, 12, sea);
    const baseWaterFarG = lerp(64, 94, sea);
    const baseWaterFarB = lerp(96, 126, sea);
    const scatterR = lerp(22, 34, elevNorm);
    const scatterG = lerp(80, 116, elevNorm);
    const scatterB = lerp(110, 146, elevNorm);

    const foamR = 218;
    const foamG = 244;
    const foamB = 246;

    const ampScale = heightScale;
    const chopBoost = lerp(0.78, 1.35, heightNorm);
    for (const wave of waves) {
      wave.amplitude = wave.amp * ampScale * Math.max(0.3, 1 - wave.shortness * heightNorm * 0.45);
      wave.steepness = wave.chop * chopBoost;
      wave.offset = t * wave.omega + wave.phase;
    }
    const stepScale = (2 * renderCamera.tanHalfFovX / width) * renderCamera.height;
    const rippleScale = lerp(0.55, 1.05, sea);
    const rippleAmp = lerp(0.015, 0.07, sea) * (0.35 + 0.65 * heightNorm);
    const rippleDrift = t * lerp(0.06, 0.18, sea);
    const foamScale = lerp(0.03, 0.075, sea) * lerp(0.9, 1.08, heightNorm);
    const foamDrift = t * lerp(0.04, 0.12, sea);

    const vignetteStrength = 0.035;
    const glowStrength = 0.55;
    const discR2 = 0.00055;
    const glowR2 = 0.028;

    let o = 0;
    let p = 0;
    for (let y = 0; y < height; y++) {
      const skyR = skyRowR[y];
      const skyG = skyRowG[y];
      const skyB = skyRowB[y];
      const v2 = rowSq[y];
      const yv = rowNorm[y];
      const cloudFade = smoothstep(0.05, 0.75, 1 - yv);
      let firstWater = true;
      for (let x = 0; x < width; x++, p++, o += 4) {
        const u = colNorm[x];
        const u2 = colSq[x];
        const vignette = clamp(1 - (u2 + v2) * vignetteStrength, 0.76, 1);
        const dither = (BAYER4[(x & 3) + ((y & 3) << 2)] / 16 - 0.5) * 1.2;

        if (!waterMask[p]) {
          let r = skyR;
          let g = skyG;
          let b = skyB;

          if (cloudStrength > 0.001) {
            const cloudU = u * cloudScale + cloudDrift;
            const cloudV = yv * cloudScale * 0.7 + cloudDrift * 0.6;
            const cloudNoise = fbmNoise(cloudU, cloudV);
            const cloudMask = smoothstep(0.52, 0.82, cloudNoise) * cloudFade;
            const cloud = cloudMask * cloudStrength;
            r = lerp(r, r * 0.86 + 16, cloud);
            g = lerp(g, g * 0.88 + 18, cloud);
            b = lerp(b, b * 0.9 + 22, cloud);
          }

          if (light.sunVisible) {
            const dx = u - light.sunU;
            const dy = yv - light.sunV;
            const r2 = dx * dx + dy * dy;
            const disc = Math.max(0, 1 - r2 / discR2);
            const glow = Math.max(0, 1 - r2 / glowR2);
            const sun = disc * disc * disc * 1.2 + glow * glow * 0.34;
            r += sun * sunR * glowStrength;
            g += sun * sunG * glowStrength;
            b += sun * sunB * glowStrength;
          }

          pixels[o] = clamp(r * vignette * state.brightness + dither, 0, 255);
          pixels[o + 1] = clamp(g * vignette * state.brightness + dither, 0, 255);
          pixels[o + 2] = clamp(b * vignette * state.brightness + dither, 0, 255);
          pixels[o + 3] = 255;
          continue;
        }

        const wx = worldX[p];
        const wz = worldZ[p];
        if (firstWater) {
          // The water plane cuts each row in one continuous segment. Projected
          // X and Z advance linearly along it, so each wave has one phase step.
          const ry = (1 - 2 * (y + 0.5) / height) * renderCamera.tanHalfFovY;
          const step = stepScale / -(ry * renderCamera.cosPitch + renderCamera.sinPitch);
          const stepX = step * renderCamera.cosYaw;
          const stepZ = -step * renderCamera.sinYaw;
          for (const wave of waves) {
            const phase = wx * wave.kx + wz * wave.kz + wave.offset;
            const delta = stepX * wave.kx + stepZ * wave.kz;
            wave.sine = Math.sin(phase);
            wave.cosine = Math.cos(phase);
            wave.stepSin = Math.sin(delta);
            wave.stepCos = Math.cos(delta);
          }
          firstWater = false;
        }
        let dhdx = 0;
        let dhdz = 0;
        let h = 0;
        let crest = -1;

        for (let i = 0; i < waves.length; i++) {
          const wave = waves[i];
          const amp = wave.amplitude;
          const s1 = wave.sine;
          const c1 = wave.cosine;
          wave.sine = s1 * wave.stepCos + c1 * wave.stepSin;
          wave.cosine = c1 * wave.stepCos - s1 * wave.stepSin;
          const chop = wave.steepness;
          const s2 = 2 * s1 * c1;
          const c2 = c1 * c1 - s1 * s1;
          const s3 = s2 * c1 + c2 * s1;
          const c3 = c2 * c1 - s2 * s1;
          const s4 = 2 * s2 * c2;
          const c4 = c2 * c2 - s2 * s2;
          const s = s1 + chop * (0.32 * s2 + 0.15 * s3 + 0.07 * s4);
          const dSdP = c1 + chop * (0.64 * c2 + 0.45 * c3 + 0.28 * c4);
          h += amp * s;
          dhdx += amp * dSdP * wave.kx;
          dhdz += amp * dSdP * wave.kz;
          const crestCandidate = s1 + chop * (0.28 * s2 + 0.1 * s3);
          if (crestCandidate > crest) crest = crestCandidate;
        }

        const flowX = wx * windX + wz * windZ;
        const flowZ = -wx * windZ + wz * windX;
        const rippleU = flowX * rippleScale + rippleDrift;
        const rippleV = flowZ * rippleScale - rippleDrift * 0.6;
        const rippleBase = sampleNoise(rippleU, rippleV);
        const rippleDx = sampleNoise(rippleU + 0.8, rippleV);
        const rippleDz = sampleNoise(rippleU, rippleV + 0.8);
        const rippleHigh = sampleNoise(rippleU * 2.2 + 1.7, rippleV * 2.2 - 0.6);
        const rippleMix = rippleBase * 0.72 + rippleHigh * 0.28;
        const microSlopeX = (rippleDx - rippleBase) * 1.45 + (rippleHigh - rippleBase) * 0.6;
        const microSlopeZ = (rippleDz - rippleBase) * 1.45 + (rippleHigh - rippleBase) * 0.6;
        dhdx += microSlopeX * rippleAmp;
        dhdz += microSlopeZ * rippleAmp;

        let nx = -dhdx;
        let ny = 1;
        let nz = -dhdz;
        const nLen = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;

        const vx = viewX[p];
        const vy = viewY[p];
        const vz = viewZ[p];
        const ndv = nx * vx + ny * vy + nz * vz;
        const ndotv = clamp(ndv, 0.001, 1);
        const ndotl = clamp(nx * lx + ny * ly + nz * lz, 0, 1);

        const fresnel = 0.14 + 0.86 * Math.pow(1 - ndotv, 4);

        const reflX = 2 * ndv * nx - vx;
        const reflY = 2 * ndv * ny - vy;
        const reflZ = 2 * ndv * nz - vz;
        const reflUp = clamp(reflY, 0, 1);
        const reflMix = smoothstep(0.0, 0.85, 1 - reflUp);
        let reflSkyR = lerp(skyTopR, skyHorizonR, reflMix);
        let reflSkyG = lerp(skyTopG, skyHorizonG, reflMix);
        let reflSkyB = lerp(skyTopB, skyHorizonB, reflMix);

        const sunAlign = clamp(reflX * lx + reflY * ly + reflZ * lz, 0, 1);
        const slope2 = dhdx * dhdx + dhdz * dhdz;
        const foamHint = smoothstep(0.2, 0.9, slope2 * (0.6 + sea))
          * smoothstep(0.0, 0.75, h / (ampScale + 0.6));
        const roughBase = lerp(0.055, 0.24, sea);
        const rough = clamp(
          roughBase + slope2 * 0.14 + rippleAmp * (0.55 + 0.45 * rippleMix) + foamHint * 0.32,
          0.035,
          0.7
        );

        const sunFocus = Math.pow(sunAlign, lerp(50, 230, 1 - rough));
        const sunBoost = sunFocus * sunIntensity * 0.22;
        reflSkyR += sunBoost * sunR;
        reflSkyG += sunBoost * sunG;
        reflSkyB += sunBoost * sunB;

        const hx = lx + vx;
        const hy = ly + vy;
        const hz = lz + vz;
        const hLen = Math.sqrt(hx * hx + hy * hy + hz * hz) || 1;
        const hxN = hx / hLen;
        const hyN = hy / hLen;
        const hzN = hz / hLen;
        const ndoth = clamp(nx * hxN + ny * hyN + nz * hzN, 0, 1);
        const vdoth = clamp(vx * hxN + vy * hyN + vz * hzN, 0, 1);

        const alpha = rough * rough;
        const alpha2 = alpha * alpha;
        const denom = ndoth * ndoth * (alpha2 - 1) + 1;
        const D = alpha2 / (Math.PI * denom * denom);
        const k = rough + 1;
        const k2 = (k * k) / 8;
        const Gv = ndotv / (ndotv * (1 - k2) + k2);
        const Gl = ndotl / (ndotl * (1 - k2) + k2);
        const G = Gv * Gl;
        const F = 0.02 + (1 - 0.02) * Math.pow(1 - vdoth, 5);
        let spec = (D * G * F) / Math.max(0.001, 4 * ndotv * ndotl);
        const sparkle = smoothstep(0.58, 0.94, rippleMix) * (1 - rough);
        const glint = Math.pow(sunAlign, lerp(70, 240, 1 - rough))
          * smoothstep(0.2, 1, ndotl)
          * (0.4 + 0.6 * heightNorm);
        spec = Math.min(0.15, spec * (1 + sparkle * 0.2 + glint * 0.1)) * (1 - foamHint * 0.5);

        const d = clamp(distance[p] / maxD, 0, 1);
        const depthMix = smoothstep(0.04, 0.98, d);
        let baseR = lerp(baseWaterNearR, baseWaterFarR, depthMix);
        let baseG = lerp(baseWaterNearG, baseWaterFarG, depthMix);
        let baseB = lerp(baseWaterNearB, baseWaterFarB, depthMix);

        const depth = lerp(0.8, 12.5, depthMix * depthMix);
        const attenR = 1 / (1 + depth * 0.28);
        const attenG = 1 / (1 + depth * 0.12);
        const attenB = 1 / (1 + depth * 0.05);
        baseR *= attenR;
        baseG *= attenG;
        baseB *= attenB;

        const scatterMix = (1 - depthMix) * lerp(0.18, 0.34, 1 - elevNorm) * lerp(0.9, 1.15, heightNorm);
        baseR = lerp(baseR, scatterR, scatterMix);
        baseG = lerp(baseG, scatterG, scatterMix);
        baseB = lerp(baseB, scatterB, scatterMix);

        const tint = clamp(h * 0.08 + 0.5, 0, 1);
        baseR = lerp(baseR * 0.92, baseR * 1.06, tint);
        baseG = lerp(baseG * 0.92, baseG * 1.06, tint);
        baseB = lerp(baseB * 0.92, baseB * 1.06, tint);

        const ambient = lerp(0.48, 0.55, elevNorm) + sea * 0.02;
        const diffuse = ambient + ndotl * lerp(0.32, 0.7, elevNorm);
        const refractR = baseR * diffuse;
        const refractG = baseG * diffuse;
        const refractB = baseB * diffuse;

        let r = lerp(refractR, reflSkyR, fresnel);
        let g = lerp(refractG, reflSkyG, fresnel);
        let b = lerp(refractB, reflSkyB, fresnel);

        r += spec * sunR * sunIntensity;
        g += spec * sunG * sunIntensity;
        b += spec * sunB * sunIntensity;

        const haze = clamp(smoothstep(0.22, 1.0, d) * lerp(0.85, 1.1, sea), 0, 1);
        r = lerp(r, skyR, haze * 0.78);
        g = lerp(g, skyG, haze * 0.78);
        b = lerp(b, skyB, haze * 0.82);

        const foamBase = smoothstep(0.18, lerp(1.0, 0.7, elevNorm), slope2 * (0.7 + 1.4 * sea));
        if (foamBase > 0) {
          const foamNoiseA = sampleNoise(flowX * foamScale + foamDrift, flowZ * foamScale * 0.7 - foamDrift * 0.5);
          const foamNoiseB = sampleNoise(flowX * foamScale * 2.3 + foamDrift * 1.3, flowZ * foamScale * 1.8 - foamDrift * 1.1);
          const foamField = foamNoiseA * 0.6 + foamNoiseB * 0.4;
          const crestBoost = smoothstep(0.1, 0.9, crest) * smoothstep(0.0, 0.85, h / (ampScale + 0.6));
          const foam = clamp(
            foamBase * smoothstep(0.35, 0.82, foamField) * (0.25 + 0.75 * crestBoost)
              * lerp(0.2, 0.75, sea) * lerp(0.75, 1.05, rippleMix),
            0,
            1
          );
          if (foam > 0.001) {
            r = lerp(r, foamR, foam);
            g = lerp(g, foamG, foam);
            b = lerp(b, foamB, foam);
          }
        }

        pixels[o] = clamp(r * vignette * state.brightness + dither, 0, 255);
        pixels[o + 1] = clamp(g * vignette * state.brightness + dither, 0, 255);
        pixels[o + 2] = clamp(b * vignette * state.brightness + dither, 0, 255);
        pixels[o + 3] = 255;
      }
    }

    ctx.putImageData(imageData, 0, 0);
  };

  const canAnimate = () => !disposed && !pageSuspended && rendererAvailable && !state.paused && !document.hidden
    && stage.dataset.oceanVisible !== 'false' && !contextLost && (!gl || !!gpuProgram);

  const resetPacing = () => {
    lastFrame = lastRefresh = smoothSince = null;
    fastPlayback = false;
    missedRefreshes = 0;
  };

  // Sample every display callback, including ones skipped by the 30 fps cap.
  // Let touch devices use spare capacity at full detail. If callbacks start
  // missing refreshes, shed the extra frames before touching image quality.
  const playbackInterval = (ts, normalInterval) => {
    if (!gl || !touchDevice?.matches || state.qualityMode !== 'auto' || motionPreference?.matches
      || adaptiveDetail || adaptiveScale < 1 || ts < retryFastAt) {
      fastPlayback = false;
      lastRefresh = smoothSince = null;
      return normalInterval;
    }
    const gap = lastRefresh === null ? 0 : ts - lastRefresh;
    lastRefresh = ts;
    if (fastPlayback) {
      missedRefreshes = gap > 24 ? missedRefreshes + 2 : Math.max(0, missedRefreshes - 1);
      if (missedRefreshes >= 6) {
        fastPlayback = false;
        retryFastAt = ts + 10000;
        smoothSince = null;
      }
    } else {
      if (smoothSince === null || gap > 20) smoothSince = ts;
      if (ts - smoothSince >= 1000) {
        fastPlayback = true;
        missedRefreshes = 0;
      }
    }
    return fastPlayback ? 1000 / 60 : normalInterval;
  };

  const start = () => {
    if (rafId || !canAnimate()) return;
    resetPacing();
    slowFrameCount = 0;
    stalledFrames = 0;
    fastFrameCount = 0;
    lastQualityAdjustment = performance.now();
    rafId = window.requestAnimationFrame(tick);
  };

  const stop = () => {
    if (!rafId) return;
    window.cancelAnimationFrame(rafId);
    rafId = 0;
    resetPacing();
  };

  const tick = (ts) => {
    if (!canAnimate()) {
      stop();
      return;
    }
    // A live media query can change before the browser delivers its event.
    // Stop automatic motion before advancing even one more tide or glide.
    if (Boolean(motionPreference?.matches) !== reducedMotion) syncMotionPreference();
    const minimumFrameInterval = 1000 / getQualityProfile().fps;
    const interval = playbackInterval(ts, minimumFrameInterval);
    if (lastFrame !== null && ts - lastFrame < interval - 1) {
      rafId = window.requestAnimationFrame(tick);
      return;
    }
    if (lastFrame === null) lastFrame = ts;
    const elapsed = ts - lastFrame;
    // Visible simulation time follows elapsed time even below 20 FPS. Hidden
    // tabs and pauses reset lastFrame, so resuming never catches up a long gap.
    const dt = Math.max(0, elapsed / 1000);
    lastFrame = ts;
    simTimeSec += dt;
    if (dt && state.sceneKind === 'cove' && state.tidePeriod) {
      setTide((state.tidePhase + dt * 100 / state.tidePeriod) % 100, state.tidePeriod, false);
      scenes?.refreshTide?.(simTimeSec);
    }
    scenes?.tick(simTimeSec);
    if (cameraDirty) {
      cameraDirty = false;
      rebuildCameraRays();
      publishConditions();
    }
    let drewOnResize = false;
    if (gl && (state.qualityMode === 'auto' || state.qualityMode === 'ultra')) {
      const minimumScale = state.qualityMode === 'ultra' ? 0.5 : 0.7;
      const canReduceDetail = state.qualityMode === 'auto' && adaptiveDetail < AUTO_DETAIL_PROFILES.length - 1;
      const slow = elapsed > minimumFrameInterval * 1.35;
      // Waiting 24 frames to react on a stalled GPU can lock up controls for seconds.
      // Only lower Auto below its usual floor after repeated very long frames.
      stalledFrames = elapsed > 160 ? stalledFrames + 1 : 0;
      slowFrameCount = slow ? slowFrameCount + 1 : Math.max(0, slowFrameCount - 1);
      // A 30 FPS cap lands on 40 ms frames at 75/100 Hz. Allow that normal
      // display cadence to recover resolution, below the overload threshold.
      fastFrameCount = elapsed > 0 && elapsed <= minimumFrameInterval * 1.28 ? fastFrameCount + 1 : 0;
      if (stalledFrames >= 3 && ts - lastQualityAdjustment > 600 && (canReduceDetail ||
        adaptiveScale > (state.qualityMode === 'auto' ? 0.32 : minimumScale))) {
        if (canReduceDetail) adaptiveDetail++;
        const floor = state.qualityMode === 'auto' ? 0.32 : minimumScale;
        adaptiveScale = Math.max(floor, adaptiveScale * Math.max(0.5, Math.sqrt(75 / elapsed)));
        stalledFrames = slowFrameCount = fastFrameCount = 0;
        lastQualityAdjustment = ts;
        drewOnResize = resize();
      } else if (slowFrameCount >= 24 && (adaptiveScale > minimumScale || canReduceDetail) && ts - lastQualityAdjustment > 4000) {
        if (canReduceDetail) adaptiveDetail++;
        else adaptiveScale = Math.max(minimumScale, adaptiveScale * 0.85);
        slowFrameCount = 0;
        fastFrameCount = 0;
        lastQualityAdjustment = ts;
        drewOnResize = resize();
      } else if (fastFrameCount >= 180 && (adaptiveScale < 1 || adaptiveDetail > 0) && ts - lastQualityAdjustment > 8000) {
        if (adaptiveScale < 1) adaptiveScale = Math.min(1, adaptiveScale / 0.85);
        else {
          adaptiveDetail--;
          // Enter Medium at its resolution floor so its larger pixel budget
          // does not double GPU work in a single recovery step.
          adaptiveScale = minimumScale;
        }
        fastFrameCount = 0;
        lastQualityAdjustment = ts;
        drewOnResize = resize();
      }
    }
    if (!drewOnResize) renderFrame(simTimeSec);
    if (!canAnimate()) {
      stop();
      return;
    }
    rafId = window.requestAnimationFrame(tick);
  };

  const setPaused = (paused) => {
    cancelStill();
    state.paused = !!paused;
    syncUI();
    if (state.paused) {
      stop();
      if (state.sceneKind === 'cove' && state.tidePeriod) scheduleSceneUrlUpdate();
    } else start();
    renderFrame(simTimeSec);
  };

  const syncFromInputs = () => {
    state.wind = clamp(parseFloat(windInput.value || DEFAULTS.wind), 0, 20);
    state.waveHeight = clamp(parseFloat(heightInput.value || DEFAULTS.waveHeight), 0, MAX_WAVE_HEIGHT);
    state.brightness = clamp(parseFloat(lightInput.value || 100) / 100, 0.5, 1.5);
    state.qualityMode = normalizeQuality(qualityInput.value) || DEFAULTS.qualityMode;
    buildWaves();
    updateLight();
    syncUI();
  };

  let activePreset = '';

  const setActivePreset = (presetName = Object.keys(PRESETS).find((name) => PRESETS[name].mood === state.mood) || '') => {
    activePreset = presetName;
    const sceneName = $('#ocean-wave-scene-name');
    if (sceneName) {
      sceneName.textContent = state.sceneKind === 'cove' ? 'Quiet cove' : 'Open ocean';
    }
    presetButtons.forEach((button) => {
      const active = button.dataset.oceanPreset === activePreset;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  };

  const syncInputsFromState = () => {
    windInput.value = fmt(state.wind, 1);
    heightInput.value = fmt(state.waveHeight, 2);
    lightInput.value = String(Math.round(state.brightness * 100));
    qualityInput.value = state.qualityMode;
    if (sceneInput) sceneInput.value = state.sceneKind;
    if (swellInput) swellInput.value = state.swell;
    if (floatInput) floatInput.checked = state.floating;
  };

  const homePose = () => state.submerged ? {
    x: 0, z: 0, height: -1.3, yaw: 0, pitch: 3 * DEG,
  } : ({
    x: 0, z: 0, height: Math.max(2.2, state.waveHeight * 1.3),
    yaw: DEFAULTS.cameraYawDeg * DEG, pitch: DEFAULTS.cameraPitchDeg * DEG,
  });

  const constrainCameraPose = (pose) => {
    const cove = state.sceneKind === 'cove';
    if (cove) window.OceanWaveShaders.constrainCoveCamera?.(pose, state.tideLevel);
    if (state.submerged) {
      const floor = cove ? window.OceanWaveShaders.getWaterDepth(pose.x,pose.z,state.tideLevel) : 18;
      pose.height = clamp(pose.height, -Math.max(.35,Math.min(7,floor - .35)), -.35);
    }
  };

  const chooseView = value => {
    if (!gl) return;
    const view = value === 'dive' || (value === 'cinematic' && !motionPreference?.matches) ? value : 'surface';
    if (state.view === view) return;
    if (state.view === 'cinematic') {
      const { x, z, yaw, pitch, height } = getRenderCamera(simTimeSec);
      Object.assign(camera, { x, z, yaw, pitch, height });
    }
    if (state.submerged) {
      camera.height = Math.max(surfaceHeight, state.waveHeight * 1.3);
      camera.pitch = surfacePitch;
    }
    state.view = view;
    state.submerged = view === 'dive';
    if (state.submerged) {
      surfaceHeight = camera.height;
      surfacePitch = camera.pitch;
      camera.height = -1.3;
      camera.pitch = 3 * DEG;
    }
    glideStart = simTimeSec;
    if (view === 'cinematic') cameraController.setEnabled(false);
    cameraController.sync();
    cameraController.setHomePose(homePose());
    if (state.submerged) cameraController.setFloatEnabled(false);
    updateFloatAvailability();
    rebuildCameraRays();
    syncUI();
    renderFrame(simTimeSec);
    scheduleSceneUrlUpdate();
  };

  // A full cycle runs from low water through high water and back to low.
  // Reuse the visible simulation clock so pauses and background tabs freeze the shore.
  const setTide = (phase, period, manual = true) => {
    state.tidePhase = clamp(phase, 0, 100);
    state.tidePeriod = !motionPreference?.matches && [60, 240, 720].includes(period) ? period : 0;
    const level = -0.9 * Math.cos(TAU * state.tidePhase / 100);
    state.tideLevel = Math.abs(level) < 1e-8 ? 0 : level;
    if (state.sceneKind !== 'cove') return;
    constrainCameraPose(camera);
    if (manual || simTimeSec - lastAudioTime >= .12) {
      publishConditions(getRenderCamera(simTimeSec));
      lastAudioTime = simTimeSec;
    }
  };

  const applyLighting = (preset, presetName) => {
    state.mood = preset.mood;
    state.sunElevationDeg = preset.sunElevationDeg;
    environment?.select(state.mood, state.qualityMode);
    updateLight();
    syncUI();
    setActivePreset(presetName);
    renderFrame(simTimeSec);
    scheduleSceneUrlUpdate();
  };

  const applyScene = (scene, resetView = true) => {
    state.sceneKind = gl && SCENES.has(scene) ? scene : DEFAULTS.sceneKind;
    stage.dataset.oceanScene = state.sceneKind;
    if (resetView) {
      Object.assign(camera, homePose());
      cameraController?.setHomePose(homePose());
      cameraController?.sync();
      rebuildCameraRays();
    }
    stage.dispatchEvent(new CustomEvent('ocean:scene-change', { detail: { scene: state.sceneKind } }));
    syncUI();
    setActivePreset();
  };

  const applyConditions = (conditions, presetName = '') => {
    state.wind = clamp(Number(conditions.wind), 0, 20);
    state.waveHeight = clamp(Number(conditions.waveHeight), 0, MAX_WAVE_HEIGHT);
    state.sunElevationDeg = clamp(Number(conditions.sunElevationDeg), 5, 75);
    state.brightness = 1;
    if (MOODS.includes(conditions.mood)) state.mood = conditions.mood;
    environment?.select(state.mood, state.qualityMode);
    if (!state.submerged) camera.height = Math.max(camera.height, state.waveHeight * 1.3);
    cameraController?.sync();
    cameraController?.setHomePose(homePose());
    syncInputsFromState();
    buildWaves();
    rebuildCameraRays();
    syncUI();
    setActivePreset(presetName || undefined);
    renderFrame(simTimeSec);
    scheduleSceneUrlUpdate();
  };

  const restoreSceneFromUrl = (params = new URLSearchParams(window.location.search)) => {
    let preferences = {};
    try {
      const saved = JSON.parse(window.localStorage.getItem(PREFERENCES_KEY));
      if (saved && typeof saved === 'object' && !Array.isArray(saved)) preferences = saved;
    } catch {}
    const readNumber = (key, fallback) => {
      const saved = preferences[key];
      const baseline = typeof saved === 'number' && Number.isFinite(saved) ? saved : fallback;
      const value = params.has(key) && params.get(key).trim() !== '' ? Number(params.get(key)) : NaN;
      return Number.isFinite(value) ? value : baseline;
    };
    const readChoice = (key, allowed, fallback) => allowed.has(params.get(key)) ? params.get(key)
      : allowed.has(preferences[key]) ? preferences[key] : fallback;
    const readCamera = (key, fallback) => {
      const value = params.has(key) && params.get(key).trim() !== '' ? Number(params.get(key)) : NaN;
      return Number.isFinite(value) ? value : fallback;
    };

    state.wind = clamp(readNumber('wind', DEFAULTS.wind), 0, 20);
    state.waveHeight = clamp(readNumber('waves', DEFAULTS.waveHeight), 0, MAX_WAVE_HEIGHT);
    state.sunElevationDeg = clamp(readNumber('sun', DEFAULTS.sunElevationDeg), 5, 75);
    state.brightness = clamp(readNumber('brightness', 1), 0.5, 1.5);
    camera.x = clamp(readCamera('cx', 0), -100000, 100000);
    camera.z = clamp(readCamera('cz', 0), -100000, 100000);
    const view = params.get('view');
    state.view = gl && (view === 'dive' || (view === 'cinematic' && !motionPreference?.matches)) ? view : 'surface';
    state.submerged = state.view === 'dive';
    glideStart = simTimeSec;
    state.sky = gl ? readChoice('sky', SKY_NAMES, 'fair') : 'fair';
    surfaceHeight = clamp(readCamera('alt', 2.2), Math.max(1.4, state.waveHeight * 1.3), 24);
    surfacePitch = DEFAULTS.cameraPitchDeg * DEG;
    camera.height = state.submerged ? -clamp(readCamera('depth',1.3),.35,7) : surfaceHeight;
    state.mood = readChoice('mood', new Set(MOODS), DEFAULTS.mood);
    if (!gl && state.mood === 'moon') state.mood = 'dusk';
    state.sceneKind = gl ? readChoice('scene', SCENES, DEFAULTS.sceneKind) : DEFAULTS.sceneKind;
    // Older shared views and favorites predate tides and used mean sea level.
    const legacyCove = params.has('scene') && !params.has('tide');
    setTide(legacyCove ? 25 : readNumber('tide', 25),
      legacyCove || (params.has('tide') && !params.has('tidePeriod')) ? 0 : readNumber('tidePeriod', 0));
    state.qualityMode = normalizeQuality(params.get('quality')) || normalizeQuality(preferences.quality) || DEFAULTS.qualityMode;
    state.swell = readChoice('swell', SWELL_STYLES, DEFAULTS.swell);
    state.floating = !state.submerged && !motionPreference?.matches && (params.has('float')
      ? params.get('float') === '1' : preferences.floating === true);
    camera.yaw = wrapAngle(readCamera('yaw', DEFAULTS.cameraYawDeg) * DEG);
    camera.pitch = clamp(
      readCamera('pitch', state.submerged ? 3 : DEFAULTS.cameraPitchDeg) * DEG,
      camera.minPitch,
      camera.maxPitch
    );
    constrainCameraPose(camera);
    syncInputsFromState();
  };

  const copyText = async (text) => {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return;
    }
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    document.body.appendChild(textarea);
    textarea.select();
    const copied = document.execCommand('copy');
    textarea.remove();
    if (!copied) throw new Error('Copy command was unavailable.');
  };

  const cancelStill = () => {
    if (stillId) window.cancelAnimationFrame(stillId);
    stillId = 0;
  };
  // Touch sliders can deliver several values before the next paint. Keep
  // controls and saved state live, and render only the latest paused view.
  const redrawStill = () => {
    if (!state.paused || stillId) return;
    if (!touchDevice?.matches) return renderFrame(simTimeSec);
    stillId = window.requestAnimationFrame(() => {
      stillId = 0;
      if (!disposed && state.paused) renderFrame(simTimeSec);
    });
  };
  windInput.addEventListener('input', () => {
    scenes?.manualWeather();
    state.wind = clamp(parseFloat(windInput.value), 0, 20);
    buildWaves();
    syncUI();
    setActivePreset();
    redrawStill();
    scheduleSceneUrlUpdate();
  });

  heightInput.addEventListener('input', () => {
    scenes?.manualWeather();
    state.waveHeight = clamp(parseFloat(heightInput.value), 0, MAX_WAVE_HEIGHT);
    if (!state.submerged) camera.height = Math.max(camera.height, state.waveHeight * 1.3);
    cameraController?.sync();
    cameraController?.setHomePose(homePose());
    rebuildCameraRays();
    syncUI();
    setActivePreset();
    redrawStill();
    scheduleSceneUrlUpdate();
  });

  lightInput.addEventListener('input', () => {
    state.brightness = clamp(parseFloat(lightInput.value) / 100, 0.5, 1.5);
    syncUI();
    setActivePreset();
    redrawStill();
    scheduleSceneUrlUpdate();
  });

  qualityInput.addEventListener('change', () => {
    state.qualityMode = normalizeQuality(qualityInput.value) || DEFAULTS.qualityMode;
    alternateFailed = false;
    resetPacing();
    environment?.select(state.mood, state.qualityMode);
    if (!resize()) renderFrame(simTimeSec);
    syncUI();
    scheduleSceneUrlUpdate();
  });

  swellInput?.addEventListener('change', () => {
    state.swell = SWELL_STYLES.has(swellInput.value) ? swellInput.value : DEFAULTS.swell;
    buildWaves();
    syncUI();
    renderFrame(simTimeSec);
    scheduleSceneUrlUpdate();
  });
  floatInput?.addEventListener('change', () => {
    cameraController?.setFloatEnabled?.(floatInput.checked);
  });
  const updateFloatAvailability = () => {
    const glide = viewInput?.querySelector('option[value="cinematic"]');
    if (glide) glide.disabled = Boolean(motionPreference?.matches);
    if (motionPreference?.matches && state.view === 'cinematic') chooseView('surface');
    if (!floatInput) return;
    floatInput.disabled = Boolean(motionPreference?.matches) || state.submerged;
    floatInput.title = state.submerged ? 'Return to the surface to float.'
      : floatInput.disabled ? 'Gentle floating is disabled while reduced motion is enabled.' : '';
  };
  const syncMotionPreference = () => {
    const next = Boolean(motionPreference?.matches);
    if (reducedMotion === next) return;
    reducedMotion = next;
    if (next) cameraController?.setFloatEnabled(false);
    updateFloatAvailability();
    scenes?.motionChanged();
  };
  motionPreference?.addEventListener?.('change', syncMotionPreference);
  skyInput?.addEventListener('change', () => {
    scenes?.manualWeather();
    state.sky = SKY_NAMES.has(skyInput.value) ? skyInput.value : 'fair';
    syncUI();
    redrawStill();
    scheduleSceneUrlUpdate();
  });
  viewInput?.addEventListener('change', () => chooseView(viewInput.value));
  surfaceButton?.addEventListener('click', () => {
    chooseView('surface');
    stage.focus({ preventScroll: true });
  });
  $('#ocean-wave-camera-toggle')?.addEventListener('click', () => {
    if (state.view === 'cinematic') chooseView('surface');
  });

  sceneInput?.addEventListener('change', () => {
    if (sceneInput.value === state.sceneKind) return;
    applyScene(sceneInput.value);
    renderFrame(simTimeSec);
    scheduleSceneUrlUpdate();
  });

  const onRest = () => {
    cameraController?.setEnabled(false);
    setPaused(true);
  };
  const onResume = () => { setPaused(false); };
  stage.addEventListener('ocean:rest', onRest);
  stage.addEventListener('ocean:resume', onResume);

  toggleBtn.addEventListener('click', () => {
    setPaused(!state.paused);
  });

  resetBtn.addEventListener('click', () => {
    scenes?.stop();
    state.sky = 'fair';
    chooseView('surface');
    setTide(25, 0);
    state.swell = DEFAULTS.swell;
    cameraController?.setFloatEnabled?.(false);
    applyConditions(PRESETS['calm-dawn'], 'calm-dawn');
  });

  resetCameraBtn.addEventListener('click', () => {
    cameraController?.reset();
    stage.focus({ preventScroll: true });
  });

  randomizeBtn.addEventListener('click', () => {
    scenes?.stop();
    applyConditions({
      wind: 1 + Math.random() * 6,
      waveHeight: 0.25 + Math.random() * 1.15,
      sunElevationDeg: 6 + Math.random() * 49,
      yawDeg: -20 + Math.random() * 40,
      pitchDeg: -5 - Math.random() * 4,
      mood: MOODS[Math.floor(Math.random() * (gl ? MOODS.length : 4))],
    });
  });

  presetButtons.forEach((button) => {
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => {
      const presetName = button.dataset.oceanPreset;
      scenes?.manualLight();
      const preset = PRESETS[presetName];
      if (preset) applyLighting(preset, presetName);
    });
  });

  let copyLinkTimeout = 0;
  copyLinkBtn.addEventListener('click', async () => {
    const url = buildSceneUrl();
    replaceSceneUrl();
    try {
      await copyText(url.toString());
      if (disposed) return;
      setStatus('Scene link copied');
      copyLinkBtn.textContent = 'Link copied';
    } catch {
      if (disposed) return;
      setStatus('Copy unavailable - use the URL in the address bar');
      copyLinkBtn.textContent = 'Copy unavailable';
    }
    window.clearTimeout(copyLinkTimeout);
    copyLinkTimeout = window.setTimeout(() => { if (!disposed) copyLinkBtn.textContent = 'Copy link'; }, 2600);
  });

  let resizeTimeout = 0;
  const onResize = () => {
    window.clearTimeout(resizeTimeout);
    resizeTimeout = window.setTimeout(() => {
      if (!disposed) resize();
    }, 100);
  };
  window.addEventListener('resize', onResize);

  const onVisibilityChange = () => {
    if (document.hidden) stop();
    else if (!state.paused) start();
  };
  document.addEventListener('visibilitychange', onVisibilityChange);

  const resizeObserver = typeof ResizeObserver === 'function' ? new ResizeObserver(onResize) : null;
  resizeObserver?.observe(stage);
  const intersectionObserver = typeof IntersectionObserver === 'function' ? new IntersectionObserver((entries) => {
    const visible = entries.some((entry) => entry.isIntersecting);
    const changed = stage.dataset.oceanVisible !== String(visible);
    stage.dataset.oceanVisible = String(visible);
    if (changed) stage.dispatchEvent(new CustomEvent('ocean:visibility', { detail: { visible } }));
    if (visible) start();
    else stop();
  }, { threshold: 0.01 }) : null;
  intersectionObserver?.observe(stage);

  const cleanup = () => {
    if (disposed) return;
    savePreferences();
    disposed = true;
    stop();
    cancelStill();
    window.clearTimeout(resizeTimeout);
    window.clearTimeout(sceneUrlTimeout);
    window.clearTimeout(copyLinkTimeout);
    resizeObserver?.disconnect();
    intersectionObserver?.disconnect();
    window.removeEventListener('resize', onResize);
    document.removeEventListener('visibilitychange', onVisibilityChange);
    window.removeEventListener('pagehide', onPageHide);
    window.removeEventListener('pageshow', onPageShow);
    motionPreference?.removeEventListener?.('change', syncMotionPreference);
    stage.removeEventListener('ocean:rest', onRest);
    stage.removeEventListener('ocean:resume', onResume);
    cameraController?.dispose();
    scenes?.dispose();
    cancelGpuCompilation();
    if (gl) releaseOceanResources();
    if (gl && !contextLost) {
      if (gpuBuffer) gl.deleteBuffer(gpuBuffer);
      if (gpuProgram) gl.deleteProgram(gpuProgram);
    }
    gpuBuffer = null;
    gpuProgram = null;
    gpuUniforms = null;
  };
  const onPageHide = (event) => {
    if (!event.persisted) {
      cleanup();
      return;
    }
    savePreferences();
    pageSuspended = true;
    stop();
  };
  const onPageShow = (event) => {
    if (!event.persisted) return;
    pageSuspended = false;
    start();
  };
  window.addEventListener('pagehide', onPageHide);
  window.addEventListener('pageshow', onPageShow);
  window.SiteRoutes?.addCleanup?.(cleanup);

  restoreSceneFromUrl();
  cameraController = window.OceanWaveCamera.create({
    stage, camera,
    toggleButton: $('#ocean-wave-camera-toggle'),
    relaxButton: $('#ocean-wave-relax'),
    resetButton: resetCameraBtn,
    pad: $('#ocean-wave-camera-pad'),
    hint: $('#ocean-wave-camera-hint'),
    constrainPose: constrainCameraPose,
    minHeight: () => state.submerged ? -7 : Math.max(1.4, state.waveHeight * 1.3),
    maxHeight: 24,
    speed: 2.4,
    onFloatChange: (enabled) => {
      state.floating = enabled;
      syncUI();
      renderFrame(simTimeSec);
      scheduleSceneUrlUpdate();
    },
    onChange: markCameraDirty,
    onCommit: () => { updateConditionSummary(); scheduleSceneUrlUpdate(); },
    onReset: () => { syncUI(); scheduleSceneUrlUpdate(); },
  });
  cameraController.setFloatEnabled?.(state.floating);
  updateFloatAvailability();
  cameraController.setHomePose(homePose());
  scenes = window.OceanWaveScenes?.create({
    state, presets: PRESETS, motion: motionPreference,
    redraw: () => renderFrame(simTimeSec),
    onTide: gl ? (phase, period) => {
      setTide(phase, period);
      scenes?.refreshTide?.();
      updateConditionSummary();
      redrawStill();
      scheduleSceneUrlUpdate();
    } : null,
    visitShore() {
      chooseView('surface');
      Object.assign(camera, { x: -2, z: 0, height: Math.max(4, state.waveHeight * 1.3), yaw: -45 * DEG, pitch: -13 * DEG });
      applyScene('cove', false);
      cameraController.sync();
      rebuildCameraRays();
      redrawStill();
      scheduleSceneUrlUpdate();
    },
    snapshot() {
      const params = buildSceneUrl().searchParams;
      const view = new URLSearchParams();
      for (const key of ['wind', 'waves', 'sun', 'yaw', 'pitch', 'quality', 'mood', 'scene', 'swell', 'float', 'brightness', 'cx', 'cz', 'alt', 'sky', 'view']) {
        view.set(key, params.get(key));
      }
      if (params.has('depth')) view.set('depth', params.get('depth'));
      if (params.has('tide')) {
        view.set('tide', params.get('tide'));
        view.set('tidePeriod', params.get('tidePeriod'));
      }
      return view.toString();
    },
    restore(params) {
      restoreSceneFromUrl(params);
      if (state.view === 'cinematic') cameraController.setEnabled(false);
      updateFloatAvailability();
      cameraController.sync();
      cameraController.setHomePose(homePose());
      cameraController.setFloatEnabled?.(state.floating);
      syncFromInputs();
      applyScene(state.sceneKind, false);
      environment?.select(state.mood, state.qualityMode);
      if (!resize()) {
        rebuildCameraRays();
        renderFrame(simTimeSec);
      }
      scheduleSceneUrlUpdate();
    },
    onLighting(mood, elevation) {
      state.sunElevationDeg = elevation;
      if (state.mood !== mood) {
        state.mood = mood;
        environment?.select(mood, state.qualityMode);
        setActivePreset();
        updateConditionSummary();
      }
      updateLight();
    },
    onWeather(wind, height) {
      state.wind = wind;
      state.waveHeight = height;
      if (!state.submerged) camera.height = Math.max(camera.height, height * 1.3);
      cameraController.setHomePose(homePose());
      syncInputsFromState();
      buildWaves();
      rebuildCameraRays();
      syncUI();
    }
  });
  if (!gl) buildNoise();
  syncFromInputs();
  applyScene(state.sceneKind, false);
  resize();

  if (motionPreference?.matches) {
    if (!pendingGpuCompilation) setStatus('Paused (reduce motion)');
    setToggleIcon(true);
    toggleBtn.setAttribute('aria-pressed', 'true');
  }

  if (!state.paused) start();
})();
