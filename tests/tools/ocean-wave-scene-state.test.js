'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const script = name => fs.readFileSync(path.join(__dirname, '../../js/tools', name), 'utf8');
const PREFERENCES_KEY = 'ocean-wave-preferences-v1';

class Element {
  constructor() {
    this.dataset = {};
    this.style = {};
    this.attributes = new Map();
    this.listeners = new Map();
    const classes = new Set();
    this.classList = {
      add: name => classes.add(name), remove: name => classes.delete(name), contains: name => classes.has(name),
      toggle: (name, force) => { if (force) classes.add(name); else classes.delete(name); },
    };
  }
  addEventListener(type, callback) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(callback);
  }
  removeEventListener(type, callback) { this.listeners.get(type)?.delete(callback); }
  dispatchEvent(event) {
    event.target ??= this;
    event.preventDefault ??= () => { event.defaultPrevented = true; };
    for (const listener of [...this.listeners.get(event.type) || []]) listener(event);
  }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name); }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return { width: 600, height: 400 }; }
  focus() {}
  closest() { return null; }
}

const harness = ({ stored = {}, search = '', reduced = false, touch = false, blockedStorage = false, webgl = true, withScenes = false,
  viewport = webgl ? { width: 600, height: 400 } : { width: 24, height: 24 }, math = Math,
  dpr = 1, maxViewport = null, maxRenderbuffer = null,
  drawingBuffer = null, parallelCompile = false, shaderLinkSuccess = true, floatLinear = false,
  failShaderAllocation = false, failFirstDraw = false } = {}) => {
  const elements = new Map();
  const get = name => {
    if (!elements.has(name)) elements.set(name, new Element());
    return elements.get(name);
  };
  const presets = ['calm-dawn', 'open-ocean-swell', 'golden-hour', 'dusk', 'moon'].map(name => {
    const button = new Element();
    button.dataset.oceanPreset = name;
    return button;
  });
  const document = new Element();
  document.hidden = false;
  document.querySelector = selector => get(selector.replace('#ocean-wave-', ''));
  document.querySelectorAll = () => presets;
  const window = new Element();
  const queue = new Map();
  const timers = new Map();
  let sequence = 0;
  let timestamp = 0;
  const cleanups = [];
  const uniforms = {};
  const contextRequests = [];
  const gpuViewports = [];
  let bufferAllocation = drawingBuffer;
  let draws = 0;
  let camera;
  let skyChange;
  let visibilityChange;
  const conditions = [];
  const spectrumUpdates = [];
  const spectrumViews = [];
  const spectrumAllocations = [];
  const skySelections = [];
  let retainedSkies = [];
  const gpuResources = new Set();
  const deletedGpuResources = new Set();
  const shaderSources = [];
  const statusQueries = [];
  let compilationComplete = !parallelCompile;
  let prematureResourceQueries = 0;
  const allocateGpu = kind => { const resource = { kind }; gpuResources.add(resource); return resource; };
  const motionPreference = new Element();
  motionPreference.matches = reduced;
  const storage = new Map([[PREFERENCES_KEY, typeof stored === 'string' ? stored : JSON.stringify(stored)]]);
  window.localStorage = {
    getItem: key => { if (blockedStorage) throw Error('Storage blocked'); return storage.get(key) || null; },
    setItem: (key, value) => { if (blockedStorage) throw Error('Storage blocked'); storage.set(key, value); },
  };
  window.location = { href: `https://example.test/games/ocean-wave-simulation${search}`, search };
  window.history = { replaceState: (_state, _title, url) => { window.location.href = new URL(url, window.location.href).href; } };
  window.matchMedia = query => query === '(pointer: coarse)' ? { matches: touch } : motionPreference;
  window.devicePixelRatio = dpr;
  window.performance = { now: () => timestamp };
  window.requestAnimationFrame = callback => { const id = ++sequence; queue.set(id, callback); return id; };
  window.cancelAnimationFrame = id => queue.delete(id);
  window.setTimeout = callback => { const id = ++sequence; timers.set(id, callback); return id; };
  window.clearTimeout = id => timers.delete(id);
  window.SiteRoutes = { addCleanup: callback => cleanups.push(callback) };
  window.OceanWaveSpectrum = {
    create: (_gl, options) => {
      let mode;
      const fields = [{ texture: {}, length: 180 }, { texture: {}, length: 18 }];
      const foam = { texture: {}, size: 128 };
      const setQuality = value => {
        if (value === mode) return false;
        mode = value;
        spectrumAllocations.push(value);
        const size = { low: 64, medium: 128, high: 256, ultra: 512 }[value];
        fields.forEach(field => { field.size = size; });
        foam.size = size * 2;
        return true;
      };
      setQuality(options.quality);
      return {
        fields, foam, linear: true, mipmapped: true, setQuality,
        update: (...values) => spectrumUpdates.push(values),
        setView: (...values) => spectrumViews.push(values),
        dispose() {},
      };
    },
  };
  window.OceanWaveEnvironment = {
    create: (_gl, options) => {
      skyChange = options.onChange;
      return { select: (mood, quality) => {
        const selection = `${mood}:${quality}`;
        if (skySelections.at(-1) !== selection) skySelections.push(selection);
      }, releaseUnused: skies => { retainedSkies = [...skies]; }, dispose() {} };
    },
  };
  const gl = new Proxy({
    MAX_VIEWPORT_DIMS: 0x0D3A,
    MAX_RENDERBUFFER_SIZE: 0x84E8,
    LINK_STATUS: 0x8B82,
    COMPILE_STATUS: 0x8B81,
    getParameter: name => name === 0x0D3A && maxViewport ? new Int32Array(maxViewport)
      : name === 0x84E8 ? maxRenderbuffer : null,
    get drawingBufferWidth() { return bufferAllocation?.[0] ?? get('canvas').width; },
    get drawingBufferHeight() { return bufferAllocation?.[1] ?? get('canvas').height; },
    viewport: (...values) => { gpuViewports.push(values); },
    getShaderPrecisionFormat: () => ({ precision: 23 }),
    createShader: () => failShaderAllocation ? null : allocateGpu('shader'),
    createProgram: () => allocateGpu('program'),
    createBuffer: () => allocateGpu('buffer'),
    createTexture: () => allocateGpu('texture'),
    deleteShader: resource => deletedGpuResources.add(resource),
    deleteProgram: resource => deletedGpuResources.add(resource),
    deleteBuffer: resource => deletedGpuResources.add(resource),
    deleteTexture: resource => deletedGpuResources.add(resource),
    shaderSource: (_shader, source) => shaderSources.push(source),
    getShaderParameter: () => { statusQueries.push({ type: 'shader', complete: compilationComplete }); return shaderLinkSuccess; },
    getProgramParameter: (_program, name) => {
      const completion = name === 0x91B1;
      statusQueries.push({ type: completion ? 'completion' : 'link', complete: compilationComplete });
      return completion ? compilationComplete : shaderLinkSuccess;
    },
    getUniformLocation: (_program, name) => { if (!compilationComplete) prematureResourceQueries++; return name; },
    getAttribLocation: () => { if (!compilationComplete) prematureResourceQueries++; return 0; },
    getExtension: name => name === 'KHR_parallel_shader_compile' && parallelCompile ? { COMPLETION_STATUS_KHR: 0x91B1 }
      : name === 'OES_texture_float_linear' && floatLinear ? {} : null,
    uniform1f: (name, value) => { uniforms[name] = value; },
    uniform2f: (name, ...value) => { uniforms[name] = value; },
    uniform3f: (name, ...value) => { uniforms[name] = value; },
    uniform4f: (name, ...value) => { uniforms[name] = value; },
    drawArrays: () => {
      if (failFirstDraw && draws === 0) throw new Error('Initial GPU draw failed.');
      draws++;
    },
  }, { get: (target, name) => name in target ? target[name] : (() => ({})) });
  get('scene').querySelector = selector => selector === 'option[value="cove"]' ? get('cove-option') : null;
  get('view').querySelector = selector => selector === 'option[value="cinematic"]' ? get('cinematic-option') : null;
  const canvas2d = {
    createImageData: (width, height) => ({ data: new Uint8ClampedArray(width * height * 4) }),
    putImageData(image) { get('canvas').pixels = image.data; },
  };
  get('canvas').getContext = (type, options) => {
    contextRequests.push({ type, options });
    return type === 'webgl' ? (webgl ? gl : null) : canvas2d;
  };
  get('stage').getBoundingClientRect = () => viewport;
  get('stage').addEventListener('ocean:conditions', event => conditions.push({ ...event.detail }));
  const context = vm.createContext({
    window, document, navigator: {}, URL, URLSearchParams, performance: window.performance, Math: math,
    CustomEvent: class { constructor(type, options) { this.type = type; Object.assign(this, options); } },
    IntersectionObserver: class {
      constructor(callback) { visibilityChange = callback; }
      observe() {}
      disconnect() {}
    },
  });
  vm.runInContext(script('ocean-wave-shaders.js'), context);
  vm.runInContext(script('ocean-wave-camera.js'), context);
  if (withScenes) {
    // Exercise the actual weather clock and favorite serialization alongside the renderer.
    document.getElementById = id => get(id.replace('ocean-wave-', ''));
    context.localStorage = window.localStorage;
    context.Option = Element;
    get('favorites').replaceChildren = () => {};
    get('favorites').add = () => {};
    get('life').getContext = () => canvas2d;
    get('tide-panel').hidden = true;
    vm.runInContext(script('ocean-wave-scenes.js'), context);
  }
  const createCamera = window.OceanWaveCamera.create;
  window.OceanWaveCamera.create = options => { camera = options.camera; return createCamera(options); };
  vm.runInContext(script('ocean-wave-simulation.js'), context);
  const frame = (milliseconds = 1000 / 60) => {
    timestamp += milliseconds;
    const callbacks = [...queue.values()];
    queue.clear();
    callbacks.forEach(callback => callback(timestamp));
  };
  return {
    window, document, get, camera, uniforms, queue, contextRequests, gpuViewports, frame,
    conditions, spectrumUpdates, spectrumViews, spectrumAllocations, skySelections, motionPreference,
    gpuResources, deletedGpuResources, shaderSources, statusQueries,
    get retainedSkies() { return retainedSkies.filter(Boolean); },
    finishCompilation: () => { compilationComplete = true; },
    restartCompilation: () => { compilationComplete = false; },
    get prematureResourceQueries() { return prematureResourceQueries; },
    setDrawingBuffer: value => { bufferAllocation = value; },
    get drawCount() { return draws; },
    dimensions: () => [get('canvas').width, get('canvas').height],
    preferences: () => JSON.parse(storage.get(PREFERENCES_KEY)),
    click: name => get(name).dispatchEvent({ type: 'click' }),
    preset: name => presets.find(button => button.dataset.oceanPreset === name).dispatchEvent({ type: 'click' }),
    selectedPreset: () => presets.find(button => button.getAttribute('aria-pressed') === 'true')?.dataset.oceanPreset,
    input: (name, value, type = 'input') => { get(name).value = String(value); get(name).dispatchEvent({ type }); },
    check: (name, checked) => { get(name).checked = checked; get(name).dispatchEvent({ type: 'change' }); },
    reduceMotion: value => { motionPreference.matches = value; motionPreference.dispatchEvent({ type: 'change' }); },
    visible: value => visibilityChange([{ isIntersecting: value }]),
    flush: () => { const pending = [...timers.values()]; timers.clear(); pending.forEach(callback => callback()); },
    sky: (name, height = .3, metadata = {}) => skyChange({ texture: { name }, textureScale: 1, hasSun: true, sunDirection: [0, height, .8], ...metadata }),
    step: (seconds, milliseconds = 1000 / 60) => {
      for (let i = 0; i < seconds * 1000 / milliseconds; i++) frame(milliseconds);
    },
    dispose: () => cleanups.forEach(cleanup => cleanup()),
  };
};

{
  const app = harness({ stored: { mood: 'dusk', scene: 'cove', wind: 3.7, waves: .85, brightness: .8,
    quality: 'battery', cx: 800, cz: 900, alt: 18, yaw: 120, pitch: 25 } });
  assert.equal(app.selectedPreset(), 'dusk');
  assert.equal(app.get('stage').dataset.oceanScene, 'cove');
  assert.equal(app.get('wind').value, '3.7');
  assert.equal(app.get('height').value, '0.85');
  assert.equal(app.get('light').value, '80');
  assert.equal(app.get('quality').value, 'low');
  assert.equal(app.camera.x, 0, 'Returning visitors must receive the composed view rather than a saved exploration position.');
  assert.equal(app.camera.z, 0);
  assert.equal(app.camera.height, 2.2);
  assert.equal(app.camera.yaw, 0);
  assert.equal(app.get('stage').dataset.oceanCameraMode, 'relax');
  app.dispose();
}

{
  const app = harness({ stored: { mood: 'dusk', scene: 'cove', wind: 3.7, waves: .85, brightness: .8 },
    search: '?mood=daylight&wind=4.2&cx=12&cz=-5&alt=7&yaw=24&pitch=-12' });
  assert.equal(app.selectedPreset(), 'open-ocean-swell');
  assert.equal(app.get('wind').value, '4.2');
  assert.equal(app.get('height').value, '0.85', 'A URL only overrides preferences for parameters it actually contains.');
  assert.equal(app.get('light').value, '80');
  assert.equal(app.get('stage').dataset.oceanScene, 'cove');
  assert.equal(app.camera.x, 12);
  assert.equal(app.camera.z, -5);
  assert.equal(app.camera.height, 7);
  const pose = JSON.stringify(app.camera);
  app.preset('golden-hour');
  assert.equal(JSON.stringify(app.camera), pose, 'Choosing lighting must not teleport or tilt the camera.');
  assert.equal(app.get('wind').value, '4.2');
  assert.equal(app.get('height').value, '0.85');
  assert.equal(app.get('light').value, '80', 'Choosing lighting must preserve brightness.');
  app.input('wind', 2.6);
  assert.equal(app.selectedPreset(), 'golden-hour', 'Adjusting sea conditions must not clear the selected lighting.');
  app.flush();
  assert.equal(app.preferences().mood, 'golden');
  assert.equal(app.preferences().wind, 2.6);
  assert.equal(app.preferences().cx, undefined, 'Persistent preferences must exclude exploration positions.');
  assert.equal(new URL(app.window.location.href).searchParams.get('cx'), '12.00', 'Shared scene links retain explicitly positioned cameras.');
  app.click('camera-toggle');
  assert.equal(app.get('reset-camera').hidden, false);
  app.click('reset-camera');
  assert.equal(app.camera.x, 0, 'Recenter must return to the composed scene rather than the initial URL viewpoint.');
  assert.equal(app.camera.height, 2.2);
  app.dispose();
}

{
  const app = harness();
  app.sky('dawn', .1);
  app.step(7);
  app.preset('open-ocean-swell');
  app.sky('daylight', .8);
  assert.equal(app.uniforms.environmentMix, 0);
  app.step(3);
  assert.ok(app.uniforms.environmentMix > .45 && app.uniforms.environmentMix < .55, 'HDR skies must ease over six seconds.');
  assert.ok(app.uniforms.sunDirection[1] > .4 && app.uniforms.sunDirection[1] < .5, 'Sunlight must move with the sky transition.');
  const midFade = app.uniforms.environmentMix;
  app.preset('dusk');
  app.sky('dusk', .15);
  assert.equal(app.uniforms.environmentMix, midFade, 'A rapid lighting selection must not replace a partially faded sky abruptly.');
  app.step(3.2);
  assert.ok(app.uniforms.environmentMix < .05, 'The latest requested lighting begins once the visible transition finishes.');
  app.step(6);
  assert.equal(app.uniforms.environmentMix, 1);
  assert.ok(Math.abs(app.uniforms.sunDirection[1] - .15) < .0001);
  app.click('toggle');
  app.preset('calm-dawn');
  app.sky('dawn', .1);
  assert.equal(app.uniforms.environmentMix, 1, 'Paused scenes must show newly selected lighting immediately.');
  assert.equal(app.queue.size, 0, 'Changing paused lighting must not start an animation loop.');
  app.dispose();
}

{
  const app = harness({ reduced: true });
  app.sky('dawn', .1);
  app.preset('dusk');
  app.sky('dusk', .15);
  assert.equal(app.uniforms.environmentMix, 1);
  assert.equal(app.get('stage').dataset.oceanPaused, 'true');
  app.camera.x = 40;
  app.input('scene', 'cove', 'change');
  assert.equal(app.get('stage').dataset.oceanScene, 'cove');
  assert.equal(app.uniforms.sceneKind, 1);
  assert.equal(app.camera.x, 0, 'Choosing a different location returns to its composed view.');
  app.click('camera-toggle');
  app.get('stage').dispatchEvent({ type: 'ocean:rest' });
  assert.equal(app.get('stage').dataset.oceanCameraMode, 'relax');
  assert.equal(app.get('stage').dataset.oceanPaused, 'true');
  app.get('stage').dispatchEvent({ type: 'ocean:resume' });
  assert.equal(app.get('stage').dataset.oceanPaused, 'false');
  assert.equal(app.get('stage').dataset.oceanCameraMode, 'relax');
  app.dispose();
  assert.equal(app.queue.size, 0);
  assert.equal([...app.window.listeners.values()].every(listeners => listeners.size === 0), true);
  assert.equal(app.get('stage').listeners.get('ocean:rest').size, 0);
}

{
  const app = harness({ webgl: false, reduced: true, stored: { scene: 'cove', mood: 'dusk', wind: 3.2 }, search: '?scene=cove' });
  assert.equal(app.get('stage').dataset.oceanRenderer, 'canvas');
  assert.equal(app.get('stage').dataset.oceanScene, 'ocean', 'The compatibility renderer must not claim to render an unsupported cove.');
  assert.equal(app.get('scene').value, 'ocean');
  assert.equal(app.get('cove-option').disabled, true);
  assert.equal(app.get('wind').value, '3.2', 'Disabling the cove must preserve unrelated preferences.');
  assert.equal(app.selectedPreset(), 'dusk');
  app.input('scene', 'cove', 'change');
  assert.equal(app.get('stage').dataset.oceanScene, 'ocean');
  app.dispose();
}

{
  let trigCalls = 0;
  const math = Object.create(Math);
  for (const key of ['sin', 'cos']) {
    math[key] = angle => { trigCalls++; return Math[key](angle); };
  }
  const app = harness({
    webgl: false, math, viewport: { width: 192, height: 108 },
    search: '?wind=16&waves=3.4&yaw=95&pitch=-32&alt=7&cz=-4.4&cx=31&swell=chop',
  });
  const [width, height] = app.dimensions();
  // Reference RGB samples from direct per-pixel phase evaluation. Allow one
  // quantization step for accumulated floating-point differences across a row.
  const checkPixel = (x, y, rgb) => {
    const start = 4 * (y * width + x);
    const pixels = app.get('canvas').pixels;
    assert.ok(rgb.every((value, channel) => Math.abs(pixels[start + channel] - value) <= 1),
      `The compatibility renderer must preserve wave shading at ${x},${y}.`);
  };
  app.frame(100);
  checkPixel(0, 1, [105, 116, 120]);
  checkPixel(48, 40, [46, 64, 70]);
  checkPixel(95, 52, [23, 56, 70]);
  trigCalls = 0;
  app.frame(100);
  checkPixel(0, 1, [78, 103, 113]);
  checkPixel(48, 40, [55, 71, 77]);
  checkPixel(95, 52, [40, 59, 66]);
  assert.ok(trigCalls < height * 64, 'Wave trigonometry must be bounded per row, independent of pixel width.');
  app.dispose();
}

for (const options of [{ stored: '{broken' }, { blockedStorage: true }, { stored: { wind: 'oops', waves: Infinity, mood: 'invalid' }, search: '?wind=NaN&brightness=&scene=unknown' }]) {
  const app = harness(options);
  assert.equal(app.get('wind').value, '2.4');
  assert.equal(app.get('light').value, '100');
  assert.equal(app.get('stage').dataset.oceanScene, 'ocean');
  app.input('wind', 3);
  app.flush();
  app.dispose();
}

const qualityTiers = [
  { name: 'low', shader: 0, budget: 720000, smallDimensions: [640, 480] },
  { name: 'medium', shader: 1, budget: 1500000, smallDimensions: [800, 600] },
  { name: 'high', shader: 2, budget: 4000000, smallDimensions: [1600, 1200] },
  { name: 'ultra', shader: 3, budget: 8300000, smallDimensions: [2400, 1800] },
];
const pixelCount = dimensions => dimensions[0] * dimensions[1];
const cameraPose = app => ['x', 'z', 'height', 'yaw', 'pitch'].map(axis => app.camera[axis]);

{
  const app = harness({ withScenes: true, search: '?sky=clouds&mood=daylight' });
  const [clouds, rain, mist] = app.uniforms.weather;
  assert.ok(clouds > .5 && rain === 0 && mist < .2);
  const daylight = app.uniforms.solarStrength;
  const drift = app.uniforms.cloudDrift;
  app.check('weather', true);
  app.frame();
  app.frame(45000);
  assert.ok(app.uniforms.weather[1] > .4 && app.uniforms.weather[1] < .6, 'The advancing front adds rain gradually.');
  assert.notDeepEqual(app.uniforms.cloudDrift, drift);
  app.frame(45000);
  assert.ok(app.uniforms.weather[1] > .99 && app.uniforms.solarStrength < daylight * .2);
  assert.ok(app.conditions.at(-1).rain > .99, 'Rain also reaches the sound layer.');
  app.input('sky', 'fog', 'change');
  assert.equal(app.get('weather').checked, false);
  app.frame(1000);
  assert.ok(app.uniforms.weather[1] > 0 && app.uniforms.weather[1] < 1, 'Changing skies during playback should crossfade.');
  app.click('toggle');
  const still = app.uniforms.cloudDrift;
  assert.equal(app.uniforms.weather[2], 1);
  assert.equal(app.uniforms.weather[1], 0);
  app.frame(30000);
  assert.deepEqual(app.uniforms.cloudDrift, still, 'Pause also freezes cloud drift.');
  app.preset('moon');
  assert.equal(app.uniforms.night, 1);
  assert.ok(app.uniforms.solarRadiance[2] > app.uniforms.solarRadiance[0], 'Moonlight has a cooler tint than sunlight.');
  app.flush();
  assert.equal(app.preferences().sky, 'fog');
  assert.equal(new URL(app.window.location.href).searchParams.get('mood'), 'moon');
  app.click('reset');
  assert.equal(app.get('sky').value, 'fair');
  assert.equal(app.uniforms.night, 0);
  app.dispose();
}

{
  const app = harness({ withScenes: true, search: '?scene=ocean&alt=5&pitch=-15&yaw=24&float=1' });
  app.click('toggle');
  const surface = cameraPose(app);
  app.input('view', 'dive', 'change');
  assert.equal(app.uniforms.cameraPosition[1], -1.3);
  assert.equal(app.get('surface').hidden, false);
  assert.equal(app.conditions.at(-1).submerged, true);
  assert.equal(app.get('float').disabled, true);
  assert.equal(app.get('float').checked, false);
  app.input('sky', 'storm', 'change');
  app.get('favorite-name').value = 'Rain below the surface';
  app.click('save');
  assert.equal(app.get('restore').disabled, false);
  app.flush();
  const link = new URL(app.window.location.href);
  assert.equal(link.searchParams.get('depth'), '1.30');
  assert.equal(link.searchParams.get('alt'), '5.00', 'The surface height and dive depth travel independently.');
  const shared = harness({ search: link.search });
  assert.deepEqual(cameraPose(shared), cameraPose(app));
  assert.equal(shared.get('stage').dataset.oceanView, 'dive');
  assert.equal(shared.uniforms.weather[1], 1);
  shared.dispose();
  app.click('surface');
  assert.deepEqual(cameraPose(app), surface, 'Surfacing restores the prior height and pitch.');
  assert.equal(app.get('surface').hidden, true);
  assert.equal(app.conditions.at(-1).submerged, false);
  app.flush();
  assert.equal(new URL(app.window.location.href).searchParams.has('depth'), false);
  app.click('reset');
  app.click('restore');
  assert.equal(app.get('view').value, 'dive');
  assert.equal(app.uniforms.cameraPosition[1], -1.3);
  assert.equal(app.get('sky').value, 'storm');
  app.input('height', 5, 'input');
  assert.equal(app.camera.height, -1.3, 'Changing swell cannot lift the diver above the water.');
  app.click('surface');
  assert.ok(app.camera.height >= 6.5, 'Surfacing clears waves raised during the dive.');
  app.dispose();
}

{
  const app = harness({ search: '?view=dive&depth=99&scene=cove&tide=50&tidePeriod=60&cx=0' });
  const bottom = () => app.window.OceanWaveShaders.getWaterDepth(app.camera.x, app.camera.z, app.uniforms.tideLevel);
  const initialDepth = -app.camera.height;
  assert.ok(initialDepth < bottom() && initialDepth > 1);
  app.frame();
  app.frame(30000);
  assert.ok(-app.camera.height < initialDepth && -app.camera.height < bottom(), 'A falling tide keeps the dive above the seabed.');
  assert.ok(app.camera.height <= -.35);
  app.dispose();
}

for (const [depth, expected] of [['-4', -.35], ['invalid', -1.3], ['100', -7]]) {
  const app = harness({ search: '?view=dive&depth=' + depth });
  assert.equal(app.uniforms.cameraPosition[1], expected, 'An invalid depth must stay inside the dive range.');
  app.dispose();
}

for (const [depth, key, limit] of [[6.8, 'q', -7], [.6, 'e', -.35]]) {
  const app = harness({ search: '?view=dive&depth=' + depth });
  app.click('camera-toggle');
  const code = 'Key' + key.toUpperCase();
  app.get('stage').dispatchEvent({ type: 'keydown', code, key });
  app.step(2);
  app.window.dispatchEvent({ type: 'keyup', code });
  app.step(1);
  assert.equal(app.uniforms.cameraPosition[1], limit, 'Swimming in Explore respects the dive limits after coasting.');
  assert.equal(app.get('view').value, 'dive');
  app.dispose();
}

{
  const app = harness({ withScenes: true, search: '?scene=cove&cx=4&cz=6&yaw=15' });
  const origin = cameraPose(app);
  app.click('camera-toggle');
  app.input('view', 'cinematic', 'change');
  assert.equal(app.get('stage').dataset.oceanCameraMode, 'relax');
  app.frame();
  app.frame(8000);
  const position = app.uniforms.cameraPosition;
  assert.ok(Math.abs(position[0] - origin[0]) > 1);
  assert.deepEqual(cameraPose(app), origin, 'The glide must not accumulate changes in shared coordinates.');
  app.get('favorite-name').value = 'Glide';
  app.click('save');
  app.click('toggle');
  app.frame(60000);
  assert.deepEqual(app.uniforms.cameraPosition, position);
  app.click('camera-toggle');
  assert.equal(app.get('view').value, 'surface');
  assert.equal(app.get('stage').dataset.oceanCameraMode, 'explore');
  assert.deepEqual(app.uniforms.cameraPosition, position, 'Explore takes over the current glide position without a jump.');
  app.click('restore');
  assert.equal(app.get('view').value, 'cinematic');
  assert.equal(app.get('stage').dataset.oceanCameraMode, 'relax');
  assert.deepEqual(cameraPose(app), origin, 'Reloading a favorite restarts the glide from its original position.');
  app.reduceMotion(true);
  assert.equal(app.get('view').value, 'surface');
  assert.equal(app.get('cinematic-option').disabled, true);
  app.reduceMotion(false);
  assert.equal(app.get('view').value, 'surface', 'Motion cannot restart without opting in again.');
  app.dispose();
}

{
  const app = harness({ withScenes: true, search: '?scene=cove&view=cinematic&float=1&tide=25&tidePeriod=60' });
  app.check('weather', true);
  app.frame();
  app.motionPreference.matches = true;
  app.frame(1000);
  assert.equal(app.get('view').value, 'surface', 'A delayed media change event must not leave a glide active.');
  assert.equal(app.get('weather').checked, false);
  assert.equal(app.get('float').checked, false);
  assert.equal(app.uniforms.tideLevel, 0);
  app.dispose();
}

for (const options of [{ reduced: true }, { webgl: false }]) {
  const app = harness({ ...options, search: '?view=cinematic&sky=unknown' });
  assert.equal(app.get('view').value, 'surface');
  assert.equal(app.get('sky').value, 'fair');
  app.dispose();
}

{
  const app = harness({ search: '?scene=cove&tide=0&tidePeriod=60&cx=-24' });
  assert.equal(app.uniforms.tideLevel, -.9);
  assert.equal(app.spectrumViews.at(-1)[3], -.9);
  assert.ok(app.camera.x > -12, 'Low tide keeps an explicitly positioned camera off the exposed sand.');
  const low = app.conditions.at(-1).shore;
  app.frame();
  app.frame(15000);
  assert.equal(app.uniforms.tideLevel, 0);
  app.click('toggle');
  app.frame(60000);
  assert.equal(app.uniforms.tideLevel, 0, 'Pause holds the tide.');
  app.click('toggle');
  app.frame();
  app.frame(15000);
  assert.equal(app.uniforms.tideLevel, .9);
  assert.ok(app.conditions.at(-1).shore < low, 'The shore moves away from the camera as water rises.');
  app.visible(false);
  app.frame(60000);
  app.visible(true);
  app.frame();
  assert.equal(app.uniforms.tideLevel, .9);
  app.input('light', 105);
  app.flush();
  const shared = new URL(app.window.location.href).searchParams;
  assert.equal(shared.get('tide'), '50.00');
  assert.equal(shared.get('tidePeriod'), '60');
  assert.equal(app.preferences().tide, 50);
  app.input('scene', 'ocean', 'change');
  app.flush();
  assert.equal(app.uniforms.tideLevel, 0);
  assert.equal(new URL(app.window.location.href).searchParams.has('tide'), false);
  app.input('scene', 'cove', 'change');
  app.click('reset');
  app.flush();
  assert.equal(app.uniforms.tideLevel, 0);
  assert.equal(app.preferences().tidePeriod, 0);
  app.dispose();
}

for (const [search, reduced, expected] of [
  ['?scene=cove', false, 0],
  ['?scene=cove&tide=50&tidePeriod=60', true, .9],
  ['?scene=cove&tide=0&tidePeriod=-1', false, -.9],
  ['?scene=cove&tide=500', false, -.9],
]) {
  const app = harness({ stored: { tide: 50, tidePeriod: 60 }, search, reduced });
  if (reduced) app.click('toggle');
  app.step(5, 100);
  assert.equal(app.uniforms.tideLevel, expected, 'Old links, invalid periods and reduced motion use a static tide.');
  app.dispose();
}

{
  const app = harness({ search: '?quality=auto' });
  const before = app.drawCount;
  const initial = pixelCount(app.dimensions());
  for (let i = 1; i <= 18; i++) app.input('wind', 3 + i / 10);
  assert.equal(app.get('wind-value').textContent, '4.8 m/s');
  assert.equal(app.drawCount, before, 'Slider bursts update controls immediately without queuing identical GPU frames.');
  app.frame(250);
  assert.equal(app.drawCount, before + 1);
  app.frame(250);
  app.frame(250);
  assert.equal(app.uniforms.renderQuality, 1, 'Two slow frames do not lower quality.');
  app.frame(250);
  assert.equal(app.uniforms.renderQuality, 0);
  assert.ok(pixelCount(app.dimensions()) < initial * .5);
  assert.equal(app.drawCount, before + 4, 'Adaptive resize draws exactly once.');
  app.click('toggle');
  const paused = app.drawCount;
  app.input('quality', 'medium', 'change');
  assert.equal(app.drawCount, paused + 1);
  app.input('wind', 5.8);
  assert.equal(app.uniforms.wind, 5.8, 'A paused still must reflect edits without an animation loop.');
  app.dispose();
}

for (const hz of [60, 90, 120, 144]) {
  const app = harness({ touch: true, dpr: 3, viewport: { width: 382, height: 565 },
    search: '?quality=auto&scene=cove&tide=25&tidePeriod=60' });
  const initial = app.dimensions();
  app.step(2, 1000 / hz);
  const frames = app.drawCount;
  const seconds = app.uniforms.time;
  const updates = app.spectrumUpdates.length;
  app.step(2, 1000 / hz);
  const expected = 2 * hz / Math.ceil(hz / 60);
  assert.ok(Math.abs(app.drawCount - frames - expected) <= 1, `Smooth ${hz} Hz phones should use available refreshes up to 60 fps.`);
  assert.equal(app.spectrumUpdates.length - updates, app.drawCount - frames, 'Every displayed frame must advance the waves.');
  assert.ok(Math.abs(app.uniforms.time - seconds - 2) < .04, 'The animation rate must not change the sea clock.');
  assert.ok(Math.abs(app.uniforms.tideLevel - .9 * Math.sin(app.uniforms.time * Math.PI / 30)) < 1e-6);
  app.step(1, 1000 / 30);
  const backedOff = app.drawCount;
  app.step(2, 1000 / 60);
  assert.ok(Math.abs(app.drawCount - backedOff - 60) <= 1, 'Repeated misses must back off to a steady 30 before retrying.');
  assert.deepEqual(app.dimensions(), initial);
  assert.deepEqual(app.spectrumAllocations, ['medium'], 'Faster playback cannot cost spectrum or reflection detail.');
  app.step(11, 1000 / 60);
  const recovered = app.drawCount;
  app.step(1, 1000 / 60);
  assert.ok(app.drawCount - recovered >= 59, 'Smooth playback can resume once the load clears.');
  app.visible(false);
  app.frame(60000);
  app.visible(true);
  const resumed = app.drawCount;
  app.step(.5, 1000 / 60);
  assert.ok(app.drawCount - resumed <= 16, 'A resumed view needs fresh evidence of spare capacity.');
  app.dispose();
}

for (const options of [{ touch: false }, { touch: true, search: '?quality=medium' }, { touch: true, reduced: true }]) {
  const app = harness(options);
  if (options.reduced) app.click('toggle');
  app.step(2);
  const before = app.drawCount;
  app.step(1);
  assert.ok(Math.abs(app.drawCount - before - 30) <= 1, 'Manual Medium, desktop Auto and reduced motion keep their original cap.');
  app.dispose();
}

{
  const app = harness({ touch: true });
  app.step(6, 50);
  assert.equal(app.uniforms.renderQuality, 0);
  const updates = app.spectrumUpdates.length;
  for (let i = 0; i < 30; i++) app.frame(1000 / 30);
  assert.equal(app.spectrumUpdates.length - updates, 30, 'Recovering Auto should not hold alternate wave frames.');
  app.click('toggle');
  const before = app.drawCount;
  for (let i = 0; i < 18; i++) app.input('wind', 4 + i / 10);
  assert.equal(app.drawCount, before);
  assert.equal(app.queue.size, 1);
  app.frame();
  assert.equal(app.drawCount, before + 1);
  assert.equal(app.uniforms.wind, 5.7, 'Only the last scrub value needs a new still.');
  app.input('wind', 4);
  app.click('toggle');
  assert.equal(app.queue.size, 1, 'Resuming replaces the pending still with the playback loop.');
  app.click('toggle');
  app.input('wind', 6);
  app.dispose();
  assert.equal(app.queue.size, 0, 'Leaving the game cancels pending touch paints.');
}

{
  const app = harness({ reduced: true, parallelCompile: true });
  app.finishCompilation();
  app.frame();
  const programs = () => [...app.gpuResources].filter(resource => resource.kind === 'program').length;
  assert.ok(app.shaderSources.some(source => source.includes('#define OCEAN_STANDARD')));
  assert.equal(programs(), 1);
  app.restartCompilation();
  app.input('quality', 'ultra', 'change');
  assert.equal(app.get('canvas').style.opacity, '', 'A shader upgrade keeps the previous image visible.');
  app.finishCompilation();
  app.frame();
  assert.equal(app.uniforms.renderQuality, 3);
  assert.equal(app.queue.size, 0);
  app.input('quality', 'low', 'change');
  app.input('quality', 'ultra', 'change');
  assert.equal(programs(), 2, 'Repeated switches reuse both programs.');
  app.dispose();
  assert.equal(app.deletedGpuResources.size, app.gpuResources.size);
}

for (const { stored, search, expected } of [
  { stored: 'battery', search: '', expected: 'low' },
  { stored: 'quality', search: '', expected: 'high' },
  { stored: 'ultra', search: '?quality=battery', expected: 'low' },
  { stored: 'medium', search: '?quality=quality', expected: 'high' },
  { stored: 'battery', search: '?quality=ultra', expected: 'ultra' },
  { stored: 'medium', search: '?quality=invalid', expected: 'medium' },
]) {
  const app = harness({ stored: { quality: stored, mood: 'dusk', scene: 'cove', wind: 3.7, brightness: .8 }, search });
  assert.equal(app.get('quality').value, expected, `Quality must migrate legacy values and honor a valid explicit URL (${stored}, ${search}).`);
  assert.equal(app.get('wind').value, '3.7');
  assert.equal(app.get('stage').dataset.oceanScene, 'cove');
  assert.equal(app.selectedPreset(), 'dusk');
  app.dispose();
  assert.equal(app.preferences().quality, expected, 'Persisted quality must use the canonical tier after migration.');
  assert.equal(app.preferences().brightness, .8, 'Quality migration must preserve unrelated saved preferences.');
}

{
  const app = harness({ stored: { quality: 'auto' }, search: '?cx=14&cz=-6&alt=4&yaw=20&pitch=-8', dpr: 2,
    viewport: { width: 800, height: 600 } });
  const originalPose = cameraPose(app);
  assert.equal(app.contextRequests.find(request => request.type === 'webgl').options.powerPreference, 'high-performance',
    'WebGL must be allowed to use the graphics processor appropriate for the higher quality tiers.');
  assert.equal(app.uniforms.renderQuality, 1, 'Auto must begin at the Medium shader tier.');
  assert.deepEqual(app.dimensions(), [800, 600], 'Auto must begin within the Medium render profile.');
  assert.deepEqual(app.spectrumAllocations, ['medium'], 'Auto must allocate the Medium FFT without a transient High allocation.');
  assert.equal(app.get('stage').dataset.oceanSpectrum, '128');
  assert.equal(app.get('stage').dataset.oceanFoamResolution, '256');
  for (const tier of qualityTiers) {
    app.input('quality', tier.name, 'change');
    assert.equal(app.get('quality').value, tier.name);
    assert.equal(app.uniforms.renderQuality, tier.shader, `${tier.name} must select the corresponding shader detail tier immediately.`);
    assert.deepEqual(app.dimensions(), tier.smallDimensions, `${tier.name} must honor its device-pixel ratio and supersampling settings.`);
    const fieldSize = [64, 128, 256, 512][tier.shader];
    assert.deepEqual(app.uniforms.fieldSizes, [fieldSize, fieldSize], 'Shader filtering must follow the allocated FFT resolution.');
    assert.equal(app.uniforms.foamSize, fieldSize * 2, 'Foam filtering must use its independent texture resolution.');
    assert.equal(app.spectrumAllocations.at(-1), tier.name, 'Changing visual quality must update the wave simulation too.');
    assert.equal(app.skySelections.at(-1), `dawn:${tier.name}`, 'Ultra must request the higher resolution environment.');
    assert.deepEqual(cameraPose(app), originalPose, 'Quality changes must preserve the exploration viewpoint.');
    app.flush();
    assert.equal(app.preferences().quality, tier.name);
    assert.equal(new URL(app.window.location.href).searchParams.get('quality'), tier.name);
  }
  app.dispose();
}

{
  const app = harness({ search: '?quality=high&mood=golden' });
  app.click('toggle');
  const pose = cameraPose(app);
  const clock = app.uniforms.time;
  app.sky('golden', .12, { textureEncoding: 1, sunRadiance: [45, 24, 6] });
  assert.deepEqual(app.uniforms.environmentEncoding, [1, 1]);
  assert.deepEqual(app.uniforms.solarRadiance, [45, 24, 6], 'The renderer must use decoded solar energy rather than a clipped highlight.');
  app.input('quality', 'ultra', 'change');
  const allocations = app.spectrumAllocations.length;
  app.input('light', 110);
  assert.equal(app.spectrumAllocations.length, allocations, 'Lighting changes must not reallocate the simulation.');
  assert.equal(app.uniforms.time, clock, 'Quality changes while paused must keep the same sea clock.');
  assert.deepEqual(cameraPose(app), pose);
  assert.equal(app.get('stage').dataset.oceanSpectrum, '512');
  assert.equal(app.get('stage').dataset.oceanFoamResolution, '1024');
  app.dispose();
}

{
  const sizes = [];
  for (const tier of qualityTiers) {
    const app = harness({ search: `?quality=${tier.name}`, viewport: { width: 3840, height: 2160 }, dpr: 2 });
    const dimensions = app.dimensions();
    const pixels = pixelCount(dimensions);
    sizes.push(pixels);
    assert.ok(pixels <= tier.budget * 1.002, `${tier.name} must respect its pixel budget, allowing only integer dimension rounding.`);
    assert.ok(pixels >= tier.budget * .97, `${tier.name} should use its available pixel budget at a large viewport.`);
    app.step(30, 100);
    if (tier.name === 'ultra') {
      assert.ok(pixelCount(app.dimensions()) <= pixels * .26, 'Ultra must shed excess pixels after sustained slow frames.');
      assert.ok(pixelCount(app.dimensions()) >= pixels * .24, 'Ultra must retain its bounded resolution floor.');
    } else {
      assert.deepEqual(app.dimensions(), dimensions, `Manual ${tier.name} quality retains its requested resolution.`);
    }
    assert.equal(app.uniforms.renderQuality, tier.shader, `Manual ${tier.name} must retain shader detail during slow frames.`);
    app.dispose();
  }
  assert.ok(sizes.every((pixels, index) => index === 0 || pixels > sizes[index - 1] * 1.5),
    'The four manual tiers must provide materially distinct render resolutions.');
}

{
  const app = harness({ search: '?quality=ultra&cx=14&cz=-6&yaw=20', viewport: { width: 1920, height: 1080 }, dpr: 2 });
  const initialDimensions = app.dimensions();
  const originalPose = cameraPose(app);
  app.step(3, 100);
  assert.deepEqual(app.dimensions(), initialDimensions, 'A brief slowdown must not immediately resize Ultra.');
  app.step(30, 100);
  const reducedPixels = pixelCount(app.dimensions());
  assert.ok(reducedPixels < pixelCount(initialDimensions) * .3);
  assert.equal(app.uniforms.renderQuality, 3, 'Ultra adaptation preserves its rendering features.');
  assert.equal(app.get('stage').dataset.oceanSpectrum, '512');
  assert.equal(app.get('stage').dataset.oceanFoamResolution, '1024');
  assert.equal(app.get('quality').value, 'ultra');
  assert.deepEqual(cameraPose(app), originalPose);
  app.step(2);
  assert.equal(pixelCount(app.dimensions()), reducedPixels, 'A brief recovery must not immediately raise GPU load again.');
  app.step(50);
  assert.deepEqual(app.dimensions(), initialDimensions, 'Sustained smooth frames recover Ultra within its original pixel budget.');
  app.step(30, 100);
  app.input('quality', 'medium', 'change');
  app.input('quality', 'ultra', 'change');
  assert.deepEqual(app.dimensions(), initialDimensions, 'A new quality selection resets previous adaptation.');
  app.step(3, 100);
  assert.deepEqual(app.dimensions(), initialDimensions, 'Reselecting Ultra starts a fresh observation period.');
  app.dispose();
}

for (const interruption of ['hidden', 'paused', 'offscreen']) {
  const app = harness({ search: '?quality=ultra' });
  const initialDimensions = app.dimensions();
  app.step(3, 100);
  if (interruption === 'hidden') { app.document.hidden = true; app.document.dispatchEvent({ type: 'visibilitychange' }); }
  if (interruption === 'paused') app.click('toggle');
  if (interruption === 'offscreen') app.visible(false);
  app.frame(60000);
  if (interruption === 'hidden') { app.document.hidden = false; app.document.dispatchEvent({ type: 'visibilitychange' }); }
  if (interruption === 'paused') app.click('toggle');
  if (interruption === 'offscreen') app.visible(true);
  app.step(3, 100);
  assert.deepEqual(app.dimensions(), initialDimensions, `Ultra must not count ${interruption} time as evidence of overload.`);
  app.dispose();
}

for (const refreshRate of [60, 75, 100, 120, 144]) {
  const app = harness({ search: '?quality=ultra' });
  const initialDimensions = app.dimensions();
  app.step(30, 100);
  assert.ok(pixelCount(app.dimensions()) < pixelCount(initialDimensions) * .3);
  app.step(90, 1000 / refreshRate);
  assert.deepEqual(app.dimensions(), initialDimensions,
    `Ultra must recover at a smooth ${refreshRate} Hz display cadence despite frame-cap rounding.`);
  app.dispose();
}

{
  const app = harness({ search: '?quality=ultra' });
  app.sky('golden-4k', .1, { assetId: 'golden', resolution: '4k' });
  app.step(7);
  app.sky('daylight-2k', .8, { assetId: 'daylight', resolution: '2k' });
  app.step(3);
  assert.deepEqual([...new Set(app.retainedSkies.map(sky => sky.texture.name))], ['golden-4k', 'daylight-2k'],
    'The cache must retain both visible textures during a lighting crossfade.');
  app.step(3.2);
  assert.ok(app.retainedSkies.every(sky => sky.texture.name === 'daylight-2k'),
    'Completing a crossfade releases the former high-resolution sky.');
  app.click('toggle');
  app.input('quality', 'low', 'change');
  app.sky('daylight-1k', .8, { assetId: 'daylight', resolution: '1k' });
  assert.equal(app.get('stage').dataset.oceanSkyResolution, '1k');
  assert.ok(app.retainedSkies.every(sky => sky.texture.name === 'daylight-1k'),
    'A quality downgrade releases the larger same-photo sky even while paused.');
  assert.equal(app.queue.size, 0);
  app.dispose();
}

{
  const app = harness();
  const staleFrame = [...app.queue.values()][0];
  app.dispose();
  const draws = app.drawCount;
  staleFrame(1000);
  assert.equal(app.queue.size, 0, 'A callback already queued during teardown must not revive a disposed render loop.');
  assert.equal(app.drawCount, draws);
}

{
  const app = harness();
  app.input('wind', '5.5');
  app.window.dispatchEvent({ type: 'pagehide', persisted: false });
  assert.equal(app.queue.size, 0, 'Leaving the document must stop animation before the browser releases its context.');
  assert.equal(app.deletedGpuResources.size, app.gpuResources.size,
    'A full navigation must release the same GPU resources as a soft route change.');
  assert.equal(app.preferences().wind, 5.5, 'Full navigation must save the latest scene preferences.');
  app.dispose();
  app.window.dispatchEvent({ type: 'pageshow', persisted: true });
  assert.equal(app.queue.size, 0, 'A disposed page must never resume animation.');
}

{
  const app = harness();
  app.window.dispatchEvent({ type: 'pagehide', persisted: true });
  assert.equal(app.queue.size, 0, 'Entering the page cache must suspend animation.');
  assert.ok(app.deletedGpuResources.size < app.gpuResources.size,
    'A page-cache visit must retain GPU resources for restoration.');
  app.visible(true);
  assert.equal(app.queue.size, 0, 'Visibility callbacks must not restart a page cached scene.');
  const draws = app.drawCount;
  app.window.dispatchEvent({ type: 'pageshow', persisted: true });
  assert.equal(app.queue.size, 1, 'Returning from the page cache must resume one animation loop.');
  app.frame();
  assert.ok(app.drawCount > draws);
  app.dispose();
}

{
  const app = harness({ viewport: { width: 1920, height: 1080 }, dpr: 2 });
  app.setDrawingBuffer([0, 0]);
  app.step(6, 100);
  assert.equal(app.get('toggle').disabled, true, 'Adaptive resize must detect an unavailable GPU buffer.');
  assert.equal(app.queue.size, 0, 'A buffer failure during an animation frame must not restart the render loop.');
  app.dispose();
}

{
  const app = harness({ search: '?quality=auto', viewport: { width: 1920, height: 1080 }, dpr: 2 });
  const initialPixels = pixelCount(app.dimensions());
  const originalPose = cameraPose(app);
  app.step(30, 100);
  const reducedPixels = pixelCount(app.dimensions());
  assert.ok(reducedPixels < initialPixels * .9, 'Auto must reduce resolution after sustained slow frames.');
  app.step(120);
  const recoveredPixels = pixelCount(app.dimensions());
  assert.ok(recoveredPixels > reducedPixels * 1.1, 'Auto must recover resolution after sustained smooth frames.');
  assert.ok(recoveredPixels <= initialPixels * 1.002, 'Auto recovery must stay within its original rendering budget.');
  assert.deepEqual(cameraPose(app), originalPose, 'Automatic quality adjustment must preserve the camera.');
  assert.equal(app.get('quality').value, 'auto');
  app.step(30, 100);
  app.input('quality', 'high', 'change');
  const high = harness({ search: '?quality=high', viewport: { width: 1920, height: 1080 }, dpr: 2 });
  assert.deepEqual(app.dimensions(), high.dimensions(), 'Selecting a manual tier must clear any reduced scale left by Auto.');
  assert.equal(app.uniforms.renderQuality, 2);
  high.dispose();
  app.dispose();
}

for (const maxViewport of [[1024, 512], [640, 4096]]) {
  const app = harness({ search: '?quality=ultra', viewport: { width: 3840, height: 2160 }, dpr: 2, maxViewport });
  const [width, height] = app.dimensions();
  assert.ok(width <= maxViewport[0] && height <= maxViewport[1], 'Ultra must respect both reported hardware viewport limits.');
  assert.ok(Math.abs(width / height - 3840 / 2160) < .005, 'Applying a hardware limit must preserve the view aspect ratio within pixel rounding.');
  assert.equal(app.uniforms.renderQuality, 3, 'A hardware resolution cap must preserve the selected shader detail tier.');
  app.dispose();
}

{
  const app = harness({ search: '?quality=ultra', viewport: { width: 3840, height: 2160 }, dpr: 2,
    maxViewport: [8192, 8192], maxRenderbuffer: 1024 });
  const [width, height] = app.dimensions();
  assert.ok(width <= 1024 && height <= 1024, 'The renderbuffer limit must constrain dimensions even when viewport limits allow larger buffers.');
  assert.equal(width, 1024);
  assert.equal(app.uniforms.renderQuality, 3);
  app.dispose();
}

{
  const app = harness({ reduced: true, search: '?quality=high', viewport: { width: 1200, height: 800 }, dpr: 2,
    drawingBuffer: [960, 640] });
  assert.deepEqual(app.dimensions(), [2400, 1600], 'The renderer should still request the selected quality dimensions.');
  assert.deepEqual(app.uniforms.resolution, [960, 640], 'Shader coordinates must use the drawing buffer actually allocated by the driver.');
  assert.deepEqual(app.gpuViewports.at(-1), [0, 0, 960, 640]);
  assert.equal(app.get('stage').dataset.oceanResolution, '960x640');
  app.dispose();
}

for (const failAtStartup of [true, false]) {
  const app = harness({ search: '?quality=high', drawingBuffer: failAtStartup ? [0, 0] : null });
  if (!failAtStartup) {
    app.setDrawingBuffer([0, 0]);
    app.input('quality', 'ultra', 'change');
  }
  const drawsBefore = app.drawCount;
  app.step(2);
  assert.equal(app.drawCount, drawsBefore, 'A zero-size drawing buffer must not issue render calls.');
  assert.equal(app.queue.size, 0, 'A zero-size drawing buffer must stop the animation loop.');
  assert.equal(app.get('toggle').disabled, true);
  assert.match(app.get('status').textContent, /lower quality/i);
  app.setDrawingBuffer(null);
  app.input('quality', 'low', 'change');
  assert.equal(app.get('toggle').disabled, false, 'Choosing a supported lower quality must recover the renderer.');
  assert.equal(app.get('stage').classList.contains('has-buffer-error'), false);
  assert.ok(app.drawCount > drawsBefore, 'Recovered buffers must render an updated frame.');
  assert.ok(app.queue.size > 0, `Recovered running scenes must restart animation, including initial allocation failure (${failAtStartup}).`);
  app.dispose();
}

{
  const app = harness({ search: '?quality=auto', viewport: { width: 1920, height: 1080 }, dpr: 2 });
  const initialPixels = pixelCount(app.dimensions());
  app.step(20, 50);
  assert.ok(pixelCount(app.dimensions()) < initialPixels * .9, 'Auto must react to sustained 20 FPS rather than waiting for a severe slowdown.');
  app.dispose();
}

{
  const app = harness({ reduced: true, search: '?quality=medium', viewport: { width: 800, height: 600 }, dpr: 1 });
  const dimensions = app.dimensions();
  const initialDraws = app.drawCount;
  assert.equal(app.uniforms.renderQuality, 1);
  app.input('quality', 'high', 'change');
  assert.deepEqual(app.dimensions(), dimensions, 'Medium and High have identical canvas dimensions at this viewport and DPR.');
  assert.equal(app.uniforms.renderQuality, 2, 'A paused quality selection must update shader detail even when canvas dimensions are unchanged.');
  assert.ok(app.drawCount > initialDraws, 'A paused quality selection must draw the updated still immediately.');
  assert.equal(app.queue.size, 0, 'Updating paused quality must not resume the animation.');
  assert.equal(app.get('stage').dataset.oceanPaused, 'true');
  app.dispose();
}

{
  const app = harness({ stored: { swell: 'long', mood: 'dusk', wind: 3.7, waves: .85 },
    search: '?cx=14&cz=-6&alt=4&yaw=20&pitch=-8' });
  const originalPose = cameraPose(app);
  assert.equal(app.get('swell').value, 'long', 'Swell style must restore independently from saved lighting and wind.');
  assert.equal(app.spectrumUpdates.at(-1)[3], 'long', 'The restored style must reach the wave spectrum.');
  for (const style of ['chop', 'balanced', 'long']) {
    app.input('swell', style, 'change');
    assert.equal(app.get('stage').dataset.oceanSwell, style);
    assert.equal(app.spectrumUpdates.at(-1)[3], style, 'Each selection must update the spectrum immediately.');
    assert.deepEqual(cameraPose(app), originalPose, 'Changing swell style must preserve the exploration viewpoint.');
    assert.equal(app.get('wind').value, '3.7');
    assert.equal(app.get('height').value, '0.85');
    assert.equal(app.selectedPreset(), 'dusk');
    app.flush();
    assert.equal(app.preferences().swell, style);
    assert.equal(new URL(app.window.location.href).searchParams.get('swell'), style);
  }
  const shared = harness({ stored: { swell: 'balanced', mood: 'dawn', wind: 8 }, search: new URL(app.window.location.href).search });
  assert.equal(shared.get('swell').value, 'long', 'Explicit shared swell must override the local preference.');
  assert.deepEqual(cameraPose(shared), originalPose, 'A complete scene link must reproduce the canonical viewpoint.');
  assert.equal(shared.get('wind').value, '3.7');
  assert.equal(shared.selectedPreset(), 'dusk');
  app.input('swell', 'invalid', 'change');
  assert.equal(app.get('swell').value, 'balanced', 'An invalid selection must recover to natural swell.');
  shared.dispose();
  app.dispose();
}

{
  const app = harness({ search: '?alt=4&yaw=20&pitch=-8' });
  const canonical = cameraPose(app);
  assert.equal(app.get('float').checked, false);
  assert.equal(app.get('stage').dataset.oceanFloating, 'false', 'A new scene must keep its viewpoint stationary by default.');
  app.step(2);
  assert.equal(app.uniforms.cameraPosition[1], app.camera.height);
  assert.equal(app.uniforms.cameraAngle[1], app.camera.pitch);
  app.check('float', true);
  app.flush();
  assert.equal(app.get('stage').dataset.oceanFloating, 'true');
  assert.equal(app.preferences().floating, true);
  assert.equal(new URL(app.window.location.href).searchParams.get('float'), '1');
  let maximumRise = 0;
  let maximumPitch = 0;
  for (let frame = 0; frame < 600; frame++) {
    app.frame(1000 / 30);
    maximumRise = Math.max(maximumRise, Math.abs(app.uniforms.cameraPosition[1] - app.camera.height));
    maximumPitch = Math.max(maximumPitch, Math.abs(app.uniforms.cameraAngle[1] - app.camera.pitch));
  }
  assert.ok(maximumRise > .015 && maximumRise <= .065, 'The checked control must produce gentle rise and fall in actual render uniforms.');
  assert.ok(maximumPitch > .0003 && maximumPitch <= .001625, 'The checked control must produce a subtle rendered pitch.');
  assert.deepEqual(cameraPose(app), canonical, 'Rendered floating must never alter the canonical camera.');
  app.input('swell', 'long', 'change');
  app.flush();
  const sharedUrl = new URL(app.window.location.href);
  assert.equal(sharedUrl.searchParams.get('alt'), '4.00', 'Sharing during floating must preserve the user-selected height.');
  assert.equal(sharedUrl.searchParams.get('yaw'), '20');
  assert.equal(sharedUrl.searchParams.get('pitch'), '-8');
  const shared = harness({ search: sharedUrl.search });
  assert.equal(shared.get('float').checked, true, 'A shared scene may explicitly opt into floating.');
  assert.deepEqual(cameraPose(shared), canonical);
  const stored = harness({ stored: { floating: true } });
  assert.equal(stored.get('float').checked, true, 'A saved opt in must restore on a motion-capable device.');
  app.click('reset');
  app.flush();
  assert.equal(app.get('float').checked, false, 'Reset scene must disable floating.');
  assert.equal(app.get('swell').value, 'balanced');
  assert.equal(app.preferences().floating, false);
  assert.equal(new URL(app.window.location.href).searchParams.get('float'), '0');
  stored.dispose();
  shared.dispose();
  app.dispose();
}

{
  const app = harness({ stored: { floating: true }, search: '?float=1', reduced: true });
  assert.equal(app.get('float').checked, false, 'Reduced motion must override both saved and shared floating settings.');
  assert.equal(app.get('float').disabled, true);
  assert.match(app.get('float').title, /reduced motion/i);
  assert.equal(app.get('stage').dataset.oceanFloating, 'false');
  assert.equal(app.queue.size, 0);
  assert.equal(app.uniforms.cameraPosition[1], app.camera.height);
  app.click('toggle');
  app.step(5);
  assert.equal(app.uniforms.cameraPosition[1], app.camera.height, 'Explicitly playing waves must still honor reduced camera motion.');
  app.dispose();
}

{
  const app = harness({ stored: { floating: true } });
  app.step(3);
  assert.ok(Math.abs(app.uniforms.cameraPosition[1] - app.camera.height) > .01);
  app.click('toggle');
  const pausedTime = app.uniforms.time;
  const pausedPosition = [...app.uniforms.cameraPosition];
  app.step(10);
  assert.equal(app.uniforms.time, pausedTime);
  assert.deepEqual(app.uniforms.cameraPosition, pausedPosition, 'Pause must also freeze the rendered floating pose.');
  app.reduceMotion(true);
  assert.equal(app.get('float').disabled, true);
  assert.equal(app.get('float').checked, false);
  assert.equal(app.get('stage').dataset.oceanFloating, 'false');
  assert.equal(app.uniforms.cameraPosition[1], app.camera.height, 'Live reduced motion must redraw the canonical view even while paused.');
  assert.equal(app.uniforms.cameraAngle[1], app.camera.pitch);
  assert.equal(app.queue.size, 0);
  app.flush();
  assert.equal(app.preferences().floating, false);
  app.reduceMotion(false);
  assert.equal(app.get('float').disabled, false);
  assert.equal(app.get('float').checked, false, 'Ending reduced motion must leave camera movement opted out.');
  app.dispose();
  assert.equal([...app.motionPreference.listeners.values()].every(listeners => listeners.size === 0), true,
    'Scene cleanup must remove both floating and UI media-query listeners.');
}

for (const interruption of ['hidden', 'paused', 'offscreen']) {
  const app = harness({ search: '?quality=medium' });
  app.frame(100);
  const start = app.uniforms.time;
  app.step(10, 100);
  assert.ok(Math.abs(app.uniforms.time - start - 10) < .000001, 'Sustained 10 FPS must advance ten simulation seconds in ten real seconds.');
  assert.ok(Math.abs(app.spectrumUpdates.at(-1)[0] - app.uniforms.time) < .000001, 'The spectrum and shading must receive the same elapsed sea time.');
  if (interruption === 'hidden') { app.document.hidden = true; app.document.dispatchEvent({ type: 'visibilitychange' }); }
  if (interruption === 'paused') app.click('toggle');
  if (interruption === 'offscreen') app.visible(false);
  const suspendedAt = app.uniforms.time;
  const draws = app.drawCount;
  app.frame(60000);
  assert.equal(app.uniforms.time, suspendedAt, `${interruption} must not advance sea time.`);
  assert.equal(app.drawCount, draws, `${interruption} must release the renderer animation loop.`);
  if (interruption === 'hidden') { app.document.hidden = false; app.document.dispatchEvent({ type: 'visibilitychange' }); }
  if (interruption === 'paused') app.click('toggle');
  if (interruption === 'offscreen') app.visible(true);
  app.frame(100);
  assert.equal(app.uniforms.time, suspendedAt, `Resuming from ${interruption} must not catch up the suspended minute.`);
  app.frame(100);
  assert.ok(Math.abs(app.uniforms.time - suspendedAt - .1) < .000001, 'Normal sea time must resume after establishing the new frame clock.');
  app.dispose();
}

{
  const app = harness({ search: '?quality=auto', viewport: { width: 1920, height: 1080 }, dpr: 2 });
  const initialDimensions = app.dimensions();
  const originalPose = cameraPose(app);
  assert.ok(pixelCount(initialDimensions) <= 1500000 * 1.002, 'Auto must begin within the Medium pixel budget.');
  app.step(3, 100);
  assert.equal(app.uniforms.renderQuality, 1, 'A brief slowdown must leave Auto at Medium.');
  assert.deepEqual(app.dimensions(), initialDimensions);
  app.step(2, 100);
  assert.equal(app.uniforms.renderQuality, 0, 'Sustained slow frames must lower Auto to Low at the first adjustment gate.');
  assert.ok(pixelCount(app.dimensions()) <= 720000 * 1.002, 'The Low tier must also use its smaller pixel budget.');
  assert.equal(app.get('stage').dataset.oceanSpectrum, '64');
  assert.equal(app.get('stage').dataset.oceanFoamResolution, '128');
  const lowDimensions = app.dimensions();
  app.step(15, 100);
  const floorDimensions = app.dimensions();
  assert.ok(pixelCount(floorDimensions) < pixelCount(lowDimensions) * .51,
    'Auto must reduce Low resolution further if the slowdown continues.');
  app.step(6, 100);
  assert.deepEqual(app.dimensions(), floorDimensions, 'Auto must keep its bounded Low resolution floor.');
  assert.equal(app.get('stage').dataset.oceanDetail, '0');
  app.step(18);
  assert.equal(app.uniforms.renderQuality, 0, 'Smooth frames must recover Low resolution before raising the tier.');
  assert.ok(pixelCount(app.dimensions()) > pixelCount(floorDimensions));
  app.step(8);
  const recoveredLowPixels = pixelCount(app.dimensions());
  assert.equal(app.uniforms.renderQuality, 0, 'Auto must finish recovering the Low pixel budget before raising detail.');
  assert.ok(recoveredLowPixels <= 720000 * 1.002);
  app.step(8);
  assert.equal(app.uniforms.renderQuality, 1, 'Sustained smooth rendering must restore Medium detail.');
  assert.ok(pixelCount(app.dimensions()) <= recoveredLowPixels * 1.05,
    'Restoring Medium detail must not double the GPU pixel workload in one step.');
  app.step(30);
  assert.deepEqual(app.dimensions(), initialDimensions, 'Continued smooth rendering must recover the original Auto pixel budget.');
  assert.deepEqual(cameraPose(app), originalPose);
  assert.equal(app.get('quality').value, 'auto', 'Internal adaptation must not rewrite the selected quality preference.');
  app.dispose();
}

{
  const app = harness();
  assert.deepEqual(app.conditions.at(-1), { wind: 2.4, waveHeight: .65, shore: 0, wash: 0, pan: 0, rain: 0, submerged: false },
    'Initial sound conditions must describe the visible open ocean.');
  app.input('wind', 7.1);
  assert.equal(app.conditions.at(-1).wind, 7.1);
  app.input('height', 1.25);
  assert.equal(app.conditions.at(-1).waveHeight, 1.25);
  app.input('scene', 'cove', 'change');
  const cove = app.conditions.at(-1);
  assert.equal(cove.wind, 7.1);
  assert.equal(cove.waveHeight, 1.25);
  assert.ok(cove.shore > 0 && cove.shore < 1, 'Moving into the cove must expose its shoreline proximity to audio.');
  assert.equal(Number(app.get('stage').dataset.oceanShore), cove.shore);
  const eventCount = app.conditions.length;
  app.click('camera-toggle');
  app.get('stage').dispatchEvent({ type: 'keydown', code: 'KeyA', key: 'a' });
  app.step(3);
  app.window.dispatchEvent({ type: 'keyup', code: 'KeyA' });
  app.step(3);
  const approaching = app.conditions.at(-1);
  assert.ok(app.conditions.length > eventCount, 'Exploration must update sound conditions as the camera approaches shore.');
  assert.ok(approaching.shore > cove.shore + .04);
  assert.ok(approaching.shore <= 1 && approaching.shore >= 0);
  assert.ok(Math.abs(Number(app.get('stage').dataset.oceanShore) - approaching.shore) < .02,
    'Throttled condition events must stay close to the current shoreline proximity.');
  const stationaryEvents = app.conditions.length;
  app.step(10);
  assert.equal(app.conditions.length, stationaryEvents, 'A stationary scene must not emit redundant condition events each frame.');
  app.input('scene', 'ocean', 'change');
  assert.equal(app.conditions.at(-1).shore, 0);
  assert.equal(app.conditions.at(-1).wind, 7.1);
  app.dispose();
}

{
  const app = harness({ parallelCompile: true, search: '?quality=ultra' });
  assert.equal(app.drawCount, 0, 'Background compilation must not try to render before linking completes.');
  assert.equal(app.get('canvas').style.opacity, '0', 'The CSS horizon must remain visible while preparing the GPU scene.');
  assert.equal(app.get('stage').getAttribute('aria-busy'), 'true');
  assert.equal(app.get('stage').dataset.oceanRenderer, 'loading');
  assert.match(app.get('status').textContent, /preparing/i);
  assert.equal(app.get('toggle').disabled, false, 'Playback preference must remain editable during compilation.');
  assert.equal(app.statusQueries.length, 0, 'Startup must yield before querying even non-blocking completion.');
  assert.equal(app.spectrumAllocations.length, 0, 'Dependent GPU resources must wait for the main program to link.');
  const allocations = app.gpuResources.size;
  app.step(30, 100);
  assert.equal(app.drawCount, 0);
  assert.ok(app.statusQueries.every(query => query.type === 'completion'), 'Pending jobs may only query the non-blocking completion status.');
  assert.equal(app.prematureResourceQueries, 0, 'Uniform and attribute queries must not block unfinished compilation.');
  app.input('quality', 'high', 'change');
  app.input('wind', 5.7);
  app.preset('dusk');
  app.click('toggle');
  assert.equal(app.gpuResources.size, allocations, 'Changing controls and resizing must reuse the pending compilation.');
  assert.equal(app.get('stage').dataset.oceanPaused, 'true');
  app.finishCompilation();
  app.frame();
  assert.ok(app.drawCount > 0, 'Completion must draw a first frame even when the user paused during setup.');
  assert.equal(app.uniforms.renderQuality, 2, 'The first frame must use the latest quality selection.');
  assert.equal(app.uniforms.wind, 5.7);
  assert.equal(app.uniforms.mood[3], 1);
  assert.equal(app.uniforms.time, 0, 'Preparing the shader must not advance the sea by the loading delay.');
  assert.equal(app.get('stage').getAttribute('aria-busy'), 'false');
  assert.equal(app.get('stage').dataset.oceanRenderer, 'webgl');
  assert.equal(app.queue.size, 0, 'Completing a paused scene must release the compilation loop without starting animation.');
  assert.ok(app.statusQueries.filter(query => query.type === 'link').every(query => query.complete));
  assert.equal(app.prematureResourceQueries, 0);
  assert.equal([...app.deletedGpuResources].filter(resource => resource.kind === 'shader').length, 2,
    'Completed shader objects must be freed once the linked program owns their executable.');
  app.dispose();
  assert.equal(app.deletedGpuResources.size, app.gpuResources.size);
}

{
  const app = harness({ parallelCompile: true });
  app.finishCompilation();
  app.frame(100);
  assert.ok(app.drawCount > 0);
  assert.equal(app.queue.size, 1, 'A completed running scene must transfer from compilation to one animation loop.');
  app.frame(100);
  app.frame(100);
  assert.ok(Math.abs(app.uniforms.time - .1) < .000001, 'Animation should begin with a fresh clock after shader readiness.');
  app.dispose();
}

{
  const app = harness({ parallelCompile: true, reduced: true });
  app.finishCompilation();
  app.frame();
  assert.ok(app.drawCount > 0, 'Reduced motion still needs a complete initial still frame.');
  assert.equal(app.queue.size, 0);
  assert.equal(app.get('stage').dataset.oceanPaused, 'true');
  app.dispose();
}

{
  const app = harness({ parallelCompile: true });
  const stalePoll = [...app.queue.values()][0];
  app.dispose();
  assert.equal(app.queue.size, 0, 'Navigation cleanup must cancel an unfinished compilation poll.');
  assert.equal(app.deletedGpuResources.size, app.gpuResources.size, 'Navigation cleanup must free the pending program and both shaders.');
  assert.equal(app.get('stage').getAttribute('aria-busy'), 'false');
  app.finishCompilation();
  stalePoll(1000);
  app.get('canvas').dispatchEvent({ type: 'webglcontextrestored' });
  assert.equal(app.queue.size, 0, 'Stale completion and restore events must not revive a disposed scene.');
  assert.equal(app.drawCount, 0);
  assert.equal(app.spectrumAllocations.length, 0);
}

{
  const app = harness({ parallelCompile: true, search: '?quality=ultra' });
  const firstJob = [...app.gpuResources];
  const stalePoll = [...app.queue.values()][0];
  app.get('canvas').dispatchEvent({ type: 'webglcontextlost' });
  assert.equal(app.queue.size, 0, 'Context loss must cancel the pending completion poll.');
  assert.ok(firstJob.every(resource => app.deletedGpuResources.has(resource)));
  app.restartCompilation();
  app.get('canvas').dispatchEvent({ type: 'webglcontextrestored' });
  assert.equal(app.get('stage').dataset.oceanRenderer, 'loading');
  assert.equal(app.queue.size, 1, 'A restored context must start exactly one fresh compilation.');
  stalePoll(1000);
  assert.equal(app.queue.size, 1, 'An old context completion must not replace or duplicate the new job.');
  app.finishCompilation();
  app.frame();
  assert.equal(app.get('stage').dataset.oceanRenderer, 'webgl');
  assert.equal(app.uniforms.renderQuality, 3);
  assert.ok(app.drawCount > 0);
  app.dispose();
  assert.equal(app.deletedGpuResources.size, app.gpuResources.size);
}

for (const parallelCompile of [false, true]) {
  const app = harness({ parallelCompile, shaderLinkSuccess: false });
  if (parallelCompile) { app.finishCompilation(); app.frame(); }
  assert.equal(app.drawCount, 0);
  assert.equal(app.queue.size, 0);
  assert.equal(app.get('toggle').disabled, true);
  assert.equal(app.get('canvas').style.opacity, '0', 'A failed link must preserve the CSS fallback view.');
  assert.equal(app.get('stage').classList.contains('has-render-error'), true);
  assert.match(app.get('status').textContent, /unavailable/i);
  assert.equal(app.deletedGpuResources.size, app.gpuResources.size, 'Failed linking must release every partially created resource.');
  app.dispose();
}

{
  const app = harness({ parallelCompile: true, search: '?quality=high' });
  app.setDrawingBuffer([0, 0]);
  app.input('quality', 'ultra', 'change');
  app.finishCompilation();
  app.frame();
  assert.equal(app.drawCount, 0, 'Compilation completion must not draw into a zero-size buffer.');
  assert.equal(app.get('toggle').disabled, true);
  assert.equal(app.queue.size, 0);
  app.setDrawingBuffer(null);
  app.input('quality', 'low', 'change');
  assert.ok(app.drawCount > 0, 'A lower quality must recover an allocation failure that occurred during compilation.');
  assert.equal(app.get('toggle').disabled, false);
  assert.equal([...app.gpuResources].filter(resource => resource.kind === 'program').length, 1,
    'Buffer recovery must reuse the already linked program.');
  app.dispose();
}

{
  const app = harness({ parallelCompile: true, failShaderAllocation: true });
  assert.equal(app.drawCount, 0);
  assert.equal(app.queue.size, 0);
  assert.equal(app.statusQueries.length, 0, 'An allocation failure must not query a missing program.');
  assert.equal(app.get('toggle').disabled, true);
  app.dispose();
}

{
  const app = harness({ parallelCompile: true, failFirstDraw: true });
  app.finishCompilation();
  app.frame();
  assert.equal(app.get('stage').dataset.oceanRenderer, 'unavailable', 'A failure during the first ready frame must restore the fallback state.');
  assert.equal(app.get('canvas').style.opacity, '0');
  assert.equal(app.get('toggle').disabled, true);
  assert.equal(app.queue.size, 0, 'A failed first frame must not leave a render loop running.');
  assert.equal(app.deletedGpuResources.size, app.gpuResources.size,
    'The ready-state transition must retain cleanup ownership until its first frame succeeds.');
  app.dispose();
}

for (const floatLinear of [false, true]) {
  const app = harness({ floatLinear });
  const fragment = app.shaderSources.find(source => source.includes('precision highp float;'));
  assert.equal(/^#define OCEAN_FLOAT_LINEAR$/m.test(fragment), floatLinear,
    'Only a float-linear-capable context may compile out manual field reconstruction.');
  assert.ok(app.drawCount > 0, 'Browsers without parallel compilation must retain the synchronous rendering fallback.');
  app.dispose();
}

console.log('Ocean preferences, swell, floating, real-time clocks, quality adaptation, shader compilation, and scene lifecycle checks passed.');
