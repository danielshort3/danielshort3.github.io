'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const root = path.resolve(__dirname, '../..');
const read = (relativePath) => fs.readFileSync(path.join(root, relativePath), 'utf8');
const context = vm.createContext({ console, setTimeout, clearTimeout, navigator: { userAgent: 'node' }, performance }, {
  codeGeneration: { strings: false, wasm: false }
});

vm.runInContext(read('js/vendor/pixi.min.js'), context);
assert.strictEqual(context.PIXI.VERSION, '8.18.1', 'the CSP interpreter must match the vendored Pixi version');
assert.throws(() => context.PIXI.AbstractRenderer.prototype._unsafeEvalCheck(), /does not allow unsafe-eval/,
  'the fixture must reproduce the original strict-CSP startup failure');
vm.runInContext(read('js/vendor/pixi-unsafe-eval.min.js'), context);
assert.doesNotThrow(() => context.PIXI.AbstractRenderer.prototype._unsafeEvalCheck());

const group = new context.PIXI.UniformGroup({ uAlpha: { value: 0.25, type: 'f32' } });
const uniforms = { uAlpha: { location: 'alpha-location', value: 0 } };
const uploads = [];
const synchronize = context.PIXI.GlUniformGroupSystem.prototype._generateUniformsSync(group, uniforms);
synchronize(uniforms, { uAlpha: 0.25 }, { gl: { uniform1f: (...args) => uploads.push(args) } });
assert.deepStrictEqual(uploads, [['alpha-location', 0.25]],
  'shader uniforms must upload through the interpreter with string code generation disabled');

const rendererModule = require(path.join(root, 'js/games/project-starfall/project-starfall-renderer-pixi.js'));
const probe = rendererModule.createRenderer({ PIXI: context.PIXI });
for (const [type, label] of [['CANVAS', 'Canvas 2D'], ['WEBGL', 'WebGL'], ['WEBGPU', 'WebGPU']]) {
  probe.app = { renderer: { type: context.PIXI.RendererType[type] } };
  assert.strictEqual(probe.getInfo().backend, 'PixiJS ' + label);
}
const renderer = rendererModule.createRenderer({ PIXI: {} });
renderer.app = {
  get canvas() { throw new Error('uninitialized Application.canvas getter'); },
  destroy() { throw new Error('uninitialized application must not be destroyed through Pixi'); }
};
assert.doesNotThrow(() => renderer.setActive(false), 'fallback must preserve the original init error');
assert.doesNotThrow(() => renderer.syncCanvasStyle());
assert.doesNotThrow(() => renderer.destroy());
assert.strictEqual(renderer.active, false);

const injector = require(path.join(root, 'build/inject-script-bundles.js'));
const route = 'pages/games/project-starfall.html';
const first = injector.processHtml(read(route), route).html;
const second = injector.processHtml(first, route).html;
const scripts = [...second.matchAll(/<script\b[^>]*src="([^"]+)"/g)].map((match) => match[1]);
assert.strictEqual(scripts.filter(src => /^dist\/project-starfall/.test(src)).length, 1);
assert.match(second, /data-starfall-pixi-src="js\/vendor\/pixi\.min\.js\?v=20260619"/);
assert.ok(!scripts.some(src => src.includes('/pixi')), 'the optional runtime must not block initial navigation');
const manifest = JSON.parse(second.match(/<script[^>]+data-site-route-manifest[^>]*>([^<]+)<\/script>/)[1]);
assert(!JSON.stringify(manifest).includes('/pixi'), 'the router must not require vendor bytes before mounting the game');
assert.ok(!second.includes('pixi-unsafe-eval.min.js'), 'only a ready Pixi runtime may request the interpreter');
assert.strictEqual(first, second, 'repeat builds must preserve the dependency order');

async function testOptionalPixi() {
  const config = context.PIXI.loadTextures.config;
  assert.strictEqual(context.PIXI.Assets.loader.parsers.find(parser => parser.name === 'loadTextures').config, config);
  const first = rendererModule.createRenderer({ PIXI: context.PIXI });
  const second = rendererModule.createRenderer({ PIXI: context.PIXI });
  assert.strictEqual(config.preferWorkers, true);
  const original = { ...config };
  await first.primeTextures([]);
  await first.primeTextures([]);
  assert.strictEqual(config.preferWorkers, false, "the site's connect-src blocks Pixi's data URL probe");
  assert.strictEqual(config.preferCreateImageBitmap, original.preferCreateImageBitmap);
  await second.primeTextures([]);
  first.destroy();
  first.destroy();
  assert.strictEqual(config.preferWorkers, false, 'overlapping games still own the loader');
  second.destroy();
  assert.deepStrictEqual({ ...config }, original, 'leaving must restore the shared parser');
  const disabled = { preferWorkers: false };
  const local = rendererModule.createRenderer({ PIXI: { loadTextures: { config: disabled } } });
  await local.primeTextures([]);
  local.destroy();
  assert.strictEqual(disabled.preferWorkers, false, 'respect a host that already opted out');

  let finishApp;
  let disposals = 0;
  const busy = rendererModule.createRenderer({
    anchorCanvas: { parentElement: {} },
    PIXI: {
      Application: class {
        init() { return new Promise(resolve => { finishApp = resolve; }); }
        destroy() { disposals++; }
      },
      AbstractRenderer: class {},
      generateUniformsSyncPolyfill() {}
    }
  });
  const pending = busy.init();
  await Promise.resolve();
  assert.strictEqual(typeof finishApp, 'function');
  busy.destroy();
  finishApp();
  assert.strictEqual(await pending, false, 'navigation during init cannot install a stale canvas');
  assert.strictEqual(disposals, 1);
  assert.strictEqual(busy.app, null);

  const requests = [];
  const fixture = vm.createContext({
    console, setTimeout, clearTimeout, performance, navigator: { userAgent: 'node' },
    document: {
      createElement: (type) => ({ type }),
      head: { appendChild(script) { requests.push(script); } }
    }
  }, { codeGeneration: { strings: false, wasm: false } });
  vm.runInContext(read('js/games/project-starfall/project-starfall-renderer-pixi.js'), fixture);
  const make = () => fixture.ProjectStarfallPixiRenderer.createRenderer({ anchorCanvas: { parentElement: {} } });
  assert.strictEqual(await make().init(), false);
  assert.strictEqual(requests.length, 0, 'a missing runtime must not request the dependent interpreter');
  const anchor = { parentElement: {}, closest: () => ({ dataset: { starfallPixiSrc: 'js/vendor/pixi.min.js?v=20260619' } }) };
  const runtime = () => fixture.ProjectStarfallPixiRenderer.createRenderer({ anchorCanvas: anchor });
  const unloaded = [runtime().init(), runtime().init()];
  assert.strictEqual(requests.length, 1, 'route entry shares one runtime request');
  assert.strictEqual(requests[0].src, anchor.closest().dataset.starfallPixiSrc);
  requests[0].onerror();
  await Promise.all(unloaded.map(pending => assert.rejects(pending, /runtime/)));
  assert.strictEqual(requests.length, 1, 'a failed Pixi runtime cannot load its interpreter');
  const absent = runtime().init();
  requests[1].onload();
  await assert.rejects(absent, /runtime/, 'an empty script cannot enable Pixi');
  const stale = runtime();
  const load = stale.init();
  stale.destroy();
  vm.runInContext(read('js/vendor/pixi.min.js'), fixture);
  requests[2].onload();
  assert.strictEqual(await load, false);
  assert.strictEqual(requests.length, 3, 'late Pixi does not start a shader request after navigation');
  requests.length = 0;
  const init = make().init();
  const parallel = make().init();
  assert.strictEqual(requests.length, 1);
  assert.strictEqual(requests[0].src, 'js/vendor/pixi-unsafe-eval.min.js?v=8.18.1');
  requests[0].onerror();
  await Promise.all([init, parallel].map((pending) => assert.rejects(pending, /interpreter/)));

  const malformed = make().init();
  assert.strictEqual(requests.length, 2);
  requests[1].onload();
  await assert.rejects(malformed, /interpreter/, 'a load event by itself cannot prove readiness');

  const retry = make();
  const reloading = retry.init();
  assert.strictEqual(requests.length, 3);
  retry.destroy();
  vm.runInContext(read('js/vendor/pixi-unsafe-eval.min.js'), fixture);
  requests[2].onload();
  assert.strictEqual(await reloading, false, 'a late dependency must not revive a destroyed renderer');
  assert.strictEqual(retry.app, null);
  const cached = make();
  const cachedInit = cached.init();
  cached.destroy();
  assert.strictEqual(await cachedInit, false);
  assert.strictEqual(requests.length, 3);
}

testOptionalPixi().then(() => {
  console.log('Project Starfall Pixi strict-CSP and failed-init recovery tests passed.');
}).catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
