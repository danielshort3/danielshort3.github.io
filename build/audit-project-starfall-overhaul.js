#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const Data = require('../js/games/project-starfall/project-starfall-data.js');
const Assets = require('../js/games/project-starfall/engine/assets.js');
const ROOT = path.resolve(__dirname, '..');
const DIR = path.join(ROOT, 'asset-sources/project-starfall/overhaul-v1');
const BASELINE = path.join(DIR, 'baseline.json');
const hash = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
function filesIn(directory) {
  if (!fs.existsSync(directory)) return [];
  return fs.readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const file = path.join(directory, entry.name);
    return entry.isDirectory() ? filesIn(file) : [file];
  });
}
function relative(file) { return path.relative(ROOT, file).replace(/\\/g, '/'); }
function activePaths() {
  return Array.from(new Set(Assets.collectAssetPaths(Data).concat([
    'img/project-starfall/ui/start-screen.avif',
    'img/project-starfall/ui/start-screen.webp'
  ]))).sort();
}
if (process.argv.includes('--snapshot')) {
  fs.mkdirSync(DIR, { recursive: true });
  if (fs.existsSync(BASELINE)) throw new Error('Baseline is immutable; refusing to replace it.');
  const record = {
    created: new Date().toISOString(),
    source: 'Live runtime registry; generated start-screen alternatives included.',
    assets: activePaths().map((file) => ({ path: file, sha256: hash(path.join(ROOT, file)) })),
    protectedSessionFiles: filesIn(path.join(ROOT, 'output/starfall-animation-samples'))
      .filter((file) => /\.(png|gif|webp)$/i.test(file))
      .map((file) => ({ path: relative(file), sha256: hash(file) }))
  };
  fs.writeFileSync(BASELINE, `${JSON.stringify(record, null, 2)}\n`);
  console.log(`Saved ${record.assets.length} active assets and ${record.protectedSessionFiles.length} protected session images.`);
} else {
  const baseline = JSON.parse(fs.readFileSync(BASELINE, 'utf8'));
  const currentPaths = new Set(activePaths());
  // Include uncommitted assets in the identity of this run. Reuse the same
  // bytes for baseline comparisons, retirement checks and public parity.
  const digests = new Map();
  for (const name of currentPaths) {
    const file = path.join(ROOT, name);
    digests.set(name, fs.existsSync(file) ? hash(file) : null);
  }
  const inventoryPath = path.join(DIR, 'enemies/inventory.json');
  const inventory = fs.existsSync(inventoryPath) ? JSON.parse(fs.readFileSync(inventoryPath, 'utf8')) : { items: [] };
  // Former aliases retain the shared compact sheet for comparison. Only its original owner retired it.
  const replacements = new Map(inventory.items.filter((item) => item.replacement && !item.previousFileId)
    .map((item) => [item.replacement.oldSheet, item.replacement]));
  const missing = [], unchanged = [], changed = [], retired = [], unaccounted = [];
  for (const item of baseline.assets) {
    const replacement = replacements.get(item.path);
    if (!currentPaths.has(item.path)) {
      if (replacement && digests.get(replacement.sheet) && digests.get(replacement.sheet) === replacement.sheetSha256) {
        retired.push({ path: item.path, replacement: replacement.sheet, sha256: replacement.sheetSha256 });
      } else {
        unaccounted.push(item.path);
      }
      continue;
    }
    const current = digests.get(item.path);
    if (!current) missing.push(item.path);
    else (current === item.sha256 ? unchanged : changed).push(item.path);
  }
  const protectedMissing = [], protectedChanged = [];
  for (const item of baseline.protectedSessionFiles) {
    const file = path.join(ROOT, item.path);
    if (!fs.existsSync(file)) protectedMissing.push(item.path);
    else if (hash(file) !== item.sha256) protectedChanged.push(item.path);
  }
  const originalPaths = new Set(baseline.assets.map((item) => item.path));
  const added = Array.from(currentPaths).filter((file) => !originalPaths.has(file));
  for (const file of added) if (!digests.get(file)) missing.push(file);
  const publicVerified = process.argv.includes('--public');
  const publicFailures = publicVerified ? Array.from(currentPaths).filter((file) => {
    const publicFile = path.join(ROOT, 'public', file);
    return !digests.get(file) || !fs.existsSync(publicFile) || digests.get(file) !== hash(publicFile);
  }) : [];
  const protectedFailures = protectedMissing.concat(protectedChanged);
  const summary = {
    checked: new Date().toISOString(), total: baseline.assets.length, activeTotal: currentPaths.size,
    baseline: relative(BASELINE), baselineSha256: hash(BASELINE),
    activeSha256: crypto.createHash('sha256').update(JSON.stringify([...digests])).digest('hex'),
    missing, unaccounted, protectedMissing, protectedChanged, publicVerified, publicFailures
  };
  // The tracked coverage.json is the reviewed comparison point. A failed
  // local run is evidence too, but must never replace that record.
  const output = path.join(ROOT, 'output/starfall-overhaul/coverage.json');
  fs.mkdirSync(path.dirname(output), { recursive: true });
  const report = { ...summary, changed, retired, added, unchanged, protectedFailures };
  fs.writeFileSync(output, `${JSON.stringify(report, null, 2)}\n`);
  console.log(JSON.stringify({
    ...summary, changed: changed.length, retired: retired.length, added: added.length,
    unchanged: unchanged.length, report: relative(output)
  }, null, 2));
  if (missing.length || unaccounted.length || protectedFailures.length || publicFailures.length || (process.argv.includes('--complete') && unchanged.length)) process.exitCode = 1;
}
