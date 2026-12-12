'use strict';

const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { describe, json, read, render, targets, validate, verifyTree } = require('./shared-core.cjs');

function sharedSite(write = false) {
  const root = path.resolve(__dirname, '..');
  const folder = path.join(root, 'shared');
  const manifestPath = path.join(folder, 'manifest.json');
  const manifest = JSON.parse(read(manifestPath));
  const load = name => read(path.join(folder, name));
  verifyTree(folder, false);
  const next = describe(manifest.version, load);
  if (!write) validate(manifest, load);
  for (const [name, target] of Object.entries(targets)) {
    const file = path.join(root, target);
    const bytes = render(root, load(name));
    if (write && (!fs.existsSync(file) || !bytes.equals(read(file)))) {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, bytes);
    }
    assert(bytes.equals(read(file)), 'Outdated generated mirror ' + target + '. Run npm run shared:sync.');
  }
  if (write) fs.writeFileSync(manifestPath, json(next));
  console.log('Verified shared website ' + next.version + ' (' + next.files.length + ' files)');
}

if (require.main === module) sharedSite(process.argv.includes('--write'));
module.exports = sharedSite;
