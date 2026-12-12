'use strict';

const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');

// This allowlist belongs to the consumer. An incoming manifest cannot choose
// the files we read, overwrite a build script, or add executable install steps.
const targets = require('./shared-files.json');
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const json = value => JSON.stringify(value, null, 2) + '\n';
const read = file => {
  assert(fs.lstatSync(file).isFile(), 'Expected a regular file: ' + file);
  return fs.readFileSync(file);
};

function describe(version, load) {
  assert.match(version, /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/);
  assert.equal(
    new Set(Object.values(targets)).size,
    Object.keys(targets).length,
    'Duplicate shared destination'
  );
  const files = Object.entries(targets).map(([name, target]) => {
    assert.match(name, /^(behavior|components|design|templates|tests)\/[a-z0-9-]+\.(css|js|cjs)$/);
    assert.match(target, /^(css|js|tests)\/(?:[a-z0-9-]+\/)*[a-z0-9_-]+\.(css|js|cjs)$/);
    return { path: name, target, sha256: digest(load(name)) };
  });
  return { schemaVersion: 1, compatibilityVersion: 1, version, files };
}

function validate(manifest, load) {
  assert.deepEqual(
    manifest,
    describe(manifest.version, load),
    'Incompatible foundation, unapproved mapping or checksum mismatch'
  );
}

function render(root, bytes) {
  const text = bytes.toString('utf8').replace(/\/\* @site-config:([a-z0-9-]+) \*\//g, (_, slot) => {
    const file = path.join(root, 'site-adapters', slot + '.js');
    return read(file)
      .toString('utf8')
      .replace(/\r?\n$/, '');
  });
  assert(!text.includes('/* @site-config:'), 'Invalid adapter placeholder');
  return Buffer.from(text);
}

function verifyTree(folder, privateSite, names = Object.keys(targets)) {
  assert(fs.lstatSync(folder).isDirectory(), 'Expected a regular shared directory');
  const expected = ['manifest.json', ...names];
  if (privateSite) expected.push('lock.json');
  const actual = [];
  for (const item of fs.readdirSync(folder, { recursive: true, withFileTypes: true })) {
    if (item.isDirectory()) continue;
    assert(item.isFile(), 'Non-file in shared sources');
    actual.push(path.relative(folder, path.join(item.parentPath, item.name)).split(path.sep).join('/'));
  }
  assert.deepEqual(actual.sort(), expected.sort(), 'Missing or unexpected shared source');
}

module.exports = { describe, digest, json, read, render, targets, validate, verifyTree };
