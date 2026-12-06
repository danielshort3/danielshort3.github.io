'use strict';

const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const zlib = require('node:zlib');

const archive = path.join(__dirname, 'issued-navigation-assets');
const fingerprint = /^(?:site-[\w-]+|styles(?:-[\w-]+)?)\.([a-f0-9]{8})\.(?:css|js)$/;

function verify(name, bytes) {
  const hash = crypto.createHash('sha256').update(bytes).digest('hex');
  if (fingerprint.exec(name)?.[1] !== hash.slice(0, 8)) throw new Error('Invalid issued asset: ' + name);
}

// A fresh deployment must still serve immutable URLs advertised by an open tab.
function publish(directory) {
  for (const file of fs.readdirSync(archive)) {
    const name = path.basename(file, '.br');
    const bytes = zlib.brotliDecompressSync(fs.readFileSync(path.join(archive, file)));
    verify(name, bytes);
    fs.writeFileSync(path.join(directory, name), bytes);
  }
}

function record(previous, current) {
  fs.mkdirSync(archive, { recursive: true });
  for (const kind of ['scripts', 'styles']) {
    const manifest = kind + '-manifest.json';
    const read = directory => JSON.parse(fs.readFileSync(path.join(directory, manifest), 'utf8'));
    const next = read(current);
    for (const [key, name] of Object.entries(read(previous))) {
      if (name === next[key] || !fingerprint.test(name)) continue;
      const bytes = fs.readFileSync(path.join(previous, name));
      verify(name, bytes);
      const destination = path.join(archive, name + '.br');
      if (!fs.existsSync(destination)) fs.writeFileSync(destination, zlib.brotliCompressSync(bytes));
    }
  }
}

if (require.main === module) {
  if (!process.argv[2]) throw new Error('Pass the dist directory from the outgoing release.');
  record(process.argv[2], path.resolve(__dirname, '../dist'));
}
module.exports = { publish };
