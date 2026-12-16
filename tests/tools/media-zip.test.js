'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { unzipSync } = require('../../js/vendor/fflate/fflate.min.js');

async function testMediaZip() {
  const window = {};
  const source = fs.readFileSync(path.join(__dirname, '../../js/tools/media-zip.js'), 'utf8');
  vm.runInNewContext(source, { window, Blob, TextEncoder });
  const { buildZipBlob, maxBytes } = window.MediaZip;
  const archive = await buildZipBlob([
    { name: 'Café.png', blob: new Blob(['123456789']) },
    { name: 'café.PNG', blob: new Blob(['second']) },
    { name: 'clip/video.webm', blob: new Blob(['third']) }
  ]);
  assert.equal(archive.type, 'application/zip');
  const bytes = Buffer.from(await archive.arrayBuffer());
  assert.equal(bytes.readUInt32LE(14), 0xcbf43926, 'Standard CRC-32 for 123456789');
  const files = unzipSync(bytes);
  assert.deepEqual(Object.keys(files), ['Café.png', 'café-2.PNG', 'clip_video.webm']);
  assert.deepEqual(Object.values(files).map((data) => Buffer.from(data).toString()), ['123456789', 'second', 'third']);

  await assert.rejects(buildZipBlob([]), /smaller batch/);
  await assert.rejects(buildZipBlob([
    { name: 'one', blob: { size: maxBytes } },
    { name: 'two', blob: { size: 1 } }
  ]), /download files individually/, 'Check the combined size before reading any file');
}

testMediaZip().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
