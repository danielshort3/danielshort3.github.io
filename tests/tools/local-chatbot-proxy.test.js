'use strict';

const assert = require('node:assert/strict');
const { once } = require('node:events');
const os = require('node:os');
const { createLocalServer } = require('../../build/dev');

(async () => {
  const server = createLocalServer({ envDir: os.tmpdir() }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const base = 'http://127.0.0.1:' + server.address().port;
    for (const [route, method] of [
      ['/api/chatbot-stream', 'POST'], ['/api/chatbot-demo/bedrock/status', 'GET'],
      ['/api/chatbot-demo/qwen/warmup', 'POST'], ['/api/chatbot-demo/qwen/submit', 'POST']
    ]) {
      const response = await fetch(base + route, { method });
      assert.equal(response.status, 410, route);
      assert.equal((await response.json()).demo, '/ask-daniel-demo');
    }
    const config = await fetch(base + '/api/chatbot');
    assert.equal(config.status, 200);
    assert.equal(typeof (await config.json()).enabled, 'boolean');
  } finally {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
  console.log('Archived local travel routes return 410 and the website assistant configuration remains accessible.');
})().catch(error => { console.error(error); process.exitCode = 1; });
