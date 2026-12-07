'use strict';

const assert = require('node:assert/strict');
const retiredRoute = require('../../api/chatbot-stream');

for (const method of ['GET', 'POST']) {
  const headers = {};
  const response = {
    setHeader(key, value) { headers[key] = value; },
    end(body) { this.data = JSON.parse(body); }
  };
  retiredRoute({ method }, response);
  assert.equal(response.statusCode, 410);
  assert.equal(response.data.demo, '/ask-daniel-demo');
  assert.equal(headers['Cache-Control'], 'no-store');
}
console.log('Retired chatbot stream returns its replacement without invoking an upstream service.');
