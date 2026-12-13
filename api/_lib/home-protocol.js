'use strict';

const crypto = require('node:crypto');

const projects = Object.freeze({
  nonogram: ['health', 'warmup', 'solve'],
  minesweeper: ['health', 'warmup', 'solve'],
  'digit-generator': ['health', 'warmup', 'generate'],
  handwriting: ['health', 'warmup', 'score'],
  shape: ['health', 'warmup', 'predict'],
  'smart-sentence': ['health', 'rank'],
  'ask-daniel': ['embed', 'chat'],
  system: ['status']
});
const maxRequest = 1024 * 1024;
const maxResponse = 3 * 1024 * 1024;
const lifetime = 30000;

function supported(project, operation) {
  return typeof project === 'string' && Object.hasOwn(projects, project) && projects[project].includes(operation);
}

function sign(secret, body) {
  if (typeof secret !== 'string' || Buffer.byteLength(secret) < 32) throw new Error('Invalid processing key');
  return crypto.createHmac('sha256', secret).update('home-processing/v1\n').update(body).digest('hex');
}

function verifier(secret) {
  sign(secret, '');
  const seen = new Map();
  return (body, signature, now = Date.now()) => {
    if (body.length > maxRequest || typeof signature !== 'string' || !/^[a-f0-9]{64}$/.test(signature) ||
        !crypto.timingSafeEqual(Buffer.from(sign(secret, body)), Buffer.from(signature))) return null;
    let data;
    try { data = JSON.parse(body); } catch { return null; }
    if (data?.v !== 1 || !Number.isSafeInteger(data.iat) || Math.abs(now - data.iat) > lifetime ||
        typeof data.nonce !== 'string' || !/^[a-f0-9]{32}$/.test(data.nonce) ||
        (data.traceId !== undefined && (typeof data.traceId !== 'string' || !/^[a-f0-9]{32}$/.test(data.traceId))) ||
        !supported(data.project, data.operation) || !data.payload || typeof data.payload !== 'object' ||
        Array.isArray(data.payload)) return null;
    for (const [key, expires] of seen) {
      if (expires >= now) break;
      seen.delete(key);
    }
    if (seen.has(data.nonce) || seen.size >= 8192) return null;
    seen.set(data.nonce, now + 2 * lifetime);
    return data;
  };
}

module.exports = { projects, maxRequest, maxResponse, supported, sign, verifier };
