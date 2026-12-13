'use strict';

const crypto = require('node:crypto');
const protocol = require('./home-protocol');

const breakers = new Map();
const failures = new Set(['busy', 'disabled', 'paused', 'stopped', 'unavailable', 'timeout', 'offline', 'invalid-response']);
const defaultUrl = 'https://daniel-pc.tail9686c5.ts.net:8443/home-processing/v1';
const statusUrl = 'https://daniel-pc.tail9686c5.ts.net:8443/home-status/v1';

function mode(project, admin = false) {
  if (!Object.hasOwn(protocol.projects, project)) return 'aws-only';
  const env = process.env;
  const selected = (env.HOME_PROCESSING_PROJECTS || '').split(',').map(x => x.trim());
  if (project === 'system') {
    const localDiagnostic = !env.VERCEL && !env.VERCEL_ENV && env.HOME_PROCESSING_SECRET;
    return env.HOME_STATUS_SECRET || localDiagnostic ? 'home-first' : 'aws-only';
  }
  if (!selected.includes(project) || env.HOME_PROCESSING_MODE === 'aws-only') return 'aws-only';
  const key = 'HOME_PROCESSING_' + project.replace(/-/g, '_').toUpperCase();
  const value = env[key] || env.HOME_PROCESSING_MODE || 'home-first';
  if (value === 'admin' && admin) return 'home-first';
  return ['home-first', 'home-only'].includes(value) ? value : 'aws-only';
}

function endpoint() {
  const url = new URL(process.env.HOME_PROCESSING_URL || defaultUrl);
  const loopback = url.protocol === 'http:' && url.hostname === '127.0.0.1' && !process.env.VERCEL;
  if ((!loopback && url.href !== defaultUrl) || url.username || url.password || url.search || url.hash) {
    throw new Error('Invalid gateway address');
  }
  return url;
}

function inRollout(project, actor = '') {
  const key = 'HOME_PROCESSING_' + project.replace(/-/g, '_').toUpperCase() + '_PERCENT';
  const percent = Number(process.env[key] ?? process.env.HOME_PROCESSING_PERCENT ?? 100);
  if (!Number.isInteger(percent) || percent < 0 || percent > 100) return false;
  if (percent === 100) return true;
  // The existing per-visitor digest never leaves the website for a rollout.
  const bucket = crypto.createHash('sha256').update(project + '/' + actor).digest().readUInt32BE(0) % 100;
  return bucket < percent;
}

function unavailable(reason) {
  return Object.assign(new Error('Home processing is unavailable.'), { code: 'HOME_UNAVAILABLE', reason, statusCode: 503 });
}

// These IDs are unrelated to client request IDs, signed nonces and accounts.
// Only internal constant labels, numeric timings and HTTP codes enter this log.
function createTrace(project, { req, region, startedAt = Date.now() } = {}) {
  const id = crypto.randomBytes(16).toString('hex');
  const origin = Date.now();
  let pcMs;
  let lastProvider;
  let counted = false;
  function finishPc(start) {
    lastProvider = 'home';
    // Ask Daniel can visit the PC twice (retrieval, then generation).
    pcMs = (pcMs ?? 0) + Math.max(0, Date.now() - start);
  }
  // A request may call multiple providers or stream many tokens. Only the
  // endpoint knows when it has one complete, usable answer for the visitor.
  async function recordInference(provider, reason, { status = 'ok', usd } = {}) {
    if (counted || process.env.VERCEL_ENV !== 'production' || process.env.HOME_PROCESSING_DIAGNOSTIC === '1') return;
    counted = true;
    try {
      // The usage writer derives the country and client label from the request.
      // Neither the request nor any visitor-supplied identifier enters the trace.
      await require('./processing-usage').recordUsage({
        project, provider, reason, eventId: id, traceId: id, status, req,
        ms: Math.max(0, Date.now() - startedAt),
        ...(Number.isFinite(usd) ? { usd } : {}),
        ...(pcMs !== undefined ? { pcMs } : {}),
        ...(provider === 'aws' && region ? { region } : {})
      });
    } catch { /* A failed usage write must never change or repeat the inference. */ }
  }
  async function recordFailure(error, signal) {
    if (!lastProvider || (signal?.aborted && signal.reason?.name !== 'TimeoutError')) return;
    const reason = signal?.aborted || error?.code === 'DEMO_TIMEOUT' ? 'timeout'
      : error?.code === 'DEMO_INVALID_RESPONSE' ? 'invalid-response'
        : error?.code === 'HOME_UNAVAILABLE' && failures.has(error.reason) ? error.reason : 'failed';
    await recordInference(lastProvider, reason, { status: 'failed' });
  }
  function log(operation, event, provider, reason, since = origin, statusCode) {
    if ((!process.env.VERCEL && process.env.HOME_PROCESSING_LOGS !== '1') ||
        project === 'system' || !(protocol.supported(project, operation) ||
          (project === 'ask-daniel' && operation === 'followups'))) return;
    const now = Date.now();
    try {
      console.info(JSON.stringify({
        time: new Date(now).toISOString(), source: 'website', traceId: id, project,
        operation, event, provider, reason, ms: now - since, totalMs: now - origin,
        ...(Number.isInteger(statusCode) && statusCode >= 100 && statusCode <= 599 ? { statusCode } : {})
      }));
    } catch { /* A logging failure must never trigger an extra provider call. */ }
  }
  async function runAws(operation, reason, signal, task) {
    const start = Date.now();
    log(operation, 'provider-started', 'aws', reason, start);
    try {
      signal?.throwIfAborted();
      if (operation !== 'followups') lastProvider = 'aws';
      const value = await task();
      const status = value?.statusCode;
      if (operation === 'chat' && (typeof value?.answer !== 'string' || !value.answer.trim())) {
        log(operation, 'provider-failed', 'aws', 'invalid-response', start);
      } else if (status >= 500) log(operation, 'provider-failed', 'aws', 'upstream-error', start, status);
      else if (status >= 400) log(operation, 'provider-rejected', 'aws', 'rejected', start, status);
      else log(operation, 'provider-completed', 'aws', reason, start, status);
      return value;
    } catch (err) {
      if (signal?.aborted && signal.reason?.name !== 'TimeoutError') {
        log(operation, 'provider-cancelled', 'aws', 'client-cancelled', start);
      } else {
        const failure = signal?.aborted || err?.code === 'DEMO_TIMEOUT' ? 'timeout'
          : err?.code === 'CHATBOT_BEDROCK_CREDENTIALS_MISSING' ? 'configuration'
            : err?.code === 'DEMO_INVALID_RESPONSE' ? 'invalid-response' : 'upstream-error';
        log(operation, 'provider-failed', 'aws', failure, start, err?.statusCode ?? err?.$metadata?.httpStatusCode);
      }
      throw err;
    }
  }
  return { id, log, runAws, finishPc, recordInference, recordFailure };
}

// Each warm serverless instance has its own circuit. Allow one recovery request at a time.
function trip(project, reason) {
  const state = breakers.get(project) || { count: 0 };
  state.probing = false;
  if (++state.count >= 2) state.retryAt = Date.now() + 30000;
  state.reason = reason;
  breakers.set(project, state);
  return state.retryAt;
}

async function invoke({ project, operation, payload, signal, onToken, timeoutMs = 8000,
  firstTokenMs = 4000, admin = false, diagnostic = process.env.HOME_PROCESSING_DIAGNOSTIC === '1',
  onRoute, homeOnly = false, trace = createTrace(project) }) {
  if (!protocol.supported(project, operation)) throw new TypeError('Unknown processing operation');
  const policy = mode(project, admin);
  let strict = homeOnly || policy === 'home-only';
  let started = false;
  const start = Date.now();
  const log = (event, reason, status) => trace.log(operation, event, 'home', reason, start, status);
  const checkCancelled = () => {
    if (!signal?.aborted) return;
    if (signal.reason?.name === 'TimeoutError') log('provider-failed', 'timeout');
    else log('provider-cancelled', 'client-cancelled');
    signal.throwIfAborted();
  };
  const report = (provider, reason) => {
    const event = { project, operation, provider, reason, ms: Date.now() - start, ...(strict ? { homeOnly: true } : {}) };
    if (onRoute) onRoute(event);
  };
  const fallback = (reason) => {
    checkCancelled();
    if (strict || started) {
      log('fallback-blocked', started ? 'output-started' : 'home-only');
      report('failed', reason);
      throw unavailable(reason);
    }
    if (reason !== 'aws-only') log('fallback-eligible', reason);
    report('aws', reason);
    return null;
  };
  checkCancelled();
  if (policy === 'aws-only') return fallback('aws-only');
  const statusOnly = project === 'system' && !!process.env.HOME_STATUS_SECRET;
  const secret = statusOnly ? process.env.HOME_STATUS_SECRET : process.env.HOME_PROCESSING_SECRET;
  if (!(secret?.length >= 32)) return fallback('configuration');
  const state = breakers.get(project);
  if (state?.retryAt) {
    if (state.retryAt > start || state.probing) return fallback('circuit-open');
    state.probing = true;
    log('circuit-probe', 'recovery');
  }
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal?.addEventListener('abort', abort, { once: true });
  const deadline = setTimeout(() => controller.abort('timeout'), Math.min(125000, Math.max(1, timeoutMs)));
  const connect = setTimeout(() => controller.abort('connect-timeout'), statusOnly ? 2500 : 1000);
  const first = operation === 'chat'
    ? setTimeout(() => controller.abort('first-token-timeout'), Math.min(4000, Math.max(1, firstTokenMs))) : null;
  let reason = 'offline';
  let accepted = false;
  let responseStatus;
  log('provider-started', policy);
  try {
    const body = JSON.stringify({
      v: 1, iat: start, nonce: crypto.randomBytes(16).toString('hex'), traceId: trace.id, project, operation, payload,
      ...(diagnostic === true && !process.env.VERCEL ? { diagnostic: true } : {})
    });
    if (Buffer.byteLength(body) > protocol.maxRequest) {
      throw Object.assign(new Error('Payload too large.'), { statusCode: 413 });
    }
    const response = await fetch(statusOnly ? statusUrl : endpoint(), {
      method: 'POST', signal: controller.signal, redirect: 'error', cache: 'no-store', body,
      headers: { 'content-type': 'application/json', 'x-home-signature': protocol.sign(secret, body) }
    });
    if (!response.ok) {
      responseStatus = response.status;
      reason = 'unavailable';
      await response.body?.cancel();
      if ([400, 401, 403, 413, 422, 429].includes(response.status)) throw unavailable('rejected');
      throw new Error();
    }
    reason = 'invalid-response';
    let pending = '';
    let length = 0;
    const decoder = new TextDecoder('utf-8', { fatal: true });
    for await (const chunk of response.body) {
      signal?.throwIfAborted();
      length += chunk.length;
      if (length > protocol.maxResponse) break;
      pending += decoder.decode(chunk, { stream: true });
      let newline;
      while ((newline = pending.indexOf('\n')) !== -1) {
        const frame = JSON.parse(pending.slice(0, newline));
        pending = pending.slice(newline + 1);
        if (!accepted) {
          if (frame?.accepted !== true) throw new Error();
          clearTimeout(connect);
          accepted = true;
          strict ||= frame.homeOnly === true;
        } else if (typeof frame.token === 'string' && frame.token && typeof onToken === 'function') {
          if (!started) log('first-token', 'stream');
          started = true;
          clearTimeout(first);
          await onToken(frame.token);
          signal?.throwIfAborted();
        } else if (frame.error) {
          if (!failures.has(frame.error)) throw unavailable('rejected');
          reason = frame.error;
          throw new Error();
        } else if (frame.result && typeof frame.result === 'object' && !Array.isArray(frame.result)) {
          if (frame.result.statusCode >= 500) {
            reason = 'unavailable';
            responseStatus = frame.result.statusCode;
            throw new Error();
          }
          if (state?.retryAt) log('circuit-closed', 'recovered');
          breakers.delete(project);
          log(frame.result.statusCode >= 400 ? 'provider-rejected' : 'provider-completed',
            frame.result.statusCode >= 400 ? 'rejected' : 'response', frame.result.statusCode);
          report('home', 'completed');
          return frame.result;
        } else {
          throw new Error();
        }
      }
    }
  } catch (err) {
    checkCancelled();
    if (err?.statusCode) {
      log('provider-rejected', 'rejected', responseStatus || err.statusCode);
      throw err;
    }
    if (controller.signal.aborted) reason = controller.signal.reason;
  } finally {
    trace.finishPc(start);
    controller.abort();
    signal?.removeEventListener('abort', abort);
    clearTimeout(deadline);
    clearTimeout(connect);
    clearTimeout(first);
    if (state) state.probing = false;
  }
  // Load shedding and explicit control-panel choices are healthy responses.
  if (['busy', 'paused', 'disabled', 'stopped'].includes(reason)) {
    log('provider-declined', reason);
    if (state?.retryAt) log('circuit-closed', 'recovered');
    breakers.delete(project);
  } else {
    log('provider-failed', reason, responseStatus);
    if (!started && !strict && trip(project, reason)) log('circuit-opened', reason);
  }
  return fallback(reason);
}

module.exports = { invoke, mode, inRollout, createTrace, _internal: { breakers } };
