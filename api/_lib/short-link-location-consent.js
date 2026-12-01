'use strict';

const { createHmac, timingSafeEqual } = require('node:crypto');
const personalPages = require('./short-links-personal-pages.json');

const SETTINGS_SLUG = '_location';
const SETTINGS_PATH = '/go/' + SETTINGS_SLUG;
const COOKIE = '__Secure-dshort_location';
const DAY = 86400;
const LOCATION_LIFETIME = 30 * DAY;
const PERSONAL_PATHS = new Set(personalPages.map(page => new URL(page.path, 'https://www.danielshort.me').pathname));

function shortHost(req){
  const host = String(req.headers?.host || '').toLowerCase();
  return ['dshort.me', 'www.dshort.me'].includes(host) ? host : '';
}

function privacySignal(req){
  return /^(1|yes)$/i.test(req.headers?.dnt || '') || req.headers?.['sec-gpc'] === '1';
}

function consentSignature(expires){
  const secret = process.env.SHORTLINKS_ADMIN_TOKEN;
  if (!secret) return '';
  return createHmac('sha256', secret).update('dshort:optional-click-location:v1:' + expires).digest('base64url');
}

function consentExpiry(req, now){
  const values = String(req.headers?.cookie || '').split(';').map(s => s.trim()).filter(s => s.startsWith(COOKIE + '='));
  if (values.length !== 1) return 0;
  const match = /^v1\.(\d{10})\.([A-Za-z0-9_-]{43})$/.exec(values[0].slice(COOKIE.length + 1));
  if (!match) return 0;
  const expires = Number(match[1]);
  if (expires <= now || expires > now + LOCATION_LIFETIME || expires % DAY) return 0;
  const signature = consentSignature(expires);
  return signature && timingSafeEqual(Buffer.from(signature), Buffer.from(match[2])) ? expires : 0;
}

function eligibleDestination(destination){
  try {
    const url = new URL(destination);
    if (url.username || url.password) return false;
    if (url.origin === 'https://www.danielshort.me') return PERSONAL_PATHS.has(url.pathname);
    return url.origin === 'https://danielshort.me' && /^\/(?:tourism|analytics|data-science)(?:\/|$)/.test(url.pathname);
  } catch {
    return false;
  }
}

function networkLocation(req, destination, country, now = Math.floor(Date.now() / 1000)){
  const headers = req.headers || {};
  if (!shortHost(req) || req.method !== 'GET' || privacySignal(req) || !/^[A-Z]{2}$/.test(country) ||
      !eligibleDestination(destination) || !consentExpiry(req, now) || process.env.VERCEL !== '1') return null;
  if ((headers['sec-fetch-mode'] && headers['sec-fetch-mode'] !== 'navigate') ||
      (headers['sec-fetch-dest'] && headers['sec-fetch-dest'] !== 'document') ||
      /prefetch|prerender/i.test([headers.purpose, headers['sec-purpose'], headers['x-purpose']].join(' '))) return null;
  let city = '';
  try {
    const decoded = decodeURIComponent(String(headers['x-vercel-ip-city'] || '')).trim();
    if (decoded.length <= 100 && /\p{L}/u.test(decoded) && /^[\p{L}\p{M}0-9 .'\u2019()-]+$/u.test(decoded)) city = decoded;
  } catch { /* An unavailable or malformed city does not invalidate a usable region. */ }
  const regionHeader = String(headers['x-vercel-ip-country-region'] || '');
  const region = /^[A-Z0-9]{1,3}$/.test(regionHeader) ? regionHeader : '';
  return city || region ? { city, region } : null;
}

function setChoiceCookie(res, expires, now){
  const value = expires ? 'v1.' + expires + '.' + consentSignature(expires) : '';
  res.setHeader('Set-Cookie', COOKIE + '=' + value + '; Domain=dshort.me; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=' + (expires ? expires - now : 0));
}

function settingsHtml(active, held, configured){
  const status = held ? 'Off. Your browser is sending a privacy signal.' : active ? 'On for this browser' : 'Off for this browser';
  const allow = !held && configured && !active;
  const style = [
    '* { box-sizing: border-box; }',
    'body { margin: 0; background: #f5f8f8; color: #142e34; font: 1rem/1.55 system-ui, sans-serif; }',
    'main { max-width: 38rem; margin: clamp(1rem, 9vh, 5rem) auto; padding: clamp(1.25rem, 5vw, 2.75rem); background: white; border: 1px solid #ccdadb; border-radius: 1rem; }',
    'h1 { font-size: clamp(1.6rem, 5vw, 2.3rem); line-height: 1.12; margin: 0 0 1.4rem; }',
    'p { margin: .85rem 0; } a { color: #09615e; }',
    'form { display: flex; flex-wrap: wrap; gap: .75rem; margin: 1.25rem 0; }',
    'button { min-height: 44px; border: 1px solid #0c6664; border-radius: .55rem; padding: .65rem 1rem; color: #0c5553; background: white; font: inherit; font-weight: 650; cursor: pointer; }',
    'button:hover { background: #edf5f4; } button:disabled { color: #485556; background: #e3e9e9; border-color: #b7c4c5; cursor: default; }',
    'button:focus-visible, a:focus-visible { outline: 3px solid #166a82; outline-offset: 3px; }',
    '#location-status { border-inline-start: 3px solid #327f78; padding-inline-start: .75rem; font-weight: 650; }'
  ].join('\n');
  return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' +
    '<title>Short-link location settings | Daniel Short</title><style>' + style + '</style>' +
    '<script src="/js/privacy/short-link-location-choice.js" defer></script></head><body><main><h1>Short-link location settings</h1>' +
    '<p>When you open a dshort.me link or scan its QR code, Daniel Short can see the visit time, destination, referring site and country. Some links are unique to a particular resume or job application.</p>' +
    '<p>If you allow it, each future visit from this browser to Daniel’s personal or professional portfolio can also show the approximate city and state or region estimated by the hosting network. Daniel can see that estimate beside the individual visit in his private link history. The estimate can be inaccurate.</p>' +
    '<p>Daniel can view the location estimate for up to 30 days. The estimate is stored separately and removed during scheduled cleanup. Your choice is saved in a first-party dshort.me cookie for up to 30 days. You can turn it off here at any time for future visits. Every link works with this setting off.</p>' +
    '<p id="location-status" role="status">' + status + '</p>' +
    (!configured ? '<p>Optional location collection is currently unavailable.</p>' : '') +
    '<form method="post" action="' + SETTINGS_PATH + '">' +
    (allow ? '<button type="submit" name="choice" value="allow" data-location-allow disabled>Allow approximate location</button>' : '') +
    '<button type="submit" name="choice" value="off"' + (active && !held ? ' data-location-active' : '') + '>' + (active ? 'Turn off for this browser' : 'Keep off') + '</button>' +
    '</form>' + (allow ? '<noscript><p>Enable JavaScript to allow location detail. This preference is off.</p></noscript>' : '') +
    '<p><a href="https://www.danielshort.me/privacy#assistant-and-links" rel="noreferrer">Read the privacy policy</a></p></main></body></html>';
}

async function formChoice(req){
  if (!/^application\/x-www-form-urlencoded(?:;|$)/i.test(req.headers['content-type'] || '')) return '';
  if (req.body && typeof req.body === 'object' && !Buffer.isBuffer(req.body)) return req.body.choice;
  let body = req.body === undefined ? '' : String(req.body);
  if (req.body === undefined) {
    for await (const part of req) {
      body += part;
      if (body.length > 64) return '';
    }
  }
  if (body.length > 64) return '';
  const values = new URLSearchParams(body).getAll('choice');
  return values.length === 1 ? values[0] : '';
}

async function handleSettings(req, res){
  const host = shortHost(req);
  res.setHeader('Cache-Control', 'private, no-store');
  res.setHeader('Vary', 'Cookie, DNT, Sec-GPC');
  // A native form POST needs its own Origin. Suppress referrers when navigating off this host.
  res.setHeader('Referrer-Policy', 'same-origin');
  res.setHeader('X-Robots-Tag', 'noindex, nofollow');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Content-Security-Policy', "default-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'; style-src 'unsafe-inline'; script-src 'self'");
  if (!host) { res.statusCode = 404; return res.end('Not Found'); }
  const now = Math.floor(Date.now() / 1000);
  const active = consentExpiry(req, now);
  const held = privacySignal(req);
  const configured = Boolean(process.env.SHORTLINKS_ADMIN_TOKEN && process.env.VERCEL === '1');
  if (req.method === 'POST') {
    if (req.headers.origin !== 'https://' + host || (req.headers['sec-fetch-site'] && req.headers['sec-fetch-site'] !== 'same-origin')) {
      res.statusCode = 403;
      return res.end('Open these settings directly to save a choice.');
    }
    const choice = await formChoice(req);
    if (choice !== 'allow' && choice !== 'off') { res.statusCode = 400; return res.end('Choose a setting.'); }
    if (choice === 'allow' && !configured) { res.statusCode = 503; return res.end('Optional location collection is unavailable.'); }
    const expires = choice === 'allow' && !held ? Math.floor(now / DAY) * DAY + LOCATION_LIFETIME : 0;
    setChoiceCookie(res, expires, now);
    res.setHeader('Location', SETTINGS_PATH);
    res.statusCode = 303;
    return res.end();
  }
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.setHeader('Allow', 'GET, HEAD, POST');
    res.statusCode = 405;
    return res.end('Method Not Allowed');
  }
  if (active && held) setChoiceCookie(res, 0, now);
  res.statusCode = 200;
  res.setHeader('Content-Type', 'text/html; charset=utf-8');
  return res.end(req.method === 'HEAD' ? undefined : settingsHtml(active, held, configured));
}

module.exports = { SETTINGS_SLUG, LOCATION_LIFETIME, eligibleDestination, handleSettings, networkLocation };
