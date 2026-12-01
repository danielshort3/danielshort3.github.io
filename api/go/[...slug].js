/*
  Public redirect endpoint: /go/<slug>
  Backed by AWS DynamoDB.
*/
'use strict';

const crypto = require('crypto');
const { getLinkWithLegacyFallback, recordClick } = require('../_lib/short-links-store');
const { normalizeSlug, getRequestBaseUrl } = require('../_lib/short-links');
const { SETTINGS_SLUG, handleSettings, networkLocation } = require('../_lib/short-link-location-consent');

function isShortDomainHost(req){
  const hostHeader = req.headers && req.headers.host ? String(req.headers.host) : '';
  const host = hostHeader.split(':')[0].trim().toLowerCase();
  return host === 'dshort.me' || host === 'www.dshort.me';
}

function getRequestHost(req){
  const hostHeader = req.headers && req.headers.host ? String(req.headers.host) : '';
  return hostHeader.split(':')[0].trim();
}

function getHeader(req, name){
  if (!req || !req.headers) return '';
  const value = req.headers[name];
  if (Array.isArray(value)) return value[0] ? String(value[0]) : '';
  return value ? String(value) : '';
}

function decodeHeaderValue(value){
  const raw = String(value || '').trim();
  if (!raw) return '';
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

function getRequestPath(req, base){
  try {
    const url = new URL(req.url, base);
    return url.pathname;
  } catch {
    return typeof req.url === 'string' ? req.url.split(/[?#]/, 1)[0] : '';
  }
}

function getUrlHost(value){
  const raw = String(value || '').trim();
  if (!raw) return '';
  try {
    return new URL(raw).hostname;
  } catch {
    return '';
  }
}

function getTelemetryUrl(value){
  const raw = String(value || '').trim();
  if (!raw) return '';
  try {
    const url = new URL(raw);
    url.username = '';
    url.password = '';
    url.search = '';
    url.hash = '';
    return url.toString();
  } catch {
    return '';
  }
}

function buildUnavailableRedirect(req, slug){
  const host = getRequestHost(req) || 'dshort.me';
  const params = new URLSearchParams();
  params.set('from', host);
  if (slug) params.set('path', slug);
  return `https://www.danielshort.me/dshort?${params.toString()}`;
}

function sendUnavailable(res, req, slug){
  if (req.method !== 'GET') {
    res.statusCode = 404;
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Robots-Tag', 'noindex');
    res.end('Not Found');
    return;
  }

  res.statusCode = 302;
  res.setHeader('Location', buildUnavailableRedirect(req, slug));
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Robots-Tag', 'noindex');
  res.end();
}

function getSlugFromRequest(req){
  const querySlug = req.query && req.query.slug;
  if (Array.isArray(querySlug)) return querySlug.join('/');
  if (typeof querySlug === 'string') return querySlug;
  try {
    const url = new URL(req.url, getRequestBaseUrl(req));
    const match = url.pathname.match(/\/(?:api\/)?go\/(.+)$/);
    if (match) return decodeURIComponent(match[1]);
    if (isShortDomainHost(req)) return url.pathname.replace(/^\/+|\/+$/g, '');
    return '';
  } catch {
    return '';
  }
}

function buildRedirectTarget(req, destination, base, placements = []){
  const reqUrl = new URL(req.url, base);
  const destUrl = new URL(destination, base);
  const channel = reqUrl.searchParams.get('__qr') === '1' ? 'qr' : 'link';
  const requestedPlacement = reqUrl.searchParams.get('__p');
  const placement = requestedPlacement && placements.find(item => item.id === requestedPlacement && item.channel === channel);
  destUrl.searchParams.delete('__qr');
  destUrl.searchParams.delete('__p');
  reqUrl.searchParams.forEach((value, key) => {
    if (key === '__qr' || key === '__p' || key === 'slug' || key === '...slug' || key === 'first' || key === 'rest' || key.startsWith('...')) return;
    destUrl.searchParams.append(key, value);
  });
  return { finalUrl: destUrl.toString(), channel, placementId: placement?.id || '' };
}

module.exports = async (req, res) => {
  const requestedSlug = getSlugFromRequest(req);
  if (requestedSlug === SETTINGS_SLUG) return handleSettings(req, res);
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.statusCode = 405;
    res.setHeader('Allow', 'GET, HEAD');
    res.end('Method Not Allowed');
    return;
  }

  const slug = normalizeSlug(requestedSlug);
  if (!slug) {
    res.statusCode = 404;
    res.setHeader('Cache-Control', 'no-store');
    res.end('Not Found');
    return;
  }

  let link;
  try {
    link = await getLinkWithLegacyFallback(slug);
  } catch (err) {
    res.statusCode = err.code === 'DDB_ENV_MISSING' ? 503 : 502;
    res.setHeader('Cache-Control', 'no-store');
    res.end('Short links backend unavailable');
    return;
  }

  if (!link) {
    if (isShortDomainHost(req)) {
      sendUnavailable(res, req, slug);
      return;
    }

    res.statusCode = 404;
    res.setHeader('Cache-Control', 'no-store');
    res.end('Not Found');
    return;
  }

  if (link.disabled) {
    if (isShortDomainHost(req)) {
      sendUnavailable(res, req, slug);
      return;
    }

    res.statusCode = 404;
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Robots-Tag', 'noindex');
    res.end('Not Found');
    return;
  }

  const expiresAt = Number.isFinite(Number(link.expiresAt)) ? Number(link.expiresAt) : 0;
  if (expiresAt && Math.floor(Date.now() / 1000) >= expiresAt) {
    if (isShortDomainHost(req)) {
      sendUnavailable(res, req, slug);
      return;
    }

    res.statusCode = 404;
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Robots-Tag', 'noindex');
    res.end('Not Found');
    return;
  }

  const destination = typeof link.destination === 'string' ? String(link.destination).trim() : '';
  if (!destination) {
    if (isShortDomainHost(req)) {
      sendUnavailable(res, req, slug);
      return;
    }

    res.statusCode = 404;
    res.setHeader('Cache-Control', 'no-store');
    res.end('Not Found');
    return;
  }

  const base = getRequestBaseUrl(req);
  let finalUrl;
  let channel = 'link';
  let placementId = '';
  try {
    ({ finalUrl, channel, placementId } = buildRedirectTarget(req, destination, base, Array.isArray(link.placements) ? link.placements : []));
  } catch {
    finalUrl = destination;
  }

  if (req.method === 'GET') {
    const now = new Date();
    const canonicalSlug = normalizeSlug(link.slug) || slug;
    const clickId = `${now.toISOString()}#${crypto.randomBytes(4).toString('hex')}`;
    const hostHeader = getHeader(req, 'host');
    const referer = getHeader(req, 'referer') || getHeader(req, 'referrer');
    const country = decodeHeaderValue(getHeader(req, 'x-vercel-ip-country'));

    const clickEvent = {
      slug: canonicalSlug,
      clickId,
      clickedAt: now.toISOString(),
      channel,
      placementId,
      currentLastOpenedAt: link.lastOpenedAt || '',
      currentAggregateClicks: Number.isFinite(Number(link.clicks))
        ? Math.max(0, Math.floor(Number(link.clicks)))
        : 0,
      destination: getTelemetryUrl(finalUrl),
      statusCode: link.permanent && channel !== 'qr' ? 301 : 302,
      host: hostHeader.split(':')[0].trim(),
      path: getRequestPath(req, base),
      refererHost: getUrlHost(referer),
      country: /^[A-Z]{2}$/.test(country) ? country : ''
    };
    const location = networkLocation(req, finalUrl, clickEvent.country);
    if (location) clickEvent.optionalLocation = location;

    try {
      await recordClick(clickEvent);
    } catch (err) {
      const reason = err || {};
      console.warn('Shortlinks click telemetry failed', {
        slug: canonicalSlug,
        name: reason.name || '',
        message: reason.message || ''
      });
    }
  }

  res.statusCode = link.permanent && channel !== 'qr' ? 301 : 302;
  res.setHeader('Location', finalUrl);
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Robots-Tag', 'noindex');
  res.end();
};

module.exports._internal = { buildRedirectTarget };
