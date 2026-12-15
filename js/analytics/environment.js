(function () {
  'use strict';

  const DEBUG_STORAGE_KEY = 'site_analytics_debug_v1';
  const PRODUCTION_HOSTS = ['www.danielshort.me', 'danielshort.me'];
  let isProduction = false;
  let mode;
  try {
    const url = new URL(window.location.href);
    isProduction = url.protocol === 'https:' && PRODUCTION_HOSTS.includes(url.hostname);
    const requestedDebug = url.searchParams.get('analytics_debug');
    const isQaCampaign = String(url.searchParams.get('utm_source') || '').toLowerCase() === 'qa';
    // A connected Tag Assistant session can supply only its timestamp. It
    // must not turn on a production destination on an unrelated preview.
    const tagAssistant = isProduction && /^\d+$/.test(url.searchParams.get('gtm_debug'));
    try {
      const saved = window.sessionStorage.getItem(DEBUG_STORAGE_KEY);
      if (saved === '1' || saved === 'internal') mode = 'internal';
      if (saved === 'developer') mode = 'developer';
    } catch (err) {}
    // The internal exclusion can discard hits before DebugView receives
    // them. Developer visits use the separate GA4 developer exclusion.
    if (requestedDebug === '0') mode = undefined;
    if (requestedDebug === '1' || tagAssistant) mode = 'developer';
    if (isQaCampaign) mode = 'internal';
    try {
      if (mode) window.sessionStorage.setItem(DEBUG_STORAGE_KEY, mode);
      else if (requestedDebug === '0') window.sessionStorage.removeItem(DEBUG_STORAGE_KEY);
    } catch (err) {}
  } catch (err) {}

  const debug = Boolean(mode);
  const trafficType = mode === 'internal' ? 'internal' : undefined;
  window.SiteAnalyticsEnvironment = Object.freeze({
    enabled: isProduction || debug,
    debug,
    trafficType
  });
  window.dataLayer = window.dataLayer || [];
  // GA4 treats even debug_mode=false as debug traffic. Omit it for visitors.
  window.dataLayer.push({
    analytics_debug: debug ? true : undefined,
    traffic_type: trafficType
  });
})();
