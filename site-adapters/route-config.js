/* ===================================================================
   File: page-transitions.js
   Purpose: Persistent-shell navigation for personal site routes.
=================================================================== */
(() => {
  'use strict';

  if (typeof window === 'undefined' || typeof document === 'undefined') return;
  if (window.SiteNavigation?.version === 1) return;

  const CONTENT_SELECTOR = '[data-site-route-content], [data-personal-detail-content]';
  const MANIFEST_SELECTOR = 'script#site-route-manifest[data-site-route-manifest]';
  const SHELL_SELECTOR = '[data-site-persistent-shell], [data-personal-accordion-shell], [data-home-accordion]';
  const ROUTE_CACHE_LIMIT = 12;
  const ROUTE_EVENT = 'site:route-change';
  const CONTENT_EVENT = 'site:content-updated';
  const NAVIGATION_EVENT = 'site:navigation-start';
  const REQUEST_HEADER = 'X-Site-Route';
  const ROUTE_VIEWS = new Set(['closed', 'overview', 'library', 'detail']);
  const ROUTE_CATEGORIES = new Set(['about', 'projects', 'tools', 'games', 'contact']);
  let documentDeparture = null;
  const PERSISTENT_BODY_CLASSES = new Set([
    'consent-blocked',
    'has-mobile-site-dock',
    'has-mobile-site-masthead',
    'has-mobile-scroll-chrome',
    'is-mobile-chrome-hidden',
    'is-mobile-site-dock-hidden'
  ]);
  const ROUTE_DATA_PREFIXES = [
    'data-site-route-',
    'data-personal-',
    'data-tools-',
    'data-game-'
  ];
  const ROUTE_RUNTIME_BODY_ATTRIBUTES = new Set([
    'data-contact-audience',
    'data-performance-tier',
    'data-project-demo-autosize',
    'data-qrtool-ui-mode',
    'data-shortlinks-mode'
  ]);
  const PERSISTENT_SCRIPT_PATTERNS = [
    /\/js\/common\/no-js\.js$/i,
    /\/(?:dist\/)?site-(?:shell|consent|tools-account)(?:[.-]|$)/i,
    /\/js\/common\/(?:no-js|common|audience-config|site-realm|modal-accessibility|certifications-modal)(?:[.-]|$)/i,
    /\/js\/navigation\/navigation(?:[.-]|$)/i,
    /\/js\/animations\/animations(?:[.-]|$)/i,
    /\/js\/(?:analytics|privacy)\//i
  ];

  const routeCache = new Map();
  const preparedRoutes = new Map();
  const preparedStyleRefs = new Map();
  const scriptBytes = new Map();
  const styleLoads = new Map();
  const pendingFetches = new Map();
  const loadedScripts = new Set();
  const scriptLoads = new Map();
  const routeMotions = new Map();
  let activeNavigation = null;
  let keyboardInput = false;
  let inputSequence = 0;
  let navigationSequence = 0;
  let historySequence = 0;
  let committedHistoryIndex = 0;
  let committedHistoryState = null;
  let committedUrl = window.location.href;
  let committedSnapshot = null;
  let restoringVetoedPop = false;
  const shellGeneration = Object.freeze(getShellGeneration(readRouteManifest(document, resolveUrl(window.location.href))));
  let shellStyleLink = shellGeneration.style ? findStylesheet(shellGeneration.style) : null;
  const shellStyleMedia = shellStyleLink?.getAttribute('media') || '';

  Array.from(document.scripts || []).forEach((script) => {
    if (script.src) loadedScripts.add(scriptIdentity(script.src));
  });
