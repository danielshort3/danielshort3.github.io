/* ===================================================================
   File: navigation.js
   Purpose: Enhances the shared brand/search masthead and measures its layout
=================================================================== */
(() => {
  'use strict';
  const $  = (s, c=document) => c.querySelector(s);
  const $$ = (s, c=document) => [...c.querySelectorAll(s)];
  const NAVIGATION_EVENT = 'site:navigation-start';
  const NAV_HEIGHT_FALLBACK = 60;
  const MOBILE_CHROME_QUERY = '(max-width: 768px), (max-width: 959px) and (max-height: 619px)';
  let cachedNavHeight = null;
  let navHeightRaf = null;
  let navResizeObserver = null;

  const measureNavHeight = () => {
    const visibleHeights = $$('.mobile-site-masthead, #combined-header-nav .nav')
      .map((header) => header.getBoundingClientRect().height)
      .filter((height) => Number.isFinite(height) && height > 0);
    return visibleHeights.length ? Math.max(...visibleHeights) : NAV_HEIGHT_FALLBACK;
  };

  const setCssNavHeight = (value) => {
    document.documentElement.style.setProperty('--nav-height', `${value}px`);
    window.__navHeight = value;
  };

  const emitNavHeightChange = (value) => {
    try {
      document.dispatchEvent(new CustomEvent('navheightchange', { detail: value }));
    } catch {
      const evt = document.createEvent('CustomEvent');
      evt.initCustomEvent('navheightchange', false, false, value);
      document.dispatchEvent(evt);
    }
  };

  window.getNavOffset = () => {
    if (typeof window.__navHeight === 'number' && window.__navHeight > 0) {
      return window.__navHeight;
    }
    const measured = measureNavHeight();
    setCssNavHeight(measured);
    cachedNavHeight = measured;
    return measured;
  };

  function startNavigationChrome() {
    if (!$('#combined-header-nav .nav')) return;
    initNav();
    setNavHeight();
    setupNavHeightObservers();
    window.addEventListener('load', setNavHeight);
    window.addEventListener('resize', setNavHeight);
    window.addEventListener('orientationchange', setNavHeight);
  }
