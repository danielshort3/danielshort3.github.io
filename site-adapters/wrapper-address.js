/* ===================================================================
   File: project-demo-wrapper.js
   Purpose: Route-safe sizing for same-origin project demo wrappers.
=================================================================== */
(() => {
  'use strict';

  const mountProjectDemoWrapper = (context) => {
    const root = context?.root || document;
    const localCleanups = [];
    const cleanup = typeof context?.cleanup === 'function'
      ? context.cleanup
      : (callback) => localCleanups.push(callback);
    const frame = root.querySelector?.('.project-demo-wrapper-iframe');
    if (!frame) return;
    const frameContainer = frame.closest('.project-demo-wrapper-frame');
    const frameMain = frame.closest('.project-demo-wrapper-main');
    const mobileQuery = window.matchMedia('(max-width: 959px), (max-height: 619px)');
    const usesContentHeight = () => mobileQuery.matches && frame.dataset.projectDemoFit !== 'viewport';
    const routeUrl = context?.url instanceof URL
      ? context.url
      : new URL(String(context?.url || window.location.href), window.location.href);
    const suffix = routeUrl.search + routeUrl.hash;
