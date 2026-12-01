'use strict';

(() => {
  const allow = document.querySelector('[data-location-allow]');
  const signal = navigator.globalPrivacyControl === true ||
    [navigator.doNotTrack, window.doNotTrack, navigator.msDoNotTrack].some(value => /^(1|yes)$/i.test(value));
  if (signal) {
    document.getElementById('location-status').textContent = 'Off. Your browser is sending a privacy signal.';
    const active = document.querySelector('[data-location-active]');
    if (active) active.form.requestSubmit(active);
  } else if (allow) {
    allow.disabled = false;
  }
})();
