  if (document.readyState === 'interactive' || document.readyState === 'complete') {
    startNavigationChrome();
  } else {
    document.addEventListener('DOMContentLoaded', startNavigationChrome, { once: true });
  }
})();
