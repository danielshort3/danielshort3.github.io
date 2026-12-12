  function setupMobileSiteMasthead(config) {
    const { currentPathVariants, activeAudience } = config;
    const isHome = currentPathVariants.includes('/') || document.body.dataset.page === 'home';
    const existing = document.querySelector('[data-mobile-site-masthead]');
    const masthead = existing || document.createElement('header');
    masthead.className = `mobile-site-masthead${isHome ? ' mobile-site-masthead--home' : ''}`;
    if (!existing) {
      masthead.dataset.mobileSiteMasthead = '';
      masthead.innerHTML = window.SiteMobileMastheadMarkup;
    }
