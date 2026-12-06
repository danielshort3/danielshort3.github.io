(function (root) {
  'use strict';

  // The build and the interactive header use the same controls and geometry.
  const markup = `
      <div class="mobile-site-masthead__inner">
        <a class="mobile-site-masthead__brand" data-entry-home-link="true" href="/" aria-label="Daniel Short home">
          <img src="img/brand/00-ds-logo-master-full-color.svg" srcset="img/brand/00-ds-logo-master-full-color.svg 1x" sizes="40px" alt="Daniel Short DS logo" class="mobile-site-masthead__logo" decoding="async" loading="eager" width="381" height="392">
          <span class="mobile-site-masthead__name">
            <span class="mobile-site-masthead__title">Daniel Short</span>
          </span>
        </a>
        <div class="mobile-site-masthead__explore" data-mobile-explore>
          <button class="mobile-site-masthead__explore-button" type="button" aria-expanded="false" aria-controls="mobile-explore-links">
            <span>Explore</span><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"></path></svg>
          </button>
          <nav id="mobile-explore-links" class="mobile-site-masthead__explore-links" aria-label="Explore sections" hidden>
            ${['about', 'projects', 'tools', 'games', 'contact'].map((category) =>
              `<a href="/#${category}" data-mobile-explore-category="${category}"><span class="mobile-site-masthead__section-dot" aria-hidden="true"></span><span>${category.charAt(0).toUpperCase() + category.slice(1)}</span><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 5 7 7-7 7"></path></svg></a>`
            ).join('\n            ')}
          </nav>
        </div>
        <form class="mobile-site-masthead__search" action="/search" method="get" role="search" data-mobile-masthead-search="collapsed">
          <label class="visually-hidden" for="mobile-masthead-search-q">Search site</label>
          <input id="mobile-masthead-search-q" class="mobile-site-masthead__search-input" type="search" name="q" placeholder="Search" autocomplete="off">
          <button class="mobile-site-masthead__search-button" type="submit" aria-controls="mobile-masthead-search-q" aria-expanded="false" aria-label="Open search">
            <img src="/img/ui/site-icons/action-search.webp" alt="" width="128" height="128" decoding="async">
          </button>
        </form>
      </div>
    `.trim();
  if (typeof module === 'object' && module.exports) module.exports = markup;
  if (root) root.SiteMobileMastheadMarkup = markup;
})(typeof window === 'undefined' ? null : window);
