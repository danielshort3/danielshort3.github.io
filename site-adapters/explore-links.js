      explore.hidden = context.activeAudience.key !== 'personal';
      if (explore.hidden) setExploreExpanded(false);
      const state = window.SiteFrame?.current();
      const category = state?.view === 'closed' ? '' : state?.category || document.body.dataset.siteRouteCategory;
      exploreLinks.querySelectorAll('[data-mobile-explore-category]').forEach((link) => {
        if (link.dataset.mobileExploreCategory === category) link.setAttribute('aria-current', 'page');
