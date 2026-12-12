/* @site-config:breadcrumb-context */

  function init() {
    const nav = document.querySelector('[data-header-breadcrumbs]');
    const list = nav?.querySelector('[data-header-breadcrumb-list]');
    if (!list || nav.dataset.headerBreadcrumbsBound === 'true') return;
    nav.dataset.headerBreadcrumbsBound = 'true';
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let animation = null;
    let previous = '';
    let finishExit = null;
    let revision = 0;

    function update(animate = true) {
      const page = readPage();
      const trail = buildTrail(page);
      const signature = JSON.stringify([trail, page.hard, page.accent, page.category]);
      if (signature === previous) return;
      previous = signature;
      const token = ++revision;
      const returning = Boolean(finishExit);
      const opacity = returning ? getComputedStyle(list).opacity : '1';
      animation?.cancel();
      animation = null;
      finishExit = null;
      const duration = window.SiteMotion?.duration(nav, '--motion-fast', 160) ?? 160;
      const canAnimate = animate && !reducedMotion.matches && duration > 0 && list.animate && nav.getClientRects().length;
      if (!trail.length) {
        const finish = () => {
          if (token !== revision) return;
          list.replaceChildren();
          nav.hidden = true;
          nav.inert = false;
          finishExit = null;
          animation = null;
        };
        if (canAnimate && !nav.hidden && list.children.length) {
          nav.inert = true;
          finishExit = finish;
          animation = list.animate([{ opacity }, { opacity: '0' }], { duration, easing: 'ease-out' });
          animation.onfinish = finish;
        } else finish();
        return;
      }
      nav.inert = false;
      nav.style.setProperty('--breadcrumb-accent', page.accent || colors[page.category] || colors.about);
      const fragment = document.createDocumentFragment();
      trail.forEach((crumb, index) => {
        const item = document.createElement('li');
        item.className = 'header-breadcrumbs__item';
        if (index) {
          const separator = document.createElement('span');
          separator.className = 'header-breadcrumbs__separator';
          separator.setAttribute('aria-hidden', 'true');
          separator.textContent = '›';
          item.append(separator);
        }
        const current = index === trail.length - 1;
        const label = document.createElement(current ? 'span' : 'a');
        label.className = `header-breadcrumbs__${current ? 'current' : 'link'}`;
        label.textContent = crumb.label;
        if (current) label.setAttribute('aria-current', 'page');
        else {
          label.href = crumb.href;
          if (page.hard) label.dataset.navigation = 'hard';
        }
        item.append(label);
        fragment.append(item);
      });
      // Replace only after the next trail is complete; never blank the masthead between routes.
      list.replaceChildren(fragment);
      nav.hidden = false;
      if (animate && !reducedMotion.matches && duration > 0 && list.animate && nav.getClientRects().length) {
        const frames = returning
          ? [{ opacity }, { opacity: '1' }]
          : [{ transform: 'translateY(3px)' }, { transform: 'translateY(0)' }];
        animation = list.animate(frames, {
          duration,
          easing: getComputedStyle(nav).getPropertyValue('--easing-standard').trim() || 'ease-out'
        });
      }
    }

    update(false);
    document.addEventListener('site:route-change', () => update());
    // Local home changes commit without entering the document router.
    document.addEventListener('home:category-change', () => update());
    reducedMotion.addEventListener?.('change', () => {
      if (reducedMotion.matches) { animation?.cancel(); animation = null; finishExit?.(); }
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
  else init();
})();
