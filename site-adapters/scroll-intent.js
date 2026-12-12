  function getFrameScrollIntent(value, url) {
    const header = document.querySelector('[data-site-shell-header]');
    return {
      top: Number(value?.windowY || 0),
      target: getRouteHashTarget(url),
      offset: Math.max(0, header?.getBoundingClientRect().bottom || 0)
    };
  }

  function restoreScroll(value, url, options = {}) {
    const scroll = value && typeof value === 'object' ? value : {};
    window.requestAnimationFrame(() => {
      const target = getRouteHashTarget(url);
      if (target && options.window !== false) {
        target.scrollIntoView({ block: 'start' });
        return;
      }
      const owner = getScrollOwner();
      if (owner) {
        if (target && owner.contains(target) && owner.scrollHeight > owner.clientHeight + 1) {
          const margin = parseFloat(window.getComputedStyle(target).scrollMarginTop) || 0;
          owner.scrollTop += target.getBoundingClientRect().top - owner.getBoundingClientRect().top - margin;
        } else owner.scrollTop = Number(scroll.panelTop || 0);
        owner.scrollLeft = Number(scroll.panelLeft || 0);
      }
      if (options.window !== false) window.scrollTo(Number(scroll.windowX || 0), Number(scroll.windowY || 0));
    });
  }
