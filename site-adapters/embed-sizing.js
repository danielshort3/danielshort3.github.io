  const resizeViewportProjectEmbed = (ifr) => {
    if (projectEmbedFit(ifr) !== 'viewport') return;
    const viewport = ifr.closest('.site-frame__viewport');
    if (!viewport) return;
    const shell = ifr.closest('.project-demo-shell');
    const compact = window.matchMedia?.('(max-width: 959px), (max-height: 619px)').matches;
    const screenHeight = window.visualViewport?.height || window.innerHeight;
    const heightOf = (element) => element?.getBoundingClientRect().height || 0;
    let available = viewport.clientHeight;
    if (compact) {
      const frame = viewport.closest('[data-site-persistent-shell]');
      available = screenHeight
        - heightOf(document.querySelector('.mobile-site-masthead'))
        - heightOf(frame?.querySelector('[data-site-tab][aria-current="page"]'))
        - heightOf(frame?.querySelector('.site-frame__toolbar'))
        - heightOf(document.querySelector('.mobile-site-dock'));
    }
    available = Math.min(available || screenHeight, screenHeight);
    available -= heightOf(shell?.querySelector('.project-demo-header'));
    for (let element = ifr.parentElement; element && element !== shell?.parentElement; element = element.parentElement) {
      const style = window.getComputedStyle(element);
      available -= ['paddingTop', 'paddingBottom', 'borderTopWidth', 'borderBottomWidth']
        .reduce((total, property) => total + (Number.parseFloat(style[property]) || 0), 0);
      if (element === shell) break;
    }
    try {
      const doc = ifr.contentDocument;
      const empty = doc?.querySelector('.chat-shell--regular .empty-state');
      // The inline greeting belongs to a full-height conversation. Keep the
      // viewport height so its choices and composer remain usable together.
      if (!doc?.querySelector('.chat-greeting') && empty?.getBoundingClientRect().height > 0) {
        let preferred = heightOf(empty)
          + heightOf(doc.querySelector('.demo-toolbar'))
          + heightOf(doc.querySelector('.chat-shell--regular .chat-composer'));
        for (let element = empty.parentElement; element && element !== doc.body; element = element.parentElement) {
          const style = doc.defaultView.getComputedStyle(element);
          preferred += ['paddingTop', 'paddingBottom', 'borderTopWidth', 'borderBottomWidth']
            .reduce((total, property) => total + (Number.parseFloat(style[property]) || 0), 0);
          if (element.matches('.demo-root')) preferred += Number.parseFloat(style.rowGap) || 0;
        }
        available = Math.min(available, Math.ceil(preferred));
      }
    } catch {}
    if (!Number.isFinite(available) || available <= 0) return;
    const height = `${Math.max(160, Math.floor(available))}px`;
    if (ifr.style.height === height) return;
    ifr.style.height = height;
    projectEmbedForFrame(ifr)?.style.setProperty('--project-demo-height', height);
  };
