/* @site-config:content-context */

  function ensurePortfolioScripts(pageId = 'portfolio'){
    const normalizedPageId = String(pageId || 'portfolio').trim();
    const directoryDataScripts = {
      tools: 'js/portfolio/tools-directory-data.js',
      games: 'js/portfolio/games-directory-data.js'
    };
    const dataScript = directoryDataScripts[normalizedPageId] || 'js/portfolio/projects-data.js';
    if (portfolioBundles.has(normalizedPageId)) return portfolioBundles.get(normalizedPageId);
    const chain = [dataScript,'js/portfolio/modal-helpers.js','js/portfolio/portfolio.js']
      .reduce((p, src) => p.then(() => loadScriptOnce(src)), Promise.resolve());
    const bundle = chain.catch(err => {
      portfolioBundles.delete(normalizedPageId);
      throw err;
    });
    portfolioBundles.set(normalizedPageId, bundle);
    return bundle;
  }

  function hydrateProjectModals(){
    if (modalsHydrated) return;
    if (!Array.isArray(window.PROJECTS)) return;
    const host = $('#modals') || (() => {
      const d = document.createElement('div');
      d.id = 'modals';
      document.body.appendChild(d);
      return d;
    })();
    window.PROJECTS.forEach(p => {
      if (!p || p.published === false) return;
      if ($('#' + p.id + '-modal')) return;
      const modal = document.createElement('div');
      modal.className = 'modal';
      modal.id = `${p.id}-modal`;
      modal.innerHTML = window.generateProjectModal(p);
      host.appendChild(modal);
    });
    modalsHydrated = true;
  }

  function preparePortfolioModals(){
    if (modalsPromise) return modalsPromise;
    modalsPromise = ensurePortfolioScripts()
      .then(() => {
        if (typeof window.generateProjectModal !== 'function' || typeof window.openModal !== 'function') {
          throw new Error('Portfolio modal helpers missing');
        }
        hydrateProjectModals();
      })
      .catch(err => {
        console.warn('Failed to prepare project modals', err);
        modalsHydrated = false;
        modalsPromise = null;
        throw err;
      });
    return modalsPromise;
  }

  function openProjectModal(id){
    if (!id) return;
    const p = preparePortfolioModals();
    if (!p || typeof p.then !== 'function') return;
    return p.then(() => {
      if (typeof window.openModal === 'function') window.openModal(id);
    });
  }

	  function initSkillPopups(){
	    if (!isPage('home')) return;
	    const buttons = $$('[data-project-modal="true"]');
	    if (!buttons.length) return;

    const safePreload = () => {
      const promise = preparePortfolioModals();
      if (promise && typeof promise.then === 'function') promise.catch(() => {});
    };

    buttons.forEach(btn => {
      if (btn.dataset.modalBound === 'yes') return;
      btn.dataset.modalBound = 'yes';
      btn.setAttribute('aria-haspopup', 'dialog');
      on(btn, 'pointerenter', safePreload, { once: true });
      on(btn, 'focus', safePreload, { once: true });
      on(btn, 'touchstart', safePreload, { once: true, passive: true });
      on(btn, 'click', (evt) => {
        if (!btn.dataset.project) return;
        if (evt && (evt.metaKey || evt.ctrlKey || evt.shiftKey || evt.altKey)) return;
        if (evt && typeof evt.button === 'number' && evt.button !== 0) return;
        const tag = (btn.tagName || '').toLowerCase();
        if (tag === 'a') evt.preventDefault();
        const promise = openProjectModal(btn.dataset.project);
        if (promise && typeof promise.catch === 'function') promise.catch(() => {});
      });
      on(btn, 'keydown', (evt) => {
        const tag = (btn.tagName || '').toLowerCase();
        if (tag === 'a') return;
        if (evt.key === 'Enter' || evt.key === ' ') {
          evt.preventDefault();
          if (!btn.dataset.project) return;
          const promise = openProjectModal(btn.dataset.project);
          if (promise && typeof promise.catch === 'function') promise.catch(() => {});
        }
      });
    });

    const projectFromLocation = () => {
      try {
        const search = (location.search || '').replace(/^\?/, '');
        if (search) {
          const parts = search.split('&');
          for (const kv of parts) {
            const [k, v] = kv.split('=');
            if (decodeURIComponent(k) === 'project' && v) return decodeURIComponent(v);
          }
        }
        if (location.hash && location.hash.length > 1) {
          const hashId = decodeURIComponent(location.hash.slice(1));
          if (!document.getElementById(hashId)) return hashId;
        }
      } catch {
        if (location.hash && location.hash.length > 1) {
          const hashId = location.hash.slice(1);
          if (!document.getElementById(hashId)) return hashId;
        }
      }
      return null;
    };

    const deepLinkId = projectFromLocation();
    if (deepLinkId) {
      const promise = openProjectModal(deepLinkId);
      if (promise && typeof promise.catch === 'function') promise.catch(() => {});
    }
  }

  function initSmoothScrollLinks(root = document){
    const links = $$('a[data-smooth-scroll="true"]', root);
    if (!links.length) return;

    const prefersReducedMotion = () => {
      try {
        return Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
      } catch {
        return false;
      }
    };

    const focusScrollTarget = (target) => {
      if (!target || typeof target.focus !== 'function') return;
      const isNaturallyFocusable = target.matches?.('a[href], button, input, select, textarea, summary, [tabindex]');
      const needsTemporaryTabindex = !isNaturallyFocusable;
      if (needsTemporaryTabindex) target.setAttribute('tabindex', '-1');
      try {
        target.focus({ preventScroll: true });
      } catch {
        target.focus();
      }
      if (!needsTemporaryTabindex) return;
      const restoreTabindex = () => {
        if (target.getAttribute('tabindex') === '-1') target.removeAttribute('tabindex');
      };
      target.addEventListener('blur', restoreTabindex, { once: true });
    };

    const smoothScrollToTarget = (target, options = {}) => {
      if (!target) return;

      if (typeof activeSmoothScrollCancel === 'function') {
        activeSmoothScrollCancel();
      }

      const openAncestorDetails = (node) => {
        let current = node;
        while (current && current.closest) {
          const details = current.closest('details');
          if (!details) break;
          if (!details.open) details.open = true;
          current = details.parentElement;
        }
      };
      openAncestorDetails(target);

      const startTop = window.scrollY || window.pageYOffset || 0;
      const navOffset = typeof window.getNavOffset === 'function' ? window.getNavOffset() : 0;
      let marginTop = 0;
      try {
        marginTop = parseFloat(window.getComputedStyle(target).scrollMarginTop || '0') || 0;
      } catch {}
      const targetTop = target.getBoundingClientRect().top + startTop - navOffset - marginTop;
      const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
      const clampedTop = Math.min(Math.max(0, targetTop), maxScroll);
      const distance = clampedTop - startTop;

      const jumpPanelToken = options.jumpPanel ? beginJumpPanelAutoScroll() : 0;
      let jumpPanelTailTimer = null;
      let rafId = null;
      let startTime = null;
      let cleaned = false;
      const duration = Math.min(1200, Math.max(260, Math.abs(distance) * 0.6));
      const ease = (t) => (
        t < 0.5
          ? 2 * t * t
          : 1 - Math.pow(-2 * t + 2, 2) / 2
      );

      const releaseJumpPanelAutoScroll = (delayMs = 0) => {
        if (!jumpPanelToken) return;
        if (jumpPanelTailTimer) {
          clearTimeout(jumpPanelTailTimer);
          jumpPanelTailTimer = null;
        }
        if (delayMs > 0) {
          jumpPanelTailTimer = setTimeout(() => {
            endJumpPanelAutoScroll(jumpPanelToken);
          }, delayMs);
          return;
        }
        endJumpPanelAutoScroll(jumpPanelToken);
      };

      const cleanup = ({ cancelled = false } = {}) => {
        if (cleaned) return;
        cleaned = true;
        if (rafId) cancelAnimationFrame(rafId);
        window.removeEventListener('wheel', cancel);
        window.removeEventListener('touchstart', cancel);
        window.removeEventListener('pointerdown', cancel);
        window.removeEventListener('keydown', onKeydown);
        if (activeSmoothScrollCancel === cancel) activeSmoothScrollCancel = null;
        if (jumpPanelToken) {
          if (cancelled) {
            releaseJumpPanelAutoScroll();
          } else {
            releaseJumpPanelAutoScroll(180);
          }
        }
        if (!cancelled) focusScrollTarget(target);
      };

      const cancel = () => {
        cleanup({ cancelled: true });
      };

      const onKeydown = (event) => {
        const key = event?.key;
        if (!key) return;
        if (['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' '].includes(key)) {
          cancel();
        }
      };

      const step = (now) => {
        if (cleaned) return;
        if (startTime === null) startTime = now;
        const progress = Math.min(1, (now - startTime) / duration);
        const nextTop = startTop + distance * ease(progress);
        window.scrollTo(0, nextTop);
        if (progress < 1) {
          rafId = requestAnimationFrame(step);
        } else {
          cleanup();
        }
      };

      if (options.reducedMotion || Math.abs(distance) < 1) {
        if (Math.abs(distance) >= 1) {
          try {
            window.scrollTo({ top: clampedTop, left: 0, behavior: 'auto' });
          } catch {
            window.scrollTo(0, clampedTop);
          }
        }
        cleanup();
        return;
      }

      window.addEventListener('wheel', cancel, { passive: true });
      window.addEventListener('touchstart', cancel, { passive: true });
      window.addEventListener('pointerdown', cancel, { passive: true });
      window.addEventListener('keydown', onKeydown);
      activeSmoothScrollCancel = cancel;
      rafId = requestAnimationFrame(step);
    };

    links.forEach((link) => {
      if (link.dataset.smoothBound === 'yes') return;
      link.dataset.smoothBound = 'yes';
      on(link, 'click', (evt) => {
        if (evt && (evt.metaKey || evt.ctrlKey || evt.shiftKey || evt.altKey)) return;
        if (evt && typeof evt.button === 'number' && evt.button !== 0) return;

        const href = link.getAttribute('href') || '';
        const hash = samePageHashFromHref(href);
        if (!hash) return;
        const targetId = decodeURIComponent(hash.slice(1));
        const target = document.getElementById(targetId);
        if (!target) return;
        const isJumpPanelLink = Boolean(link.closest('.jump-panel'));
        evt.preventDefault();
        smoothScrollToTarget(target, {
          jumpPanel: isJumpPanelLink,
          reducedMotion: prefersReducedMotion()
        });
        try {
          history.pushState(null, '', currentHashUrl(hash));
        } catch {}
      });
    });
  }

  function initProjectDemoTabs(root = document) {
    const shells = $$('[data-demo-tabs="true"]', root);
    if (!shells.length) return;

    shells.forEach((shell) => {
      if (shell.dataset.demoTabsBound === 'yes') return;
      const tabs = $$('[role="tab"]', shell);
      const panels = $$('[role="tabpanel"]', shell);
      if (tabs.length < 2 || panels.length < 2) return;
      shell.dataset.demoTabsBound = 'yes';

      const panelById = new Map(
        panels
          .map((panel) => [panel.id, panel])
          .filter(([id]) => Boolean(id))
      );

      const getPanelForTab = (tab) => {
        if (!tab) return null;
        const panelId = tab.getAttribute('aria-controls');
        if (!panelId) return null;
        return panelById.get(panelId) || document.getElementById(panelId);
      };

      const loadPanelIframes = (panel) => {
        if (!panel) return;
        $$('iframe[data-src]', panel).forEach((iframe) => {
          if (!iframe || iframe.getAttribute('src')) return;
          const dataSrc = iframe.getAttribute('data-src');
          if (!dataSrc) return;
          iframe.setAttribute('src', dataSrc);
          iframe.removeAttribute('data-src');
        });
      };

      const setActiveTab = (nextTab, { focus = false } = {}) => {
        if (!nextTab) return;
        const nextPanel = getPanelForTab(nextTab);
        if (!nextPanel) return;
        if (focus) nextTab.focus();
        if (nextTab.getAttribute('aria-selected') === 'true' && !nextPanel.hidden) {
          loadPanelIframes(nextPanel);
          return;
        }

        const update = () => {
          tabs.forEach((tab) => {
            const active = tab === nextTab;
            tab.classList.toggle('is-active', active);
            tab.setAttribute('aria-selected', String(active));
            if (active) {
              tab.removeAttribute('tabindex');
            } else {
              tab.setAttribute('tabindex', '-1');
            }
          });

          panels.forEach((panel) => {
            const active = panel === nextPanel;
            panel.classList.toggle('is-active', active);
            panel.hidden = !active;
          });

          loadPanelIframes(nextPanel);
        };
        const container = shell.querySelector('.project-demo-panels') || nextPanel.parentElement;
        if (window.SiteMotion && container) {
          window.SiteMotion.swap(container, update, { duration: '--motion-fast' });
        } else {
          update();
        }
      };

      tabs.forEach((tab) => {
        on(tab, 'click', () => setActiveTab(tab));
        on(tab, 'keydown', (event) => {
          const key = event?.key;
          if (!key) return;
          if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(key)) return;
          event.preventDefault();
          const currentIndex = tabs.indexOf(tab);
          if (currentIndex === -1) return;
          const lastIndex = tabs.length - 1;
          const nextIndex = (() => {
            if (key === 'Home') return 0;
            if (key === 'End') return lastIndex;
            if (key === 'ArrowLeft') return currentIndex === 0 ? lastIndex : currentIndex - 1;
            return currentIndex === lastIndex ? 0 : currentIndex + 1;
          })();
          const nextTab = tabs[nextIndex];
          setActiveTab(nextTab, { focus: true });
        });
      });

      on(shell, 'click', (event) => {
        const trigger = event.target.closest('[data-demo-tabs-open="demo"]');
        if (!trigger) return;
        const demoTab = tabs.find((tab) => tab.textContent.trim().toLowerCase() === 'demo') || tabs[1];
        setActiveTab(demoTab, { focus: true });
      });
    });
  }

  const responsiveDisclosureMedia = typeof window.matchMedia === 'function'
    ? window.matchMedia('(max-width: 768px)')
    : null;
  let responsiveDisclosureMediaBound = false;
  const responsiveDisclosureStates = new WeakMap();

  function prepareResponsiveDisclosure(details) {
    let state = responsiveDisclosureStates.get(details);
    if (state) return state;
    const summary = details.querySelector(':scope > summary');
    if (!summary) return null;
    const content = document.createElement('div');
    content.className = 'site-disclosure-content';
    content.dataset.disclosureContent = 'true';
    [...details.childNodes].filter((node) => node !== summary).forEach((node) => content.appendChild(node));
    details.appendChild(content);
    details.dataset.disclosureMotionReady = 'true';
    state = { content, expanded: details.open, summary };
    responsiveDisclosureStates.set(details, state);

    on(summary, 'click', (event) => {
      if (event.defaultPrevented) return;
      // Native summary activation handles pointer, Enter, and Space consistently.
      event.preventDefault();
      if (!responsiveDisclosureMedia?.matches) return;
      const expanded = !state.expanded;
      state.expanded = expanded;
      details.dataset.disclosureExpanded = String(expanded);
      summary.setAttribute('aria-expanded', String(expanded));
      content.inert = !expanded;
      details.open = true;
      const complete = () => {
        if (state.expanded === expanded) details.open = expanded;
      };
      if (window.SiteMotion) {
        window.SiteMotion.height(content, expanded, { duration: '--motion-slow', onFinish: complete });
      } else {
        content.hidden = !expanded;
        complete();
      }
    });
    return state;
  }

  function enhanceWorkExperienceDisclosures(root = document) {
    $$('.work-card:not([data-work-disclosure-ready="true"])', root).forEach((card) => {
      const list = card.querySelector(':scope > .work-highlights');
      const firstItem = list?.querySelector(':scope > li');
      if (!list || !firstItem) return;

      const primary = document.createElement('p');
      primary.className = 'work-primary-highlight';
      primary.textContent = firstItem.textContent.trim();
      firstItem.remove();
      list.before(primary);

      if (list.children.length) {
        const details = document.createElement('details');
        details.className = 'work-details';
        details.dataset.projectMobileDisclosure = 'true';
        const summary = document.createElement('summary');
        summary.textContent = 'More role highlights';
        list.before(details);
        details.append(summary, list);
      } else {
        list.remove();
      }
      card.dataset.workDisclosureReady = 'true';
    });
  }

  function syncResponsiveDisclosures(root = document) {
    const viewport = responsiveDisclosureMedia?.matches ? 'mobile' : 'desktop';
    $$('[data-project-mobile-disclosure]', root).forEach((details) => {
      if (!(details instanceof HTMLDetailsElement)) return;
      const state = prepareResponsiveDisclosure(details);
      if (!state) return;
      if (details.dataset.responsiveDisclosureViewport === viewport) return;
      window.SiteMotion?.finish(state.content);
      const expanded = viewport === 'desktop';
      state.expanded = expanded;
      state.content.hidden = !expanded;
      state.content.inert = !expanded;
      state.summary.setAttribute('aria-expanded', String(expanded));
      details.dataset.disclosureExpanded = String(expanded);
      details.open = expanded;
      details.dataset.responsiveDisclosureViewport = viewport;
    });
  }

  function initResponsiveDisclosures(root = document) {
    enhanceWorkExperienceDisclosures(root);
    syncResponsiveDisclosures(root);
    if (responsiveDisclosureMediaBound || !responsiveDisclosureMedia) return;
    const sync = () => syncResponsiveDisclosures(document);
    if (typeof responsiveDisclosureMedia.addEventListener === 'function') {
      responsiveDisclosureMedia.addEventListener('change', sync);
    } else if (typeof responsiveDisclosureMedia.addListener === 'function') {
      responsiveDisclosureMedia.addListener(sync);
    }
    responsiveDisclosureMediaBound = true;
  }

/* @site-config:content-sections */

  function initCookieSettingsButton(){
    if (!document || !document.body || typeof document.createElement !== 'function') return;
    try {
      if (window.self !== window.top) return;
    } catch {
      return;
    }
    $$('[data-cookie-settings]').forEach((host) => {
      host.remove();
    });
  }

  initCookieSettingsButton();

  // ---- Global modal close handlers (X button and backdrop) ----
  document.addEventListener('click', (e) => {
    // 1) Close when X is clicked
    const closeBtn = e.target.closest('.modal-close');
    if (closeBtn) {
      const modal = closeBtn.closest('.modal');
      if (modal && modal.id === CONTACT_MODAL_ID) return;
      e.preventDefault();
      if (modal) {
        const id = modal.id?.replace(/-modal$/, '') || modal.id || 'modal';
        window.closeModal && window.closeModal(id);
      }
      return;
    }
    // 2) Close when clicking the backdrop (outside modal-content)
    const backdrop = e.target.closest('.modal');
    const insideContent = e.target.closest('.modal-content');
    if (backdrop && !insideContent) {
      if (backdrop.id === CONTACT_MODAL_ID) return;
      const id = backdrop.id?.replace(/-modal$/, '') || backdrop.id || 'modal';
      window.closeModal && window.closeModal(id);
    }
  });

  const PROJECT_EMBED_MIN_HEIGHT_PX = 360;
  const PROJECT_EMBED_RESIZE_TYPE_RE = /(?:^portfolio-demo:resize$|-demo-resize$)/;

  const projectEmbedForFrame = (ifr) => (
    ifr ? ifr.closest('.project-embed') : null
  );

/* @site-config:embed-fit */

  const readPositiveNumber = (value, fallback) => {
    const numeric = Number(value);
    return Number.isFinite(numeric) && numeric > 0 ? numeric : fallback;
  };

  const projectEmbedHeightLimits = (ifr) => {
    const embed = projectEmbedForFrame(ifr);
    const min = readPositiveNumber(embed?.dataset?.embedMinHeight, PROJECT_EMBED_MIN_HEIGHT_PX);
    // Content demos share the page's scroll viewport unless a project explicitly
    // opts into its own bounded workspace.
    const max = readPositiveNumber(embed?.dataset?.embedMaxHeight, Infinity);
    return {
      min: Math.max(1, Math.floor(min)),
      max: Math.max(Math.floor(min), Math.floor(max))
    };
  };

  const shouldAutoResizeProjectEmbed = (ifr) => (
    !!ifr && projectEmbedFit(ifr) === 'content'
  );

  const setProjectEmbedIframeHeight = (ifr, height) => {
    if (!shouldAutoResizeProjectEmbed(ifr)) return;
    if (!Number.isFinite(height) || height <= 0) return;
    const { min, max } = projectEmbedHeightLimits(ifr);
    const measured = Math.ceil(height);
    const constrained = Math.min(max, Math.max(min, measured));
    const next = `${constrained}px`;
    const embed = projectEmbedForFrame(ifr);
    const isCapped = measured > max;
    ifr.setAttribute('scrolling', isCapped ? 'auto' : 'no');
    ifr.style.overflow = isCapped ? 'auto' : 'hidden';
    if (ifr.style.height === next && embed?.style?.getPropertyValue('--project-demo-height') === next) return;
    ifr.style.height = next;
    if (embed) embed.style.setProperty('--project-demo-height', next);
  };

  const measureProjectEmbedDocumentHeight = (doc) => {
    if (!doc) return 0;
    const body = doc.body;
    const docEl = doc.documentElement;
    if (body) {
      const workspace = doc.querySelector('#demo-box, #demo-shell, #demo-card, main.card, .demo-root, main, #main');
      if (workspace) {
        const style = doc.defaultView?.getComputedStyle?.(body);
        const bottom = workspace.getBoundingClientRect().bottom + (doc.defaultView?.scrollY || 0);
        const measured = bottom + (Number.parseFloat(style?.paddingBottom || '0') || 0);
        // The root is at least as tall as its iframe; measuring it after a
        // disclosure closes would keep the previous, taller height forever.
        if (Number.isFinite(measured) && measured > 0) return measured;
      }
      let marginY = 0;
      try {
        const style = doc.defaultView?.getComputedStyle?.(body);
        const marginTop = Number.parseFloat(style?.marginTop || '0');
        const marginBottom = Number.parseFloat(style?.marginBottom || '0');
        marginY = (Number.isFinite(marginTop) ? marginTop : 0) + (Number.isFinite(marginBottom) ? marginBottom : 0);
      } catch {}
      let rectHeight = 0;
      try {
        rectHeight = body.getBoundingClientRect().height + marginY;
      } catch {}
      const bodyHeight = Math.max(
        body.scrollHeight || 0,
        body.offsetHeight || 0,
        rectHeight || 0
      );
      if (bodyHeight > 0) return bodyHeight;
    }
    if (!docEl) return 0;
    return Math.max(
      docEl.scrollHeight || 0,
      docEl.offsetHeight || 0
    );
  };

/* @site-config:embed-sizing */

  const resizeProjectEmbedIframe = (ifr) => {
    if (projectEmbedFit(ifr) === 'viewport') {
      resizeViewportProjectEmbed(ifr);
      return;
    }
    if (!shouldAutoResizeProjectEmbed(ifr)) return;
    try {
      const doc = ifr.contentDocument || ifr.contentWindow?.document;
      if (!doc) return;
      const height = measureProjectEmbedDocumentHeight(doc);
      setProjectEmbedIframeHeight(ifr, height);
    } catch {}
  };

  const observeProjectEmbedIframe = (ifr) => {
    const contentFit = shouldAutoResizeProjectEmbed(ifr);
    const viewportFit = projectEmbedFit(ifr) === 'viewport';
    if (!contentFit && !viewportFit) return;
    if (typeof ResizeObserver !== 'function') return;

    try {
      if (ifr._projectEmbedResizeObserver) {
        ifr._projectEmbedResizeObserver.disconnect();
      }
    } catch {}
    ifr._projectEmbedResizeObserver = null;

    let targets = [];
    if (viewportFit) {
      targets = [ifr.closest('.site-frame__viewport'), ifr.closest('.project-demo-shell')?.querySelector('.project-demo-header')];
    } else {
      let doc = null;
      try { doc = ifr.contentDocument || ifr.contentWindow?.document; } catch {}
      if (!doc) return;
      targets = [doc.documentElement, doc.body];
    }

    const scheduleResize = () => {
      if (ifr._projectEmbedResizeScheduled) return;
      ifr._projectEmbedResizeScheduled = true;
      ifr._projectEmbedResizeFrame = requestAnimationFrame(() => {
        ifr._projectEmbedResizeScheduled = false;
        ifr._projectEmbedResizeFrame = 0;
        if (ifr._resizeBound) resizeProjectEmbedIframe(ifr);
      });
    };

    const ro = new ResizeObserver(scheduleResize);
    targets.filter(Boolean).forEach((target) => { try { ro.observe(target); } catch {} });
    ifr._projectEmbedResizeObserver = ro;
    scheduleResize();
  };

  // Keep work only for the lifetime of the current same-origin demo document.
  const activeDemoDocuments = new WeakSet();
  const rememberDemoInteraction = (event) => activeDemoDocuments.add(event.currentTarget);
  const watchDemoInteraction = (ifr) => {
    if (!shouldAutoResizeProjectEmbed(ifr)) return;
    const doc = ifr.contentDocument;
    if (!doc || !ifr.getAttribute('src')) return;
    for (const type of ['pointerdown', 'keydown', 'input', 'click']) {
      doc.addEventListener(type, rememberDemoInteraction, { capture: true, once: true });
    }
  };

  const bindProjectEmbedResize = (root = document) => {
    root.querySelectorAll('.project-embed-frame').forEach((ifr) => {
      if (ifr._resizeBound) return;
      ifr._resizeBound = true;
      if (!shouldAutoResizeProjectEmbed(ifr) && projectEmbedFit(ifr) !== 'viewport') {
        ifr.setAttribute('scrolling', 'auto');
        ifr.style.removeProperty('overflow');
        return;
      }
      ifr.setAttribute('scrolling', shouldAutoResizeProjectEmbed(ifr) ? 'no' : 'auto');
      ifr.style.overflow = shouldAutoResizeProjectEmbed(ifr) ? 'hidden' : 'auto';
      const handleLoad = () => {
        watchDemoInteraction(ifr);
        (ifr._projectEmbedResizeTimers || []).forEach((timer) => clearTimeout(timer));
        resizeProjectEmbedIframe(ifr);
        ifr._projectEmbedResizeTimers = [50, 350, 1000].map((delay) => (
          setTimeout(() => resizeProjectEmbedIframe(ifr), delay)
        ));
        observeProjectEmbedIframe(ifr);
      };
      ifr._projectEmbedLoadHandler = handleLoad;
      ifr.addEventListener('load', handleLoad);
      watchDemoInteraction(ifr);
      resizeProjectEmbedIframe(ifr);
      observeProjectEmbedIframe(ifr);
    });
  };

  const projectEmbedMobileMedia = typeof window.matchMedia === 'function'
    ? window.matchMedia('(max-width: 959px), (max-height: 619px)')
    : null;

  const syncProjectEmbedLoading = (root = document) => {
    root.querySelectorAll('.project-embed[data-embed-fit="content"] .project-embed-frame, .project-embed[data-embed-fit="dashboard"] .project-embed-frame').forEach((ifr) => {
      let currentSrc = ifr.getAttribute('src');
      const deferredSrc = ifr.getAttribute('data-src');
      const embed = projectEmbedForFrame(ifr);
      const embedStyle = embed ? window.getComputedStyle(embed) : null;
      const contentDemo = shouldAutoResizeProjectEmbed(ifr);
      const useLaunchCard = contentDemo
        ? projectEmbedMobileMedia?.matches === true
        : !embed || embedStyle.display === 'none' || embed.getBoundingClientRect().width <= 0;

      if (useLaunchCard) {
        // Untouched embeds stay deferred. Removing an active iframe's src
        // would discard its live canvas, form entries and results on resize.
        if (currentSrc && !(contentDemo && activeDemoDocuments.has(ifr.contentDocument))) {
          ifr.setAttribute('data-src', currentSrc);
          ifr.removeAttribute('src');
        }
        ifr.style.removeProperty('height');
        embed?.style?.removeProperty('--project-demo-height');
        try { ifr._projectEmbedResizeObserver?.disconnect(); } catch {}
        ifr._projectEmbedResizeObserver = null;
        return;
      }

      const dashboardDefaultSrc = ifr.getAttribute('data-dashboard-default-src');
      if (dashboardDefaultSrc) {
        // The viewport selects the device layout; a laptop's narrower project
        // panel must not force Tableau's Phone layout. Scale the authored desktop
        // canvas to fit without changing its native iframe dimensions or state.
        const device = embedStyle.getPropertyValue('--project-tableau-device').trim() === 'phone' ? 'phone' : 'desktop';
        if (device === 'desktop') {
          const available = embed.clientWidth - (parseFloat(embedStyle.paddingLeft) || 0) - (parseFloat(embedStyle.paddingRight) || 0);
          embed.style.setProperty('--project-tableau-scale', String(Math.min(1, available / 1200)));
        } else {
          embed.style.removeProperty('--project-tableau-scale');
        }
        const width = ifr.clientWidth;
        clearTimeout(ifr._projectDashboardResizeTimer);
        ifr._projectDashboardResizeTimer = 0;
        const loadDashboard = (source) => {
          const url = new URL(source, document.baseURI);
          url.searchParams.set(':device', device);
          ifr._projectDashboardWidth = ifr.clientWidth;
          ifr.setAttribute('data-dashboard-device', device);
          ifr.setAttribute('src', url.href);
          ifr.removeAttribute('data-src');
          return url.href;
        };
        const deviceChanged = ifr.getAttribute('data-dashboard-device') !== device;
        if (!currentSrc) {
          currentSrc = loadDashboard(dashboardDefaultSrc);
        } else if (deviceChanged || (device === 'phone' && width !== ifr._projectDashboardWidth)) {
          ifr._projectDashboardResizeTimer = setTimeout(() => {
            ifr._projectDashboardResizeTimer = 0;
            if (ifr.isConnected && ifr._projectEmbedLoadingBound) {
              loadDashboard(deviceChanged ? dashboardDefaultSrc : (ifr.getAttribute('src') || dashboardDefaultSrc));
            }
          }, 200);
        }
      }

      if (!currentSrc && deferredSrc) {
        ifr.setAttribute('src', deferredSrc);
        ifr.removeAttribute('data-src');
      }
      if (contentDemo && !ifr._projectEmbedResizeObserver) {
        resizeProjectEmbedIframe(ifr);
        observeProjectEmbedIframe(ifr);
      }
    });
  };

  const bindProjectEmbedLoading = (root = document) => {
    root.querySelectorAll('.project-embed[data-embed-fit="dashboard"] .project-embed-frame').forEach((ifr) => {
      if (ifr._projectEmbedLoadingBound || typeof ResizeObserver !== 'function') return;
      const shell = ifr.closest('.project-demo-shell');
      if (!shell) return;
      ifr._projectEmbedLoadingBound = true;
      const observer = new ResizeObserver(() => {
        if (ifr._projectEmbedLoadingFrame) return;
        ifr._projectEmbedLoadingFrame = requestAnimationFrame(() => {
          ifr._projectEmbedLoadingFrame = 0;
          if (ifr._projectEmbedLoadingBound) syncProjectEmbedLoading(shell);
        });
      });
      observer.observe(shell);
      ifr._projectEmbedLoadingObserver = observer;
    });
  };

  // Content-fit iframes measure themselves; use the host viewport for drawing
  // density so a shorter canvas cannot recursively shrink its own breakpoint.
/* @site-config:drawing-density */

  const bindDrawingDemoDensity = (root = document) => {
    root.querySelectorAll('.project-embed-frame, .project-demo-wrapper-iframe').forEach((ifr) => {
      if (!ifr._drawingDensityHandler) {
        ifr._drawingDensityHandler = () => syncDrawingDemoDensity(ifr);
        ifr.addEventListener('load', ifr._drawingDensityHandler);
      }
      syncDrawingDemoDensity(ifr);
    });
  };

  const initProjectEmbeds = (root = document) => {
    bindDrawingDemoDensity(root);
    bindProjectEmbedResize(root);
    bindProjectEmbedLoading(root);
    syncProjectEmbedLoading(root);
  };

  const cleanupProjectEmbeds = (root = document) => {
    root.querySelectorAll?.('.project-embed-frame, .project-demo-wrapper-iframe').forEach((ifr) => {
      if (ifr._drawingDensityHandler) ifr.removeEventListener('load', ifr._drawingDensityHandler);
      ifr._drawingDensityHandler = null;
    });
    root.querySelectorAll?.('.project-embed-frame').forEach((ifr) => {
      try { ifr._projectEmbedResizeObserver?.disconnect(); } catch {}
      ifr._projectEmbedResizeObserver = null;
      if (ifr._projectEmbedResizeFrame) cancelAnimationFrame(ifr._projectEmbedResizeFrame);
      ifr._projectEmbedResizeFrame = 0;
      ifr._projectEmbedResizeScheduled = false;
      (ifr._projectEmbedResizeTimers || []).forEach((timer) => clearTimeout(timer));
      ifr._projectEmbedResizeTimers = [];
      if (ifr._projectEmbedLoadHandler) {
        ifr.removeEventListener('load', ifr._projectEmbedLoadHandler);
      }
      ifr._projectEmbedLoadHandler = null;
      ifr._resizeBound = false;
      try { ifr._projectEmbedLoadingObserver?.disconnect(); } catch {}
      if (ifr._projectEmbedLoadingFrame) cancelAnimationFrame(ifr._projectEmbedLoadingFrame);
      ifr._projectEmbedLoadingObserver = null;
      ifr._projectEmbedLoadingFrame = 0;
      ifr._projectEmbedLoadingBound = false;
      clearTimeout(ifr._projectDashboardResizeTimer);
      ifr._projectDashboardResizeTimer = 0;
      ifr._projectDashboardWidth = 0;
    });
  };

  const resetPersonalProjectDetailScroll = () => {
    if (window.location.hash) return;
    if (!document.body.matches(
      '.personal-accordion-page[data-personal-category="projects"][data-personal-accordion-view="detail"]'
    )) return;
    const navigation = typeof window.performance?.getEntriesByType === 'function'
      ? window.performance.getEntriesByType('navigation')[0]
      : null;
    if (navigation?.type === 'back_forward') return;
    const content = document.querySelector('[data-personal-detail-content]');
    if (!content) return;
    content.scrollTop = 0;
    requestAnimationFrame(() => {
      content.scrollTop = 0;
    });
  };

  document.addEventListener('DOMContentLoaded', resetPersonalProjectDetailScroll);
  document.addEventListener('DOMContentLoaded', () => initProjectEmbeds());
  window.addEventListener('load', resetPersonalProjectDetailScroll);
  window.addEventListener('load', () => initProjectEmbeds());
  if (projectEmbedMobileMedia) {
    if (typeof projectEmbedMobileMedia.addEventListener === 'function') {
      projectEmbedMobileMedia.addEventListener('change', () => syncProjectEmbedLoading());
    } else if (typeof projectEmbedMobileMedia.addListener === 'function') {
      projectEmbedMobileMedia.addListener(() => syncProjectEmbedLoading());
    }
  }
  const resizeViewportProjectEmbeds = () => {
    document.querySelectorAll('.project-embed[data-embed-fit="viewport"] .project-embed-frame')
      .forEach(resizeViewportProjectEmbed);
  };
  window.addEventListener('resize', () => {
    document.querySelectorAll('.project-embed-frame, .project-demo-wrapper-iframe').forEach(syncDrawingDemoDensity);
    syncProjectEmbedLoading();
    resizeViewportProjectEmbeds();
  });
  window.visualViewport?.addEventListener('resize', resizeViewportProjectEmbeds);
  window.addEventListener('message', (event) => {
    if (event.origin && event.origin !== window.location.origin) return;
    const data = event && event.data || {};
    const type = typeof data?.type === 'string' ? data.type : '';
    if (!PROJECT_EMBED_RESIZE_TYPE_RE.test(type)) return;
    const ifrs = document.querySelectorAll('.project-embed-frame');
    for (const ifr of ifrs) {
      if (ifr.contentWindow === event.source) {
        if (!shouldAutoResizeProjectEmbed(ifr) && projectEmbedFit(ifr) !== 'viewport') break;
        // The sender's root may still contain the previous iframe height.
        // Re-measure the actual same-origin workspace after each update.
        resizeProjectEmbedIframe(ifr);
        break;
      }
    }
  });
  document.addEventListener('site:route-unmounted', (event) => {
    if (typeof activeSmoothScrollCancel === 'function') activeSmoothScrollCancel();
    const root = event.detail?.root || document;
    root.querySelectorAll?.('[data-disclosure-content], .project-demo-panels').forEach((element) => {
      window.SiteMotion?.finish(element);
    });
    cleanupProjectEmbeds(root);
  });
  document.addEventListener('site:route-mounted', (event) => {
    initCookieSettingsButton();
    initProjectEmbeds(event.detail?.root || document);
  });

  const mountSharedContent = (context) => {
    window.SiteRealm?.sync({ url: context.url });
    // The viewport observer belongs to the shared service, not the first route
    // that happens to contain a disclosure.
    initResponsiveDisclosures(context.root);
    const initialize = () => initializeRouteContent(context.root);
    if (window.SiteRoutes?.runInScope) window.SiteRoutes.runInScope(context.id, initialize);
    else initialize();
    context.cleanup(() => cleanupProjectEmbeds(context.root));
  };
  const preloadSharedContent = async (module, context = {}) => {
    const root = context.document || context.root;
    if (module === 'portfolio:workbench') {
      await ensurePortfolioScripts(root?.body?.dataset.page || 'portfolio');
    } else if (module === 'contact:contact') {
      if (!window.SiteContact) await ensureContactScript();
    } else if (module === 'search:search') {
      if (!window.SiteSearch) await loadScriptOnce('js/search/site-search.js');
      await window.SiteSearch?.preload(context);
    } else if (module === 'page:content') {
      if (root?.querySelector('[data-project-image-comparison]') && !window.ProjectImageComparisons) {
        await loadScriptOnce('js/portfolio/project-image-comparison.js');
      }
    }
  };
  window.SiteContent = Object.freeze({ mount: mountSharedContent, preload: preloadSharedContent });
  if (window.SiteRoutes?.register) {
    window.SiteRoutes.register('page:content', {
      preload(context) { return preloadSharedContent('page:content', context); },
      async mount(context) {
        mountSharedContent(context);
        if (context.root.querySelector('[data-project-image-comparison]')) {
          if (!window.ProjectImageComparisons) await loadScriptOnce('js/portfolio/project-image-comparison.js');
          if (!context.signal.aborted) context.cleanup(window.ProjectImageComparisons.mount(context.root));
        }
      }
    });
    window.SiteRoutes.register('portfolio:workbench', {
      preload(context) { return preloadSharedContent('portfolio:workbench', context); },
      async mount(context) {
        mountSharedContent(context);
        await ensurePortfolioScripts(document.body?.dataset.page || 'portfolio');
        if (context.signal.aborted) return;
        window.buildPortfolioWorkbench?.(context.root, { stateKey: String(context.url) });
        context.cleanup(() => window.disposePortfolioWorkbench?.(context.root));
      }
    });
    window.SiteRoutes.register('contact:contact', {
      preload(context) { return preloadSharedContent('contact:contact', context); },
      async mount(context) {
        mountSharedContent(context);
        await ensureContactScript();
        if (context.signal.aborted) return;
        const controller = window.initializeContactModal?.(context.root);
        if (controller) context.cleanup(() => controller.dispose());
      },
      beforeLeave() { return window.SiteContact?.canLeave() !== false; }
    });
    window.SiteRoutes.register('search:search', {
      preload(context) { return preloadSharedContent('search:search', context); },
      async mount(context) {
        mountSharedContent(context);
        await loadScriptOnce('js/search/site-search.js');
        if (context.signal.aborted) return;
        await window.SiteSearch?.mount(context)?.ready;
      }
    });
  }
})();
