  const setupProfessionalJumpRail = (panel, links) => {
    const isProfessionalPage = document.body?.matches('[data-page="analytics"], [data-page="data-science"], [data-page="tourism"]');
    if (!isProfessionalPage || !panel || !links.length) return null;

    let track = panel.querySelector('[data-jump-rail-track]');
    let previousButton = panel.querySelector('[data-jump-rail-step="previous"]');
    let nextButton = panel.querySelector('[data-jump-rail-step="next"]');

    if (!track) {
      track = document.createElement('div');
      track.className = 'jump-panel-track';
      track.dataset.jumpRailTrack = 'true';
      track.id = `${panel.id || 'jump-panel'}-track`;
      panel.insertBefore(track, links[0]);
      links.forEach((link) => track.appendChild(link));
    }

    const createStepButton = (direction, label, path) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `jump-panel-step jump-panel-step--${direction}`;
      button.dataset.jumpRailStep = direction;
      button.setAttribute('aria-label', label);
      button.setAttribute('aria-controls', track.id);
      button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"></path></svg>`;
      return button;
    };

    if (!previousButton) {
      previousButton = createStepButton('previous', 'Show previous section links', 'm15 18-6-6 6-6');
      panel.insertBefore(previousButton, track);
    }
    if (!nextButton) {
      nextButton = createStepButton('next', 'Show next section links', 'm9 18 6-6-6-6');
      track.insertAdjacentElement('afterend', nextButton);
    }

    const prefersReducedMotion = () => {
      try {
        return Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
      } catch {
        return false;
      }
    };
    const getMaxScroll = () => Math.max(0, track.scrollWidth - track.clientWidth);
    const scrollTrackTo = (left) => {
      const nextLeft = Math.min(getMaxScroll(), Math.max(0, left));
      try {
        track.scrollTo({ left: nextLeft, behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
      } catch {
        track.scrollLeft = nextLeft;
      }
    };
    const updateControls = () => {
      const maxScroll = getMaxScroll();
      const hasOverflow = maxScroll > 2;
      const canScrollPrevious = hasOverflow && track.scrollLeft > 2;
      const canScrollNext = hasOverflow && track.scrollLeft < maxScroll - 2;
      previousButton.disabled = !canScrollPrevious;
      nextButton.disabled = !canScrollNext;
      panel.classList.toggle('has-overflow', hasOverflow);
      panel.classList.toggle('can-scroll-prev', canScrollPrevious);
      panel.classList.toggle('can-scroll-next', canScrollNext);
    };
    const centerLink = (link) => {
      if (!link || getMaxScroll() <= 2) {
        updateControls();
        return;
      }
      const left = link.offsetLeft - ((track.clientWidth - link.offsetWidth) / 2);
      scrollTrackTo(left);
      requestAnimationFrame(updateControls);
    };
    const stepTrack = (direction) => {
      const center = track.scrollLeft + (track.clientWidth / 2);
      const centers = links.map((link) => ({
        link,
        center: link.offsetLeft + (link.offsetWidth / 2)
      }));
      const currentIndex = centers.reduce((bestIndex, entry, index) => (
        Math.abs(entry.center - center) < Math.abs(centers[bestIndex].center - center)
          ? index
          : bestIndex
      ), 0);
      const targetIndex = Math.min(
        centers.length - 1,
        Math.max(0, currentIndex + (direction > 0 ? 1 : -1))
      );
      const target = centers[targetIndex];
      if (target) centerLink(target.link);
    };

    if (panel.dataset.jumpRailControlsBound !== 'yes') {
      panel.dataset.jumpRailControlsBound = 'yes';
      previousButton.addEventListener('click', () => stepTrack(-1));
      nextButton.addEventListener('click', () => stepTrack(1));
      track.addEventListener('scroll', updateControls, { passive: true });
    }
    requestAnimationFrame(updateControls);
    return { centerLink, updateControls };
  };

  function initJumpPanelSpy(root = document){
    const panel = root.querySelector('.jump-panel');
    if (!panel) return;
    const isStoryRail = panel.dataset.storyRail === 'true';
    const storyMain = isStoryRail ? (panel.closest('main') || document.getElementById('main')) : null;
    const storyOrigin = storyMain?.querySelector('.hero-identity') || null;
    const links = $$('.jump-panel-link', panel);
    const railControls = setupProfessionalJumpRail(panel, links);
    const hideBtn = panel.querySelector('[data-jump-hide]');
    const showBtn = document.querySelector('[data-jump-show]');
    if (!links.length) return;
    if (panel.dataset.jumpPanelSpyBound === 'yes') return;
    panel.dataset.jumpPanelSpyBound = 'yes';
    const focusables = [...links];
    if (hideBtn) focusables.push(hideBtn);
    const items = links.map((link) => {
      const href = link.getAttribute('href') || '';
      const hash = samePageHashFromHref(href);
      if (!hash) return null;
      let id = hash.slice(1);
      try {
        id = decodeURIComponent(id);
      } catch {}
      const target = document.getElementById(id);
      if (!target) return null;
      return { id, link, target };
    }).filter(Boolean);
    if (!items.length) return;

    let activeId = null;
    let ticking = false;
    let manualOverrideId = null;
    let storyStartY = 0;
    let storyEndY = 0;
    let storyMeasureToken = 0;
    let storyAnimationsReady = false;
    let storyRenderedFill = 0;
    let storyTargetIndex = -1;
    let storyAnimationFrame = 0;
    let storyAnimationToken = 0;
    let storyOriginConfirmTimer = 0;
    let storyLastScrollY = window.scrollY || window.pageYOffset || 0;
    let storyInitialized = false;
    let storyInputIntent = false;
    const STORY_FIRST_ACTIVATE_RATIO = .60;
    const STORY_ACTIVATE_RATIO = .70;
    const STORY_FIRST_RETRACT_RATIO = .64;
    const STORY_RETRACT_RATIO = .78;
    const STORY_STEP_DURATION_MS = 620;
    const STORY_MAX_DURATION_MS = 850;
    const storyMotionQuery = typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)')
      : null;

    const prefersReducedStoryMotion = () => Boolean(storyMotionQuery?.matches);
    const clearStoryOriginConfirmation = () => {
      if (!storyOrigin) return;
      if (storyOriginConfirmTimer) {
        window.clearTimeout(storyOriginConfirmTimer);
        storyOriginConfirmTimer = 0;
      }
      storyOrigin.classList.remove('story-node-confirm');
    };
    const renderStoryOriginState = (isComplete, { confirm = true } = {}) => {
      if (!storyOrigin) return;
      const wasComplete = storyOrigin.classList.contains('is-story-complete');
      storyOrigin.classList.toggle('is-story-active', !isComplete);
      storyOrigin.classList.toggle('is-story-complete', isComplete);
      if (!isComplete) {
        clearStoryOriginConfirmation();
        return;
      }
      if (
        !wasComplete &&
        confirm &&
        storyAnimationsReady &&
        !prefersReducedStoryMotion()
      ) {
        clearStoryOriginConfirmation();
        storyOrigin.classList.add('story-node-confirm');
        storyOriginConfirmTimer = window.setTimeout(() => {
          clearStoryOriginConfirmation();
        }, 420);
      }
    };
    const storyScrollKeys = new Set([
      'ArrowDown',
      'ArrowUp',
      'End',
      'Home',
      'PageDown',
      'PageUp',
      ' ',
      'Spacebar'
    ]);
    const markStoryInputIntent = (event) => {
      if (event?.type === 'keydown' && !storyScrollKeys.has(event.key)) return;
      storyInputIntent = true;
    };

    const getNavOffset = () => {
      if (typeof window.getNavOffset === 'function') {
        return window.getNavOffset();
      }
      return 72;
    };

    const setActive = (id) => {
      const activeIndex = items.findIndex((item) => item.id === id);
      items.forEach((item) => {
        const isActive = item.id === id;
        item.link.classList.toggle('is-active', isActive);
        item.link.classList.toggle('is-complete', activeIndex >= 0 && items.indexOf(item) < activeIndex);
        if (isStoryRail) {
          item.target.classList.toggle('is-current', isActive);
          item.target.classList.toggle('is-complete', activeIndex >= 0 && items.indexOf(item) < activeIndex);
        }
        if (isActive) {
          item.link.setAttribute('aria-current', 'location');
        } else {
          item.link.removeAttribute('aria-current');
        }
      });
      const activeItem = activeIndex >= 0 ? items[activeIndex] : null;
      if (activeItem) railControls?.centerLink(activeItem.link);
      railControls?.updateControls();
    };

    const remapStoryFill = (fill, previousStops, nextStops) => {
      const oldBreakpoints = [0, ...previousStops];
      const newBreakpoints = [0, ...nextStops];
      if (oldBreakpoints.length !== newBreakpoints.length || oldBreakpoints.length < 2) {
        return fill;
      }
      for (let index = 0; index < oldBreakpoints.length - 1; index += 1) {
        const oldStart = oldBreakpoints[index];
        const oldEnd = oldBreakpoints[index + 1];
        if (fill > oldEnd && index < oldBreakpoints.length - 2) continue;
        const span = Math.max(1, oldEnd - oldStart);
        const progress = Math.min(1, Math.max(0, (fill - oldStart) / span));
        const newStart = newBreakpoints[index];
        const newEnd = newBreakpoints[index + 1];
        return newStart + ((newEnd - newStart) * progress);
      }
      return newBreakpoints[newBreakpoints.length - 1];
    };

    const measureStoryRail = () => {
      if (!isStoryRail) return;
      const main = panel.closest('main') || document.getElementById('main');
      if (!main) return;
      const previousStops = items.map((item) => (
        Number.isFinite(item.storyStopY) ? Math.max(0, item.storyStopY - storyStartY) : 0
      ));
      const previousFill = storyRenderedFill;
      const hadStoryGeometry = storyInitialized && storyEndY > storyStartY;
      const scrollTop = window.scrollY || window.pageYOffset || 0;
      const mainTop = main.getBoundingClientRect().top + scrollTop;
      const heroIdentity = main.querySelector('.hero-identity');
      const heroOrigin = heroIdentity || main.querySelector('.hero h1');
      const heroOriginRect = heroOrigin?.getBoundingClientRect();
      const heroWrapper = main.querySelector('.hero.hero--default > .wrapper');
      const panelRect = panel.getBoundingClientRect();
      const panelStyle = window.getComputedStyle(panel);
      const storyRailOffset = Number.parseFloat(panelStyle.getPropertyValue('--story-rail-x')) || 23;
      const storyOriginClearance = Number.parseFloat(panelStyle.getPropertyValue('--story-origin-clearance')) || 0;
      const isMobileStoryRail = window.matchMedia('(max-width: 768px)').matches;
      if (heroIdentity && heroWrapper) {
        const identityRect = heroIdentity.getBoundingClientRect();
        const wrapperRect = heroWrapper.getBoundingClientRect();
        const originY = identityRect.top - wrapperRect.top + (identityRect.height / 2);
        const railX = panelRect.left + storyRailOffset;
        const connectorWidth = Math.max(0, identityRect.left - railX);
        heroWrapper.style.setProperty('--story-hero-origin-y', `${Math.max(0, originY)}px`);
        heroIdentity.style.setProperty('--story-hero-connector-width', `${connectorWidth}px`);
      }
      const stops = items.map((item) => {
        const anchor = item.target.querySelector('[data-story-anchor]') || item.target.querySelector('h2') || item.target;
        const anchorRect = anchor.getBoundingClientRect();
        const targetRect = item.target.getBoundingClientRect();
        const stopY = anchorRect.top + (window.scrollY || window.pageYOffset || 0) - mainTop + Math.min(20, anchorRect.height / 2);
        item.storyStopY = Math.max(0, stopY);
        item.link.style.setProperty('--story-stop-y', `${Math.max(0, stopY)}px`);
        item.target.style.setProperty('--story-anchor-y', `${Math.max(0, anchorRect.top - targetRect.top + Math.min(20, anchorRect.height / 2))}px`);
        const connectorTarget = item.id === 'cta'
          ? item.target.querySelector('#cta-link')
          : null;
        if (isMobileStoryRail || connectorTarget) {
          const branchStyle = window.getComputedStyle(item.target, '::after');
          const branchLeft = Number.parseFloat(branchStyle.left) || 0;
          let connectorLeft = connectorTarget?.getBoundingClientRect().left ?? anchorRect.left;
          if (isMobileStoryRail && !connectorTarget && document.createRange) {
            const textRange = document.createRange();
            textRange.selectNodeContents(anchor);
            const textRect = textRange.getBoundingClientRect();
            if (textRect.width > 0) connectorLeft = textRect.left;
          }
          const branchGap = connectorTarget ? 0 : 4;
          const branchWidth = Math.max(0, connectorLeft - targetRect.left - branchLeft - branchGap);
          item.target.style.setProperty('--story-branch-width', `${branchWidth}px`);
        }
        return stopY;
      });
      if (!stops.length) return;
      storyStartY = heroOriginRect
        ? Math.max(0, heroOriginRect.top + scrollTop - mainTop + (heroOriginRect.height / 2) + storyOriginClearance)
        : Math.max(0, stops[0]);
      storyEndY = Math.max(storyStartY, stops[stops.length - 1]);
      panel.style.setProperty('--story-start-y', `${storyStartY}px`);
      panel.style.setProperty('--story-end-y', `${storyEndY}px`);
      panel.classList.add('is-rail-ready');
      if (hadStoryGeometry) {
        const nextStops = items.map((item) => getStoryStopDistance(items.indexOf(item)));
        const geometryChanged = nextStops.some((stop, index) => Math.abs(stop - previousStops[index]) > .5);
        if (geometryChanged) {
          const remappedFill = remapStoryFill(previousFill, previousStops, nextStops);
          renderStoryFill(remappedFill, { confirm: false });
          retargetStoryMilestone(storyTargetIndex, { force: true, confirm: false });
        }
      }
    };

    const requestStoryMeasure = () => {
      if (!isStoryRail || storyMeasureToken) return;
      storyMeasureToken = requestAnimationFrame(() => {
        storyMeasureToken = 0;
        measureStoryRail();
        requestUpdate();
      });
    };

    const clampStoryFill = (value) => Math.min(
      Math.max(0, storyEndY - storyStartY),
      Math.max(0, Number(value) || 0)
    );

    const storyEaseInOutCubic = (progress) => (
      progress < .5
        ? 4 * progress * progress * progress
        : 1 - (Math.pow((-2 * progress) + 2, 3) / 2)
    );

    const getStoryStopDistance = (index) => {
      if (index < 0) return 0;
      const stopY = Number.isFinite(items[index]?.storyStopY)
        ? items[index].storyStopY
        : storyEndY;
      return clampStoryFill(stopY - storyStartY);
    };

    const clearStoryConfirmation = (item) => {
      if (!item) return;
      if (item.storyConfirmTimer) {
        window.clearTimeout(item.storyConfirmTimer);
        item.storyConfirmTimer = 0;
      }
      item.link.classList.remove('story-node-confirm');
      item.target.classList.remove('is-segment-confirming');
    };

    const renderStoryFill = (nextFill, { confirm = true } = {}) => {
      const previousFill = storyRenderedFill;
      storyRenderedFill = clampStoryFill(nextFill);
      const fillHeadY = storyStartY + storyRenderedFill;
      const movingForward = storyRenderedFill >= previousFill;
      panel.style.setProperty('--story-fill-y', `${storyRenderedFill}px`);
      items.forEach((item) => {
        const stopY = Number.isFinite(item.storyStopY) ? item.storyStopY : storyEndY;
        const cellRamp = 120;
        const rawProgress = Math.min(1, Math.max(0, (fillHeadY - (stopY - cellRamp)) / cellRamp));
        const cellProgress = rawProgress * rawProgress * (3 - (2 * rawProgress));
        const wasComplete = item.target.classList.contains('is-segment-complete');
        const isComplete = wasComplete ? rawProgress >= .92 : rawProgress >= .999;
        item.target.style.setProperty('--story-cell-progress', cellProgress.toFixed(4));
        item.target.style.setProperty('--story-cell-fill', `${(cellProgress * 100).toFixed(2)}%`);
        item.target.style.setProperty('--story-title-opacity', (.68 + (.32 * cellProgress)).toFixed(3));
        item.target.style.setProperty('--story-title-shift', `${((1 - cellProgress) * 6).toFixed(2)}px`);
        item.target.classList.toggle('is-segment-complete', isComplete);
        item.link.classList.toggle('is-segment-complete', isComplete);
        if (isComplete) item.target.classList.add('has-revealed-cards');
        if (!isComplete) clearStoryConfirmation(item);
        if (
          !wasComplete &&
          isComplete &&
          movingForward &&
          confirm &&
          storyAnimationsReady &&
          !prefersReducedStoryMotion()
        ) {
          clearStoryConfirmation(item);
          item.link.classList.add('story-node-confirm');
          item.target.classList.add('is-segment-confirming');
          item.storyConfirmTimer = window.setTimeout(() => {
            clearStoryConfirmation(item);
          }, 420);
        }
      });
    };

    const getReachedStoryIndex = () => {
      let reachedIndex = -1;
      items.forEach((item, index) => {
        if (getStoryStopDistance(index) <= storyRenderedFill + .5) reachedIndex = index;
      });
      return reachedIndex;
    };

    const retargetStoryMilestone = (index, { immediate = false, confirm = true, force = false } = {}) => {
      if (!isStoryRail || storyEndY <= storyStartY) return;
      const numericIndex = Number(index);
      const normalizedIndex = Number.isFinite(numericIndex)
        ? Math.min(items.length - 1, Math.max(-1, numericIndex))
        : -1;
      if (!force && normalizedIndex === storyTargetIndex) return;
      const previousTargetIndex = storyTargetIndex;
      storyTargetIndex = normalizedIndex;
      renderStoryOriginState(normalizedIndex >= 0, { confirm });
      panel.dataset.storyMilestone = normalizedIndex < 0
        ? 'start'
        : String(normalizedIndex + 1).padStart(2, '0');
      const targetFill = getStoryStopDistance(normalizedIndex);
      storyAnimationToken += 1;
      const animationToken = storyAnimationToken;
      if (storyAnimationFrame) {
        cancelAnimationFrame(storyAnimationFrame);
        storyAnimationFrame = 0;
      }
      const delta = targetFill - storyRenderedFill;
      if (immediate || prefersReducedStoryMotion() || Math.abs(delta) < .5) {
        panel.dataset.storyAnimating = 'false';
        renderStoryFill(targetFill, { confirm: false });
        return;
      }
      const reachedIndex = getReachedStoryIndex();
      const crossedMilestones = Math.max(
        1,
        Math.abs(normalizedIndex - (reachedIndex >= 0 ? reachedIndex : previousTargetIndex))
      );
      const duration = Math.min(
        STORY_MAX_DURATION_MS,
        STORY_STEP_DURATION_MS + (Math.max(0, crossedMilestones - 1) * 115)
      );
      const startFill = storyRenderedFill;
      const startTime = performance.now();
      panel.dataset.storyAnimating = 'true';
      const stepStoryAnimation = (time) => {
        if (animationToken !== storyAnimationToken) return;
        const elapsed = Math.min(1, Math.max(0, (time - startTime) / duration));
        renderStoryFill(startFill + (delta * storyEaseInOutCubic(elapsed)), { confirm });
        if (elapsed < 1) {
          storyAnimationFrame = requestAnimationFrame(stepStoryAnimation);
          return;
        }
        storyAnimationFrame = 0;
        panel.dataset.storyAnimating = 'false';
        renderStoryFill(targetFill, { confirm });
      };
      storyAnimationFrame = requestAnimationFrame(stepStoryAnimation);
    };

    const resetStoryToStart = () => {
      storyInputIntent = false;
      manualOverrideId = null;
      storyLastScrollY = window.scrollY || window.pageYOffset || 0;
      items.forEach((item) => {
        clearStoryConfirmation(item);
        item.target.classList.remove('has-revealed-cards', 'is-current', 'is-complete', 'is-segment-complete');
        item.link.classList.remove('is-active', 'is-complete', 'is-segment-complete');
        item.link.removeAttribute('aria-current');
        item.target.style.setProperty('--story-cell-progress', '0');
        item.target.style.setProperty('--story-cell-fill', '0%');
        item.target.style.setProperty('--story-title-opacity', '.68');
        item.target.style.setProperty('--story-title-shift', '6px');
      });
      storyRenderedFill = 0;
      storyTargetIndex = -1;
      panel.dataset.storyMilestone = 'start';
      panel.dataset.storyAnimating = 'false';
      panel.style.setProperty('--story-fill-y', '0px');
      retargetStoryMilestone(-1, { immediate: true, confirm: false, force: true });
      activeId = null;
      setActive(null);
    };

    const getStoryAnchorTop = (item) => {
      const anchor = item?.target.querySelector('[data-story-anchor]') || item?.target;
      return anchor ? anchor.getBoundingClientRect().top : Number.POSITIVE_INFINITY;
    };

    const getStoryActivationLine = (index, viewportHeight) => (
      viewportHeight * (index === 0 ? STORY_FIRST_ACTIVATE_RATIO : STORY_ACTIVATE_RATIO)
    );

    const getStoryRetractionLine = (index, viewportHeight) => (
      viewportHeight * (index === 0 ? STORY_FIRST_RETRACT_RATIO : STORY_RETRACT_RATIO)
    );

    const resolveStoryMilestone = (direction, viewportHeight, atBottom, { initial = false } = {}) => {
      if (atBottom) return items.length - 1;
      let nextIndex = initial ? -1 : storyTargetIndex;
      if (direction > 0 || initial) {
        while (nextIndex + 1 < items.length) {
          const candidateIndex = nextIndex + 1;
          if (
            getStoryAnchorTop(items[candidateIndex]) > getStoryActivationLine(candidateIndex, viewportHeight)
          ) break;
          nextIndex += 1;
        }
      } else if (direction < 0) {
        while (
          nextIndex >= 0 &&
          getStoryAnchorTop(items[nextIndex]) > getStoryRetractionLine(nextIndex, viewportHeight)
        ) {
          nextIndex -= 1;
        }
      }
      return nextIndex;
    };

    const storyIndexFromHash = () => {
      const hash = String(window.location?.hash || '').replace(/^#/, '');
      if (!hash) return -1;
      let id = hash;
      try {
        id = decodeURIComponent(hash);
      } catch {}
      return items.findIndex((item) => item.id === id);
    };

    const initializeStoryMilestone = (scrollTop, viewportHeight, atBottom) => {
      const hashIndex = storyIndexFromHash();
      const initialIndex = hashIndex >= 0
        ? hashIndex
        : -1;
      storyInitialized = true;
      retargetStoryMilestone(initialIndex, { immediate: true, confirm: false, force: true });
      if (initialIndex < 0) {
        activeId = null;
        setActive(null);
      }
      storyLastScrollY = scrollTop;
      storyAnimationsReady = true;
      return initialIndex;
    };

    const setManualActive = (item, event) => {
      if (!item) return;
      if (event && (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)) return;
      if (event && typeof event.button === 'number' && event.button !== 0) return;
      manualOverrideId = item.id;
      if (isStoryRail) {
        const itemIndex = items.indexOf(item);
        retargetStoryMilestone(itemIndex, { immediate: prefersReducedStoryMotion() });
      }
      activeId = item.id;
      setActive(item.id);
    };

    const blurAfterPointer = (link) => {
      requestAnimationFrame(() => {
        if (document.activeElement === link) link.blur();
      });
    };

    const bindPointerBlur = (link) => {
      if (link.dataset.jumpBlur === 'yes') return;
      link.dataset.jumpBlur = 'yes';
      if ('PointerEvent' in window) {
        link.addEventListener('pointerup', (event) => {
          const type = event?.pointerType;
          if (type && !['mouse', 'touch', 'pen'].includes(type)) return;
          blurAfterPointer(link);
        });
      } else {
        link.addEventListener('mouseup', (event) => {
          if (event && event.button && event.button !== 0) return;
          blurAfterPointer(link);
        });
        link.addEventListener('touchend', () => blurAfterPointer(link), { passive: true });
      }
    };

    const shouldCondenseOnScroll = () => {
      try {
        return Boolean(window.matchMedia && window.matchMedia('(hover: none) and (pointer: coarse), (max-width: 768px)').matches);
      } catch {
        return true;
      }
    };

    const setPanelCondensed = (condensed) => {
      if (!shouldCondenseOnScroll()) return;
      panel.classList.toggle('is-condensed', condensed);
    };

    const clearPanelFocusOnScroll = () => {
      if (!shouldCondenseOnScroll()) return;
      const active = document.activeElement;
      if (active && panel.contains(active)) active.blur();
    };

    const setFocusable = (el, hidden) => {
      if (!el) return;
      if (hidden) {
        if (!Object.prototype.hasOwnProperty.call(el.dataset, 'jumpTabindex')) {
          const prev = el.getAttribute('tabindex');
          el.dataset.jumpTabindex = prev === null ? '' : prev;
        }
        el.setAttribute('tabindex', '-1');
        return;
      }
      if (!Object.prototype.hasOwnProperty.call(el.dataset, 'jumpTabindex')) {
        return;
      }
      const prev = el.dataset.jumpTabindex;
      delete el.dataset.jumpTabindex;
      if (prev === '') {
        el.removeAttribute('tabindex');
      } else {
        el.setAttribute('tabindex', prev);
      }
    };

    const setPanelHidden = (hidden, { focus = true } = {}) => {
      panel.classList.toggle('is-hidden', hidden);
      panel.setAttribute('aria-hidden', hidden ? 'true' : 'false');
      focusables.forEach((el) => setFocusable(el, hidden));
      if (showBtn) {
        showBtn.setAttribute('aria-hidden', hidden ? 'false' : 'true');
        showBtn.setAttribute('aria-expanded', hidden ? 'false' : 'true');
        showBtn.setAttribute('tabindex', hidden ? '0' : '-1');
      }
      if (hideBtn) {
        hideBtn.setAttribute('aria-expanded', hidden ? 'false' : 'true');
      }
      if (!focus) return;
      if (hidden) {
        showBtn?.focus();
        return;
      }
      links[0]?.focus();
    };

    items.forEach((item) => {
      bindPointerBlur(item.link);
      if (item.link.dataset.jumpManual === 'yes') return;
      item.link.dataset.jumpManual = 'yes';
      item.link.addEventListener('click', (event) => setManualActive(item, event));
    });

    const clearPanelFocus = (event) => {
      if (event?.pointerType && event.pointerType !== 'mouse') return;
      const active = document.activeElement;
      if (active && panel.contains(active)) active.blur();
    };
    panel.addEventListener('pointerleave', clearPanelFocus);
    panel.addEventListener('mouseleave', clearPanelFocus);
    panel.addEventListener('pointerdown', () => setPanelCondensed(false));
    panel.addEventListener('focusin', () => setPanelCondensed(false));

    if (hideBtn && hideBtn.dataset.jumpHideBound !== 'yes') {
      hideBtn.dataset.jumpHideBound = 'yes';
      hideBtn.addEventListener('click', () => setPanelHidden(true));
    }
    if (showBtn && showBtn.dataset.jumpShowBound !== 'yes') {
      showBtn.dataset.jumpShowBound = 'yes';
      showBtn.addEventListener('click', () => {
        setPanelHidden(false);
        setPanelCondensed(false);
      });
    }
    if (hideBtn || showBtn) {
      setPanelHidden(false, { focus: false });
    }

    const update = () => {
      ticking = false;
      const viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
      if (!viewportHeight) {
        setActive(null);
        return;
      }
      const navOffset = getNavOffset();
      const topLimit = Math.min(Math.max(0, navOffset), viewportHeight);
      const bottomLimit = viewportHeight;
      const focusSpan = Math.max(0, bottomLimit - topLimit);
      const doc = document.documentElement;
      const scrollTop = window.scrollY || window.pageYOffset || 0;
      const atBottom = scrollTop + viewportHeight >= (doc.scrollHeight - 2);
      const autoScrolling = isJumpPanelAutoScrolling();
      const manualLocked = Boolean(manualOverrideId && autoScrolling);
      if (manualOverrideId && !manualLocked) manualOverrideId = null;
      let nextId = null;

      if (isStoryRail && storyEndY > storyStartY) {
        if (!storyInitialized) {
          initializeStoryMilestone(scrollTop, viewportHeight, atBottom);
        } else if (!manualLocked) {
          const scrollDirection = scrollTop > storyLastScrollY + 1
            ? 1
            : (scrollTop < storyLastScrollY - 1 ? -1 : 0);
          const atStoryStart = scrollTop <= 2 && storyIndexFromHash() < 0;
          const canResolveStory = storyInputIntent || storyIndexFromHash() >= 0;
          const nextMilestone = atStoryStart || !canResolveStory
            ? -1
            : resolveStoryMilestone(scrollDirection, viewportHeight, atBottom);
          if (nextMilestone !== storyTargetIndex) retargetStoryMilestone(nextMilestone);
        }
        storyLastScrollY = scrollTop;
        nextId = manualLocked
          ? manualOverrideId
          : (storyTargetIndex >= 0 ? items[storyTargetIndex]?.id || null : null);
      } else {
        let best = null;
        let bestRatio = 0;
        let bestDistance = Infinity;

        items.forEach((item) => {
          const rect = item.target.getBoundingClientRect();
          const visible = Math.max(0, Math.min(rect.bottom, bottomLimit) - Math.max(rect.top, topLimit));
          if (visible <= 0) return;
          const denom = Math.min(rect.height || 0, focusSpan) || 1;
          const ratio = visible / denom;
          const distance = Math.abs(rect.top - topLimit);
          if (ratio > bestRatio || (Math.abs(ratio - bestRatio) < 0.001 && distance < bestDistance)) {
            bestRatio = ratio;
            bestDistance = distance;
            best = item;
          }
        });

        nextId = best ? best.id : null;
        const lastItem = items[items.length - 1];
        if (lastItem && atBottom) {
          const rect = lastItem.target.getBoundingClientRect();
          const visible = Math.max(0, Math.min(rect.bottom, bottomLimit) - Math.max(rect.top, topLimit));
          if (visible > 0) nextId = lastItem.id;
        }
      }

      if (nextId === activeId) return;
      activeId = nextId;
      setActive(nextId);
    };

    const requestUpdate = () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(update);
    };

    const syncStoryLocation = () => {
      if (!isStoryRail || !storyInitialized) return;
      const hashIndex = storyIndexFromHash();
      if (hashIndex < 0) return;
      manualOverrideId = items[hashIndex].id;
      retargetStoryMilestone(hashIndex, {
        immediate: prefersReducedStoryMotion(),
        confirm: false,
        force: true
      });
      activeId = items[hashIndex].id;
      setActive(activeId);
    };

    const handleStoryMotionChange = () => {
      if (!storyInitialized || !prefersReducedStoryMotion()) return;
      retargetStoryMilestone(storyTargetIndex, {
        immediate: true,
        confirm: false,
        force: true
      });
    };

    measureStoryRail();
    requestUpdate();
    const handleScroll = () => {
      const autoScrolling = isJumpPanelAutoScrolling();
      if (!autoScrolling) {
        clearPanelFocusOnScroll();
        setPanelCondensed(true);
        if (manualOverrideId) manualOverrideId = null;
      }
      requestUpdate();
    };
    const handleResize = () => {
      if (!shouldCondenseOnScroll()) {
        panel.classList.remove('is-condensed');
      }
      railControls?.updateControls();
      requestStoryMeasure();
    };
    window.addEventListener('scroll', handleScroll, { passive: true });
    window.addEventListener('wheel', markStoryInputIntent, { passive: true });
    window.addEventListener('touchmove', markStoryInputIntent, { passive: true });
    window.addEventListener('pointerdown', markStoryInputIntent, { passive: true });
    window.addEventListener('keydown', markStoryInputIntent);
    window.addEventListener('resize', handleResize);
    window.addEventListener('orientationchange', handleResize);
    window.addEventListener('hashchange', syncStoryLocation);
    window.addEventListener('popstate', syncStoryLocation);
    window.addEventListener('pageshow', () => {
      if (storyIndexFromHash() < 0) resetStoryToStart();
      requestStoryMeasure();
      requestUpdate();
    });
    document.addEventListener('navheightchange', requestUpdate);
    if (storyMotionQuery) {
      if (typeof storyMotionQuery.addEventListener === 'function') {
        storyMotionQuery.addEventListener('change', handleStoryMotionChange);
      } else if (typeof storyMotionQuery.addListener === 'function') {
        storyMotionQuery.addListener(handleStoryMotionChange);
      }
    }
    if (isStoryRail) {
      if (document.fonts?.ready && typeof document.fonts.ready.then === 'function') {
        document.fonts.ready.then(requestStoryMeasure).catch(() => {});
      }
      $$('img', document.getElementById('main') || document).forEach((image) => {
        if (!image.complete) image.addEventListener('load', requestStoryMeasure, { once: true });
      });
      if ('ResizeObserver' in window) {
        const storyObserver = new ResizeObserver(requestStoryMeasure);
        items.forEach((item) => storyObserver.observe(item.target));
      }
    }
  }
