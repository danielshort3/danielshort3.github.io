  /**
   * Create the consent banner element.
   */
  function createBanner(localeStrings) {
    const banner = document.createElement('div');
    banner.id = 'pcz-banner';
    banner.setAttribute('role', 'region');
    banner.setAttribute('aria-live', 'polite');
    banner.setAttribute('aria-label', localeStrings.bannerTitle);
    banner.innerHTML =
      '<div class="pcz-card">' +
        '<div class="pcz-copy">' +
          '<p class="pcz-body">' +
            localeStrings.bannerDesc +
            ' <button id="pcz-manage" type="button" class="pcz-link pcz-inline-link">' + localeStrings.managePrefs + '</button>' +
          '</p>' +
        '</div>' +
        '<div class="pcz-actions">' +
          '<button id="pcz-reject" type="button" class="pcz-btn pcz-secondary">' + localeStrings.rejectAll + '</button>' +
          '<button id="pcz-accept" type="button" class="pcz-btn pcz-primary">' + localeStrings.acceptAll + '</button>' +
        '</div>' +
        '<button id="pcz-close" type="button" class="pcz-close" aria-label="' + localeStrings.close + '"><span aria-hidden="true">&times;</span></button>' +
      '</div>';
    return banner;
  }

  /**
   * Create the preferences modal overlay.
   */
  function createModal(localeStrings, initialState) {
    const overlay = document.createElement('div');
    overlay.id = 'pcz-modal';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-labelledby', 'pcz-modal-title');
    overlay.setAttribute('aria-describedby', 'pcz-modal-lead');
    const panel = document.createElement('div');
    panel.className = 'pcz-panel policy-card';
    panel.setAttribute('tabindex', '-1');
    let categoriesHTML = '';
    const stateOnLabel = localeStrings.stateOn || 'On';
    const stateOffLabel = localeStrings.stateOff || 'Off';
    const stateAlwaysOnLabel = localeStrings.stateAlwaysOn || 'Always on';
    ['necessary','analytics','functional','advertising'].forEach(function (key) {
      const cat = localeStrings.categories[key];
      const descId = 'pcz-pref-desc-' + key;
      const isDisabled = key === 'necessary';
      const checked = initialState[key] || isDisabled;
      const isOn = checked ? 'true' : 'false';
      const stateLabel = checked ? stateOnLabel : stateOffLabel;
      categoriesHTML +=
        '<div class="pref-option' + (isDisabled ? ' pref-option-locked' : '') + '" data-pref="' + key + '" role="listitem">' +
          '<div class="pref-option-head">' +
            (isDisabled
              ? '<div class="pref-status-row" data-locked="true" aria-disabled="true">' +
                  '<span class="pref-label-group">' +
                    '<span class="pref-label">' + cat.label + '</span>' +
                  '</span>' +
                  '<span class="pref-state" aria-hidden="true">' + stateAlwaysOnLabel + '</span>' +
                '</div>'
              : '<button type="button" class="pref-toggle" data-pref="' + key + '" aria-pressed="' + isOn + '" aria-label="' + cat.label + '" aria-describedby="' + descId + '">' +
                  '<span class="pref-label-group">' +
                    '<span class="pref-label">' + cat.label + '</span>' +
                  '</span>' +
                  '<span class="pref-state" aria-hidden="true">' + stateLabel + '</span>' +
                '</button>') +
          '</div>' +
          '<p id="' + descId + '" class="pref-description">' + cat.description + '</p>' +
        '</div>';
    });
    const lead = '<p class="policy-lead" id="pcz-modal-lead">' + localeStrings.modalLead + '</p>';
    const gpcNotice = hasGPC() ? '<p class="policy-lead pcz-gpc-notice">' + localeStrings.gpcHonoured + '</p>' : '';
    panel.innerHTML =
      '<div class="pcz-panel-head">' +
        '<h2 id="pcz-modal-title">' + localeStrings.modalTitle + '</h2>' +
        '<button type="button" class="pcz-panel-close" id="pcz-close-modal" aria-label="' + localeStrings.closePrefs + '">' +
          '<span aria-hidden="true">&times;</span>' +
        '</button>' +
      '</div>' +
      '<div class="pcz-panel-body">' + lead + gpcNotice +
        '<div class="pref-grid" role="list">' + categoriesHTML + '</div>' +
        '<p><a href="https://dshort.me/go/_location" target="_blank" rel="noopener noreferrer">' + localeStrings.shortLinkLocation + '</a></p>' +
      '</div>' +
      '<div class="pcz-panel-actions">' +
        '<button type="button" id="pcz-save" class="pcz-save-preferences">' + localeStrings.savePrefs + '</button>' +
      '</div>';
    overlay.appendChild(panel);
    return overlay;
  }

  /**
   * Keep keyboard focus out from under the banner. Tabs, footer links and the
   * last link on a page cannot always scroll clear, so move the banner to the
   * other edge of the screen instead.
   */
  function keepFocusClear(banner) {
    const card = banner.querySelector('.pcz-card');
    let atTop = false;
    let timer = 0;
    const covered = function (control) {
      const a = control.getBoundingClientRect();
      const b = card.getBoundingClientRect();
      const across = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      return across > 0 ? Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top)) : 0;
    };
    const dock = function (top) {
      atTop = top;
      if (top) {
        banner.style.setProperty('top', 'max(8px, env(safe-area-inset-top))', 'important');
        banner.style.setProperty('bottom', 'auto', 'important');
      } else {
        banner.style.removeProperty('top');
        banner.style.removeProperty('bottom');
      }
    };
    const check = function () {
      const control = document.activeElement;
      if (!control || control === document.body || banner.contains(control) || !control.matches(':focus-visible')) return;
      if (getComputedStyle(banner).position !== 'fixed') return;
      const before = covered(control);
      if (!before) return;
      dock(!atTop);
      if (covered(control) >= before) dock(!atTop);
    };
    // Look again once scrolling and the banner's own entrance have finished.
    const onFocus = function () {
      requestAnimationFrame(check);
      clearTimeout(timer);
      timer = setTimeout(check, 350);
    };
    document.addEventListener('focusin', onFocus);
    return function () {
      clearTimeout(timer);
      document.removeEventListener('focusin', onFocus);
    };
  }

  const consentView = {
    focusSelector: 'input, button',
    allowModifiedLinks: true,
    observeBanner(banner) {
      const footer = document.querySelector('[data-site-shell-footer]');
      const sizeFooter = () => banner.style.setProperty('--consent-footer-height', Math.ceil(footer.getBoundingClientRect().height) + 'px');
      const footerObserver = footer && typeof ResizeObserver === 'function' ? new ResizeObserver(sizeFooter) : null;
      if (footer) {
        sizeFooter();
        footerObserver?.observe(footer);
      }
      const releaseFocus = keepFocusClear(banner);
      return { disconnect() { footerObserver?.disconnect(); releaseFocus(); } };
    },
    releaseBanner(banner) {
      // A pointer click can leave Page Down inside the mobile card until it
      // detaches. Let the document take over as soon as the choice is made.
      const card = banner.querySelector('.pcz-card');
      if (card) card.style.overscrollBehavior = 'auto';
    },
    bindBannerClose(closeBtn, useEssentialOnly) {
      closeBtn.addEventListener('click', useEssentialOnly);
    },
    dismiss(modal, blocking, localeStrings) {
      closePreferences(modal);
      if (blocking && !loadConsent()) showBanner(localeStrings);
    },
    restoreFocus(modal, returnFocus) {
      const fallback = document.getElementById('pcz-manage');
      const target = returnFocus && returnFocus.isConnected ? returnFocus : fallback;
      if (target && typeof target.focus === 'function') target.focus({ preventScroll: true });
      try { modal.remove(); } catch (err) {}
    },
    prepareLink(link) {
      link.setAttribute('aria-haspopup', 'dialog');
    }
  };
