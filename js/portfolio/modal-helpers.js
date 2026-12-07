/* ===================================================================
   File: modal-helpers.js
   Purpose: Shared modal helpers + media utilities for portfolio items
=================================================================== */
(() => {
  'use strict';

  if (window.generateProjectModal && window.openModal && window.closeModal) {
    // Helpers are already initialised (avoid double-binding listeners)
    return;
  }

  let __modalPrevFocus = null;
  let __srStatus = null;

  function srStatus() {
    if (__srStatus) return __srStatus;
    const el = document.createElement('div');
    el.id = 'sr-status';
    el.setAttribute('role', 'status');
    el.setAttribute('aria-live', 'polite');
    el.setAttribute('aria-atomic', 'true');
    el.style.position = 'absolute';
    el.style.left = '-9999px';
    el.style.width = '1px';
    el.style.height = '1px';
    el.style.overflow = 'hidden';
    document.body.appendChild(el);
    __srStatus = el;
    return __srStatus;
  }

  window.getSrStatusNode = srStatus;

  let __mediaViewer = null;
  let __mediaPrevFocus = null;

  function ensureMediaViewer() {
    if (__mediaViewer) return __mediaViewer;
    const wrap = document.createElement('div');
    wrap.className = 'media-viewer';
    wrap.innerHTML = `
      <div class="media-viewer-backdrop" aria-hidden="true"></div>
      <div class="media-viewer-content" role="dialog" aria-modal="true" aria-label="Expanded media">
        <button class="media-viewer-close" type="button" aria-label="Close expanded media">&times;</button>
        <div class="media-viewer-frame"></div>
      </div>
    `;
    document.body.appendChild(wrap);

    const closeBtn = wrap.querySelector('.media-viewer-close');
    closeBtn.addEventListener('click', () => closeMediaViewer());
    wrap.addEventListener('click', (e) => {
      if (e.target === wrap || e.target.classList.contains('media-viewer-backdrop')) {
        closeMediaViewer();
      }
    });
    return (__mediaViewer = wrap);
  }

  function datasetNumber(el, key) {
    if (!el || !el.dataset) return null;
    const val = parseInt(el.dataset[key] || '', 10);
    return Number.isFinite(val) && val > 0 ? val : null;
  }

  function getMediaDimensions(sourceEl) {
    if (!sourceEl) return null;
    const w = datasetNumber(sourceEl, 'videoWidth') || datasetNumber(sourceEl, 'imageWidth');
    const h = datasetNumber(sourceEl, 'videoHeight') || datasetNumber(sourceEl, 'imageHeight');
    return (w && h) ? { width: w, height: h } : null;
  }

  function mediaNaturalSize(el) {
    if (!el) return null;
    if (el.videoWidth && el.videoHeight) return { width: el.videoWidth, height: el.videoHeight };
    if (el.naturalWidth && el.naturalHeight) return { width: el.naturalWidth, height: el.naturalHeight };
    return null;
  }

  function mediaAspectFromProject(p = {}) {
    const w = Number(p.videoWidth || p.imageWidth);
    const h = Number(p.videoHeight || p.imageHeight);
    if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
      return `${w} / ${h}`;
    }
    return '';
  }

  function getImageSizeAttr(p = {}) {
    const width = Number(p.imageWidth);
    const height = Number(p.imageHeight);
    if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) {
      return ` width="${width}" height="${height}"`;
    }
    return '';
  }

  function buildResponsiveSrcset(base, ext, width, suffix = '') {
    const fullW = Number(width);
    if (!Number.isFinite(fullW) || fullW <= 0) return `${base}.${ext}${suffix}`;
    const parts = [];
    if (fullW > 640) parts.push(`${base}-640.${ext}${suffix} 640w`);
    if (fullW > 960) parts.push(`${base}-960.${ext}${suffix} 960w`);
    parts.push(`${base}.${ext}${suffix} ${fullW}w`);
    return parts.join(', ');
  }

  function buildResponsivePicture(src, alt, options = {}) {
    if (!src) return '';
    const imagePath = String(src).replace(/[?#].*$/, '');
    const suffix = String(src).slice(imagePath.length);
    const match = imagePath.match(/\.(png|jpe?g)$/i);

    const width = Number(options.width);
    const height = Number(options.height);
    const sizeAttr = options.sizeAttr || (Number.isFinite(width) && Number.isFinite(height) ? ` width="${width}" height="${height}"` : '');
    const sizes = options.sizes ? ` sizes="${options.sizes}"` : '';
    const loading = options.loading ? ` loading="${options.loading}"` : '';
    const decoding = options.decoding ? ` decoding="${options.decoding}"` : '';
    const draggable = options.draggable != null ? ` draggable="${options.draggable ? 'true' : 'false'}"` : '';
    const fetch = options.fetchpriority ? ` fetchpriority="${options.fetchpriority}"` : '';
    const cls = options.className ? ` class="${options.className}"` : '';

    if (!match) {
      return `<img${cls} src="${src}" alt="${alt || ''}"${loading}${decoding}${draggable}${sizeAttr}${sizes}${fetch}>`;
    }

    const base = imagePath.replace(/\.(png|jpe?g)$/i, '');
    const avifSrcset = buildResponsiveSrcset(base, 'avif', width, suffix);
    const webpSrcset = buildResponsiveSrcset(base, 'webp', width, suffix);
    return `<picture${cls}>
      <source srcset="${avifSrcset}" type="image/avif">
      <source srcset="${webpSrcset}" type="image/webp">
      <img src="${src}" alt="${alt || ''}"${loading}${decoding}${draggable}${sizeAttr}${sizes}${fetch}>
    </picture>`;
  }

  function computeTableauSrc(base) {
    if (!base) return '';
    const isPhone = window.matchMedia && window.matchMedia('(max-width:768px)').matches;
    return `${base}?${[':embed=y', ':showVizHome=no', `:device=${isPhone ? 'phone' : 'desktop'}`, ':tabs=no'].join('&')}`;
  }

  function sizeMediaViewer(viewer, frame, sourceEl, mediaEl) {
    if (!viewer || !frame) return;
    const maxW = Math.min(window.innerWidth - 48, 1200);
    const maxH = Math.min(window.innerHeight - 48, 900);
    const dims = mediaNaturalSize(mediaEl) || getMediaDimensions(sourceEl);
    const aspect = (() => {
      if (dims && dims.width && dims.height) {
        const a = dims.width / Math.max(1, dims.height);
        if (Number.isFinite(a) && a > 0) return a;
      }
      return 16 / 9;
    })();
    let targetW = maxW;
    let targetH = targetW / aspect;
    if (targetH > maxH) {
      targetH = maxH;
      targetW = targetH * aspect;
    }
    frame.style.width = `${Math.round(targetW)}px`;
    frame.style.height = `${Math.round(targetH)}px`;
    frame.style.maxWidth = `${maxW}px`;
    frame.style.maxHeight = `${maxH}px`;
    const content = viewer.querySelector('.media-viewer-content');
    if (content) {
      content.style.maxWidth = `${maxW}px`;
      content.style.maxHeight = `${maxH}px`;
    }
  }

  function closeMediaViewer() {
    if (!__mediaViewer || !__mediaViewer.classList.contains('active')) return false;
    try {
      const vid = __mediaViewer.querySelector('video');
      if (vid) vid.pause();
    } catch {}
    if (__mediaViewer._resize) {
      window.removeEventListener('resize', __mediaViewer._resize);
      __mediaViewer._resize = null;
    }
    const content = __mediaViewer.querySelector('.media-viewer-content');
    const finishClose = () => {
      if (content) untrapFocus(content);
      document.body.classList.remove('media-viewer-open');
      if (__mediaPrevFocus) {
        try { __mediaPrevFocus.focus({ preventScroll: true }); } catch {}
        __mediaPrevFocus = null;
      }
    };
    const accessibility = window.createModalAccessibility?.(__mediaViewer);
    if (accessibility) accessibility.hide({ onFinish: finishClose });
    else {
      __mediaViewer.classList.remove('active');
      finishClose();
    }
    return true;
  }

  function openMediaViewer(sourceEl, title) {
    if (!sourceEl) return;
    const viewer = ensureMediaViewer();
    const frame = viewer.querySelector('.media-viewer-frame');
    const image = sourceEl.dataset.image || '';
    const videoMp4 = sourceEl.dataset.videoMp4 || '';
    const videoWebm = sourceEl.dataset.videoWebm || '';
    const hasVideo = !!(videoMp4 || videoWebm);
    const label = title || sourceEl.dataset.title || 'Media preview';
    const embedBase = sourceEl.dataset.embedBase || '';
    const embedSrc = sourceEl.dataset.embedSrc || '';
    const hasEmbed = !!(embedBase || embedSrc);

    let html = '';
    if (hasEmbed) {
      const src = embedSrc || computeTableauSrc(embedBase);
      if (!src) return;
      html = `<iframe class="media-viewer-embed" src="${src}" loading="lazy" allowfullscreen aria-label="${label}"></iframe>`;
    } else if (hasVideo) {
      html = `
        <video class="media-viewer-video" controls autoplay playsinline muted loop aria-label="${label}">
          ${videoMp4 ? `<source src="${videoMp4}" type="video/mp4">` : ''}
          ${videoWebm ? `<source src="${videoWebm}" type="video/webm">` : ''}
          ${image ? `<img src="${image}" alt="${label}">` : ''}
        </video>`;
    } else if (image) {
      const dims = getMediaDimensions(sourceEl);
      html = buildResponsivePicture(image, label, {
        width: dims && dims.width,
        height: dims && dims.height,
        sizeAttr: dims && dims.width && dims.height ? ` width="${dims.width}" height="${dims.height}"` : '',
        loading: 'eager',
        decoding: 'async',
        draggable: false,
        sizes: '100vw'
      });
    } else {
      return;
    }

    frame.innerHTML = html;
    const mediaEl = frame.querySelector('img, video, iframe');
    const resizeNow = () => sizeMediaViewer(viewer, frame, sourceEl, mediaEl);
    resizeNow();
    if (__mediaViewer._resize) {
      window.removeEventListener('resize', __mediaViewer._resize);
    }
    __mediaViewer._resize = resizeNow;
    window.addEventListener('resize', resizeNow);
    if (mediaEl) {
      const onReady = () => resizeNow();
      if (mediaEl.tagName === 'VIDEO') {
        mediaEl.addEventListener('loadedmetadata', onReady, { once: true });
      } else if (mediaEl.complete) {
        onReady();
      } else {
        mediaEl.addEventListener('load', onReady, { once: true });
      }
    }

    const content = viewer.querySelector('.media-viewer-content');
    content.setAttribute('aria-label', `Expanded view: ${label}`);
    trapFocus(content);
    if (!viewer.contains(document.activeElement)) __mediaPrevFocus = document.activeElement;
    const accessibility = window.createModalAccessibility?.(viewer);
    accessibility?.show();
    viewer.classList.add('active');
    document.body.classList.add('media-viewer-open');
    const closeBtn = viewer.querySelector('.media-viewer-close');
    try { closeBtn.focus({ preventScroll: true }); } catch {}
    accessibility?.isolateBackground();
  }

  function trapFocus(modalEl) {
    untrapFocus(modalEl);
    const focusables = modalEl.querySelectorAll(
      'a,button,input,textarea,select,[tabindex]:not([tabindex="-1"])'
    );
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    modalEl.addEventListener(
      'keydown',
      (modalEl)._trap = (e) => {
        if (e.key !== 'Tab') return;
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    );
  }

  function untrapFocus(modalEl) {
    if (modalEl._trap) modalEl.removeEventListener('keydown', modalEl._trap);
  }

  function activateGifVideo(container, options = {}) {
    const vid = container && container.querySelector && container.querySelector('video.gif-video');
    if (!vid) return;
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const finePointer = window.matchMedia && window.matchMedia('(pointer: fine)').matches;
    const mode = options.mode || vid.dataset.videoMode || 'hover';
    const sources = [...vid.querySelectorAll('source[data-src]')];
    const still = (() => {
      const next = vid.nextElementSibling;
      if (!next) return null;
      const tag = (next.tagName || '').toUpperCase();
      return (tag === 'IMG' || tag === 'PICTURE') ? next : null;
    })();
    const loadSources = () => {
      if (vid.dataset.loaded === 'true') return;
      sources.forEach((source) => {
        if (!source.src && source.dataset.src) {
          source.src = source.dataset.src;
        }
      });
      vid.dataset.loaded = 'true';
      try { vid.load(); } catch {}
    };
    const showVideo = () => {
      vid.style.display = 'block';
      if (still) still.style.display = 'none';
    };
    const hideVideo = () => {
      if (still) {
        vid.style.display = 'none';
        still.style.display = '';
      } else {
        vid.style.display = 'block';
      }
    };
    const playVideo = () => {
      loadSources();
      showVideo();
      try { vid.play && vid.play().catch(() => {}); } catch {}
    };
    const pauseVideo = () => {
      try { vid.pause && vid.pause(); } catch {}
      hideVideo();
    };

    try {
      vid.muted = true;
      vid.playsInline = true;
      vid.setAttribute('muted', '');
      vid.setAttribute('playsinline', '');
    } catch {}

    if (mode === 'auto') {
      if (reduce) {
        pauseVideo();
        return;
      }
      playVideo();
      return;
    }

    if (reduce || !finePointer) {
      pauseVideo();
      return;
    }

    if (container._previewVideoBound) return;
    container._previewVideoBound = true;
    container.addEventListener('pointerenter', playVideo);
    container.addEventListener('focusin', playVideo);
    container.addEventListener('pointerleave', pauseVideo);
    container.addEventListener('focusout', pauseVideo);
  }

  function portfolioBasePath() {
    try {
      const path = location.pathname || '';
      const m = path.match(/^(.*?)(\/(?:pages\/)?portfolio(?:\.html)?)(?:\/[A-Za-z0-9_-]+)?\/?$/);
      if (m) return (m[1] || '') + (m[2] || '');
    } catch {}
    return null;
  }

  function iframeSourceUrl(ifr) {
    try {
      const source = ifr.getAttribute('src') || ifr.dataset.src || ifr.dataset.base;
      return source ? new URL(source, location.href) : null;
    } catch {
      return null;
    }
  }

  function iframeUsesViewport(ifr) {
    return ifr.dataset.projectDemoFit === 'viewport' || /(?:^|\/)ask-daniel-demo(?:\.html)?\/?$/.test(iframeSourceUrl(ifr)?.pathname || '');
  }

  function resizeIframeToContent(ifr) {
    if (!ifr) return;
    if (iframeUsesViewport(ifr)) {
      const height = 'clamp(560px, 75vh, 900px)';
      if (ifr.style.height !== height) ifr.style.height = height;
      return;
    }
    if (iframeSourceUrl(ifr)?.origin !== location.origin) return;
    try {
      const doc = ifr.contentDocument || ifr.contentWindow?.document;
      if (!doc?.body) return;
      // Root scrollHeight includes the previous iframe height and cannot shrink
      // when a disclosure closes. Measure the workspace itself, as wrappers do.
      const workspace = doc.querySelector('#demo-box, #demo-shell, #demo-card, main.card, .demo-root, main, #main');
      const rect = workspace?.getBoundingClientRect();
      const bodyStyle = ifr.contentWindow.getComputedStyle(doc.body);
      const contentBottom = rect
        ? rect.bottom + (ifr.contentWindow.scrollY || 0) + (parseFloat(bodyStyle.paddingBottom) || 0)
        : doc.body.scrollHeight;
      if (!Number.isFinite(contentBottom) || contentBottom <= 0) return;
      const height = `${Math.ceil(Math.max(560, contentBottom))}px`;
      if (ifr.style.height !== height) ifr.style.height = height;
    } catch {
      // Keep CSS sizing for inaccessible documents, including Tableau embeds.
    }
  }

  function projectMedia(p, options = {}) {
    const hasVideo = !!(p.videoWebm || p.videoMp4);
    const hasImage = !!p.image;
    const mode = options.mode || 'hover';
    const videoOnly = p.videoOnly || !hasImage;
    const sizes = options.sizes || '(max-width: 640px) 92vw, 340px';
    const loading = options.loading || 'lazy';
    const decoding = options.decoding || 'async';
    const fetchpriority = options.fetchpriority;
    const img = (() => {
      if (!hasImage) return '';
      const src = p.image || '';
      const sizeAttr = getImageSizeAttr(p);
      return buildResponsivePicture(src, p.title || '', {
        width: p.imageWidth,
        height: p.imageHeight,
        sizeAttr,
        loading,
        decoding,
        draggable: false,
        sizes,
        fetchpriority
      });
    })();

    if (!hasVideo) return img;
    const mp4 = p.videoMp4 ? `<source data-src="${p.videoMp4}" type="video/mp4">` : '';
    const webm = p.videoWebm ? `<source data-src="${p.videoWebm}" type="video/webm">` : '';
    const poster = p.image ? ` poster="${p.image}"` : '';
    const modeAttr = mode ? ` data-video-mode="${mode}"` : '';
    const videoClass = videoOnly ? 'gif-video gif-video-only' : 'gif-video';
    const video = `
    <video class="${videoClass}" muted playsinline loop preload="none"${poster}${modeAttr} aria-label="${p.title}" draggable="false">
      ${mp4}
      ${webm}
    </video>`;
    if (videoOnly) {
      return video;
    }
    return `
    ${video}
    ${img}`;
  }

  window.activateGifVideo = activateGifVideo;
  window.projectMedia = projectMedia;

  window.closeModal = function(id, options = {}) {
    const modal = document.getElementById(`${id}-modal`) || document.getElementById(id);
    if (!modal) return;
    const finishClose = () => {
      untrapFocus(modal.querySelector('.modal-content') || modal);
      if (__modalPrevFocus && options.restoreFocus !== false) {
        try { __modalPrevFocus.focus({ preventScroll: true }); } catch {}
        __modalPrevFocus = null;
      }
    };
    const accessibility = window.createModalAccessibility?.(modal);
    if (accessibility) accessibility.hide({ onFinish: finishClose, immediate: options.immediate === true });
    else {
      modal.classList.remove('active');
      document.body.classList.remove('modal-open');
      finishClose();
    }
    window.trackModalClose && window.trackModalClose(id);
    try {
      const p = (window.PROJECTS || []).find(x => x.id === id);
      if (p) srStatus().textContent = `Closed: ${p.title}`;
    } catch {}

    try {
      const base = portfolioBasePath();
      if (base && history && history.replaceState) {
        history.replaceState(null, '', base);
      } else if (location.hash) {
        location.hash = '';
      }
    } catch {}
  };

  window.openModal = function(id) {
    const modal = document.getElementById(`${id}-modal`) || document.getElementById(id);
    if (!modal || !modal.classList || !modal.classList.contains('modal')) return;
    modal.dataset.siteModal = 'projects';
    // Count views when a project modal is opened
    window.trackProjectView && window.trackProjectView(id);
    if (!modal.contains(document.activeElement) && !document.activeElement?.closest?.('.modal')) __modalPrevFocus = document.activeElement;
    const accessibility = window.createModalAccessibility?.(modal);
    accessibility?.show();
    modal.classList.add('active');
    document.body.classList.add('modal-open');
    const content = modal.querySelector('.modal-content') || modal;
    content.focus({ preventScroll: true });
    accessibility?.isolateBackground();
    trapFocus(content);
    activateGifVideo(modal, { mode: 'auto' });

    const ifr = modal.querySelector('.modal-embed iframe');
    if (ifr) {
      if (iframeUsesViewport(ifr)) resizeIframeToContent(ifr);
      const embedShell = ifr.closest('.modal-embed');
      if (embedShell && ifr.dataset.loaded !== 'true') {
        embedShell.classList.add('is-loading');
      }
      if (ifr.dataset.src && !ifr.src) {
        ifr.src = ifr.dataset.src;
      }
      if (ifr.dataset.base && !ifr.src) {
        const base = ifr.dataset.base;
        ifr.src = computeTableauSrc(base);
      }
      if (!ifr._resizeBound) {
        ifr._resizeBound = true;
        ifr.addEventListener('load', () => {
          ifr.dataset.loaded = 'true';
          const shell = ifr.closest('.modal-embed');
          if (shell) shell.classList.remove('is-loading');
          try { resizeIframeToContent(ifr); } catch {}
          setTimeout(() => { try { resizeIframeToContent(ifr); } catch {}; }, 50);
          setTimeout(() => { try { resizeIframeToContent(ifr); } catch {}; }, 350);
          try { ifr.contentWindow?.document?.fonts?.ready?.then(() => resizeIframeToContent(ifr)); } catch {}
        });
      } else if (embedShell && ifr.dataset.loaded === 'true') {
        embedShell.classList.remove('is-loading');
      }
    }

    try {
      const p = (window.PROJECTS || []).find(x => x.id === id);
      if (p) srStatus().textContent = `Opened: ${p.title}`;
    } catch {}

    try {
      const base = portfolioBasePath();
      if (base && history && history.replaceState) {
        const url = `${base}?project=${encodeURIComponent(id)}`;
        history.replaceState(null, '', url);
      }
    } catch {}

    const copyBtn = modal.querySelector('.modal-copy');
    if (copyBtn && !copyBtn._bound) {
      copyBtn._bound = true;
      copyBtn.addEventListener('click', async () => {
        let url;
        try {
          const origin = location.origin || '';
          const href = `${origin}/portfolio/${encodeURIComponent(id)}`;
          url = new URL(href);
        } catch {
          const href = `/portfolio/${encodeURIComponent(id)}`;
          try { url = new URL(href); } catch { url = { toString: () => href }; }
        }
        let ok = false;
        if (navigator.clipboard && navigator.clipboard.writeText) {
          try { await navigator.clipboard.writeText(url.toString()); ok = true; } catch {}
        }
        if (!ok) {
          const ta = document.createElement('textarea');
          ta.value = url.toString();
          ta.style.position = 'fixed';
          ta.style.left = '-9999px';
          document.body.appendChild(ta);
          ta.focus();
          ta.select();
          try { document.execCommand('copy'); ok = true; } catch {}
          document.body.removeChild(ta);
        }
        const toast = modal.querySelector('.modal-toast') || (() => {
          const t = document.createElement('div');
          t.className = 'modal-toast';
          t.setAttribute('role', 'status');
          t.setAttribute('aria-live', 'polite');
          modal.querySelector('.modal-content').appendChild(t);
          return t;
        })();
        toast.textContent = ok ? 'Link copied' : 'Copy failed';
        toast.classList.add('show');
        srStatus().textContent = ok ? 'Link copied to clipboard' : 'Copy to clipboard failed';
        setTimeout(() => toast.classList.remove('show'), 1400);
      });
    }

    const mediaToggle = modal.querySelector('.media-zoom-toggle');
    if (mediaToggle && !mediaToggle._bound) {
      mediaToggle._bound = true;
      mediaToggle.addEventListener('click', () => {
        const mediaContainer = mediaToggle.closest('.modal-image, .modal-embed');
        openMediaViewer(mediaContainer);
      });
    }
  };

  window.generateProjectModal = function(p) {
    const isTableau = p.embed?.type === 'tableau';
    const isIframe = p.embed?.type === 'iframe';
    const mediaAspect = mediaAspectFromProject(p);

    const visual = (() => {
      if (isIframe) {
        return `
        <div class="modal-embed">
          <div class="modal-embed-loader" role="status" aria-live="polite">
            <span class="modal-embed-spinner" aria-hidden="true"></span>
            <span class="modal-embed-text">Loading demo...</span>
          </div>
          <iframe data-src="${p.embed.url}" data-project-demo-fit="${p.embed.fit === 'viewport' || /(?:^|\/)ask-daniel-demo(?:\.html)?(?:[?#]|$)/.test(p.embed.url) ? 'viewport' : 'content'}" loading="lazy"></iframe>
        </div>`;
      }
      if (!isTableau) {
        const aspectStyle = mediaAspect ? ` style="--media-aspect:${mediaAspect};"` : '';
        return `
        <div class="modal-image media-zoomable"
             ${aspectStyle}
             data-image="${p.image || ''}"
             data-image-width="${p.imageWidth || ''}"
             data-image-height="${p.imageHeight || ''}"
             data-video-mp4="${p.videoMp4 || ''}"
             data-video-webm="${p.videoWebm || ''}"
             data-video-width="${p.videoWidth || p.imageWidth || ''}"
             data-video-height="${p.videoHeight || p.imageHeight || ''}"
             data-title="${p.title || ''}">
          <button class="media-zoom-toggle" type="button" aria-label="Open larger media" aria-pressed="false">
            <span class="media-zoom-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" focusable="false" aria-hidden="true">
                <circle cx="11" cy="11" r="6"></circle>
                <line x1="15" y1="15" x2="21" y2="21"></line>
              </svg>
            </span>
            <span class="sr-only">Open full view</span>
          </button>
          ${projectMedia(p, { mode: 'auto', sizes: '(max-width: 960px) 92vw, 840px' })}
        </div>`;
      }
      const base = p.embed.base || p.embed.url;
      return `
      <div class="modal-embed tableau-fit"
           data-embed-base="${base || ''}"
           data-embed-src=""
           data-title="${p.title || ''}">
        <div class="modal-embed-loader" role="status" aria-live="polite">
          <span class="modal-embed-spinner" aria-hidden="true"></span>
          <span class="modal-embed-text">Loading demo...</span>
        </div>
        <button class="media-zoom-toggle" type="button" aria-label="Open larger media" aria-pressed="false">
          <span class="media-zoom-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" focusable="false" aria-hidden="true">
              <circle cx="11" cy="11" r="6"></circle>
              <line x1="15" y1="15" x2="21" y2="21"></line>
            </svg>
          </span>
          <span class="sr-only">Open full view</span>
        </button>
        <iframe
          loading="lazy"
          allowfullscreen
          data-base="${base}"></iframe>
      </div>`;
    })();

    const textBlock = `
        <div class="modal-text">
          <p class="modal-subtitle">${p.subtitle}</p>
          <h4>Problem</h4><p>${p.problem}</p>
          <h4>Action</h4><ul>${p.actions.map(a => `<li>${a}</li>`).join('')}</ul>
          <h4>Result</h4><ul>${p.results.map(r => `<li>${r}</li>`).join('')}</ul>
        </div>`;

    const contentBlock = isTableau
      ? `<div class="modal-tableau-layout">${textBlock}${visual}</div>`
      : `${textBlock}${visual}`;

    return `
    <div class="modal-content ${(isTableau || isIframe) ? 'modal-wide' : ''}" role="dialog" aria-modal="true" tabindex="0" aria-labelledby="${p.id}-title">
      <button class="modal-copy" type="button" aria-label="Copy link to this project">Copy link</button>
      <button class="modal-close" aria-label="Close dialog">&times;</button>
      <div class="modal-title-strip"><h3 class="modal-title" id="${p.id}-title">${p.title}</h3></div>

      <div class="modal-body ${isTableau ? 'stacked' : ''}">
        <div class="modal-header-details">
          <div class="modal-half">
            <p class="header-label">Tools</p>
            <div class="tool-badges">
              ${p.tools.map(t => `<span class="badge">${t}</span>`).join('')}
            </div>
          </div>
          <div class="modal-divider" aria-hidden="true"></div>
          <div class="modal-half">
            <p class="header-label">Downloads / Links</p>
            <div class="icon-row">
              ${p.resources.map(r => `
                <a href="${r.url}" target="_blank" rel="noopener" title="${r.label}">
                  <img src="${r.icon}" alt="${r.label}" class="icon" width="30" height="30">
                </a>`).join('')}
            </div>
          </div>
        </div>

        ${contentBlock}
      </div>
    </div>`;
  };

  window.addEventListener('message', (e) => {
    const data = e && e.data || {};
    const type = typeof data?.type === 'string' ? data.type : '';
    if (!/^(chatbot|shape|sentence|nonogram|minesweeper|handwriting|digit-generator|covid-outbreak|baby-names|pizza(?:-tips)?|target-empty-package|retail-loss-sales)-demo-resize$/.test(type)) return;
    try {
      const ifrs = document.querySelectorAll('.modal-embed iframe');
      for (const f of ifrs) {
        if (f.contentWindow === e.source && iframeSourceUrl(f)?.origin === e.origin) {
          resizeIframeToContent(f);
          break;
        }
      }
    } catch {}
  });

  document.addEventListener('keydown', (e) => {
    const open = document.querySelector('.modal.active');
    if (e.key === 'Escape') {
      if (closeMediaViewer()) {
        e.preventDefault();
        return;
      }
      if (open) {
        const id = open.id?.replace('-modal', '') || 'modal';
        window.closeModal(id);
      }
      return;
    }
    if (!open) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      const id = open.id?.replace(/-modal$/, '');
      if (!id || !Array.isArray(window.PROJECTS)) return;
      const idx = window.PROJECTS.findIndex(p => p.id === id);
      if (idx < 0) return;
      const nextIdx = e.key === 'ArrowRight'
        ? (idx + 1) % window.PROJECTS.length
        : (idx - 1 + window.PROJECTS.length) % window.PROJECTS.length;
      window.closeModal(id, { restoreFocus: false, immediate: true });
      window.openModal(window.PROJECTS[nextIdx].id);
      e.preventDefault();
    }
  });
})();
