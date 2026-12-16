(() => {
  'use strict';
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const TOOL_ID = 'background-remover';

  // This tool supports two removal modes:
  // - AI matting: high-quality mask (good for hair/fur) using an ISNet/RMBG-style model in the browser.
  // - Legacy color key: fast solid-background removal that preserves the old behavior as a fallback.
  //
  // Key best-practice change vs. the original implementation:
  // - We keep the *original* image for final export and only generate a smaller processing copy to compute the mask.
  //   The mask is then scaled up and applied at export time, preserving the original resolution.

  const form = $('#bgtool-form');
  const fileInput = $('#bgtool-file');
  const dropzone = $('#bgtool-dropzone');
  const fileList = $('#bgtool-filelist');
  const resultsEl = $('#bgtool-results');
  const pickButtons = $$('[data-bgtool="pick"]');

  const countEl = $('#bgtool-count');
  const totalEl = $('#bgtool-total');
  const selectionDetails = $('[data-bgtool="selection-details"]');
  const workspaceSummary = $('[data-bgtool="workspace-summary"]');
  const outputSummary = $('[data-bgtool="output-summary"]');

  const methodSelect = $('#bgtool-method');
  const aiSettings = $('#bgtool-ai-settings');
  const processingOptions = $('.bgtool-detail-options');
  const colorkeySettings = $('#bgtool-colorkey-settings');
  const deviceSelect = $('#bgtool-device');
  const processingSelect = $('#bgtool-processing');
  const progressWrap = $('#bgtool-progress');
  const progressFill = $('#bgtool-progress-fill');
  const progressLabel = $('#bgtool-progress-label');

  const thresholdWrap = $('#bgtool-threshold-wrap');
  const thresholdInput = $('#bgtool-threshold');
  const thresholdValue = $('#bgtool-threshold-value');
  const featherInput = $('#bgtool-feather');
  const featherValue = $('#bgtool-feather-value');
  const silhouetteEnabledInput = $('#bgtool-silhouette-enabled');
  const silhouetteWidthInput = $('#bgtool-silhouette-width');
  const silhouetteWidthValue = $('#bgtool-silhouette-width-value');
  const silhouetteSampleInput = $('#bgtool-silhouette-sample');
  const silhouetteSampleValue = $('#bgtool-silhouette-sample-value');
  const silhouetteColorModeSelect = $('#bgtool-silhouette-color-mode');
  const silhouetteColorWrap = $('#bgtool-silhouette-color-wrap');
  const silhouetteColorInput = $('#bgtool-silhouette-color');
  const silhouetteColorLabel = $('#bgtool-silhouette-color-label');

  const formatSelect = $('#bgtool-format');
  const bgWrap = $('#bgtool-bg-wrap');
  const bgInput = $('#bgtool-bg');
  const bgLabel = $('#bgtool-bg-label');

  const colorInput = $('#bgtool-color');
  const colorLabel = $('#bgtool-color-label');
  const toleranceInput = $('#bgtool-tolerance');
  const toleranceValue = $('#bgtool-tolerance-value');

  const canvas = $('#bgtool-canvas');
  const overlay = $('#bgtool-overlay');
  const statusEl = $('#bgtool-status');
  const dimLabel = $('#bgtool-dim');
  const maskLabel = $('#bgtool-removed');
  const selectedLabel = $('#bgtool-selected');
  const viewButtons = $$('[data-bgtool-view]');

  const refineEnabledInput = $('#bgtool-refine-enabled');
  const brushModeSelect = $('#bgtool-brush-mode');
  const brushSizeInput = $('#bgtool-brush-size');
  const brushSizeValue = $('#bgtool-brush-size-value');
  const clearEditsBtn = $('#bgtool-clear-edits');
  const undoBtn = $('#bgtool-undo');
  const restoreSettingsBtn = $('#bgtool-restore-settings');
  const previewHead = $('.bgtool-preview-head');

  const downloadSelectedBtn = $('#bgtool-download-selected');
  const downloadAllBtn = $('#bgtool-download-all');
  const resetBtn = $('#bgtool-reset');
  const reprocessBtn = $('#bgtool-reprocess');
  const reprocessAllBtn = $('#bgtool-reprocess-all');
  const pendingEl = $('#bgtool-pending');

  if (!form || !fileInput || !dropzone || !canvas || !resultsEl) return;

  const markSessionDirty = () => {
    try {
      document.dispatchEvent(new CustomEvent('tools:session-dirty', { detail: { toolId: TOOL_ID } }));
    } catch {}
  };

  const dispatchToolRunEvent = (eventName, detail = {}) => {
    try {
      document.dispatchEvent(new CustomEvent(eventName, {
        detail: { toolId: TOOL_ID, ...detail }
      }));
    } catch {}
  };

  const classifyRunError = (jobs) => {
    const summary = Array.from(jobs || [])
      .map((job) => String(job?.message || '').toLowerCase())
      .join(' ');
    if (/permission|denied|notallowed/.test(summary)) return 'permission';
    if (/network|failed to fetch|download|cdn|offline/.test(summary)) return 'network';
    if (/not supported|unsupported|content security policy|\bcsp\b|webgl|wasm/.test(summary)) return 'unsupported';
    if (/too large|file limit|smaller version|invalid/.test(summary)) return 'validation';
    if (/model|service unavailable/.test(summary)) return 'service';
    return 'processing';
  };

  const logAsyncError = (scope, err) => {
    const label = String(scope || '').trim() || 'async';
    try {
      console.warn(`[background-remover] ${label}`, err);
    } catch {}
  };

  const LIMITS = Object.freeze({
    maxFiles: 20,
    // We allow large images, but handle oversize uploads gracefully.
    maxFileBytes: 40 * 1024 * 1024,
    maxInputBytes: 160 * 1024 * 1024,
    maxPixels: 80_000_000,
    maxDecodedPixelsTotal: 160_000_000,
    recommendedPixels: 50_000_000,
    // Canvas maximums vary by browser; 16k is a conservative, common cap.
    maxCanvasDim: 16384,
  });

  const BG_REMOVAL_IMPORT_URL = 'https://cdn.jsdelivr.net/npm/@imgly/background-removal@1.7.0/+esm';
  let bgRemovalPromise = null;

  const state = {
    runId: 0,
    working: false,
    reprocessing: false,
    exporting: false,
    selecting: false,
    jobs: [],
    activeJobId: null,
    view: 'cutout',
    maskType: 'alpha',
    thresholdPct: 50,
    featherPx: 0,
    silhouetteEnabled: false,
    silhouetteWidthPx: 6,
    silhouetteSamplePx: 14,
    silhouetteColorMode: 'auto',
    silhouetteColor: '#FFFFFF',
    outputFormat: 'image/png',
    bgColor: '#ffffff',
  };

  const updateLayoutState = () => {
    const hasResults = state.jobs.some((job) => job.status === 'ready' || job.status === 'error');
    const nextState = state.working
      ? 'working'
      : hasResults
        ? 'results'
        : state.jobs.length
          ? 'ready'
          : 'empty';
    if (document.body) document.body.dataset.toolsState = nextState;
  };

  const active = {
    job: null,
    // Processing-size sources used for preview and brush edits.
    sourceCanvas: document.createElement('canvas'),
    sourceCtx: null,
    maskCanvas: document.createElement('canvas'),
    maskCtx: null,
    derivedMaskCanvas: document.createElement('canvas'),
    derivedMaskCtx: null,
    dirtyMask: false,
    drawing: false,
    rafPending: false,
    sampledBgCache: null,
    loadedMaskBlob: null,
  };

  active.sourceCtx = active.sourceCanvas.getContext('2d', { alpha: false });
  active.maskCtx = active.maskCanvas.getContext('2d', { alpha: true });
  active.derivedMaskCtx = active.derivedMaskCanvas.getContext('2d', { alpha: true, willReadFrequently: true });

  const previewCtx = canvas.getContext('2d', { alpha: true });
  if (!previewCtx) return;

  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

  const formatBytes = (bytes) => {
    const size = Math.max(0, Number(bytes) || 0);
    if (size < 1024) return `${size} B`;
    const units = ['KB', 'MB', 'GB'];
    let val = size / 1024;
    let unit = units[0];
    for (let i = 1; i < units.length && val >= 1024; i++) {
      val /= 1024;
      unit = units[i];
    }
    return `${val.toFixed(val >= 10 ? 0 : 1)} ${unit}`;
  };

  const getErrorMessage = (err) => {
    if (!err) return '';
    if (typeof err === 'string') return err;
    if (err instanceof Error) return err.message || '';
    return String(err?.message || err || '');
  };

  const formatAiInitHint = (message) => {
    const msg = String(message || '');
    const looksLikeCsp = /content security policy/i.test(msg) || /violates the following content security policy/i.test(msg);
    const looksLikeBlobImport = /failed to fetch dynamically imported module/i.test(msg) && /blob:/i.test(msg);
    const looksLikeBackend = /no available backend found/i.test(msg);
    if (looksLikeCsp || looksLikeBlobImport) {
      return "AI init blocked (likely CSP). Ensure `script-src blob:` + `worker-src blob:` + `'unsafe-eval'` + `'wasm-unsafe-eval'` are allowed, then hard-refresh. You can also switch to Solid color (legacy).";
    }
    if (looksLikeBackend) {
      return 'AI backend is unavailable. Try hard-refreshing, or use Solid color (legacy).';
    }
    return '';
  };

  const normalizeHex = (hex) => {
    const value = String(hex || '').trim();
    if (!value) return '#000000';
    if (value.startsWith('#') && value.length === 7) return value.toUpperCase();
    if (!value.startsWith('#') && value.length === 6) return `#${value}`.toUpperCase();
    return value.toUpperCase();
  };

  const hexToRgb = (hex) => {
    const cleaned = String(hex || '').replace('#', '').trim();
    const num = parseInt(cleaned || '000000', 16);
    return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 };
  };

  const rgbToHex = (r, g, b) => {
    const rr = clamp(Math.round(Number(r) || 0), 0, 255).toString(16).padStart(2, '0');
    const gg = clamp(Math.round(Number(g) || 0), 0, 255).toString(16).padStart(2, '0');
    const bb = clamp(Math.round(Number(b) || 0), 0, 255).toString(16).padStart(2, '0');
    return `#${rr}${gg}${bb}`.toUpperCase();
  };

  const fileNameBase = (name) => String(name || 'image').replace(/\.[a-z0-9]+$/i, '');
  const fileNameSafe = (name) => String(name || 'image').replace(/[^a-z0-9._-]+/gi, '-').replace(/^-+|-+$/g, '') || 'image';
  const escapeHtml = (value) => String(value || '').replace(/[&<>"']/g, (character) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[character]));

  const extForFormat = (format) => {
    switch (format) {
      case 'image/jpeg': return 'jpg';
      case 'image/webp': return 'webp';
      case 'image/tiff': return 'tif';
      case 'image/png':
      default: return 'png';
    }
  };

  const showOverlay = (msg) => {
    if (!overlay) return;
    overlay.textContent = msg || 'Click or drop photos to start';
    overlay.style.display = 'flex';
  };

  const hideOverlay = () => {
    if (overlay) overlay.style.display = 'none';
  };

  const setStatus = (msg) => {
    if (!statusEl) return;
    statusEl.textContent = String(msg || '');
  };

  const showProgress = (label, ratio) => {
    if (!progressWrap || !progressFill || !progressLabel) return;
    progressWrap.hidden = false;
    progressLabel.textContent = label || 'Loading…';
    const pct = Number.isFinite(ratio) ? clamp(ratio, 0, 1) * 100 : 0;
    progressFill.style.width = `${pct.toFixed(1)}%`;
  };

  const hideProgress = () => {
    if (!progressWrap || !progressFill || !progressLabel) return;
    progressWrap.hidden = true;
    progressFill.style.width = '0%';
    progressLabel.textContent = '';
  };

  const loadBgRemoval = async () => {
    if (!bgRemovalPromise) {
      // Lazy-load the AI library so the tool remains fast to open.
      bgRemovalPromise = import(BG_REMOVAL_IMPORT_URL);
    }
    return await bgRemovalPromise;
  };

  const isBusy = () => state.working || state.reprocessing || state.exporting || state.selecting;
  const readProcessingSettings = () => ({
    method: String(methodSelect?.value || 'ai-best'),
    maxDim: toInt(processingSelect?.value, 1024),
    color: normalizeHex(colorInput?.value || '#ffffff'),
    tolerance: clamp(toInt(toleranceInput?.value, 24), 0, 255),
  });
  const processingSettingsKey = (settings) => JSON.stringify([
    settings.method, settings.maxDim,
    ...(settings.method === 'colorkey' ? [settings.color, settings.tolerance] : []),
  ]);
  const hasPendingSettings = (job) => job?.status === 'ready'
    && job.appliedSettingsKey !== processingSettingsKey(readProcessingSettings());
  const selectedJob = () => state.jobs.find((job) => job.id === state.activeJobId) || null;

  const createJob = (file) => ({
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    file,
    name: file?.name || 'image',
    bytes: file?.size || 0,
    status: 'queued',
    message: '',
    approved: true,
    requestedSettings: readProcessingSettings(),
    appliedSettingsKey: '',
    hasBrushEdits: false,
    previousStroke: null,
    lastRunFailed: false,
    original: { width: 0, height: 0, pixels: 0 },
    processing: { width: 0, height: 0, maxDim: 0, method: '' },
    // Results are stored as blobs + object URLs (small enough to keep for batch previews).
    // We keep an immutable "base" mask so users can revert brush edits.
    baseMaskBlob: null,
    baseCutoutBlob: null,
    maskBlob: null,
    maskUrl: '',
    cutoutBlob: null,
    cutoutUrl: '',
  });

  const replaceDisplayedObjectUrl = (previousUrl, nextUrl = '') => {
    if (!previousUrl) return;
    document.querySelectorAll('img[src]').forEach((image) => {
      if (image.getAttribute('src') !== previousUrl) return;
      if (nextUrl) image.setAttribute('src', nextUrl);
      else image.removeAttribute('src');
    });
  };

  const revokeDetachedObjectUrl = (url, replacementUrl = '') => {
    if (!url) return;
    replaceDisplayedObjectUrl(url, replacementUrl);
    URL.revokeObjectURL(url);
  };

  const replaceJobCutout = (job, blob) => {
    if (!job || !(blob instanceof Blob)) return '';
    const previousUrl = job.cutoutUrl;
    const nextUrl = URL.createObjectURL(blob);
    job.cutoutBlob = blob;
    job.cutoutUrl = nextUrl;
    if (previousUrl && previousUrl !== nextUrl) {
      revokeDetachedObjectUrl(previousUrl, nextUrl);
    }
    return nextUrl;
  };

  const revokeJobUrls = (job) => {
    if (!job) return;
    if (job.maskUrl) URL.revokeObjectURL(job.maskUrl);
    if (job.cutoutUrl) revokeDetachedObjectUrl(job.cutoutUrl);
    job.maskUrl = '';
    job.cutoutUrl = '';
  };

  const updateSummary = () => {
    const totalFiles = state.jobs.length;
    const totalBytes = state.jobs.reduce((sum, j) => sum + (j.bytes || 0), 0);
    if (countEl) countEl.textContent = `${totalFiles} file${totalFiles === 1 ? '' : 's'}`;
    if (totalEl) totalEl.textContent = `Total: ${formatBytes(totalBytes)}`;
    if (selectionDetails) {
      selectionDetails.hidden = !totalFiles;
      if (state.jobs.some((job) => job.status === 'error')) selectionDetails.open = true;
    }
    updateLayoutState();
  };

  const updateWorkspaceSummary = () => {
    const method = { 'ai-best': 'AI best quality', 'ai-fast': 'AI fast', colorkey: 'Solid color' }[methodSelect?.value] || 'AI best quality';
    const edges = $('input[name="bgtool-mask-type"]:checked')?.value === 'binary' ? 'Hard edges' : 'Smooth edges';
    if (workspaceSummary) workspaceSummary.textContent = `${method} · ${edges}`;
    const format = String(formatSelect?.value || 'image/png');
    const transparent = !['image/jpeg', 'image/webp-solid'].includes(format);
    const formatName = { 'image/png': 'PNG', 'image/tiff': 'TIFF', 'image/webp': 'WebP', 'image/jpeg': 'JPEG', 'image/webp-solid': 'WebP' }[format] || 'PNG';
    if (outputSummary) outputSummary.textContent = `${formatName} · ${transparent ? 'Transparent' : 'Solid background'}`;
  };

  const updateMethodVisibility = () => {
    const method = String(methodSelect?.value || 'ai-best');
    const aiOn = method.startsWith('ai-');
    if (aiSettings) aiSettings.hidden = !aiOn;
    if (processingOptions) processingOptions.hidden = !aiOn;
    if (colorkeySettings) colorkeySettings.hidden = aiOn;
    markSessionDirty();
  };

  const updateMaskControls = () => {
    const maskType = state.maskType;
    if (thresholdWrap) thresholdWrap.hidden = maskType !== 'binary';
    if (thresholdValue) thresholdValue.textContent = `${state.thresholdPct}%`;
    if (featherValue) featherValue.textContent = `${state.featherPx} px`;
    if (silhouetteWidthValue) silhouetteWidthValue.textContent = `${state.silhouetteWidthPx} px`;
    if (silhouetteSampleValue) silhouetteSampleValue.textContent = `${state.silhouetteSamplePx} px`;
    if (silhouetteColorLabel) silhouetteColorLabel.textContent = state.silhouetteColor;
  };

  const updateOutputControls = () => {
    const fmt = String(formatSelect?.value || 'image/png');
    state.outputFormat = fmt;
    const needsBg = fmt === 'image/jpeg' || fmt === 'image/webp-solid';
    if (bgWrap) bgWrap.hidden = !needsBg;
    markSessionDirty();
  };

  const updateSilhouetteControls = () => {
    const enabled = !!state.silhouetteEnabled && !isBusy();
    if (silhouetteWidthInput) silhouetteWidthInput.disabled = !enabled;
    if (silhouetteSampleInput) silhouetteSampleInput.disabled = !enabled;
    if (silhouetteColorModeSelect) silhouetteColorModeSelect.disabled = !enabled;
    const manual = enabled && state.silhouetteColorMode === 'manual';
    if (silhouetteColorWrap) silhouetteColorWrap.hidden = !manual;
    if (silhouetteColorInput) silhouetteColorInput.disabled = !manual;
  };

  const updateRefineControls = () => {
    const canEdit = !isBusy() && !!active.job && active.job.status === 'ready';
    if (!canEdit) active.drawing = false;
    const enabled = !!(refineEnabledInput && refineEnabledInput.checked);
    if (refineEnabledInput) refineEnabledInput.disabled = !canEdit;
    if (brushModeSelect) brushModeSelect.disabled = !canEdit || !enabled;
    if (brushSizeInput) brushSizeInput.disabled = !canEdit || !enabled;
    if (clearEditsBtn) clearEditsBtn.disabled = !canEdit || !active.job.hasBrushEdits;
    if (undoBtn) undoBtn.disabled = !canEdit || !active.job.previousStroke;
    canvas.style.touchAction = canEdit && enabled && state.view === 'cutout' ? 'none' : 'auto';
    canvas.style.cursor = (canEdit && enabled && state.view === 'cutout') ? 'crosshair' : 'default';
  };

  const updateActionButtons = () => {
    const busy = isBusy();
    const job = selectedJob();
    const activeReady = !!job && job.status === 'ready';
    const multiple = state.jobs.length > 1;
    const included = state.jobs.filter((item) => item.status === 'ready' && item.approved);
    if (selectedLabel) selectedLabel.textContent = job?.name || 'No photo selected';
    if (downloadSelectedBtn) {
      downloadSelectedBtn.textContent = 'Download photo';
      downloadSelectedBtn.disabled = busy || !activeReady || hasPendingSettings(job);
    }
    if (downloadAllBtn) {
      downloadAllBtn.textContent = included.length > 1
        ? 'Download checked ZIP (' + included.length + ')'
        : 'Download checked (' + included.length + ')';
      downloadAllBtn.hidden = !multiple;
      downloadAllBtn.disabled = busy || !included.length || included.some(hasPendingSettings);
    }
    if (reprocessBtn) {
      reprocessBtn.textContent = state.working || state.reprocessing ? 'Processing…' : 'Reprocess photo';
      reprocessBtn.disabled = busy || !job || !['ready', 'error'].includes(job.status);
    }
    if (reprocessAllBtn) {
      reprocessAllBtn.textContent = 'Reprocess all';
      reprocessAllBtn.hidden = !multiple;
      reprocessAllBtn.disabled = busy || !state.jobs.some((item) => ['ready', 'error'].includes(item.status));
    }
    if (restoreSettingsBtn) restoreSettingsBtn.hidden = busy || !job?.lastRunFailed || !hasPendingSettings(job);
    if (pendingEl) {
      const pending = state.jobs.some(hasPendingSettings);
      pendingEl.textContent = [
        job?.lastRunFailed && hasPendingSettings(job)
          ? 'Reprocessing failed. Restore the previous settings to download your saved cutout.'
          : pending ? 'Settings changed. Reprocess to apply.' : '',
        job?.hasBrushEdits ? 'Reprocessing resets brush edits.' : '',
      ].filter(Boolean).join(' ');
      pendingEl.hidden = busy || !pendingEl.textContent;
    }
    [fileInput, resetBtn, methodSelect, deviceSelect, processingSelect, colorInput, toleranceInput,
      thresholdInput, featherInput, silhouetteEnabledInput, formatSelect, bgInput].forEach((control) => {
      if (control) control.disabled = busy;
    });
    pickButtons.forEach((button) => { button.disabled = busy; });
    $$('input[name="bgtool-mask-type"]').forEach((input) => { input.disabled = busy; });
    if (overlay) {
      overlay.setAttribute('aria-disabled', String(busy));
      overlay.tabIndex = busy ? -1 : 0;
    }
    updateSilhouetteControls();
    updateRefineControls();
    viewButtons.forEach((btn) => {
      btn.disabled = busy || !activeReady;
      btn.classList.toggle('is-active', activeReady && btn.dataset.bgtoolView === state.view);
      btn.setAttribute('aria-pressed', String(btn.dataset.bgtoolView === state.view));
    });
    resultsEl.querySelectorAll('.bgtool-result').forEach((card) => {
      const selected = card.dataset.bgtoolSelect === state.activeJobId;
      card.classList.toggle('is-selected', selected);
      card.querySelector('.bgtool-result-select')?.setAttribute('aria-pressed', String(selected));
      const item = state.jobs.find((entry) => entry.id === card.dataset.bgtoolSelect);
      card.querySelectorAll('button, input').forEach((control) => {
        control.disabled = busy || !item
          || (control.hasAttribute('data-bgtool-approve') && item.status !== 'ready')
          || ((control.hasAttribute('data-bgtool-select') || control.hasAttribute('data-bgtool-rerun')) && !['ready', 'error'].includes(item.status));
      });
    });
  };

  const renderFileList = () => {
    if (!fileList) return;
    const rows = state.jobs.map((job) => {
      const status = job.status;
      const metaParts = [];
      if (job.original.width && job.original.height) metaParts.push(`${job.original.width}×${job.original.height}`);
      metaParts.push(formatBytes(job.bytes));
      const meta = metaParts.join(' · ');
      const disabled = status === 'processing' ? 'disabled' : '';
      const statusLabel = status === 'queued'
        ? 'Queued'
        : status === 'processing'
          ? 'Processing…'
          : status === 'ready'
            ? 'Ready'
            : 'Error';
      const message = job.message ? `<p class="bgtool-item-message">${escapeHtml(job.message)}</p>` : '';
      return `
        <li class="bgtool-item ${status === 'error' ? 'is-error' : ''}" data-bgtool-id="${job.id}">
          <div class="bgtool-item-main">
            <div class="bgtool-item-title">${escapeHtml(job.name)}</div>
            <div class="bgtool-item-meta">${meta}</div>
            ${message}
          </div>
          <div class="bgtool-item-actions">
            <span class="bgtool-pill">${statusLabel}</span>
            <button type="button" class="btn-ghost" data-bgtool-remove="${job.id}" ${disabled}>Remove</button>
          </div>
        </li>
      `;
    });
    fileList.innerHTML = rows.join('');
  };

  const renderResults = () => {
    const cards = state.jobs
      .map((job) => {
        const selected = job.id === state.activeJobId;
        const unavailable = isBusy() || !['ready', 'error'].includes(job.status);
        const thumb = job.cutoutUrl
          ? `<img class="bgtool-result-thumb" src="${job.cutoutUrl}" alt="Cutout preview for ${escapeHtml(job.name)}">`
          : `<div class="bgtool-result-thumb bgtool-result-thumb-empty" aria-hidden="true"></div>`;
        const rerun = `<button type="button" class="btn-secondary bgtool-result-rerun" data-bgtool-rerun="${job.id}" ${unavailable ? 'disabled' : ''}>Reprocess</button>`;
        const dims = job.original.width && job.original.height ? `${job.original.width}×${job.original.height}` : '—';
        const checked = job.approved ? 'checked' : '';
        const message = ['queued', 'processing'].includes(job.status)
          ? `<p class="bgtool-result-message" role="status">${job.status === 'queued' ? 'Queued' : 'Processing…'}</p>`
          : !job.message ? '' : job.status === 'error'
          ? `<p class="bgtool-result-message" role="status">${escapeHtml(job.message)}</p>`
          : `<details class="bgtool-result-details"><summary>Processing details</summary><p class="bgtool-result-message">${escapeHtml(job.message)}</p></details>`;
        return `
          <article class="bgtool-result ${selected ? 'is-selected' : ''}" data-bgtool-select="${job.id}">
            ${thumb}
            <div class="bgtool-result-body">
              <button type="button" class="bgtool-result-select" data-bgtool-select="${job.id}" aria-pressed="${selected}" ${unavailable ? 'disabled' : ''}>${escapeHtml(job.name)}</button>
              <div class="bgtool-result-meta">${dims} · ${formatBytes(job.bytes)}</div>
              ${message}
            </div>
            <div class="bgtool-result-actions">
              <label class="bgtool-option bgtool-approve">
                <input type="checkbox" data-bgtool-approve="${job.id}" aria-label="Include ${escapeHtml(job.name)} in batch download" ${checked} ${isBusy() || job.status !== 'ready' ? 'disabled' : ''}>
              </label>
              ${rerun}
              <button type="button" class="btn-ghost bgtool-result-remove" data-bgtool-remove="${job.id}" aria-label="Remove ${escapeHtml(job.name)}" ${isBusy() ? 'disabled' : ''}>Remove</button>
            </div>
          </article>
        `;
      });

    resultsEl.innerHTML = cards.join('') || '<p class="bgtool-empty">Processed results will appear here.</p>';
  };

  const readImageBitmap = async (file) => {
    // Attempt to respect EXIF orientation without requiring any additional libraries.
    // (Not all browsers support the imageOrientation option; we fall back safely.)
    const blob = file instanceof Blob ? file : new Blob([await file.arrayBuffer()]);
    try {
      return await createImageBitmap(blob, { imageOrientation: 'from-image' });
    } catch {
      return await createImageBitmap(blob);
    }
  };

  const drawContain = (ctx, bitmap, targetW, targetH) => {
    const sw = bitmap.width;
    const sh = bitmap.height;
    const scale = Math.min(targetW / sw, targetH / sh);
    const dw = Math.max(1, Math.round(sw * scale));
    const dh = Math.max(1, Math.round(sh * scale));
    const dx = Math.round((targetW - dw) / 2);
    const dy = Math.round((targetH - dh) / 2);
    ctx.clearRect(0, 0, targetW, targetH);
    ctx.drawImage(bitmap, dx, dy, dw, dh);
    return { drawW: dw, drawH: dh, drawX: dx, drawY: dy, scale };
  };

  const toInt = (value, fallback) => {
    const num = Number.parseInt(String(value), 10);
    return Number.isFinite(num) ? num : fallback;
  };

  const computeProcessingSize = (width, height, maxDim) => {
    const safeMax = clamp(toInt(maxDim, 1024), 512, 4096);
    const scale = Math.min(1, safeMax / Math.max(width, height));
    return {
      width: Math.max(1, Math.round(width * scale)),
      height: Math.max(1, Math.round(height * scale)),
      maxDim: safeMax,
    };
  };

  const canvasToBlob = (srcCanvas, mime, quality) => new Promise((resolve, reject) => {
    try {
      srcCanvas.toBlob((blob) => {
        if (!blob) {
          reject(new Error('Unable to export image (browser blocked).'));
          return;
        }
        resolve(blob);
      }, mime, quality);
    } catch (err) {
      reject(err);
    }
  });

  const deriveMaskCanvas = (baseMaskCanvas, { targetW, targetH, maskType, thresholdPct, featherPx, blurScale }) => {
    if (!active.derivedMaskCtx) return baseMaskCanvas;
    const w = targetW || baseMaskCanvas.width;
    const h = targetH || baseMaskCanvas.height;

    active.derivedMaskCanvas.width = w;
    active.derivedMaskCanvas.height = h;
    const ctx = active.derivedMaskCtx;
    ctx.clearRect(0, 0, w, h);

    // Feather: blur the mask in *output pixels*. For preview, we scale the blur down.
    const blurPx = clamp((Number(featherPx) || 0) * (Number(blurScale) || 1), 0, 40);
    ctx.filter = blurPx > 0 ? `blur(${blurPx}px)` : 'none';
    ctx.drawImage(baseMaskCanvas, 0, 0, w, h);
    ctx.filter = 'none';

    if (maskType === 'binary') {
      // Create a binary mask from the alpha matte.
      const threshold = clamp(Number(thresholdPct) || 50, 1, 99) / 100;
      const img = ctx.getImageData(0, 0, w, h);
      const data = img.data;
      for (let i = 0; i < data.length; i += 4) {
        const a = data[i + 3] / 255;
        data[i] = 255;
        data[i + 1] = 255;
        data[i + 2] = 255;
        data[i + 3] = a >= threshold ? 255 : 0;
      }
      ctx.putImageData(img, 0, 0);
    }

    return active.derivedMaskCanvas;
  };

  const rgbToCss = ({ r, g, b }) => `rgb(${clamp(r, 0, 255)}, ${clamp(g, 0, 255)}, ${clamp(b, 0, 255)})`;

  const createSilhouetteRingCanvas = (maskCanvas, widthPx) => {
    const w = maskCanvas?.width || 0;
    const h = maskCanvas?.height || 0;
    const width = clamp(Number(widthPx) || 0, 0, 64);
    if (!w || !h || width < 0.35) return null;

    const ring = document.createElement('canvas');
    ring.width = w;
    ring.height = h;
    const ctx = ring.getContext('2d', { alpha: true, willReadFrequently: true });
    if (!ctx) return null;

    // Build an outside-only contour band by blurring the matte, then removing the subject area.
    const blurPx = clamp((width * 0.9) + 0.6, 0.6, 64);
    ctx.clearRect(0, 0, w, h);
    ctx.filter = `blur(${blurPx}px)`;
    ctx.drawImage(maskCanvas, 0, 0, w, h);
    ctx.filter = 'none';
    ctx.globalCompositeOperation = 'destination-out';
    ctx.drawImage(maskCanvas, 0, 0, w, h);
    ctx.globalCompositeOperation = 'source-over';

    return ring;
  };

  const weightedMedianFromHistogram = (hist, totalWeight) => {
    if (!hist || !hist.length || totalWeight <= 0) return 255;
    const target = totalWeight * 0.5;
    let acc = 0;
    for (let i = 0; i < hist.length; i++) {
      acc += hist[i];
      if (acc >= target) return i;
    }
    return 255;
  };

  const sampleBorderColor = (srcData, w, h) => {
    const hr = new Float64Array(256);
    const hg = new Float64Array(256);
    const hb = new Float64Array(256);
    let totalWeight = 0;

    const samplePixel = (x, y, weight) => {
      const idx = ((y * w) + x) * 4;
      const r = srcData[idx];
      const g = srcData[idx + 1];
      const b = srcData[idx + 2];
      hr[r] += weight;
      hg[g] += weight;
      hb[b] += weight;
      totalWeight += weight;
    };

    const step = Math.max(1, Math.round(Math.max(w, h) / 256));
    for (let x = 0; x < w; x += step) {
      samplePixel(x, 0, 1);
      samplePixel(x, h - 1, 1);
    }
    for (let y = 0; y < h; y += step) {
      samplePixel(0, y, 1);
      samplePixel(w - 1, y, 1);
    }

    return {
      r: weightedMedianFromHistogram(hr, totalWeight),
      g: weightedMedianFromHistogram(hg, totalWeight),
      b: weightedMedianFromHistogram(hb, totalWeight),
    };
  };

  const sampleBackgroundColorAroundMask = (sourceCtx, maskCanvas, samplePx) => {
    const w = maskCanvas?.width || 0;
    const h = maskCanvas?.height || 0;
    if (!sourceCtx || !w || !h) return { r: 255, g: 255, b: 255 };

    const src = sourceCtx.getImageData(0, 0, w, h);
    const srcData = src.data;
    const sampleRing = createSilhouetteRingCanvas(maskCanvas, samplePx);
    if (!sampleRing) return sampleBorderColor(srcData, w, h);

    const ringCtx = sampleRing.getContext('2d', { alpha: true, willReadFrequently: true });
    if (!ringCtx) return sampleBorderColor(srcData, w, h);
    const ringData = ringCtx.getImageData(0, 0, w, h).data;

    const hr = new Float64Array(256);
    const hg = new Float64Array(256);
    const hb = new Float64Array(256);
    let totalWeight = 0;

    for (let i = 0; i < ringData.length; i += 4) {
      const weight = ringData[i + 3];
      if (weight < 8) continue;
      hr[srcData[i]] += weight;
      hg[srcData[i + 1]] += weight;
      hb[srcData[i + 2]] += weight;
      totalWeight += weight;
    }

    if (totalWeight < 2048) {
      return sampleBorderColor(srcData, w, h);
    }

    return {
      r: weightedMedianFromHistogram(hr, totalWeight),
      g: weightedMedianFromHistogram(hg, totalWeight),
      b: weightedMedianFromHistogram(hb, totalWeight),
    };
  };

  const resolveSilhouetteColorForActive = (job, samplePx, maskCanvas) => {
    if (state.silhouetteColorMode === 'manual') {
      return hexToRgb(state.silhouetteColor);
    }
    const mask = maskCanvas || active.maskCanvas;
    if (!job || !active.sourceCtx || !mask?.width || !mask?.height) {
      return { r: 255, g: 255, b: 255 };
    }
    const normalizedSamplePx = clamp(Number(samplePx) || 1, 1, 64);
    const key = [
      job.id,
      `${mask.width}x${mask.height}`,
      normalizedSamplePx.toFixed(2),
      state.maskType,
      state.thresholdPct,
      state.featherPx,
    ].join('|');
    if (active.sampledBgCache && active.sampledBgCache.key === key) {
      return active.sampledBgCache.rgb;
    }
    const rgb = sampleBackgroundColorAroundMask(active.sourceCtx, mask, normalizedSamplePx);
    active.sampledBgCache = { key, rgb };
    return rgb;
  };

  const analyzeMaskBlobQuality = async (maskBlob, width, height) => {
    const bitmap = await createImageBitmap(maskBlob);
    const scan = document.createElement('canvas');
    scan.width = width;
    scan.height = height;
    const sctx = scan.getContext('2d', { alpha: true, willReadFrequently: true });
    if (!sctx) {
      if (bitmap && typeof bitmap.close === 'function') bitmap.close();
      return { coverage: 0.5, softRatio: 0.05 };
    }

    sctx.clearRect(0, 0, width, height);
    sctx.drawImage(bitmap, 0, 0, width, height);
    if (bitmap && typeof bitmap.close === 'function') bitmap.close();

    const data = sctx.getImageData(0, 0, width, height).data;
    const sampleStride = (width * height) > 6_000_000 ? 2 : 1;
    const jump = 4 * sampleStride;
    let samples = 0;
    let kept = 0;
    let soft = 0;

    for (let i = 0; i < data.length; i += jump) {
      const a = data[i + 3];
      samples++;
      if (a > 8) kept++;
      if (a > 8 && a < 245) soft++;
    }

    const coverage = kept / Math.max(1, samples);
    const softRatio = soft / Math.max(1, kept);
    return { coverage, softRatio };
  };

  const maskLooksSuspicious = ({ coverage, softRatio }) => {
    if (!Number.isFinite(coverage) || !Number.isFinite(softRatio)) return true;
    if (coverage < 0.003 || coverage > 0.995) return true;
    if (coverage > 0.97 && softRatio < 0.001) return true;
    return false;
  };

  const renderActivePreview = () => {
    if (!active.job || active.job.status !== 'ready') {
      previewCtx.clearRect(0, 0, canvas.width, canvas.height);
      showOverlay('Add photos');
      updateActionButtons();
      updateRefineControls();
      return;
    }

    const job = active.job;
    hideOverlay();

    const w = active.sourceCanvas.width;
    const h = active.sourceCanvas.height;
    canvas.width = w;
    canvas.height = h;
    previewCtx.clearRect(0, 0, w, h);

    const originalW = job.original.width || 0;
    const originalH = job.original.height || 0;
    if (dimLabel && originalW && originalH) dimLabel.textContent = `Size: ${originalW} × ${originalH}`;
    if (selectedLabel) selectedLabel.textContent = job.name;

    // Preview blur should be scaled down vs. the final export, because the preview canvas is smaller.
    const exportScale = Math.max(1, (originalW || w) / w, (originalH || h) / h);
    const previewBlurScale = 1 / exportScale;
    const maskForPreview = deriveMaskCanvas(active.maskCanvas, {
      targetW: w,
      targetH: h,
      maskType: state.maskType,
      thresholdPct: state.thresholdPct,
      featherPx: state.featherPx,
      blurScale: previewBlurScale,
    });

    if (state.view === 'original') {
      previewCtx.drawImage(active.sourceCanvas, 0, 0);
      if (maskLabel) maskLabel.textContent = 'Mask: (hidden)';
      updateRefineControls();
      updateActionButtons();
      return;
    }

    if (state.view === 'mask') {
      previewCtx.fillStyle = '#0B0F14';
      previewCtx.fillRect(0, 0, w, h);
      previewCtx.drawImage(maskForPreview, 0, 0);
      if (maskLabel) maskLabel.textContent = `Mask: ${state.maskType === 'binary' ? 'binary' : 'alpha matte'}`;
      updateRefineControls();
      updateActionButtons();
      return;
    }

    const previewSilhouetteWidth = state.silhouetteWidthPx / exportScale;
    const previewSilhouetteSample = state.silhouetteSamplePx / exportScale;
    const silhouetteOn = !!state.silhouetteEnabled && previewSilhouetteWidth > 0;
    const silhouetteRgb = silhouetteOn ? resolveSilhouetteColorForActive(job, previewSilhouetteSample, maskForPreview) : null;

    // Cutout view: apply the (possibly edited) mask to the processing-size source.
    previewCtx.drawImage(active.sourceCanvas, 0, 0);
    previewCtx.globalCompositeOperation = 'destination-in';
    previewCtx.drawImage(maskForPreview, 0, 0);
    if (silhouetteOn && silhouetteRgb) {
      const ring = createSilhouetteRingCanvas(maskForPreview, previewSilhouetteWidth);
      if (ring) {
        const ringCtx = ring.getContext('2d', { alpha: true });
        if (ringCtx) {
          ringCtx.globalCompositeOperation = 'source-in';
          ringCtx.fillStyle = rgbToCss(silhouetteRgb);
          ringCtx.fillRect(0, 0, ring.width, ring.height);
          ringCtx.globalCompositeOperation = 'source-over';
          previewCtx.globalCompositeOperation = 'destination-over';
          previewCtx.drawImage(ring, 0, 0);
        }
      }
    }
    previewCtx.globalCompositeOperation = 'source-over';
    if (maskLabel) {
      const maskPart = `Mask: ${state.maskType === 'binary' ? 'binary' : 'alpha matte'} · Feather ${state.featherPx}px`;
      if (silhouetteOn && silhouetteRgb) {
        maskLabel.textContent = `${maskPart} · Silhouette ${rgbToHex(silhouetteRgb.r, silhouetteRgb.g, silhouetteRgb.b)} (${state.silhouetteWidthPx}px)`;
      } else {
        maskLabel.textContent = maskPart;
      }
    }

    updateRefineControls();
    updateActionButtons();
  };

  const schedulePreviewRender = () => {
    if (active.rafPending) return;
    active.rafPending = true;
    window.requestAnimationFrame(() => {
      active.rafPending = false;
      renderActivePreview();
    });
  };

  const commitActiveMask = async () => {
    if (!active.job || !active.dirtyMask) return;
    const job = active.job;
    const newMaskBlob = await canvasToBlob(active.maskCanvas, 'image/png');
    if (job.maskBlob && job.maskUrl) URL.revokeObjectURL(job.maskUrl);
    job.maskBlob = newMaskBlob;
    job.maskUrl = URL.createObjectURL(newMaskBlob);
    active.loadedMaskBlob = newMaskBlob;

    // Refresh the stored cutout thumbnail so batch previews match the edited mask.
    try {
      const cutoutCanvas = document.createElement('canvas');
      cutoutCanvas.width = job.processing.width;
      cutoutCanvas.height = job.processing.height;
      const cutoutCtx = cutoutCanvas.getContext('2d', { alpha: true });
      if (cutoutCtx) {
        cutoutCtx.drawImage(active.sourceCanvas, 0, 0);
        cutoutCtx.globalCompositeOperation = 'destination-in';
        cutoutCtx.drawImage(active.maskCanvas, 0, 0);
        cutoutCtx.globalCompositeOperation = 'source-over';
        const newCutoutBlob = await canvasToBlob(cutoutCanvas, 'image/png');
        replaceJobCutout(job, newCutoutBlob);
      }
    } catch {}

    active.dirtyMask = false;
    active.sampledBgCache = null;
    markSessionDirty();
  };

  const loadJobIntoActive = async (job, currentRunId) => {
    active.job = job;
    active.loadedMaskBlob = null;
    active.dirtyMask = false;
    active.drawing = false;
    active.sampledBgCache = null;

    if (!job || job.status !== 'ready') {
      schedulePreviewRender();
      return;
    }

    // Build a processing-size source canvas for previews and edits.
    const bitmap = await readImageBitmap(job.file);
    if (currentRunId !== state.runId || active.job !== job) {
      if (bitmap && typeof bitmap.close === 'function') bitmap.close();
      return;
    }

    active.sourceCanvas.width = job.processing.width;
    active.sourceCanvas.height = job.processing.height;
    drawContain(active.sourceCtx, bitmap, job.processing.width, job.processing.height);

    if (bitmap && typeof bitmap.close === 'function') bitmap.close();

    // Load the latest saved mask (including edits) into an editable canvas.
    active.maskCanvas.width = job.processing.width;
    active.maskCanvas.height = job.processing.height;
    active.maskCtx.clearRect(0, 0, job.processing.width, job.processing.height);
    if (job.maskBlob) {
      const maskBitmap = await createImageBitmap(job.maskBlob);
      if (currentRunId !== state.runId || active.job !== job) {
        if (maskBitmap && typeof maskBitmap.close === 'function') maskBitmap.close();
        return;
      }
      active.maskCtx.drawImage(maskBitmap, 0, 0, job.processing.width, job.processing.height);
      if (maskBitmap && typeof maskBitmap.close === 'function') maskBitmap.close();
    }

    active.loadedMaskBlob = job.maskBlob;
    schedulePreviewRender();
  };

  const selectJob = async (jobId, { allowWhileWorking = false } = {}) => {
    if (isBusy() && !allowWhileWorking) return false;
    const job = state.jobs.find((j) => j.id === jobId) || null;
    if (!job || !['ready', 'error'].includes(job.status)) return false;
    const currentRunId = state.runId;
    state.selecting = true;
    updateActionButtons();
    try {
      await commitActiveMask();
      if (currentRunId !== state.runId || !state.jobs.includes(job)) return false;
      state.activeJobId = jobId;
      await loadJobIntoActive(job, currentRunId);
      markSessionDirty();
      return true;
    } finally {
      state.selecting = false;
      updateActionButtons();
    }
  };

  const ensureCanvasLimits = (width, height, label) => {
    const maxDim = LIMITS.maxCanvasDim;
    if (width > maxDim || height > maxDim) {
      throw new Error(`${label || 'Image'} is too large for this browser (max dimension ≈ ${maxDim}px).`);
    }
  };

  const buildExportCanvas = async (job, { bgFillCss, exportMaskType }) => {
    const bitmap = await readImageBitmap(job.file);
    const w = bitmap.width;
    const h = bitmap.height;
    ensureCanvasLimits(w, h, 'Export');

    // Rebuild an export mask at the *original* resolution by scaling up the edited mask.
    // This preserves original resolution while keeping mask generation efficient.
    const maskScale = Math.max(1, w / job.processing.width, h / job.processing.height);
    const exportMaskCanvas = document.createElement('canvas');
    exportMaskCanvas.width = w;
    exportMaskCanvas.height = h;
    const exportMaskCtx = exportMaskCanvas.getContext('2d', { alpha: true });
    if (!exportMaskCtx) throw new Error('Unable to create export canvas.');

    exportMaskCtx.clearRect(0, 0, w, h);

    if (exportMaskType === 'binary') {
      // Avoid thresholding at full resolution (can be huge memory for 50MP images).
      // Instead, threshold at processing resolution, then scale up with nearest-neighbor
      // so the export stays binary without allocating a giant ImageData buffer.
      const binaryBaseMask = deriveMaskCanvas(active.maskCanvas, {
        targetW: job.processing.width,
        targetH: job.processing.height,
        maskType: 'binary',
        thresholdPct: state.thresholdPct,
        featherPx: state.featherPx,
        blurScale: 1 / maskScale,
      });
      exportMaskCtx.imageSmoothingEnabled = false;
      exportMaskCtx.drawImage(binaryBaseMask, 0, 0, w, h);
      exportMaskCtx.imageSmoothingEnabled = true;
    } else {
      const maskForExport = deriveMaskCanvas(active.maskCanvas, {
        targetW: w,
        targetH: h,
        maskType: 'alpha',
        thresholdPct: state.thresholdPct,
        featherPx: state.featherPx,
        blurScale: 1,
      });
      exportMaskCtx.drawImage(maskForExport, 0, 0, w, h);
    }

    // Create cutout via canvas compositing (no pixel loops) so large images stay manageable.
    const cutoutCanvas = document.createElement('canvas');
    cutoutCanvas.width = w;
    cutoutCanvas.height = h;
    const cutoutCtx = cutoutCanvas.getContext('2d', { alpha: true });
    if (!cutoutCtx) throw new Error('Unable to create export canvas.');
    cutoutCtx.drawImage(bitmap, 0, 0);
    cutoutCtx.globalCompositeOperation = 'destination-in';
    cutoutCtx.drawImage(exportMaskCanvas, 0, 0);
    cutoutCtx.globalCompositeOperation = 'source-over';

    const silhouetteOn = !!state.silhouetteEnabled && state.silhouetteWidthPx > 0;

    // Fast path: transparent cutout with no silhouette layer.
    if (!bgFillCss && !silhouetteOn) {
      if (bitmap && typeof bitmap.close === 'function') bitmap.close();
      return cutoutCanvas;
    }

    const outCanvas = document.createElement('canvas');
    outCanvas.width = w;
    outCanvas.height = h;
    const outCtx = outCanvas.getContext('2d', { alpha: true });
    if (!outCtx) throw new Error('Unable to create export canvas.');

    if (bgFillCss) {
      outCtx.fillStyle = bgFillCss;
      outCtx.fillRect(0, 0, w, h);
    }

    if (silhouetteOn) {
      const exportSilhouetteWidth = state.silhouetteWidthPx / maskScale;
      const exportSilhouetteSample = state.silhouetteSamplePx / maskScale;
      const maskForSilhouette = deriveMaskCanvas(active.maskCanvas, {
        targetW: job.processing.width,
        targetH: job.processing.height,
        maskType: state.maskType,
        thresholdPct: state.thresholdPct,
        featherPx: state.featherPx,
        blurScale: 1 / maskScale,
      });
      const ring = createSilhouetteRingCanvas(maskForSilhouette, exportSilhouetteWidth);
      if (ring) {
        const ringRgb = resolveSilhouetteColorForActive(job, exportSilhouetteSample, maskForSilhouette);
        const ringCtx = ring.getContext('2d', { alpha: true });
        if (ringCtx) {
          ringCtx.globalCompositeOperation = 'source-in';
          ringCtx.fillStyle = rgbToCss(ringRgb);
          ringCtx.fillRect(0, 0, ring.width, ring.height);
          ringCtx.globalCompositeOperation = 'source-over';
          outCtx.drawImage(ring, 0, 0, w, h);
        }
      }
    }

    outCtx.drawImage(cutoutCanvas, 0, 0);
    if (bitmap && typeof bitmap.close === 'function') bitmap.close();
    return outCanvas;
  };

  const ensureUtif = async () => {
    if (window.UTIF && typeof window.UTIF.encodeImage === 'function') return window.UTIF;

    // Lazy-load UTIF only when the user selects TIFF export to keep the tool lightweight.
    await new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = 'https://cdn.jsdelivr.net/npm/utif@3.1.0/UTIF.min.js';
      script.async = true;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error('Failed to load TIFF encoder.'));
      document.head.appendChild(script);
    });

    if (!window.UTIF || typeof window.UTIF.encodeImage !== 'function') {
      throw new Error('TIFF encoder is unavailable.');
    }
    return window.UTIF;
  };

  const exportBlobForJob = async (job) => {
    const fmt = state.outputFormat;
    const wantsSolid = fmt === 'image/jpeg' || fmt === 'image/webp-solid';
    const bgFillCss = wantsSolid ? normalizeHex(bgInput?.value || state.bgColor) : '';
    const mime = fmt === 'image/webp-solid' ? 'image/webp' : fmt;

    // Ensure the active mask is saved before exporting (so brush edits are included).
    if (active.job && active.job.id === job.id) await commitActiveMask();

    // If exporting a job that's not currently active, load its mask into the active editor.
    // This keeps mask derivation consistent for both preview and exports.
    if (!active.job || active.job.id !== job.id || active.loadedMaskBlob !== job.maskBlob) {
      await loadJobIntoActive(job, state.runId);
    }

    const exportCanvas = await buildExportCanvas(job, {
      bgFillCss,
      exportMaskType: state.maskType,
    });

    if (mime === 'image/tiff') {
      const UTIF = await ensureUtif();
      const ctx = exportCanvas.getContext('2d', { alpha: true, willReadFrequently: true });
      if (!ctx) throw new Error('Unable to create TIFF image.');
      const img = ctx.getImageData(0, 0, exportCanvas.width, exportCanvas.height);
      const tiff = UTIF.encodeImage(img.data.buffer, exportCanvas.width, exportCanvas.height);
      return new Blob([tiff], { type: 'image/tiff' });
    }

    const quality = (mime === 'image/jpeg' || mime === 'image/webp') ? 0.92 : undefined;
    return await canvasToBlob(exportCanvas, mime, quality);
  };

  const triggerDownload = (blob, filename) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.rel = 'noopener';
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 2000);
  };

  const downloadSelected = async () => {
    const job = selectedJob();
    if (isBusy() || !job || job.status !== 'ready' || hasPendingSettings(job)) return;
    state.exporting = true;
    updateActionButtons();
    setStatus('Preparing download…');
    try {
      const blob = await exportBlobForJob(job);
      const ext = extForFormat(state.outputFormat === 'image/webp-solid' ? 'image/webp' : state.outputFormat);
      const name = `${fileNameSafe(fileNameBase(job.name))}-cutout.${ext}`;
      triggerDownload(blob, name);
      setStatus('Download started.');
    } catch (err) {
      setStatus(err?.message || 'Unable to export that file.');
    } finally {
      state.exporting = false;
      updateActionButtons();
    }
  };

  const downloadApproved = async () => {
    if (isBusy()) return;
    const jobs = state.jobs.filter((j) => j.status === 'ready' && j.approved);
    if (!jobs.length || jobs.some(hasPendingSettings)) return;
    const previousSelection = selectedJob();
    setStatus(`Preparing ${jobs.length} download${jobs.length === 1 ? '' : 's'}…`);
    state.exporting = true;
    updateLayoutState();
    updateActionButtons();
    try {
      const files = [];
      let total = 0;
      let separate = jobs.length === 1 || !window.MediaZip;
      for (let i = 0; i < jobs.length; i++) {
        const blob = await exportBlobForJob(jobs[i]);
        const ext = extForFormat(state.outputFormat === 'image/webp-solid' ? 'image/webp' : state.outputFormat);
        const name = `${fileNameSafe(fileNameBase(jobs[i].name))}-cutout.${ext}`;
        total += blob.size;
        files.push({ blob, name });
        if (!separate && total > window.MediaZip.maxBytes) separate = true;
        if (separate) {
          for (const file of files) {
            triggerDownload(file.blob, file.name);
            await new Promise((resolve) => window.setTimeout(resolve, 180));
          }
          files.length = 0;
        }
      }
      if (separate) {
        setStatus(jobs.length === 1 ? 'Download started.' : 'Files download separately. Allow multiple downloads if prompted.');
      } else {
        triggerDownload(await window.MediaZip.buildZipBlob(files), 'cutouts.zip');
        setStatus('ZIP download started.');
      }
    } catch (err) {
      setStatus(err?.message || 'Unable to export one of the approved images.');
    } finally {
      if (previousSelection && state.jobs.includes(previousSelection)) {
        await loadJobIntoActive(previousSelection, state.runId).catch((err) => logAsyncError('download:restore-selection', err));
      }
      state.exporting = false;
      updateLayoutState();
      updateActionButtons();
    }
  };

  const processJobLegacy = async (job, bitmap, currentRunId) => {
    const settings = job.requestedSettings;
    const target = hexToRgb(settings.color);
    const tolerance = settings.tolerance;

    const maxDim = settings.maxDim;
    const processing = computeProcessingSize(bitmap.width, bitmap.height, maxDim);
    job.processing.width = processing.width;
    job.processing.height = processing.height;
    job.processing.maxDim = processing.maxDim;
    job.processing.method = 'colorkey';

    const sourceCanvas = document.createElement('canvas');
    sourceCanvas.width = processing.width;
    sourceCanvas.height = processing.height;
    const sourceCtx = sourceCanvas.getContext('2d', { alpha: false });
    if (!sourceCtx) throw new Error('Unable to create processing canvas.');
    drawContain(sourceCtx, bitmap, processing.width, processing.height);

    // Create a binary mask by measuring distance to the target background color.
    const img = sourceCtx.getImageData(0, 0, processing.width, processing.height);
    const data = img.data;
    const mask = document.createElement('canvas');
    mask.width = processing.width;
    mask.height = processing.height;
    const maskCtx = mask.getContext('2d', { alpha: true });
    if (!maskCtx) throw new Error('Unable to create mask.');
    const out = maskCtx.createImageData(processing.width, processing.height);
    const outData = out.data;

    let removed = 0;
    for (let i = 0; i < data.length; i += 4) {
      const dr = data[i] - target.r;
      const dg = data[i + 1] - target.g;
      const db = data[i + 2] - target.b;
      const dist = Math.sqrt(dr * dr + dg * dg + db * db);
      const keep = dist > tolerance;
      outData[i] = 255;
      outData[i + 1] = 255;
      outData[i + 2] = 255;
      outData[i + 3] = keep ? 255 : 0;
      if (!keep) removed++;
    }
    maskCtx.putImageData(out, 0, 0);

    if (currentRunId !== state.runId) return;

    const maskBlob = await canvasToBlob(mask, 'image/png');
    if (currentRunId !== state.runId) return;
    job.baseMaskBlob = maskBlob;
    job.maskBlob = maskBlob;
    job.maskUrl = URL.createObjectURL(maskBlob);

    // Store a quick cutout preview.
    const cutoutCanvas = document.createElement('canvas');
    cutoutCanvas.width = processing.width;
    cutoutCanvas.height = processing.height;
    const cutoutCtx = cutoutCanvas.getContext('2d', { alpha: true });
    if (!cutoutCtx) throw new Error('Unable to create cutout.');
    cutoutCtx.drawImage(sourceCanvas, 0, 0);
    cutoutCtx.globalCompositeOperation = 'destination-in';
    cutoutCtx.drawImage(mask, 0, 0);
    cutoutCtx.globalCompositeOperation = 'source-over';
    const cutoutBlob = await canvasToBlob(cutoutCanvas, 'image/png');
    if (currentRunId !== state.runId) return;
    job.baseCutoutBlob = cutoutBlob;
    replaceJobCutout(job, cutoutBlob);

    job.message = `Legacy mode removed ~${removed.toLocaleString('en-US')} pixels (tolerance ${tolerance}).`;
  };

  const processJobAi = async (job, bitmap, currentRunId) => {
    const settings = job.requestedSettings;
    const maxDim = settings.maxDim;
    const processing = computeProcessingSize(bitmap.width, bitmap.height, maxDim);
    job.processing.width = processing.width;
    job.processing.height = processing.height;
    job.processing.maxDim = processing.maxDim;
    job.processing.method = settings.method;

    // Build a processing-size canvas to keep memory stable for very large uploads.
    const workCanvas = document.createElement('canvas');
    workCanvas.width = processing.width;
    workCanvas.height = processing.height;
    const workCtx = workCanvas.getContext('2d', { alpha: false, willReadFrequently: true });
    if (!workCtx) throw new Error('Unable to create working canvas.');
    drawContain(workCtx, bitmap, processing.width, processing.height);

    const imageData = workCtx.getImageData(0, 0, processing.width, processing.height);
    // @imgly/background-removal expects a Blob / ArrayBuffer (or URL) and will convert it internally to an ndarray.
    // Passing ImageData directly breaks because it lacks `.shape`/`.data`.
    const rgbaBlob = new Blob([imageData.data], {
      type: `image/x-rgba8;width=${processing.width};height=${processing.height}`,
    });

    const lib = await loadBgRemoval();
    const device = 'cpu';
    const requestedMethod = settings.method;
    const requestedModel = requestedMethod === 'ai-fast' ? 'isnet_quint8' : 'isnet_fp16';

    const config = {
      device,
      // Default publicPath uses staticimgly.com; make it explicit so it's easy to override/host later.
      publicPath: 'https://staticimgly.com/@imgly/background-removal-data/${PACKAGE_VERSION}/dist/',
      output: { format: 'image/png', quality: 0.92 },
      progress: (key, current, total) => {
        if (currentRunId !== state.runId) return;
        const safeTotal = Math.max(1, Number(total) || 1);
        const ratio = clamp((Number(current) || 0) / safeTotal, 0, 1);
        const label = key.startsWith('compute:')
          ? 'Removing background…'
          : 'Loading model…';
        showProgress(label, ratio);
      },
    };

    const runSegmentation = async (modelName) => {
      let result;
      try {
        result = await lib.segmentForeground(rgbaBlob, { ...config, model: modelName });
      } finally {
        if (currentRunId === state.runId) hideProgress();
      }
      if (!(result instanceof Blob)) {
        throw new Error('AI model did not return a mask blob.');
      }
      return result;
    };

    let modelUsed = requestedModel;
    let maskBlob = await runSegmentation(modelUsed);
    if (currentRunId !== state.runId) return;

    let qualityStats = await analyzeMaskBlobQuality(maskBlob, processing.width, processing.height);
    let qualityNote = '';

    if (maskLooksSuspicious(qualityStats) && modelUsed === 'isnet_quint8') {
      setStatus('Retrying with best quality…');
      modelUsed = 'isnet_fp16';
      maskBlob = await runSegmentation(modelUsed);
      if (currentRunId !== state.runId) return;
      qualityStats = await analyzeMaskBlobQuality(maskBlob, processing.width, processing.height);
      qualityNote = ' Auto-retried with best model.';
    }

    if (maskLooksSuspicious(qualityStats)) {
      qualityNote += ' Edges may need manual refine.';
    }

    if (job.maskBlob && job.maskUrl) URL.revokeObjectURL(job.maskUrl);
    job.baseMaskBlob = maskBlob;
    job.maskBlob = maskBlob;
    job.maskUrl = URL.createObjectURL(maskBlob);

    // Create a quick cutout preview at processing size.
    const maskBitmap = await createImageBitmap(maskBlob);
    if (currentRunId !== state.runId) {
      if (maskBitmap && typeof maskBitmap.close === 'function') maskBitmap.close();
      return;
    }

    const cutoutCanvas = document.createElement('canvas');
    cutoutCanvas.width = processing.width;
    cutoutCanvas.height = processing.height;
    const cutoutCtx = cutoutCanvas.getContext('2d', { alpha: true });
    if (!cutoutCtx) throw new Error('Unable to create cutout.');
    cutoutCtx.drawImage(workCanvas, 0, 0);
    cutoutCtx.globalCompositeOperation = 'destination-in';
    cutoutCtx.drawImage(maskBitmap, 0, 0);
    cutoutCtx.globalCompositeOperation = 'source-over';
    if (maskBitmap && typeof maskBitmap.close === 'function') maskBitmap.close();

    const cutoutBlob = await canvasToBlob(cutoutCanvas, 'image/png');
    if (currentRunId !== state.runId) return;
    job.baseCutoutBlob = cutoutBlob;
    replaceJobCutout(job, cutoutBlob);

    const modelLabel = modelUsed === 'isnet_quint8' ? 'fast' : 'best';
    job.message = `AI processed at ${processing.maxDim}px (CPU, ${modelLabel} model).${qualityNote}`;
  };

  const processJob = async (job, currentRunId) => {
    if (job.bytes > LIMITS.maxFileBytes) {
      job.status = 'error';
      job.message = `File is too large (${formatBytes(job.bytes)}). Try compressing or resizing first.`;
      return;
    }

    let bitmap;
    try {
      bitmap = await readImageBitmap(job.file);
      if (currentRunId !== state.runId) {
        if (bitmap && typeof bitmap.close === 'function') bitmap.close();
        return;
      }
      job.original.width = bitmap.width;
      job.original.height = bitmap.height;
      job.original.pixels = bitmap.width * bitmap.height;
      if (job.original.pixels > LIMITS.maxPixels) {
        job.status = 'error';
        job.message = `Image is too large (${Math.round(job.original.pixels / 1_000_000)} MP). Try a smaller version.`;
        return;
      }

      const otherDecodedPixels = state.jobs.reduce((total, entry) => {
        if (entry.id === job.id || entry.status === 'error') return total;
        return total + Math.max(0, Number(entry?.original?.pixels) || 0);
      }, 0);
      if (otherDecodedPixels + job.original.pixels > LIMITS.maxDecodedPixelsTotal) {
        job.status = 'error';
        job.message = `This batch would exceed the ${Math.round(LIMITS.maxDecodedPixelsTotal / 1_000_000)} MP decoded-pixel limit. Remove another large image and try again.`;
        return;
      }

      if (job.original.pixels > LIMITS.recommendedPixels) {
        job.message = `Large image (${Math.round(job.original.pixels / 1_000_000)} MP). Processing may take longer.`;
      }

      const method = job.requestedSettings.method;
      if (method === 'colorkey') {
        await processJobLegacy(job, bitmap, currentRunId);
      } else {
        await processJobAi(job, bitmap, currentRunId);
      }

      if (currentRunId !== state.runId) return;
      job.appliedSettingsKey = processingSettingsKey(job.requestedSettings);
      job.hasBrushEdits = false;
      job.status = 'ready';
    } catch (err) {
      job.status = 'error';
      const raw = getErrorMessage(err) || 'Unable to process that file.';
      const aiHint = formatAiInitHint(raw);
      job.message = aiHint ? `${aiHint} (${raw})` : raw;
      hideProgress();
    } finally {
      if (bitmap && typeof bitmap.close === 'function') bitmap.close();
    }
  };

  // Build replacements separately so a failed decode, model run or encode cannot
  // revoke the displayed result, the edited mask or the last undo point.
  const replaceProcessedJob = async (job, settings, currentRunId) => {
    const candidate = { ...createJob(job.file), id: job.id, approved: job.approved, requestedSettings: { ...settings } };
    await processJob(candidate, currentRunId);
    if (currentRunId !== state.runId) {
      revokeJobUrls(candidate);
      return;
    }
    if (candidate.status === 'error' && job.maskBlob) {
      revokeJobUrls(candidate);
      job.status = 'ready';
      job.lastRunFailed = true;
      job.message = 'Previous cutout kept. ' + candidate.message;
      return;
    }
    revokeJobUrls(job);
    Object.assign(job, candidate);
  };

  const processQueue = async (settings = null) => {
    if (state.working || state.exporting || state.selecting) return;
    if (!state.jobs.some((job) => job.status === 'queued')) return;
    state.working = true;
    updateLayoutState();
    const currentRunId = state.runId;
    const runJobIds = new Set();
    const trigger = document.activeElement;
    updateActionButtons();
    dispatchToolRunEvent('tools:run-start');
    try {
      for (;;) {
        if (currentRunId !== state.runId) {
          dispatchToolRunEvent('tools:run-cancel');
          return;
        }
        const next = state.jobs.find((j) => j.status === 'queued');
        if (!next) break;
        runJobIds.add(next.id);
        next.status = 'processing';
        renderFileList();
        renderResults();
        updateSummary();
        setStatus(state.reprocessing ? 'Reprocessing…' : 'Processing…');
        if (settings) await replaceProcessedJob(next, settings, currentRunId);
        else await processJob(next, currentRunId);
        if (currentRunId !== state.runId) {
          dispatchToolRunEvent('tools:run-cancel');
          return;
        }
        renderFileList();
        renderResults();
        updateSummary();
        await new Promise((r) => window.requestAnimationFrame(r));

        // Auto-select the first ready result so users see something immediately.
        if ((!state.activeJobId || state.activeJobId === next.id) && next.status === 'ready') {
          if (next.lastRunFailed && active.job === next) schedulePreviewRender();
          else await selectJob(next.id, { allowWhileWorking: true });
        }
      }
      const runJobs = state.jobs.filter((job) => runJobIds.has(job.id));
      const readyCount = runJobs.filter((job) => job.status === 'ready' && !job.lastRunFailed).length;
      const errorCount = runJobs.length - readyCount;
      const kept = runJobs.filter((job) => job.lastRunFailed).length;
      setStatus(kept ? 'Reprocessing failed. Kept ' + kept + (kept === 1 ? ' previous cutout.' : ' previous cutouts.')
        : readyCount ? 'Ready' : 'Unable to process photos.');
      if (readyCount && window.matchMedia?.('(max-width: 1050px)').matches
          && (document.activeElement === trigger || document.activeElement === document.body)) {
        previewHead?.scrollIntoView({ block: 'start' });
      }
      if (readyCount > 0) {
        dispatchToolRunEvent('tools:run-complete', {
          resultBucket: errorCount > 0 ? 'partial_success' : 'success'
        });
      } else {
        dispatchToolRunEvent('tools:run-error', {
          errorType: classifyRunError(runJobs)
        });
      }
    } catch (err) {
      const runJobs = state.jobs.filter((job) => runJobIds.has(job.id));
      dispatchToolRunEvent('tools:run-error', {
        errorType: classifyRunError(runJobs)
      });
      throw err;
    } finally {
      hideProgress();
      state.working = false;
      updateLayoutState();
      updateActionButtons();
      updateRefineControls();
    }
  };

  const addFiles = (files) => {
    if (isBusy()) return;
    const list = Array.from(files || []).filter((f) => f && /^image\//.test(f.type));
    if (!list.length) return;

    const remaining = Math.max(0, LIMITS.maxFiles - state.jobs.length);
    const candidates = list.slice(0, remaining);
    const rejected = [];
    const toAdd = [];
    let selectedBytes = state.jobs.reduce((total, job) => total + Math.max(0, Number(job.bytes) || 0), 0);

    candidates.forEach((file) => {
      if (file.size > LIMITS.maxFileBytes) {
        rejected.push(`${file.name}: exceeds ${formatBytes(LIMITS.maxFileBytes)} per file`);
        return;
      }
      if (selectedBytes + file.size > LIMITS.maxInputBytes) {
        rejected.push(`${file.name}: would exceed ${formatBytes(LIMITS.maxInputBytes)} total input`);
        return;
      }
      selectedBytes += file.size;
      toAdd.push(file);
    });
    const overFileLimit = Math.max(0, list.length - candidates.length);
    if (overFileLimit) rejected.push(`${overFileLimit} file${overFileLimit === 1 ? '' : 's'} exceeded the ${LIMITS.maxFiles}-file limit`);

    toAdd.forEach((file) => state.jobs.push(createJob(file)));
    if (rejected.length) {
      setStatus(`${toAdd.length ? `Added ${toAdd.length} file${toAdd.length === 1 ? '' : 's'}. ` : ''}Skipped ${rejected.length}: ${rejected.slice(0, 2).join('; ')}${rejected.length > 2 ? '; and more.' : '.'}`);
    }
    markSessionDirty();

    updateSummary();
    renderFileList();
    renderResults();
    updateActionButtons();

    if (state.jobs.length) hideOverlay();
    if (!toAdd.length) return;
    processQueue().catch((err) => logAsyncError('addFiles:processQueue', err));
  };

  const clearAll = async () => {
    if (isBusy()) return;
    state.runId += 1;
    state.jobs.forEach(revokeJobUrls);
    state.jobs = [];
    state.activeJobId = null;
    active.job = null;
    active.dirtyMask = false;
    active.loadedMaskBlob = null;
    active.sampledBgCache = null;
    active.sourceCanvas.width = 1;
    active.sourceCanvas.height = 1;
    active.maskCanvas.width = 1;
    active.maskCanvas.height = 1;
    previewCtx.clearRect(0, 0, canvas.width, canvas.height);
    canvas.width = 1;
    canvas.height = 1;
    showOverlay('Add photos');
    if (dimLabel) dimLabel.textContent = 'Size: N/A';
    if (maskLabel) maskLabel.textContent = 'Mask: N/A';
    if (selectedLabel) selectedLabel.textContent = 'Selected: None';
    setStatus('Add photos');
    updateSummary();
    renderFileList();
    renderResults();
    updateActionButtons();
    updateRefineControls();
    markSessionDirty();
    document.dispatchEvent(new CustomEvent('tools:session-cleared', { detail: { toolId: TOOL_ID } }));
  };

  const removeJob = async (jobId) => {
    if (isBusy()) return;
    state.selecting = true;
    updateActionButtons();
    try {
      await commitActiveMask();
      const idx = state.jobs.findIndex((j) => j.id === jobId);
      if (idx === -1) return;
      const [job] = state.jobs.splice(idx, 1);
      revokeJobUrls(job);
      if (state.activeJobId === jobId) {
        state.activeJobId = null;
        active.job = null;
        active.loadedMaskBlob = null;
        schedulePreviewRender();
      }
      updateSummary();
      renderFileList();
      renderResults();
      updateActionButtons();
      updateRefineControls();
      markSessionDirty();
    } finally {
      state.selecting = false;
      updateActionButtons();
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-hover');
    const files = e.dataTransfer?.files;
    if (!files || !files.length) return;
    addFiles(files);
  };

  const updateBgLabel = () => {
    const hex = normalizeHex(bgInput?.value || state.bgColor);
    state.bgColor = hex;
    if (bgLabel) bgLabel.textContent = hex;
  };

  const updateLegacyLabels = () => {
    if (colorLabel) colorLabel.textContent = normalizeHex(colorInput?.value || '#ffffff');
    if (toleranceValue) toleranceValue.textContent = String(toInt(toleranceInput?.value, 24));
  };

  const updateSilhouetteLabels = () => {
    state.silhouetteColor = normalizeHex(silhouetteColorInput?.value || state.silhouetteColor);
    if (silhouetteColorLabel) silhouetteColorLabel.textContent = state.silhouetteColor;
    if (silhouetteWidthValue) silhouetteWidthValue.textContent = `${state.silhouetteWidthPx} px`;
    if (silhouetteSampleValue) silhouetteSampleValue.textContent = `${state.silhouetteSamplePx} px`;
  };

  const applyBrush = (x, y) => {
    if (isBusy()) return;
    if (!active.maskCtx) return;
    const enabled = !!(refineEnabledInput && refineEnabledInput.checked);
    if (!enabled) return;
    if (!active.job || active.job.status !== 'ready') return;
    if (state.view !== 'cutout') return;

    const mode = String(brushModeSelect?.value || 'erase');
    const radius = clamp(toInt(brushSizeInput?.value, 24), 4, 240);

    // Soft edge brush with radial gradient improves cleanup around fine structures.
    const ctx = active.maskCtx;
    ctx.save();
    ctx.globalCompositeOperation = mode === 'erase' ? 'destination-out' : 'source-over';
    const grad = ctx.createRadialGradient(x, y, 0, x, y, radius);
    if (mode === 'erase') {
      grad.addColorStop(0, 'rgba(0,0,0,0.95)');
      grad.addColorStop(1, 'rgba(0,0,0,0)');
    } else {
      grad.addColorStop(0, 'rgba(255,255,255,0.95)');
      grad.addColorStop(1, 'rgba(255,255,255,0)');
    }
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    active.dirtyMask = true;
    active.job.hasBrushEdits = true;
    updateActionButtons();
    markSessionDirty();
    schedulePreviewRender();
  };

  const canvasPoint = (event) => {
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) * (canvas.width / rect.width);
    const y = (event.clientY - rect.top) * (canvas.height / rect.height);
    return { x: clamp(x, 0, canvas.width), y: clamp(y, 0, canvas.height) };
  };

  const sampleLegacyColor = (event) => {
    if (isBusy()) return false;
    if (!active.job || active.job.status !== 'ready') return false;
    if (String(methodSelect?.value || 'ai-best') !== 'colorkey') return false;
    if (refineEnabledInput && refineEnabledInput.checked) return false;

    const point = canvasPoint(event);
    // Sample from the underlying source image (not the cutout), so transparency/checkerboards
    // do not affect the picked color.
    const img = active.sourceCtx.getImageData(Math.floor(point.x), Math.floor(point.y), 1, 1);
    const r = img.data[0];
    const g = img.data[1];
    const b = img.data[2];
    const hex = normalizeHex(((1 << 24) + (r << 16) + (g << 8) + b).toString(16).slice(1));
    if (colorInput) colorInput.value = hex.toLowerCase();
    if (colorLabel) colorLabel.textContent = hex;
    updateActionButtons();
    markSessionDirty();
    return true;
  };

  const reprocessJobs = async (jobIds) => {
    if (isBusy()) return false;
    const ids = new Set(jobIds || []);
    const jobs = state.jobs.filter((job) => ids.has(job.id) && ['ready', 'error'].includes(job.status));
    if (!jobs.length) return false;
    const settings = readProcessingSettings();
    const currentRunId = state.runId;
    state.reprocessing = true;
    updateActionButtons();
    try {
      await commitActiveMask();
      if (currentRunId !== state.runId) return false;
      if (jobs.length === 1) state.activeJobId = jobs[0].id;
      jobs.forEach((job) => { job.status = 'queued'; });
      showOverlay('Processing…');
      renderFileList();
      renderResults();
      await processQueue(settings);
      return jobs.every((job) => job.status === 'ready' && !job.lastRunFailed);
    } finally {
      state.reprocessing = false;
      updateActionButtons();
    }
  };

  const restoreMask = async (undoStroke) => {
    if (isBusy()) return;
    if (!active.job || active.job.status !== 'ready') return;
    const job = active.job;
    const previous = undoStroke ? job.previousStroke : { blob: job.baseMaskBlob, hasBrushEdits: false };
    if (!previous?.blob) return;
    state.selecting = true;
    updateActionButtons();
    try {
      const maskBitmap = await createImageBitmap(previous.blob);
      active.maskCtx.clearRect(0, 0, active.maskCanvas.width, active.maskCanvas.height);
      active.maskCtx.drawImage(maskBitmap, 0, 0, active.maskCanvas.width, active.maskCanvas.height);
      if (maskBitmap && typeof maskBitmap.close === 'function') maskBitmap.close();
      active.dirtyMask = true;
      job.hasBrushEdits = previous.hasBrushEdits;
      active.sampledBgCache = null;
      schedulePreviewRender();
      await commitActiveMask();
      job.previousStroke = null;
      renderResults();
      setStatus(undoStroke ? 'Stroke undone.' : 'Edits cleared.');
    } catch {
      setStatus('Could not restore the mask. Please try again.');
    } finally {
      state.selecting = false;
      updateActionButtons();
    }
  };

  // --- Event wiring ---

  const updateSettingsState = () => {
    updateWorkspaceSummary();
    updateActionButtons();
  };
  form.addEventListener('input', updateSettingsState);
  form.addEventListener('change', updateSettingsState);
  // Refinement and download controls sit beside the preview, outside the form.
  $$('#bgtool-panel-refine, #bgtool-panel-export').forEach((panel) => {
    panel.addEventListener('input', updateSettingsState);
    panel.addEventListener('change', updateSettingsState);
  });
  document.addEventListener('tools:session-applied', (event) => {
    if (event?.detail?.toolId === TOOL_ID) updateSettingsState();
  });

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('drag-hover');
  });
  dropzone.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dropzone.classList.add('drag-hover');
  });
  dropzone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-hover');
  });
  dropzone.addEventListener('drop', handleDrop);

  overlay?.addEventListener('click', () => fileInput.click());
  overlay?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  pickButtons.forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      fileInput.click();
    });
  });

  fileInput.addEventListener('change', () => {
    addFiles(fileInput.files);
    fileInput.value = '';
  });

  fileList?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-bgtool-remove]');
    if (!btn) return;
    removeJob(btn.dataset.bgtoolRemove);
  });

  resultsEl.addEventListener('click', (e) => {
    if (isBusy()) return;
    const removeBtn = e.target.closest('[data-bgtool-remove]');
    if (removeBtn) {
      e.preventDefault();
      removeJob(removeBtn.dataset.bgtoolRemove).catch((err) => logAsyncError('results:remove', err));
      return;
    }
    const rerunBtn = e.target.closest('[data-bgtool-rerun]');
    if (rerunBtn) {
      e.preventDefault();
      e.stopPropagation();
      const id = rerunBtn.dataset.bgtoolRerun;
      if (id) {
        reprocessJobs([id])
          .catch((err) => logAsyncError('results:rerun', err));
      }
      return;
    }

    const approve = e.target.closest('[data-bgtool-approve]');
    if (approve) {
      const id = approve.dataset.bgtoolApprove;
      const job = state.jobs.find((j) => j.id === id);
      if (job) {
        job.approved = !!approve.checked;
        updateActionButtons();
        markSessionDirty();
      }
      return;
    }

    if (e.target.closest('details, .bgtool-approve')) return;
    const card = e.target.closest('[data-bgtool-select]');
    if (!card) return;
    const id = card.dataset.bgtoolSelect;
    if (!id) return;
    selectJob(id).catch((err) => logAsyncError('results:selectJob', err));
  });

  downloadSelectedBtn?.addEventListener('click', downloadSelected);
  downloadAllBtn?.addEventListener('click', downloadApproved);
  resetBtn?.addEventListener('click', clearAll);
  clearEditsBtn?.addEventListener('click', () => restoreMask(false));
  undoBtn?.addEventListener('click', () => restoreMask(true));
  restoreSettingsBtn?.addEventListener('click', () => {
    const job = selectedJob();
    if (isBusy() || !job?.lastRunFailed) return;
    const settings = job.requestedSettings;
    methodSelect.value = settings.method;
    processingSelect.value = String(settings.maxDim);
    colorInput.value = settings.color;
    toleranceInput.value = String(settings.tolerance);
    updateMethodVisibility();
    updateLegacyLabels();
    updateSettingsState();
    setStatus('Previous settings restored.');
    markSessionDirty();
  });
  reprocessBtn?.addEventListener('click', () => {
    reprocessJobs([state.activeJobId]).catch((err) => logAsyncError('reprocess:photo', err));
  });
  reprocessAllBtn?.addEventListener('click', () => {
    reprocessJobs(state.jobs.map((job) => job.id)).catch((err) => logAsyncError('reprocess:all', err));
  });

  methodSelect?.addEventListener('change', () => {
    updateMethodVisibility();
    updateSettingsState();
  });
  deviceSelect?.addEventListener('change', () => {
    markSessionDirty();
    updateSettingsState();
  });
  processingSelect?.addEventListener('change', () => {
    markSessionDirty();
    updateSettingsState();
  });

  $$('input[name="bgtool-mask-type"]').forEach((input) => {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      state.maskType = input.value === 'binary' ? 'binary' : 'alpha';
      updateMaskControls();
      schedulePreviewRender();
      markSessionDirty();
    });
  });

  thresholdInput?.addEventListener('input', () => {
    state.thresholdPct = clamp(toInt(thresholdInput.value, 50), 1, 99);
    updateMaskControls();
    schedulePreviewRender();
    markSessionDirty();
  });
  featherInput?.addEventListener('input', () => {
    state.featherPx = clamp(toInt(featherInput.value, 0), 0, 40);
    updateMaskControls();
    schedulePreviewRender();
    markSessionDirty();
  });
  silhouetteEnabledInput?.addEventListener('change', () => {
    state.silhouetteEnabled = !!silhouetteEnabledInput.checked;
    updateSilhouetteControls();
    schedulePreviewRender();
    markSessionDirty();
  });
  silhouetteWidthInput?.addEventListener('input', () => {
    state.silhouetteWidthPx = clamp(toInt(silhouetteWidthInput.value, 6), 0, 48);
    updateMaskControls();
    schedulePreviewRender();
    markSessionDirty();
  });
  silhouetteSampleInput?.addEventListener('input', () => {
    state.silhouetteSamplePx = clamp(toInt(silhouetteSampleInput.value, 14), 1, 64);
    active.sampledBgCache = null;
    updateMaskControls();
    schedulePreviewRender();
    markSessionDirty();
  });
  silhouetteColorModeSelect?.addEventListener('change', () => {
    state.silhouetteColorMode = String(silhouetteColorModeSelect.value || 'auto') === 'manual' ? 'manual' : 'auto';
    active.sampledBgCache = null;
    updateSilhouetteControls();
    schedulePreviewRender();
    markSessionDirty();
  });
  silhouetteColorInput?.addEventListener('input', () => {
    updateSilhouetteLabels();
    schedulePreviewRender();
    markSessionDirty();
  });

  formatSelect?.addEventListener('change', updateOutputControls);
  bgInput?.addEventListener('input', () => {
    updateBgLabel();
    schedulePreviewRender();
    markSessionDirty();
  });

  colorInput?.addEventListener('input', () => {
    updateLegacyLabels();
    updateSettingsState();
    markSessionDirty();
  });
  toleranceInput?.addEventListener('input', () => {
    updateLegacyLabels();
    updateSettingsState();
    markSessionDirty();
  });

  viewButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.view = btn.dataset.bgtoolView || 'cutout';
      schedulePreviewRender();
      markSessionDirty();
    });
  });

  refineEnabledInput?.addEventListener('change', () => {
    updateRefineControls();
    markSessionDirty();
  });
  brushSizeInput?.addEventListener('input', () => {
    const size = clamp(toInt(brushSizeInput.value, 24), 6, 120);
    if (brushSizeValue) brushSizeValue.textContent = `${size} px`;
    markSessionDirty();
  });
  brushModeSelect?.addEventListener('change', markSessionDirty);

  canvas.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || isBusy() || active.drawing) return;
    if (sampleLegacyColor(event)) return;
    const enabled = !!(refineEnabledInput && refineEnabledInput.checked);
    if (!enabled) return;
    if (!active.job || active.job.status !== 'ready') return;
    if (state.view !== 'cutout') return;
    canvas.setPointerCapture(event.pointerId);
    active.job.previousStroke = { blob: active.job.maskBlob, hasBrushEdits: active.job.hasBrushEdits };
    active.drawing = true;
    const point = canvasPoint(event);
    applyBrush(point.x, point.y);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!active.drawing) return;
    const point = canvasPoint(event);
    applyBrush(point.x, point.y);
  });
  const finishStroke = async (event) => {
    if (!active.drawing) return;
    active.drawing = false;
    try {
      canvas.releasePointerCapture(event.pointerId);
    } catch {}
    state.selecting = true;
    updateActionButtons();
    try {
      await commitActiveMask();
      renderResults();
    } catch {
      setStatus('Could not save that stroke. Undo it or try again.');
    } finally {
      state.selecting = false;
      updateActionButtons();
    }
  };
  canvas.addEventListener('pointerup', finishStroke);
  canvas.addEventListener('pointercancel', finishStroke);

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    reprocessJobs([state.activeJobId]).catch((err) => logAsyncError('reprocess:submit', err));
  });

  document.addEventListener('tools:session-capture', (event) => {
    const detail = event?.detail;
    if (!detail || detail.toolId !== TOOL_ID) return;
    const payload = detail.payload;
    if (!payload || typeof payload !== 'object') return;

    const inputs = {
      Method: String(methodSelect?.value || '').trim(),
      Device: String(deviceSelect?.value || '').trim(),
      'Processing size': String(processingSelect?.value || '').trim(),
      'Mask type': state.maskType,
      Threshold: `${state.thresholdPct}%`,
      Feather: `${state.featherPx}px`,
      Silhouette: state.silhouetteEnabled
        ? `${state.silhouetteWidthPx}px · ${state.silhouetteColorMode === 'manual' ? `manual ${state.silhouetteColor}` : `auto sample ${state.silhouetteSamplePx}px`}`
        : 'off',
      Format: String(formatSelect?.value || '').trim(),
    };

    const files = state.jobs.map((j) => j.name).slice(0, 8);
    if (files.length) inputs.Files = files.join(', ') + (state.jobs.length > files.length ? ` (+${state.jobs.length - files.length} more)` : '');

    payload.inputs = inputs;

    const summaryParts = [];
    if (active.job) summaryParts.push(active.job.name);
    summaryParts.push(`${state.jobs.filter((j) => j.status === 'ready').length}/${state.jobs.length} ready`);
    payload.outputSummary = summaryParts.join(' · ') || 'Background removed';

    // Store a small preview of the current canvas output.
    try {
      const maxDim = 420;
      const srcW = canvas.width || 0;
      const srcH = canvas.height || 0;
      if (srcW && srcH) {
        const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
        const w = Math.max(1, Math.round(srcW * scale));
        const h = Math.max(1, Math.round(srcH * scale));
        const preview = document.createElement('canvas');
        preview.width = w;
        preview.height = h;
        const pctx = preview.getContext('2d', { alpha: true });
        if (pctx) {
          pctx.drawImage(canvas, 0, 0, w, h);
          const dataUrl = preview.toDataURL('image/png');
          if (dataUrl.startsWith('data:image/png')) {
            payload.output = { kind: 'image', mime: 'image/png', dataUrl, width: w, height: h };
          }
        }
      }
    } catch {}
  });

  // Initial UI state.
  state.silhouetteEnabled = silhouetteEnabledInput ? !!silhouetteEnabledInput.checked : state.silhouetteEnabled;
  state.silhouetteWidthPx = clamp(toInt(silhouetteWidthInput?.value, state.silhouetteWidthPx), 0, 48);
  state.silhouetteSamplePx = clamp(toInt(silhouetteSampleInput?.value, state.silhouetteSamplePx), 1, 64);
  state.silhouetteColorMode = String(silhouetteColorModeSelect?.value || state.silhouetteColorMode) === 'manual' ? 'manual' : 'auto';
  state.silhouetteColor = normalizeHex(silhouetteColorInput?.value || state.silhouetteColor);

  showOverlay('Add photos');
  updateSummary();
  updateMethodVisibility();
  updateLegacyLabels();
  updateSilhouetteLabels();
  updateSilhouetteControls();
  updateBgLabel();
  updateMaskControls();
  updateOutputControls();
  updateActionButtons();
  updateRefineControls();
  updateLayoutState();
  updateWorkspaceSummary();
})();
