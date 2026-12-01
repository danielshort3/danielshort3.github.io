/* Links & QR codes workspace. */
(() => {
  'use strict';

  const STORAGE_KEY = 'shortlinks_admin_token';
  const PROJECT_SHORTCUT_MODE_STORAGE_KEY = 'shortlinks_project_shortcut_mode';
  const VIEWS_STORAGE_KEY = 'shortlinks_saved_views';
  const DEFAULT_BASE_PATH = 'go';
  const DEFAULT_PUBLIC_ORIGIN = 'https://dshort.me';
  const TABLE_LAYOUT_MEDIA_QUERY = '(min-width: 900px)';

  const authForm = document.querySelector('[data-shortlinks="auth"]');
  const editorForm = document.querySelector('[data-shortlinks="editor"]');
  const listEl = document.querySelector('[data-shortlinks="list"]');
  if (!authForm || !editorForm || !listEl) return;

  const projectsListEl = document.querySelector('[data-shortlinks="projects-list"]');
  const projectsStatusEl = document.querySelector('[data-shortlinks="projects-status"]');
  const projectsMetaEl = document.querySelector('[data-shortlinks="projects-meta"]');
  const projectsRefreshButton = document.querySelector('[data-shortlinks="projects-refresh"]');
  const projectsEnsureButton = document.querySelector('[data-shortlinks="projects-ensure"]');
  const projectsShortcutModeSelect = document.querySelector('[data-shortlinks="projects-shortcut-mode"]');

  const accessCard = document.querySelector('[data-shortlinks="access-card"]');
  const adminAccessSummaryEl = document.querySelector('[data-shortlinks="admin-access-summary"]');
  const accessMetaEl = document.querySelector('[data-shortlinks="access-meta"]');
  const systemHealthStatusEl = document.querySelector('[data-shortlinks="system-health-status"]');
  const systemHealthSummaryEl = document.querySelector('[data-shortlinks="system-health-summary"]');
  const systemHealthMetaEl = document.querySelector('[data-shortlinks="system-health-meta"]');
  const filterInput = document.querySelector('[data-shortlinks="filter"]');
  const statusFilterSelect = document.querySelector('[data-shortlinks="status-filter"]');
  const sortSelect = document.querySelector('[data-shortlinks="sort"]');
  const densitySelect = document.querySelector('[data-shortlinks="density"]');
  const newLinkFromListButton = document.querySelector('[data-shortlinks="new-link-from-list"]');
  const healthStripEl = document.querySelector('[data-shortlinks="health-strip"]');
  const savedViewSelect = document.querySelector('[data-shortlinks="saved-view"]');
  const saveViewButton = document.querySelector('[data-shortlinks="save-view"]');
  const deleteViewButton = document.querySelector('[data-shortlinks="delete-view"]');
  const selectVisibleInput = document.querySelector('[data-shortlinks="select-visible"]');
  const selectionCountEl = document.querySelector('[data-shortlinks="selection-count"]');
  const testSelectedButton = document.querySelector('[data-shortlinks="test-selected"]');
  const exportViewButton = document.querySelector('[data-shortlinks="export-view"]');
  const clearSelectionButton = document.querySelector('[data-shortlinks="clear-selection"]');
  const detailPanelEl = document.querySelector('[data-shortlinks="detail-panel"]');
  const exportModeSelect = document.querySelector('[data-shortlinks="export-mode"]');
  const exportClickLimitInput = document.querySelector('[data-shortlinks="export-click-limit"]');
  const exportButton = document.querySelector('[data-shortlinks="export"]');
  const countEl = document.querySelector('[data-shortlinks="count"]');
  const listStatusEl = document.querySelector('[data-shortlinks="list-status"]');
  const summaryEl = document.querySelector('[data-shortlinks="summary"]');
  const modeTabEls = Array.from(document.querySelectorAll('[data-shortlinks="mode-tab"]'));
  const modePanelEls = Array.from(document.querySelectorAll('[data-shortlinks-mode-panel]'));
  const editorPanelEl = document.querySelector('[data-shortlinks-mode-panel="single"]');
  const editorHomeParent = editorPanelEl?.parentNode || null;
  const editorHomeSibling = editorPanelEl?.nextSibling || null;
  let editorPortalPlaceholder = null;
  let workspaceDisposed = false;
  let resumeWorkspace;
  const editorCloseButton = document.querySelector('[data-shortlinks="editor-close"]');
  const modeSummaryEl = document.querySelector('[data-shortlinks="mode-summary"]');

  const tokenInput = authForm.querySelector('[data-shortlinks="token"]');
  const rememberTokenInput = authForm.querySelector('[data-shortlinks="remember-token"]');
  const refreshButton = authForm.querySelector('[data-shortlinks="refresh"]');
  const healthButton = authForm.querySelector('[data-shortlinks="health"]');
  const forgetButton = authForm.querySelector('[data-shortlinks="forget-token"]');
  const statusEl = authForm.querySelector('[data-shortlinks="status"]');
  const healthStatusEl = authForm.querySelector('[data-shortlinks="health-status"]');

  const slugInput = editorForm.querySelector('[data-shortlinks="slug"]');
  const slugModeSelect = editorForm.querySelector('[data-shortlinks="slug-mode"]');
  const slugFieldEl = editorForm.querySelector('[data-shortlinks="slug-field"]');
  const randomLengthFieldEl = editorForm.querySelector('[data-shortlinks="random-length-field"]');
  const randomLengthInput = editorForm.querySelector('[data-shortlinks="random-length"]');
  const destinationInput = editorForm.querySelector('[data-shortlinks="destination"]');
  const expirationModeSelect = editorForm.querySelector('[data-shortlinks="expiration-mode"]');
  const expirationDurationFields = editorForm.querySelector('[data-shortlinks="expiration-duration-fields"]');
  const expirationDurationValueInput = editorForm.querySelector('[data-shortlinks="expiration-duration-value"]');
  const expirationDurationUnitSelect = editorForm.querySelector('[data-shortlinks="expiration-duration-unit"]');
  const createLinkButton = editorForm.querySelector('[data-shortlinks="create-link"]');
  const getPermanentButton = editorForm.querySelector('[data-shortlinks="get-permanent"]');
  const getTemporaryButton = editorForm.querySelector('[data-shortlinks="get-temporary"]');
  const clearButton = editorForm.querySelector('[data-shortlinks="clear"]');
  const editorStatusEl = editorForm.querySelector('[data-shortlinks="editor-status"]');
  const editorMetaEl = document.querySelector('[data-shortlinks="editor-meta"]');
  const labelInput = editorForm.querySelector('[data-shortlinks="label"]');
  const tagsInput = editorForm.querySelector('[data-shortlinks="tags"]');
  const expiresAtInput = editorForm.querySelector('[data-shortlinks="expires-at"]');
  const resultEl = document.querySelector('[data-shortlinks="create-result"]');
  const qrLibraryEl = document.querySelector('[data-shortlinks="qr-library"]');
  const analyticsContent = document.querySelector('[data-shortlinks="analytics-content"]');
  let editingLink = null;
  let resultLink = null;
  let suggestedEnding = '';
  let pendingDestinationChange = null;
  let lastDestinationChange = null;
  let detailTab = new URLSearchParams(window.location.search).get('section') || 'overview';
  let clickHistoryRequestId = 0;
  let editorTarget = null;
  let workspaceEpoch = 0;
  let accessRefreshPromise = null;

  const setsFilterInput = document.querySelector('[data-shortlinks="sets-filter"]');
  const setsRefreshButton = document.querySelector('[data-shortlinks="sets-refresh"]');
  const setsNewButton = document.querySelector('[data-shortlinks="set-new"]');
  const setsStatusEl = document.querySelector('[data-shortlinks="sets-status"]');
  const setsListEl = document.querySelector('[data-shortlinks="sets-list"]');
  const setEditorForm = document.querySelector('[data-shortlinks="set-editor"]');
  const templateEdition = document.querySelector('[data-shortlinks="template-edition"]');
  const batchEdition = document.querySelector('[data-shortlinks="batch-edition"]');
  const batchPreview = document.querySelector('[data-shortlinks="batch-preview"]');
  const activityPanel = document.querySelector('[data-shortlinks="resume-activity"]');
  const activityBatches = document.querySelector('[data-shortlinks="activity-batch"]');
  const activityStatus = document.querySelector('[data-shortlinks="batch-activity-status"]');
  const activityLinks = document.querySelector('[data-shortlinks="batch-activity-links"]');
  const setTitleInput = document.querySelector('[data-shortlinks="set-title"]');
  const setDefaultRandomLengthInput = document.querySelector('[data-shortlinks="set-default-random-length"]');
  const setDefaultExpirationModeSelect = document.querySelector('[data-shortlinks="set-default-expiration-mode"]');
  const setDefaultDurationFields = document.querySelector('[data-shortlinks="set-default-duration-fields"]');
  const setDefaultDurationValueInput = document.querySelector('[data-shortlinks="set-default-duration-value"]');
  const setDefaultDurationUnitSelect = document.querySelector('[data-shortlinks="set-default-duration-unit"]');
  const setRowsEl = document.querySelector('[data-shortlinks="set-rows"]');
  const setAddRowButton = document.querySelector('[data-shortlinks="set-add-row"]');
  const setDeleteButton = document.querySelector('[data-shortlinks="set-delete"]');
  const setEditorStatusEl = document.querySelector('[data-shortlinks="set-editor-status"]');
  const setGenerateForm = document.querySelector('[data-shortlinks="set-generate"]');
  const batchPresetSelect = document.querySelector('[data-shortlinks="batch-preset"]');
  const batchTitleInput = document.querySelector('[data-shortlinks="batch-title"]');
  const batchCompanyInput = document.querySelector('[data-shortlinks="batch-company"]');
  const batchRoleInput = document.querySelector('[data-shortlinks="batch-role"]');
  const batchRandomLengthInput = document.querySelector('[data-shortlinks="batch-random-length"]');
  const batchExpirationModeSelect = document.querySelector('[data-shortlinks="batch-expiration-mode"]');
  const batchDurationFields = document.querySelector('[data-shortlinks="batch-duration-fields"]');
  const batchDurationValueInput = document.querySelector('[data-shortlinks="batch-duration-value"]');
  const batchDurationUnitSelect = document.querySelector('[data-shortlinks="batch-duration-unit"]');
  const batchStatusEl = document.querySelector('[data-shortlinks="batch-status"]');
  const batchResultsEl = document.querySelector('[data-shortlinks="batch-results"]');

  const destinationPickerOpen = editorForm.querySelector('[data-shortlinks="destination-picker-open"]');
  const destinationModal = document.querySelector('[data-shortlinks="destination-modal"]');
  const destinationModalClose = destinationModal
    ? destinationModal.querySelector('[data-shortlinks="destination-modal-close"]')
    : null;
  const destinationSearch = destinationModal
    ? destinationModal.querySelector('[data-shortlinks="destination-search"]')
    : null;
  const destinationAudienceSelect = destinationModal
    ? destinationModal.querySelector('[data-shortlinks="destination-audience"]')
    : null;
  const destinationResults = destinationModal
    ? destinationModal.querySelector('[data-shortlinks="destination-results"]')
    : null;

  const clicksModal = document.querySelector('[data-shortlinks="clicks-modal"]');
  const clicksModalClose = clicksModal
    ? clicksModal.querySelector('[data-shortlinks="clicks-modal-close"]')
    : null;
  const clicksSlugEl = clicksModal
    ? clicksModal.querySelector('[data-shortlinks="clicks-slug"]')
    : null;
  const clicksStatusEl = clicksModal
    ? clicksModal.querySelector('[data-shortlinks="clicks-status"]')
    : null;
  const clicksListEl = clicksModal
    ? clicksModal.querySelector('[data-shortlinks="clicks-list"]')
    : null;
  const clicksMetaEl = clicksModal
    ? clicksModal.querySelector('[data-shortlinks="clicks-meta"]')
    : null;
  const clicksRefreshButton = clicksModal
    ? clicksModal.querySelector('[data-shortlinks="clicks-refresh"]')
    : null;

  const temporaryModal = document.querySelector('[data-shortlinks="temporary-modal"]');
  const temporaryModalClose = temporaryModal
    ? temporaryModal.querySelector('[data-shortlinks="temporary-modal-close"]')
    : null;
  const temporaryForm = temporaryModal
    ? temporaryModal.querySelector('[data-shortlinks="temporary-form"]')
    : null;
  const temporaryValueInput = temporaryModal
    ? temporaryModal.querySelector('[data-shortlinks="temporary-value"]')
    : null;
  const temporaryUnitSelect = temporaryModal
    ? temporaryModal.querySelector('[data-shortlinks="temporary-unit"]')
    : null;
  const temporaryCancel = temporaryModal
    ? temporaryModal.querySelector('[data-shortlinks="temporary-cancel"]')
    : null;
  const temporaryStatusEl = temporaryModal
    ? temporaryModal.querySelector('[data-shortlinks="temporary-status"]')
    : null;

  const DESTINATIONS_MANIFEST_PATH = 'dist/shortlinks-destinations.json';
  const CLICK_HISTORY_LIMIT = 250;
  const TOOL_ID = 'short-links';
  const MAX_SAVED_LINK_LINES = 120;
  const PROJECT_SLUG_PREFIX = 'p';
  const DEFAULT_RANDOM_LENGTH = 6;
  const MIN_RANDOM_LENGTH = 4;
  const MAX_RANDOM_LENGTH = 12;
  const DEFAULT_SET_DURATION_VALUE = 7;
  const DEFAULT_SET_DURATION_UNIT = 'days';
  const EXPORT_MODE_REDIRECTS_ONLY = 'redirects-only';
  const EXPORT_MODE_WITH_CLICKS = 'with-clicks';
  const EXPORT_DEFAULT_CLICK_LIMIT = 100;
  const EXPORT_MAX_CLICK_LIMIT = 500;
  const EDITIONS = { personal: 'Personal', tourism: 'Tourism', analytics: 'Analytics', 'data-science': 'Data Science' };
  const PENDING_GENERATION_KEY = 'shortlinks_pending_generation';
  let editionCatalog = null;
  let editionCatalogRequest = null;
  let templateDirty = false;
  let generatingBatch = false;
  let pendingGeneration = null;
  let activityBatchId = new URLSearchParams(window.location.search).get('batch') || '';
  let activityRequest = 0;
  let pickerRow = null;
  let pickerPlaceholder = null;

  const markSessionDirty = () => {
    try {
      document.dispatchEvent(new CustomEvent('tools:session-dirty', { detail: { toolId: TOOL_ID } }));
    } catch {}
  };

  const FALLBACK_DESTINATIONS = [
    { path: '/', label: 'Home', group: 'Pages' },
    { path: '/portfolio', label: 'Portfolio', group: 'Portfolio' },
    { path: '/contact', label: 'Contact', group: 'Pages' },
    { path: '/tools', label: 'Tools', group: 'Tools' }
  ];

  let destinationsManifest = null;
  let destinationModalPrevFocus = null;
  let clicksModalPrevFocus = null;
  let temporaryModalPrevFocus = null;
  let activeClicksSlug = '';
  let pendingTemporaryPayload = null;
  let projectCatalog = [];
  let ensuringProjectLinks = false;
  let accessCardAttentionTimer = 0;
  let editorPreviousFocus = null;

  let basePath = DEFAULT_BASE_PATH;
  let allLinks = [];
  let linksLoaded = false;
  let visibleLinksCount = 0;
  let visibleLinkSlugs = [];
  let selectedSlugs = new Set();
  let linkHealth = new Map();
  let clickRetentionDurable = false;
  let memorySavedViews = [];
  let pendingInitialDetailSlug = normalizeSlugInput(new URLSearchParams(window.location.search).get('link'));
  let activeDetailSlug = pendingInitialDetailSlug;
  let detailSelectionDismissed = true;
  let lastAnnouncedDetailSlug = '';
  let projectHealth = { total: 0, missing: 0, mismatched: 0, checked: false };
  let allSets = [];
  let activeSetId = '';
  let setRowCounter = 0;

  function setStatus(el, msg, tone){
    if (!el) return;
    el.textContent = msg || '';
    if (tone) el.dataset.tone = tone;
    else delete el.dataset.tone;
  }

  function setAdminBadge(el, message, tone){
    if (!el) return;
    el.textContent = String(message || '');
    if (tone) el.dataset.tone = tone;
    else delete el.dataset.tone;
  }

  function setSystemHealth(summary, meta, tone){
    if (systemHealthSummaryEl) systemHealthSummaryEl.textContent = String(summary || 'System status');
    if (systemHealthMetaEl) systemHealthMetaEl.textContent = String(meta || 'Waiting for access');
    if (systemHealthStatusEl) {
      if (tone) systemHealthStatusEl.dataset.tone = tone;
      else delete systemHealthStatusEl.dataset.tone;
    }
  }

  function canCompareProjectLinks(){
    return linksLoaded;
  }

  function getProjectSyncPendingCopy(){
    const hasToken = hasWorkspaceAccess();
    return {
      value: hasToken ? 'Loading' : 'Locked',
      note: hasToken
        ? 'Loading saved redirects before comparing projects'
        : 'Admin token required to compare saved redirects',
      badge: hasToken ? 'Project sync loading' : 'Unlock to check sync',
      meta: hasToken ? 'loading saved redirects' : 'admin token required',
      tone: hasToken ? 'info' : ''
    };
  }

  function setEditorMeta(message){
    if (!editorMetaEl) return;
    editorMetaEl.textContent = String(message || 'New short link');
  }

  function getModePanel(mode){
    const target = String(mode || '').trim().toLowerCase();
    return modePanelEls.find((panel) => String(panel?.dataset?.shortlinksModePanel || '').trim().toLowerCase() === target) || null;
  }

  function closeEditorOverlay(options = {}){
    if (!editorPanelEl) return;
    editorPanelEl.hidden = true;
    editorPanelEl.classList.remove('is-active');
    editorPanelEl.classList.remove('shortlinks-editor-portal');
    document.body.classList.remove('shortlinks-editor-open');
    if (editorPortalPlaceholder?.parentNode) {
      editorPortalPlaceholder.replaceWith(editorPanelEl);
    } else if (editorPanelEl.parentNode === document.body) {
      if (editorHomeParent) {
        editorHomeParent.insertBefore(editorPanelEl, editorHomeSibling?.parentNode === editorHomeParent ? editorHomeSibling : null);
      } else {
        editorPanelEl.remove();
      }
    }
    editorPortalPlaceholder = null;
    const returnFocus = editorPreviousFocus;
    editorPreviousFocus = null;
    if (options.restoreFocus && returnFocus && returnFocus.isConnected && typeof returnFocus.focus === 'function') {
      returnFocus.focus();
    }
  }

  function openEditorOverlay(){
    if (!editorPanelEl || workspaceDisposed) return;
    if (editorPanelEl.hidden) editorPreviousFocus = document.activeElement;
    if (editorPanelEl.parentNode !== document.body) {
      editorPortalPlaceholder = document.createComment('shortlinks-editor-location');
      editorPanelEl.before(editorPortalPlaceholder);
      document.body.appendChild(editorPanelEl);
    }
    editorPanelEl.classList.add('shortlinks-editor-portal');
    editorPanelEl.hidden = false;
    editorPanelEl.classList.add('is-active');
    document.body.classList.add('shortlinks-editor-open');
  }

  window.SiteRoutes?.addCleanup?.(() => {
    workspaceDisposed = true;
    workspaceEpoch += 1;
    resumeWorkspace?.dispose();

    clickHistoryRequestId += 1;
    if (destinationModal?.classList.contains('active')) closeDestinationPicker();
    closeEditorOverlay();
    window.clearTimeout(accessCardAttentionTimer);
  });

  function setActiveMode(mode, options = {}){
    const requestedMode = String(mode || '').trim().toLowerCase();
    if (requestedMode === 'single') {
      openEditorOverlay();
      if (modeSummaryEl) modeSummaryEl.textContent = 'Single link';
      return;
    }

    closeEditorOverlay({ restoreFocus: false });
    const fallbackMode = 'resumes';
    const previousMode = document.body.dataset.shortlinksMode;
    const nextMode = getModePanel(mode)
      ? requestedMode
      : fallbackMode;

    modeTabEls.forEach((tab) => {
      const isActive = String(tab?.dataset?.shortlinksMode || '').trim().toLowerCase() === nextMode;
      tab.classList.toggle('is-active', isActive);
      tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
      tab.tabIndex = isActive || tab.closest('.shortlinks-tools-menu') ? 0 : -1;
    });

    modePanelEls.forEach((panel) => {
      const panelMode = String(panel?.dataset?.shortlinksModePanel || '').trim().toLowerCase();
      const isActive = panelMode !== 'single' && panelMode === nextMode;
      panel.classList.toggle('is-active', isActive);
      panel.hidden = !isActive;
    });

    const activeTab = modeTabEls.find((tab) => String(tab?.dataset?.shortlinksMode || '').trim().toLowerCase() === nextMode);
    if (!activeTab && modeTabEls[0]) modeTabEls[0].tabIndex = 0;
    if (modeSummaryEl) {
      modeSummaryEl.textContent = activeTab?.textContent?.trim() || 'Single link';
    }
    document.body.dataset.shortlinksMode = nextMode;
    if (!options.initial) {
      const url = new URL(window.location.href);
      if (nextMode === 'resumes') url.searchParams.delete('mode');
      else {
        url.searchParams.set('mode', nextMode);
        url.searchParams.delete('resume');
        url.searchParams.delete('view');
      }
      if (nextMode !== 'templates') url.searchParams.delete('batch');
      if (nextMode !== 'links') {
        url.searchParams.delete('link');
        url.searchParams.delete('section');
      }
      if (url.href !== window.location.href) window.history.replaceState(window.history.state, '', url);
    }
    if (nextMode === 'resumes') {
      if (!options.initial && hasWorkspaceAccess()) resumeWorkspace?.activate();
    } else if (previousMode === 'resumes') {
      resumeWorkspace?.deactivate();
      if (hasWorkspaceAccess()) void refreshWorkspaceAccess();
    }
    if (nextMode === 'qr') renderQrLibrary();
    if (nextMode === 'analytics' && !options.skipAnalytics) void refreshAnalytics();

    if (options.focusTab) {
      if (activeTab && typeof activeTab.focus === 'function') activeTab.focus();
    }
  }

  function revealAccessCard(options = {}){
    if (!accessCard) {
      if (options.focusInput && tokenInput) tokenInput.focus();
      return;
    }

    const accountMenu = accessCard.closest('.shortlinks-account-menu');
    if (accountMenu) accountMenu.open = true;
    accessCard.classList.add('is-attention');
    if ('open' in accessCard) accessCard.open = true;
    window.clearTimeout(accessCardAttentionTimer);
    accessCardAttentionTimer = window.setTimeout(() => {
      accessCard.classList.remove('is-attention');
    }, 1800);

    if (typeof accessCard.scrollIntoView === 'function') {
      accessCard.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
    if (options.focusInput && tokenInput) tokenInput.focus();
  }

  function getStorage(preferLocal){
    const candidate = preferLocal ? window.localStorage : window.sessionStorage;
    try {
      if (!candidate) return null;
      const key = '__shortlinks_test__';
      candidate.setItem(key, '1');
      candidate.removeItem(key);
      return candidate;
    } catch {
      return null;
    }
  }

  const localTokenStorage = getStorage(true);
  const sessionTokenStorage = getStorage(false);
  let memoryToken = '';
  const tableLayoutQuery = typeof window.matchMedia === 'function'
    ? window.matchMedia(TABLE_LAYOUT_MEDIA_QUERY)
    : null;
  function prefersTableLayout(){
    if (tableLayoutQuery) return !!tableLayoutQuery.matches;
    return typeof window.innerWidth === 'number' ? window.innerWidth >= 900 : true;
  }

  function getSavedToken(){
    if (window.ShortLinksClient) return window.ShortLinksClient.getToken();
    const sessionToken = sessionTokenStorage ? sessionTokenStorage.getItem(STORAGE_KEY) || '' : '';
    if (sessionToken) return sessionToken;
    const localToken = localTokenStorage ? localTokenStorage.getItem(STORAGE_KEY) || '' : '';
    if (localToken) return localToken;
    return memoryToken;
  }

  function saveToken(token, remember){
    if (window.ShortLinksClient) {
      window.ShortLinksClient.setToken(token, remember);
      return;
    }
    const value = String(token || '').trim();
    if (!value) {
      if (sessionTokenStorage) sessionTokenStorage.removeItem(STORAGE_KEY);
      if (localTokenStorage) localTokenStorage.removeItem(STORAGE_KEY);
      memoryToken = '';
      return;
    }

    if (remember && localTokenStorage) {
      localTokenStorage.setItem(STORAGE_KEY, value);
      if (sessionTokenStorage) sessionTokenStorage.removeItem(STORAGE_KEY);
      memoryToken = '';
      return;
    }

    if (sessionTokenStorage) {
      sessionTokenStorage.setItem(STORAGE_KEY, value);
      if (localTokenStorage) localTokenStorage.removeItem(STORAGE_KEY);
      memoryToken = '';
      return;
    }

    if (localTokenStorage) {
      localTokenStorage.setItem(STORAGE_KEY, value);
      memoryToken = '';
      return;
    }

    memoryToken = value;
  }

  function isTokenRemembered(){
    return !!(localTokenStorage && localTokenStorage.getItem(STORAGE_KEY));
  }

  function getWorkspaceCredential(){
    // A saved workspace token takes precedence. Tools sessions retain their subject across renewal.
    const token = getSavedToken();
    if (token) return 'workspace:' + token;
    const auth = window.ToolsAuth?.getAuth?.();
    if (!auth || !window.ToolsAuth.isAdmin?.(auth)) return '';
    const subject = window.ToolsAuth.getUser?.(auth)?.sub || auth.claims?.sub;
    if (subject) return 'account:' + subject;
    return !auth.sessionOnly && auth.idToken ? 'bearer:' + auth.idToken : '';
  }

  function hasWorkspaceAccess(){
    return !!getWorkspaceCredential();
  }

  function getInitialMode(){
    const params = new URLSearchParams(window.location.search);
    if (params.has('resume')) return 'resumes';
    if (params.get('batch')) return 'templates';
    if (params.get('link')) return 'links';
    const mode = params.get('mode');
    return mode && mode !== 'single' && getModePanel(mode) ? mode : 'resumes';
  }

  function getSavedViews(){
    const fallback = Array.isArray(memorySavedViews) ? memorySavedViews : [];
    if (!localTokenStorage) return fallback;
    try {
      const parsed = JSON.parse(localTokenStorage.getItem(VIEWS_STORAGE_KEY) || '[]');
      return Array.isArray(parsed)
        ? parsed
          .filter(view => view && typeof view.name === 'string')
          .map(view => ({
            name: String(view.name || '').trim(),
            query: String(view.query || ''),
            status: String(view.status || 'all'),
            sort: String(view.sort || 'slug'),
            density: String(view.density || 'comfortable')
          }))
          .filter(view => view.name)
        : [];
    } catch {
      return fallback;
    }
  }

  function saveSavedViews(views){
    const clean = (Array.isArray(views) ? views : [])
      .filter(view => view && String(view.name || '').trim())
      .map(view => ({
        name: String(view.name || '').trim().slice(0, 64),
        query: String(view.query || '').trim().slice(0, 180),
        status: String(view.status || 'all').trim().toLowerCase(),
        sort: String(view.sort || 'slug').trim().toLowerCase(),
        density: String(view.density || 'comfortable').trim().toLowerCase() === 'compact' ? 'compact' : 'comfortable'
      }))
      .sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }));
    memorySavedViews = clean;
    if (localTokenStorage) {
      try {
        localTokenStorage.setItem(VIEWS_STORAGE_KEY, JSON.stringify(clean));
      } catch {}
    }
    return clean;
  }

  function getCurrentViewConfig(name){
    return {
      name: String(name || '').trim(),
      query: filterInput ? String(filterInput.value || '').trim() : '',
      status: getStatusFilter(),
      sort: getSortMode(),
      density: getDensityMode()
    };
  }

  function renderSavedViewOptions(selectedName){
    if (!savedViewSelect) return;
    const selected = String(selectedName || savedViewSelect.value || '').trim();
    const views = getSavedViews();
    savedViewSelect.replaceChildren();
    const current = document.createElement('option');
    current.value = '';
    current.textContent = 'Current filters';
    savedViewSelect.appendChild(current);
    views.forEach((view) => {
      const option = document.createElement('option');
      option.value = view.name;
      option.textContent = view.name;
      savedViewSelect.appendChild(option);
    });
    savedViewSelect.value = views.some(view => view.name === selected) ? selected : '';
    if (deleteViewButton) deleteViewButton.disabled = !savedViewSelect.value;
  }

  function applySavedView(name){
    const view = getSavedViews().find(item => item.name === name);
    if (!view) return;
    if (filterInput) filterInput.value = view.query || '';
    if (statusFilterSelect) statusFilterSelect.value = view.status || 'all';
    if (sortSelect) sortSelect.value = view.sort || 'slug';
    if (densitySelect) densitySelect.value = view.density === 'compact' ? 'compact' : 'comfortable';
    applyFilterAndRender();
    markSessionDirty();
  }

  function saveCurrentView(){
    if (!savedViewSelect) return;
    const defaultName = savedViewSelect.value || getFilterQuery() || getStatusFilter() || 'Link view';
    const raw = window.prompt('Save current filter view as:', defaultName);
    const name = String(raw || '').trim();
    if (!name) return;
    const views = getSavedViews().filter(view => view.name.toLowerCase() !== name.toLowerCase());
    views.push(getCurrentViewConfig(name));
    saveSavedViews(views);
    renderSavedViewOptions(name);
    setStatus(listStatusEl, `Saved view "${name}".`, 'success');
  }

  function deleteCurrentView(){
    if (!savedViewSelect || !savedViewSelect.value) return;
    const name = savedViewSelect.value;
    const views = getSavedViews().filter(view => view.name !== name);
    saveSavedViews(views);
    renderSavedViewOptions('');
    setStatus(listStatusEl, `Deleted view "${name}".`, 'success');
  }

  function updateAccessMeta(){
    const hasToken = hasWorkspaceAccess();
    const workspace = document.querySelector('[data-shortlinks="workspace"]');
    const signedOut = document.querySelector('[data-shortlinks="signed-out"]');
    if (workspace) workspace.hidden = !hasToken;
    if (signedOut) signedOut.hidden = hasToken;
    const menu = document.querySelector('[data-shortlinks="workspace-tools"]');
    if (menu) menu.hidden = !hasToken;
    if (newLinkFromListButton) newLinkFromListButton.hidden = !hasToken;
    if (accessMetaEl) {
      accessMetaEl.textContent = hasToken
        ? (getSavedToken() ? 'Workspace access connected' : 'Signed in')
        : 'Sign in to manage links';
    }
    if (rememberTokenInput) rememberTokenInput.checked = isTokenRemembered();
    if (accessCard && 'open' in accessCard) {
      accessCard.dataset.tone = hasToken ? 'success' : 'warning';
      accessCard.open = false;
    }
    if (!hasToken) setSystemHealth('System status', 'Waiting for access', 'warning');
    updateAdminSummary();
  }

  function setCount(shown, total){
    if (!countEl) return;
    if (!total) {
      countEl.textContent = '0 links';
      return;
    }
    const label = total === 1 ? 'link' : 'links';
    if (shown === total) {
      countEl.textContent = `${total} ${label}`;
      return;
    }
    countEl.textContent = `Showing ${shown} of ${total} ${label}`;
  }

  function getFilterQuery(){
    if (!filterInput) return '';
    return String(filterInput.value || '').trim().toLowerCase();
  }

  function getStatusFilter(){
    return statusFilterSelect ? String(statusFilterSelect.value || 'all').trim().toLowerCase() : 'all';
  }

  function getSortMode(){
    const mode = sortSelect ? String(sortSelect.value || '-created').trim().toLowerCase() : '-created';
    return mode === 'created-desc' ? '-created' : mode;
  }

  function getDensityMode(){
    return densitySelect && String(densitySelect.value || '').trim().toLowerCase() === 'compact'
      ? 'compact'
      : 'comfortable';
  }

  function isLinkExpired(link){
    const expiresAt = Number.isFinite(Number(link && link.expiresAt)) ? Number(link.expiresAt) : 0;
    return !!expiresAt && expiresAt * 1000 <= Date.now();
  }

  function getLinkExpiresMs(link){
    const expiresAt = Number.isFinite(Number(link && link.expiresAt)) ? Number(link.expiresAt) : 0;
    return expiresAt ? expiresAt * 1000 - Date.now() : 0;
  }

  function isLinkExpiringSoon(link){
    const ms = getLinkExpiresMs(link);
    return ms > 0 && ms <= 7 * 24 * 60 * 60 * 1000;
  }

  function getLinkStatus(link){
    if (!link) return 'unknown';
    if (link.disabled) return 'disabled';
    if (isLinkExpired(link)) return 'expired';
    return 'active';
  }

  function getLinkBySlug(slug){
    const key = normalizeSlugInput(slug);
    return allLinks.find(link => normalizeSlugInput(link && link.slug) === key) || null;
  }

  function getStoredHealth(slug){
    const key = normalizeSlugInput(slug);
    return key ? linkHealth.get(key) || null : null;
  }

  function getLinkHealth(link){
    const status = getLinkStatus(link);
    if (status === 'disabled') {
      return { key: 'disabled', label: 'Disabled', tone: 'muted', note: 'Redirect disabled' };
    }
    if (status === 'expired') {
      return { key: 'expired', label: 'Expired', tone: 'warning', note: 'No longer resolves' };
    }
    if (!String(link && link.destination || '').trim()) {
      return { key: 'broken', label: 'Missing destination', tone: 'error', note: 'Destination is empty' };
    }

    const stored = getStoredHealth(link && link.slug);
    if (stored) return stored;

    if (isLinkExpiringSoon(link)) {
      return { key: 'expiring-soon', label: 'Expires soon', tone: 'warning', note: `Expires in ${formatCountdown(getLinkExpiresMs(link))}` };
    }

    return { key: 'active', label: 'Active', tone: 'success', note: 'Not tested this session' };
  }

  function getLinkHealthClass(health){
    const tone = String(health && health.tone || '').trim().toLowerCase();
    if (tone === 'success') return 'shortlinks-health-success';
    if (tone === 'warning') return 'shortlinks-health-warning';
    if (tone === 'error') return 'shortlinks-health-error';
    if (tone === 'muted') return 'shortlinks-health-muted';
    return 'shortlinks-health-neutral';
  }

  function makeHealthPill(link){
    const health = getLinkHealth(link);
    const pill = document.createElement('span');
    pill.className = `tool-pill shortlinks-health-pill ${getLinkHealthClass(health)}`;
    pill.textContent = health.label;
    if (health.note) pill.title = health.note;
    return pill;
  }

  function matchesStatusFilter(link){
    const filter = getStatusFilter();
    if (!filter || filter === 'all') return true;
    if (filter === 'active') return getLinkStatus(link) === 'active';
    if (filter === 'disabled') return getLinkStatus(link) === 'disabled';
    if (filter === 'expired') return getLinkStatus(link) === 'expired';
    if (filter === 'temporary') return Number(link?.expiresAt) > 0;
    if (filter === 'permanent') return !Number(link?.expiresAt);
    if (filter === 'expiring-soon') return getLinkHealth(link).key === 'expiring-soon';
    if (filter === 'warning') return ['warning', 'error'].includes(getLinkHealth(link).tone);
    if (filter === 'healthy') return getLinkHealth(link).key === 'healthy';
    return true;
  }

  function getLinkSortValue(link, key){
    switch (key) {
      case 'clicks':
        return Number.isFinite(Number(link?.clicks)) ? Number(link.clicks) : 0;
      case 'updated':
        return Date.parse(link?.updatedAt) || 0;
      case 'created':
        return Date.parse(link?.createdAt) || 0;
      case 'expires':
        return Number.isFinite(Number(link?.expiresAt)) ? Number(link.expiresAt) : Number.MAX_SAFE_INTEGER;
      case 'destination':
        return String(link?.destination || '').toLowerCase();
      case 'slug':
      default:
        return normalizeSlugKey(link?.slug);
    }
  }

  function sortVisibleLinks(links){
    const mode = getSortMode();
    const descending = mode.startsWith('-');
    const key = descending ? mode.slice(1) : mode;
    return (Array.isArray(links) ? links.slice() : []).sort((a, b) => {
      const av = getLinkSortValue(a, key);
      const bv = getLinkSortValue(b, key);
      let result = 0;
      if (typeof av === 'number' && typeof bv === 'number') result = av - bv;
      else result = String(av).localeCompare(String(bv), undefined, { sensitivity: 'base' });
      if (!result) result = normalizeSlugInput(a?.slug).localeCompare(normalizeSlugInput(b?.slug));
      return descending ? -result : result;
    });
  }

  function getFilteredLinks(){
    const query = getFilterQuery();
    const filtered = allLinks.filter(link => {
      if (!matchesStatusFilter(link)) return false;
      if (!query) return true;
      const haystack = [
        link?.slug,
        link?.destination,
        link?.label,
        ...(Array.isArray(link?.tags) ? link.tags : []),
        link?.templateTitle,
        link?.batchTitle,
        link?.contextCompany,
        link?.contextTitle,
        getLinkHealth(link).label,
        getLinkHealth(link).note
      ].join(' ').toLowerCase();
      return haystack.includes(query);
    });
    return sortVisibleLinks(filtered);
  }

  function formatCount(value){
    const n = Number(value);
    if (!Number.isFinite(n)) return '0';
    return Math.max(0, Math.floor(n)).toLocaleString('en-US');
  }

  function getLinkTitle(link){
    return String(link?.label || link?.contextTitle || link?.slug || 'Untitled link');
  }

  function qrEditorUrl(link, download = false, placement = ''){
    const path = window.ShortLinksClient.qrEditorUrl(link.slug, { placement });
    return download ? path + '#export' : path;
  }

  function drawBasicQr(canvas, link, size = 256){
    if (!canvas || !window.qrcode || !link?.slug) return false;
    try {
      const code = window.qrcode(0, 'H');
      code.addData(window.ShortLinksClient.publicUrl(link.slug, { qr: true }));
      code.make();
      const count = code.getModuleCount();
      const cell = Math.max(1, Math.floor(size / (count + 8)));
      canvas.width = canvas.height = (count + 8) * cell;
      const context = canvas.getContext('2d');
      context.fillStyle = '#ffffff';
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = '#102c46';
      for (let row = 0; row < count; row += 1) {
        for (let col = 0; col < count; col += 1) {
          if (code.isDark(row, col)) context.fillRect((col + 4) * cell, (row + 4) * cell, cell, cell);
        }
      }
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', `QR code for ${getLinkTitle(link)}`);
      return true;
    } catch {
      return false;
    }
  }

  function makeQrPreview(link){
    const preview = String(link?.qrDesign?.previewDataUrl || '');
    if (/^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(preview)) {
      const image = document.createElement('img');
      image.src = preview;
      image.alt = `Saved QR design for ${getLinkTitle(link)}`;
      image.className = 'shortlinks-qr-preview';
      return image;
    }
    const canvas = document.createElement('canvas');
    canvas.className = 'shortlinks-qr-preview';
    drawBasicQr(canvas, link);
    return canvas;
  }

  function downloadQr(link){
    window.location.assign(qrEditorUrl(link, true));
  }

  function makeLinkAction(label, onClick, href){
    const button = document.createElement(href ? 'a' : 'button');
    button.className = 'btn-secondary';
    button.textContent = label;
    if (href) button.href = href;
    else {
      button.type = 'button';
      button.addEventListener('click', onClick);
    }
    return button;
  }

  function appendQuickActions(host, link){
    const copy = makeLinkAction('Copy', () => copyTextToClipboard({
      text: buildShortUrl(link.slug), button: copy, statusTarget: listStatusEl, successMessage: 'Link copied.'
    }));
    copy.setAttribute('aria-label', `Copy link for ${getLinkTitle(link)}`);
    const qr = makeLinkAction('QR code', null, qrEditorUrl(link));
    qr.setAttribute('aria-label', `QR code for ${getLinkTitle(link)}`);
    host.append(copy, qr);
  }

  function showCreateResult(link, isEditing){
    if (!resultEl || !link?.slug) return;
    resultLink = link;
    editorForm.hidden = true;
    resultEl.hidden = false;
    const url = resultEl.querySelector('[data-shortlinks="result-url"]');
    if (url) {
      url.textContent = buildShortUrl(link.slug);
      url.href = buildShortUrl(link.slug);
    }
    const destination = resultEl.querySelector('[data-shortlinks="result-destination"]');
    if (destination) destination.textContent = link.destination;
    const canvas = resultEl.querySelector('[data-shortlinks="result-qr"]');
    resultEl.querySelector('[data-shortlinks="result-saved-preview"]')?.remove();
    if (canvas) {
      canvas.hidden = !!link.qrDesign?.previewDataUrl;
      if (canvas.hidden) {
        const preview = makeQrPreview(link);
        preview.dataset.shortlinks = 'result-saved-preview';
        canvas.after(preview);
      } else drawBasicQr(canvas, link);
    }
    const customize = resultEl.querySelector('[data-shortlinks="result-customize"]');
    if (customize) customize.href = qrEditorUrl(link);
    const heading = document.getElementById('shortlinks-create-title');
    if (heading) heading.textContent = isEditing ? 'Changes saved' : 'Your link is ready';
    resultEl.querySelector('[data-shortlinks="result-copy"]')?.focus();
  }

  function renderQrLibrary(){
    if (!qrLibraryEl) return;
    qrLibraryEl.replaceChildren();
    if (!allLinks.length) {
      const message = document.createElement('p');
      message.className = 'shortlinks-empty-state';
      message.textContent = linksLoaded ? 'Create a link to get your first editable QR code.' : 'Sign in or connect workspace access to see your saved links and QR codes.';
      qrLibraryEl.appendChild(message);
      return;
    }
    [...allLinks].sort((a, b) => (Date.parse(b.createdAt) || 0) - (Date.parse(a.createdAt) || 0)).forEach((link) => {
      const card = document.createElement('article');
      card.className = 'shortlinks-qr-card';
      card.appendChild(makeQrPreview(link));
      const copy = document.createElement('div');
      copy.className = 'shortlinks-qr-card-copy';
      const title = document.createElement('h3');
      title.textContent = getLinkTitle(link);
      const url = document.createElement('p');
      url.textContent = buildShortUrl(link.slug);
      const state = document.createElement('p');
      state.textContent = link.disabled ? 'Disabled link' : isLinkExpired(link) ? 'Expired link' : link.qrDesign ? 'Saved design · Editable destination' : 'Ready to customize · Editable destination';
      copy.append(title, url, state);
      const actions = document.createElement('div');
      actions.className = 'shortlinks-qr-card-actions';
      actions.append(makeLinkAction('Download QR', () => downloadQr(link)), makeLinkAction('Customize', null, qrEditorUrl(link)));
      const details = makeLinkAction('Link details', () => {
        activeDetailSlug = link.slug;
        setActiveMode('links');
        renderDetailPanel(link);
      });
      actions.appendChild(details);
      card.append(copy, actions);
      qrLibraryEl.appendChild(card);
    });
  }

  function mountActivity(host, slug){
    window.ShortLinksActivity.mount(host, {
      slug,
      async load(days){
        const query = new URLSearchParams({ view: 'analytics', days });
        if (slug) query.set('slug', slug);
        const data = await api('/api/short-links?' + query);
        if (!data.analytics) throw new Error('Activity summary is unavailable.');
        return data.analytics;
      }
    });
  }

  function refreshAnalytics(slug = ''){
    if (analyticsContent && hasWorkspaceAccess()) mountActivity(analyticsContent, slug);
  }

  function toCsvCell(value){
    const raw = String(value ?? '');
    const escaped = raw.replace(/"/g, '""');
    if (/[",\n\r]/.test(escaped)) return `"${escaped}"`;
    return escaped;
  }

  function getExportTimestamp(){
    try {
      return new Date().toISOString().replace(/[:.]/g, '-');
    } catch {
      return String(Date.now());
    }
  }

  function downloadTextFile({ filename, text, mime }){
    let blob;
    try {
      blob = new Blob([String(text ?? '')], { type: String(mime || 'text/plain;charset=utf-8') });
    } catch {
      return false;
    }

    const link = document.createElement('a');
    const url = URL.createObjectURL(blob);
    link.href = url;
    link.download = String(filename || 'download.txt');
    link.rel = 'noopener';
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    return true;
  }

  function normalizeExportClickLimit(value){
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return EXPORT_DEFAULT_CLICK_LIMIT;
    return Math.max(1, Math.min(EXPORT_MAX_CLICK_LIMIT, Math.floor(numeric)));
  }

  function setExportBusy(isBusy){
    const busy = !!isBusy;
    [exportModeSelect, exportClickLimitInput, exportButton].forEach((control) => {
      if (!control) return;
      control.disabled = busy;
    });
  }

  function syncExportControls(){
    const mode = exportModeSelect ? String(exportModeSelect.value || '').trim() : EXPORT_MODE_REDIRECTS_ONLY;
    const clicksEnabled = mode === EXPORT_MODE_WITH_CLICKS;
    if (exportClickLimitInput) {
      exportClickLimitInput.disabled = !clicksEnabled;
    }
    updateAdminSummary();
  }

  function getSortedLinksForExport(){
    return allLinks
      .slice()
      .sort((a, b) => normalizeSlugKey(a?.slug).localeCompare(normalizeSlugKey(b?.slug)) || normalizeSlugInput(a?.slug).localeCompare(normalizeSlugInput(b?.slug)));
  }

  function serializeLinkForExport(link){
    const slug = normalizeSlugInput(link?.slug);
    const destination = formatAbsoluteUrl(link?.destination || '');
    const permanent = !!link?.permanent;
    const statusCode = permanent ? 301 : 302;
    const expiresAt = Number.isFinite(Number(link?.expiresAt)) ? Number(link.expiresAt) : 0;
    return {
      slug,
      shortPath: slug ? buildPublicPath(slug) : '',
      shortUrl: slug ? buildShortUrl(slug) : '',
      destination,
      statusCode,
      permanent,
      disabled: !!link?.disabled,
      expiresAt,
      clicks: Number.isFinite(Number(link?.clicks)) ? Number(link.clicks) : 0,
      createdAt: typeof link?.createdAt === 'string' ? link.createdAt : '',
      updatedAt: typeof link?.updatedAt === 'string' ? link.updatedAt : '',
      label: typeof link?.label === 'string' ? link.label : '',
      templateId: typeof link?.templateId === 'string' ? link.templateId : '',
      templateTitle: typeof link?.templateTitle === 'string' ? link.templateTitle : '',
      batchId: typeof link?.batchId === 'string' ? link.batchId : '',
      batchTitle: typeof link?.batchTitle === 'string' ? link.batchTitle : '',
      contextType: typeof link?.contextType === 'string' ? link.contextType : '',
      contextEntryId: typeof link?.contextEntryId === 'string' ? link.contextEntryId : '',
      contextCompany: typeof link?.contextCompany === 'string' ? link.contextCompany : '',
      contextTitle: typeof link?.contextTitle === 'string' ? link.contextTitle : ''
    };
  }

  function buildRedirectsCsv(links){
    const headers = [
      'slug',
      'short_path',
      'short_url',
      'destination',
      'status_code',
      'permanent',
      'disabled',
      'expires_at_unix',
      'clicks',
      'created_at',
      'updated_at',
      'label',
      'template_id',
      'template_title',
      'batch_id',
      'batch_title',
      'context_type',
      'context_entry_id',
      'context_company',
      'context_title'
    ];

    const rows = links.map((link) => {
      const item = serializeLinkForExport(link);
      return [
        item.slug,
        item.shortPath,
        item.shortUrl,
        item.destination,
        item.statusCode,
        item.permanent ? 'true' : 'false',
        item.disabled ? 'true' : 'false',
        item.expiresAt || '',
        item.clicks,
        item.createdAt,
        item.updatedAt,
        item.label,
        item.templateId,
        item.templateTitle,
        item.batchId,
        item.batchTitle,
        item.contextType,
        item.contextEntryId,
        item.contextCompany,
        item.contextTitle
      ].map(toCsvCell).join(',');
    });

    return `${headers.map(toCsvCell).join(',')}\n${rows.join('\n')}`;
  }

  async function fetchClickHistoryForExport(slug, limit){
    if (!slug) return normalizeClickHistoryPayload({ clicks: [] });
    const safeLimit = normalizeExportClickLimit(limit);
    const data = await api(`/api/short-links/clicks/${encodeURIComponent(slug)}?limit=${safeLimit}`, { method: 'GET' });
    return normalizeClickHistoryPayload(data);
  }

  async function exportRedirectsOnly(links){
    const csv = buildRedirectsCsv(links);
    const filename = `short-links-redirects-${getExportTimestamp()}.csv`;
    const ok = downloadTextFile({ filename, text: csv, mime: 'text/csv;charset=utf-8' });
    if (!ok) {
      setStatus(listStatusEl, 'Unable to export file on this browser.', 'error');
      return;
    }
    setStatus(listStatusEl, `Exported ${links.length} redirect${links.length === 1 ? '' : 's'} to ${filename}.`, 'success');
  }

  async function exportLinksWithClickHistory(links){
    const clickLimit = normalizeExportClickLimit(exportClickLimitInput?.value);
    if (exportClickLimitInput) exportClickLimitInput.value = String(clickLimit);

    const exportLinks = [];
    const errors = [];
    let totalClicks = 0;

    for (let index = 0; index < links.length; index += 1) {
      const raw = links[index];
      const item = serializeLinkForExport(raw);
      const progress = `${index + 1}/${links.length}`;
      const label = item.shortPath || item.slug || 'link';
      setStatus(listStatusEl, `Exporting click history ${progress} (${label})…`);
      try {
        const history = await fetchClickHistoryForExport(item.slug, clickLimit);
        item.clickEvents = history.events;
        item.clickHistorySummary = history.summary;
        totalClicks += history.events.length;
      } catch (err) {
        item.clickEvents = [];
        item.clickHistorySummary = null;
        item.clicksError = err?.message || 'Unable to fetch click history.';
        errors.push(`${item.slug || label}: ${item.clicksError}`);
      }
      exportLinks.push(item);
    }

    const payload = {
      generatedAt: new Date().toISOString(),
      exportMode: EXPORT_MODE_WITH_CLICKS,
      clickHistoryLimitPerLink: clickLimit,
      totals: {
        links: exportLinks.length,
        detailedClickEvents: totalClicks,
        clickFetchErrors: errors.length
      },
      links: exportLinks
    };

    const filename = `short-links-with-clicks-${getExportTimestamp()}.json`;
    const ok = downloadTextFile({
      filename,
      text: JSON.stringify(payload, null, 2),
      mime: 'application/json;charset=utf-8'
    });
    if (!ok) {
      setStatus(listStatusEl, 'Unable to export file on this browser.', 'error');
      return;
    }

    if (errors.length) {
      setStatus(
        listStatusEl,
        `Exported ${exportLinks.length} links with ${totalClicks} detailed click events. ${errors.length} link(s) had click history errors.`,
        'warning'
      );
      return;
    }

    setStatus(listStatusEl, `Exported ${exportLinks.length} links with ${totalClicks} detailed click events to ${filename}.`, 'success');
  }

  async function handleExport(){
    if (!requireToken(listStatusEl)) return;
    const links = getSortedLinksForExport();
    if (!links.length) {
      setStatus(listStatusEl, 'No links to export.', 'warning');
      return;
    }

    const mode = exportModeSelect ? String(exportModeSelect.value || '').trim() : EXPORT_MODE_REDIRECTS_ONLY;
    setExportBusy(true);
    try {
      if (mode === EXPORT_MODE_WITH_CLICKS) {
        await exportLinksWithClickHistory(links);
      } else {
        await exportRedirectsOnly(links);
      }
    } finally {
      setExportBusy(false);
      syncExportControls();
    }
  }

  function makeSnapshotCard({ label, value, note, tone }){
    const card = document.createElement('article');
    card.className = 'shortlinks-snapshot-card';
    const toneClass = String(tone || '').trim();
    if (toneClass) card.classList.add(`is-${toneClass}`);

    const cardLabel = document.createElement('p');
    cardLabel.className = 'shortlinks-snapshot-label';
    cardLabel.textContent = String(label || '');
    card.appendChild(cardLabel);

    const cardValue = document.createElement('p');
    cardValue.className = 'shortlinks-snapshot-value';
    cardValue.textContent = String(value || '');
    card.appendChild(cardValue);

    const cardNote = document.createElement('p');
    cardNote.className = 'shortlinks-snapshot-note';
    cardNote.textContent = String(note || '');
    card.appendChild(cardNote);

    return card;
  }

  function getHealthCounts(links){
    return (Array.isArray(links) ? links : []).reduce((counts, link) => {
      const health = getLinkHealth(link);
      counts.total += 1;
      if (!['healthy', 'warning', 'broken'].includes(health.key)) {
        counts[health.key] = (counts[health.key] || 0) + 1;
      }
      if (health.tone === 'success') counts.healthy += 1;
      if (health.tone === 'warning') counts.warning += 1;
      if (health.tone === 'error') counts.broken += 1;
      if (isLinkExpiringSoon(link)) counts.expiringSoon += 1;
      return counts;
    }, {
      total: 0,
      healthy: 0,
      warning: 0,
      broken: 0,
      expiringSoon: 0,
      unchecked: 0,
      disabled: 0,
      expired: 0
    });
  }

  function makeHealthMetric({ label, value, tone, filter }){
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `shortlinks-health-metric ${tone ? `is-${tone}` : ''}`;
    button.innerHTML = `<span>${label}</span><strong>${formatCount(value)}</strong>`;
    button.addEventListener('click', () => {
      if (statusFilterSelect && filter) statusFilterSelect.value = filter;
      applyFilterAndRender();
    });
    return button;
  }

  function renderHealthStrip(){
    if (!healthStripEl) return;
    healthStripEl.replaceChildren();
    const counts = getHealthCounts(allLinks);
    [
      { label: 'Healthy', value: counts.healthy, tone: 'success', filter: 'healthy' },
      { label: 'Warnings', value: counts.warning + counts.broken, tone: counts.warning || counts.broken ? 'warning' : '', filter: 'warning' },
      { label: 'Expiring', value: counts.expiringSoon, tone: counts.expiringSoon ? 'warning' : '', filter: 'expiring-soon' },
      { label: 'Unchecked', value: counts.unchecked, tone: counts.unchecked ? 'neutral' : '', filter: 'all' },
      { label: 'Disabled', value: counts.disabled, tone: counts.disabled ? 'muted' : '', filter: 'disabled' }
    ].forEach(metric => {
      healthStripEl.appendChild(makeHealthMetric(metric));
    });
  }

  function pruneSelectedSlugs(){
    const valid = new Set(allLinks.map(link => normalizeSlugInput(link && link.slug)).filter(Boolean));
    selectedSlugs = new Set(Array.from(selectedSlugs).filter(slug => valid.has(slug)));
  }

  function getSelectedLinks(){
    const selected = new Set(Array.from(selectedSlugs).map(normalizeSlugInput));
    return allLinks.filter(link => selected.has(normalizeSlugInput(link && link.slug)));
  }

  function updateSelectionControls(){
    pruneSelectedSlugs();
    const selectedCount = selectedSlugs.size;
    if (selectionCountEl) {
      selectionCountEl.textContent = `${formatCount(selectedCount)} selected`;
    }
    if (selectVisibleInput) {
      const visibleKeys = visibleLinkSlugs.map(normalizeSlugInput).filter(Boolean);
      const visibleSelected = visibleKeys.filter(slug => selectedSlugs.has(slug)).length;
      selectVisibleInput.checked = visibleKeys.length > 0 && visibleSelected === visibleKeys.length;
      selectVisibleInput.indeterminate = visibleSelected > 0 && visibleSelected < visibleKeys.length;
      selectVisibleInput.disabled = visibleKeys.length === 0;
    }
    [testSelectedButton, clearSelectionButton].forEach((button) => {
      if (button) button.disabled = selectedCount === 0;
    });
    if (exportViewButton) exportViewButton.disabled = visibleLinkSlugs.length === 0;
  }

  function makeSelectionControl(link){
    const slug = normalizeSlugInput(link && link.slug);
    const label = buildPublicPath(slug);
    const wrap = document.createElement('label');
    wrap.className = 'shortlinks-select-link';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = selectedSlugs.has(slug);
    input.setAttribute('aria-label', `Select ${label}`);
    input.addEventListener('change', () => {
      if (input.checked) selectedSlugs.add(slug);
      else selectedSlugs.delete(slug);
      updateSelectionControls();
    });
    const text = document.createElement('span');
    text.className = 'visually-hidden';
    text.textContent = `Select ${label}`;
    wrap.appendChild(input);
    wrap.appendChild(text);
    return wrap;
  }

  function syncActiveDetailRows(){
    const activeSlug = normalizeSlugInput(activeDetailSlug);
    document.querySelectorAll('[data-shortlinks-link-slug]').forEach((item) => {
      const itemSlug = normalizeSlugInput(item.dataset.shortlinksLinkSlug);
      const isActive = !!activeSlug && itemSlug === activeSlug;
      item.classList.toggle('is-active', isActive);
      const trigger = item.querySelector('[data-shortlinks="detail-trigger"]');
      if (trigger) trigger.setAttribute('aria-current', isActive ? 'true' : 'false');
    });
  }

  function getDetailTriggerForSlug(slug){
    const targetSlug = normalizeSlugInput(slug);
    return Array.from(listEl.querySelectorAll('[data-shortlinks="detail-trigger"]')).find((trigger) => {
      const item = trigger.closest('[data-shortlinks-link-slug]');
      return normalizeSlugInput(item?.dataset?.shortlinksLinkSlug) === targetSlug;
    }) || null;
  }

  function toClickCount(value){
    if (value === null || typeof value === 'undefined' || value === '') return null;
    const count = Number(value);
    return Number.isFinite(count) ? Math.max(0, Math.floor(count)) : null;
  }

  function isHistoricalClickBaseline(item){
    if (!item || typeof item !== 'object') return false;
    if (item.clickId === '__historical_baseline__') return true;
    if (item.entityType === 'clickBaseline') return true;
    return typeof item.eventType === 'string' && /baseline/i.test(item.eventType);
  }

  function normalizeClickHistoryPayload(payload){
    const source = payload && typeof payload === 'object' && !Array.isArray(payload)
      ? payload
      : { clicks: Array.isArray(payload) ? payload : [] };
    const rawItems = Array.isArray(source.clicks)
      ? source.clicks
      : (Array.isArray(source.events) ? source.events : []);
    const inlineBaseline = rawItems.find(isHistoricalClickBaseline) || null;
    const apiSummary = source.summary && typeof source.summary === 'object' ? source.summary : {};
    const inlineHistorical = inlineBaseline
      ? (toClickCount(inlineBaseline.historicalClicks) ?? toClickCount(inlineBaseline.count))
      : null;
    return {
      events: rawItems.filter(item => !isHistoricalClickBaseline(item)),
      summary: {
        baselineAvailable: apiSummary.baselineAvailable === true || Boolean(inlineBaseline),
        historicalClicks: toClickCount(apiSummary.historicalClicks) ?? inlineHistorical,
        recordedEventCount: toClickCount(apiSummary.recordedEventCount),
        aggregateClicks: toClickCount(apiSummary.aggregateClicks),
        reconciledAt: typeof apiSummary.reconciledAt === 'string'
          ? apiSummary.reconciledAt
          : (typeof inlineBaseline?.reconciledAt === 'string' ? inlineBaseline.reconciledAt : ''),
        retentionMode: apiSummary.retentionMode === 'indefinite-target' ? 'indefinite-target' : ''
      }
    };
  }

  function getHistoricalBaselineCopy(history){
    const normalized = normalizeClickHistoryPayload(history);
    const count = normalized.summary.historicalClicks;
    if (!normalized.summary.baselineAvailable || count === null || count <= 0) return '';
    return `${formatCount(count)} earlier aggregate click${count === 1 ? '' : 's'} preserved as a historical baseline.`;
  }

  function detailText(tag, value, className){
    const element = document.createElement(tag);
    element.textContent = value;
    if (className) element.className = className;
    return element;
  }

  function addDetailValue(list, label, value){
    const row = document.createElement('div');
    row.append(detailText('dt', label), detailText('dd', value));
    list.appendChild(row);
  }

  function cancelDestinationReview(){
    pendingDestinationChange = null;
    editorForm.classList.remove('is-reviewing');
    editorForm.querySelector('[data-shortlinks="destination-review"]').hidden = true;
  }

  function showDestinationReview(payload){
    pendingDestinationChange = payload;
    const review = editorForm.querySelector('[data-shortlinks="destination-review"]');
    const values = review.querySelector('dl');
    values.replaceChildren();
    addDetailValue(values, 'Current destination', editingLink.destination);
    addDetailValue(values, 'New destination', payload.destination);
    const printed = (editingLink.placements || []).filter(item => item.channel === 'qr');
    review.querySelector('p').textContent = printed.length
      ? 'This also updates the printed QR placements: ' + printed.map(item => item.name).join(', ') + '.'
      : 'The published short URL and its QR code will open this destination.';
    setStatus(editorStatusEl, '');
    editorForm.classList.add('is-reviewing');
    review.hidden = false;
    review.querySelector('h3').focus();
  }

  editorForm.querySelector('[data-shortlinks="confirm-destination"]').addEventListener('click', () => {
    if (pendingDestinationChange) void createOrUpdateLink(pendingDestinationChange);
  });
  editorForm.querySelector('[data-shortlinks="cancel-review"]').addEventListener('click', () => {
    cancelDestinationReview();
    destinationInput.focus();
  });

  function reviewRestoration(link, destination){
    openEditorForLink(link);
    destinationInput.value = destination;
    void handleCreateLink();
  }

  function setDetailLocation(slug, tab){
    const url = new URL(window.location.href);
    if (slug) url.searchParams.set('link', slug);
    else url.searchParams.delete('link');
    if (slug && tab !== 'overview') url.searchParams.set('section', tab);
    else url.searchParams.delete('section');
    if (url.href !== window.location.href) window.history.replaceState(window.history.state, '', url);
  }

  function renderPlacements(host, link){
    const placements = link.placements || [];
    if (!placements.length) host.appendChild(detailText('p', 'Add a placement to see which printed code or shared link brings people here.'));
    placements.forEach(placement => {
      const row = document.createElement('div');
      row.className = 'shortlinks-detail-line';
      const info = document.createElement('div');
      info.append(detailText('strong', placement.name), detailText('small', placement.channel === 'qr' ? 'QR code' : 'Short link'));
      const actions = document.createElement('div');
      actions.className = 'shortlinks-action-row';
      const copy = makeLinkAction('Copy link', () => copyTextToClipboard({
        text: window.ShortLinksClient.publicUrl(link.slug, { placement: placement.id, qr: placement.channel === 'qr' }),
        button: copy, statusTarget: feedback, successMessage: 'Placement link copied.'
      }));
      actions.appendChild(copy);
      if (placement.channel === 'qr') actions.appendChild(makeLinkAction('Download QR', null, qrEditorUrl(link, true, placement.id)));
      row.append(info, actions);
      host.appendChild(row);
    });
    const add = document.createElement('details');
    add.className = 'shortlinks-detail-disclosure';
    add.appendChild(detailText('summary', 'Add placement'));
    const form = document.createElement('form');
    form.className = 'shortlinks-placement-form';
    const nameLabel = detailText('label', 'Placement name');
    const name = document.createElement('input');
    name.required = true;
    name.maxLength = 80;
    name.placeholder = 'Visitor center brochure';
    nameLabel.appendChild(name);
    const channelLabel = detailText('label', 'Channel');
    const channel = document.createElement('select');
    channel.add(new Option('QR code', 'qr'));
    channel.add(new Option('Short link', 'link'));
    channelLabel.appendChild(channel);
    const submit = detailText('button', 'Add placement', 'btn-primary');
    submit.type = 'submit';
    form.append(nameLabel, channelLabel, submit);
    add.appendChild(form);
    const feedback = detailText('p', '', 'contact-form-status');
    feedback.setAttribute('role', 'status');
    host.append(add, feedback);
    form.addEventListener('submit', async event => {
      event.preventDefault();
      if (submit.disabled) return;
      if (!name.value.trim()) {
        setStatus(feedback, 'Enter a placement name.', 'error');
        name.focus();
        return;
      }
      submit.disabled = true;
      try {
        const data = await api('/api/short-links/' + encodeURIComponent(link.slug), {
          method: 'PATCH',
          body: JSON.stringify({ addPlacement: { name: name.value.trim(), channel: channel.value }, expectedUpdatedAt: link.updatedAt })
        });
        upsertLinkInMemory(data.link);
        markSessionDirty();
        if (host.isConnected) {
          renderDetailPanel(data.link);
          const status = detailPanelEl.querySelector('[role="tabpanel"] .contact-form-status');
          setStatus(status, 'Placement added.', 'success');
          detailPanelEl.querySelector('.shortlinks-detail-disclosure > summary')?.focus();
        }
      } catch (error) {
        setStatus(feedback, error.message, 'error');
      } finally {
        submit.disabled = false;
      }
    });
  }

  function renderLinkOverview(host, link, status){
    const address = detailText('a', link.destination, 'shortlinks-detail-destination');
    address.href = formatAbsoluteUrl(link.destination);
    address.target = '_blank';
    address.rel = 'noopener noreferrer';
    const destination = document.createElement('div');
    destination.className = 'shortlinks-detail-line';
    const main = document.createElement('div');
    main.append(detailText('h4', 'Destination'), address);
    const edit = makeLinkAction('Edit destination', () => openEditorForLink(link));
    edit.dataset.shortlinksDetailAction = 'edit';
    destination.append(main, edit);
    host.appendChild(destination);

    if (lastDestinationChange?.slug === link.slug && lastDestinationChange.to === link.destination) {
      const notice = document.createElement('div');
      notice.className = 'shortlinks-undo';
      notice.append(detailText('span', 'Destination updated.'), makeLinkAction('Undo', () => reviewRestoration(link, lastDestinationChange.from)));
      host.appendChild(notice);
    }
    const history = document.createElement('details');
    history.className = 'shortlinks-detail-disclosure';
    history.appendChild(detailText('summary', 'Destination history'));
    const entries = link.destinationHistory || [];
    if (!entries.length) history.appendChild(detailText('p', 'No previous destinations recorded.'));
    entries.forEach(entry => {
      const row = document.createElement('div');
      row.className = 'shortlinks-detail-line';
      const info = document.createElement('div');
      info.append(detailText('strong', entry.destination), detailText('small', formatTimestamp(entry.changedAt)));
      row.appendChild(info);
      if (entry.destination !== link.destination) row.appendChild(makeLinkAction('Restore', () => reviewRestoration(link, entry.destination)));
      history.appendChild(row);
    });
    host.appendChild(history);
    const metadata = document.createElement('details');
    metadata.className = 'shortlinks-detail-disclosure';
    metadata.appendChild(detailText('summary', 'Link details'));
    const values = document.createElement('dl');
    values.className = 'shortlinks-detail-grid';
    [
      ['Status', getLinkHealth(link).label], ['Created', formatTimestamp(link.createdAt) || 'Unknown'],
      ['Last updated', formatTimestamp(link.updatedAt) || 'Unknown'], ['Expiration', link.expiresAt ? new Date(link.expiresAt * 1000).toLocaleString() : 'Never'],
      ['Tags', (link.tags || []).join(', ') || 'None'], ['Campaign', link.batchTitle || link.templateTitle || 'None']
    ].forEach(([label, value]) => addDetailValue(values, label, value));
    metadata.append(values, buildActionMenu([
      { label: 'Edit link settings', onSelect: () => openEditorForLink(link) },
      { label: 'Customize QR code', href: qrEditorUrl(link), target: '_self' },
      { label: 'Test destination', onSelect: () => testRedirect(link.slug, null, status) },
      { label: link.disabled ? 'Enable link' : 'Disable link', onSelect: () => setLinkDisabled(link, !link.disabled, status) },
      { label: 'View click history', onSelect: () => openClicksModal(link.slug) },
      { label: 'Delete link', danger: true, onSelect: () => deleteLinkEntry(link, status) }
    ], { label: 'Manage link' }));
    host.appendChild(metadata);
  }

  function renderDetailPanel(link){
    if (!detailPanelEl) return;
    const entering = !!link && lastAnnouncedDetailSlug !== link.slug;
    const priorFeedback = !entering && detailPanelEl.querySelector('[data-shortlinks="detail-feedback"]');
    detailPanelEl.replaceChildren();
    detailPanelEl.hidden = !link;
    detailPanelEl.closest('.shortlinks-master-detail')?.classList.toggle('has-selection', !!link);
    detailPanelEl.closest('[data-shortlinks="workspace"]')?.classList.toggle('is-showing-link', !!link);
    if (!link) {
      activeDetailSlug = '';
      lastAnnouncedDetailSlug = '';
      syncActiveDetailRows();
      return;
    }
    if (entering && lastAnnouncedDetailSlug) detailTab = 'overview';
    if (!['overview', 'placements', 'activity'].includes(detailTab)) detailTab = 'overview';
    activeDetailSlug = link.slug;
    lastAnnouncedDetailSlug = link.slug;
    setDetailLocation(link.slug, detailTab);
    const back = makeLinkAction('← All links', () => {
      detailSelectionDismissed = true;
      detailTab = 'overview';
      setDetailLocation('', 'overview');
      renderDetailPanel(null);
      getDetailTriggerForSlug(link.slug)?.focus();
    });
    back.className = 'shortlinks-detail-back';
    const head = document.createElement('div');
    head.className = 'shortlinks-detail-head';
    const titleRow = document.createElement('div');
    titleRow.className = 'shortlinks-detail-title-row';
    const title = detailText('h1', getLinkTitle(link));
    title.tabIndex = -1;
    const url = buildShortUrl(link.slug);
    const short = detailText('a', url.replace(/^https?:\/\//, ''));
    short.href = url;
    short.target = '_blank';
    short.rel = 'noopener noreferrer';
    titleRow.append(title, short);
    const actions = document.createElement('div');
    actions.className = 'shortlinks-action-row';
    const feedback = priorFeedback || detailText('p', '', 'contact-form-status');
    feedback.dataset.shortlinks = 'detail-feedback';
    feedback.setAttribute('role', 'status');
    const copyLink = button => copyTextToClipboard({ text: url, button, statusTarget: feedback, successMessage: 'Link copied.' });
    if (detailTab === 'overview') {
      const copy = makeLinkAction('Copy link', () => copyLink(copy));
      actions.append(copy, makeLinkAction('Download QR', null, qrEditorUrl(link, true)));
    } else if (detailTab === 'activity') {
      actions.appendChild(buildActionMenu([
        { label: 'Copy link', onSelect: () => copyLink(null) },
        { label: 'Download QR', href: qrEditorUrl(link, true), target: '_self' }
      ], { label: 'Share' }));
    }
    head.append(titleRow, actions);
    const tabs = document.createElement('div');
    tabs.className = 'shortlinks-detail-tabs';
    tabs.setAttribute('role', 'tablist');
    tabs.setAttribute('aria-label', 'Link detail');
    const names = ['Overview', 'Placements', 'Activity'];
    names.forEach((label, index) => {
      const key = label.toLowerCase();
      const tab = makeLinkAction(label, () => {
        if (detailTab !== key) {
          detailTab = key;
          renderDetailPanel(link);
          document.getElementById('shortlinks-detail-tab-' + key)?.focus();
        }
      });
      tab.className = 'shortlinks-detail-tab';
      tab.id = 'shortlinks-detail-tab-' + key;
      tab.setAttribute('role', 'tab');
      tab.setAttribute('aria-controls', 'shortlinks-detail-content');
      tab.setAttribute('aria-selected', String(detailTab === key));
      tab.tabIndex = detailTab === key ? 0 : -1;
      tab.addEventListener('keydown', event => {
        const target = { ArrowLeft: (index + 2) % 3, ArrowRight: (index + 1) % 3, Home: 0, End: 2 }[event.key];
        if (target === undefined) return;
        event.preventDefault();
        tabs.children[target].click();
      });
      tabs.appendChild(tab);
    });
    const host = document.createElement('section');
    host.id = 'shortlinks-detail-content';
    host.className = 'shortlinks-detail-content';
    host.setAttribute('role', 'tabpanel');
    host.setAttribute('aria-labelledby', 'shortlinks-detail-tab-' + detailTab);
    detailPanelEl.append(back, head, feedback, tabs, host);
    if (detailTab === 'activity') mountActivity(host, link.slug);
    else if (detailTab === 'placements') renderPlacements(host, link);
    else renderLinkOverview(host, link, feedback);
    if (entering && !editorPanelEl.classList.contains('is-active')) title.focus({ preventScroll: true });
    syncActiveDetailRows();
  }

  function renderDashboardSummary(){
    if (!summaryEl) return;
    summaryEl.replaceChildren();

    const links = Array.isArray(allLinks) ? allLinks : [];
    const totalLinks = links.length;
    const permanentLinks = links.reduce((count, link) => count + (link && link.permanent ? 1 : 0), 0);
    const temporaryLinks = Math.max(0, totalLinks - permanentLinks);
    const activeLinks = links.reduce((count, link) => {
      if (!link || link.disabled || isLinkExpired(link)) return count;
      return count + 1;
    }, 0);
    const healthCounts = getHealthCounts(links);
    const expiringSoon = healthCounts.expiringSoon;
    const warnings = healthCounts.warning + healthCounts.broken;

    const totalProjects = Number.isFinite(Number(projectHealth.total)) ? Number(projectHealth.total) : 0;
    const missingProjects = Number.isFinite(Number(projectHealth.missing)) ? Number(projectHealth.missing) : 0;
    const mismatchedProjects = Number.isFinite(Number(projectHealth.mismatched)) ? Number(projectHealth.mismatched) : 0;
    const syncedProjects = Math.max(0, totalProjects - missingProjects - mismatchedProjects);
    const projectSyncChecked = projectHealth.checked === true && canCompareProjectLinks();

    const query = getFilterQuery();

    summaryEl.appendChild(makeSnapshotCard({
      label: 'Total links',
      value: formatCount(totalLinks),
      note: query ? `${formatCount(visibleLinksCount)} visible in search` : 'All saved slugs'
    }));

    summaryEl.appendChild(makeSnapshotCard({
      label: 'Active links',
      value: formatCount(activeLinks),
      note: expiringSoon ? `${formatCount(expiringSoon)} expiring within 7 days` : 'Live and available now',
      tone: expiringSoon ? 'warning' : ''
    }));

    summaryEl.appendChild(makeSnapshotCard({
      label: 'Temporary links',
      value: formatCount(temporaryLinks),
      note: `${formatCount(permanentLinks)} permanent redirects`,
      tone: temporaryLinks ? 'info' : ''
    }));

    summaryEl.appendChild(makeSnapshotCard({
      label: 'Health checks',
      value: warnings ? formatCount(warnings) : formatCount(healthCounts.healthy),
      note: warnings ? `${formatCount(warnings)} warning${warnings === 1 ? '' : 's'} need review` : `${formatCount(healthCounts.unchecked)} unchecked this session`,
      tone: warnings ? 'warning' : (healthCounts.healthy ? 'success' : '')
    }));

    if (totalProjects > 0 && projectSyncChecked) {
      const issues = missingProjects + mismatchedProjects;
      const noteBits = [];
      if (missingProjects) noteBits.push(`${formatCount(missingProjects)} missing`);
      if (mismatchedProjects) noteBits.push(`${formatCount(mismatchedProjects)} mismatched`);
      summaryEl.appendChild(makeSnapshotCard({
        label: 'Project sync',
        value: `${formatCount(syncedProjects)} / ${formatCount(totalProjects)}`,
        note: noteBits.length ? noteBits.join(' · ') : 'All mapped correctly',
        tone: issues ? 'warning' : 'success'
      }));
    } else if (totalProjects > 0) {
      const pending = getProjectSyncPendingCopy();
      summaryEl.appendChild(makeSnapshotCard({
        label: 'Project sync',
        value: pending.value,
        note: pending.note,
        tone: pending.tone
      }));
    } else {
      summaryEl.appendChild(makeSnapshotCard({
        label: 'Project sync',
        value: 'Loading',
        note: 'Waiting for portfolio destinations'
      }));
    }

    updateAdminSummary();
  }

  function updateAdminSummary(){
    const hasToken = hasWorkspaceAccess();
    setAdminBadge(
      adminAccessSummaryEl,
      hasToken ? 'Workspace connected' : 'Workspace access',
      hasToken ? 'success' : 'warning'
    );

  }

  function editionFromUrl(value){
    try {
      const url = new URL(value, 'https://www.danielshort.me');
      if (isProdHost(url.hostname)) {
        const first = url.pathname.split('/')[1];
        if (Object.hasOwn(EDITIONS, first)) return first;
      }
    } catch {}
    return 'personal';
  }

  function editionOf(target, defaultEdition = 'personal'){
    return target.edition === 'inherit' ? defaultEdition : target.edition;
  }

  function editionPage(target, defaultEdition){
    return editionCatalog?.editions[editionOf(target, defaultEdition)]?.find(page => page.id === target.id);
  }

  function pageUrl(page, edition){
    const origin = edition === 'personal' ? 'https://www.danielshort.me' : 'https://danielshort.me';
    return new URL(page.path, origin);
  }

  function targetUrl(target, defaultEdition){
    const page = editionPage(target, defaultEdition);
    if (!page) return '';
    const url = pageUrl(page, editionOf(target, defaultEdition));
    if (target.search) url.search = target.search;
    if (target.hash) url.hash = target.hash;
    return url.href;
  }

  // Typing a different page makes this a fixed URL. Query and fragment edits keep the chosen page.
  function editedTarget(target, destination, defaultEdition){
    if (!target) return null;
    const page = editionPage(target, defaultEdition);
    if (!page) return null;
    const base = pageUrl(page, editionOf(target, defaultEdition));
    try {
      const typed = new URL(destination, base.origin);
      if (typed.origin !== base.origin || typed.pathname !== base.pathname) return null;
      if ((base.hash && !typed.hash) || (base.search && !typed.search)) return null;
      const result = { id: target.id, edition: target.edition };
      if (typed.search && typed.search !== base.search) result.search = typed.search;
      if (typed.hash && typed.hash !== base.hash) result.hash = typed.hash;
      return result;
    } catch { return null; }
  }

  function editionProblem(target, defaultEdition){
    const edition = editionOf(target, defaultEdition);
    if (!editionCatalog || editionCatalog.unavailableEditions?.includes(edition)) {
      return 'The ' + EDITIONS[edition] + ' page list is unavailable. Reopen the picker to retry.';
    }
    return editionPage(target, defaultEdition) ? '' : 'This page is unavailable on ' + EDITIONS[edition] + '. Choose another page or omit this row.';
  }

  async function loadEditionCatalog(refresh = false){
    if (!refresh && editionCatalog && !editionCatalog.unavailableEditions?.length) return editionCatalog;
    if (editionCatalogRequest) return editionCatalogRequest;
    const epoch = workspaceEpoch;
    editionCatalogRequest = api('/api/short-links/sets/_destinations').then(data => {
      if (workspaceEpoch !== epoch) throw new Error('Workspace access changed.');
      if (data.version !== 1 || !data.editions || !Array.isArray(data.editions.personal)) {
        throw new Error('Could not read the website page list.');
      }
      editionCatalog = data;
      refreshTemplateTargets();
      return data;
    }).finally(() => { if (epoch === workspaceEpoch) editionCatalogRequest = null; });
    return editionCatalogRequest;
  }

  function normalizeProjectShortcutMode(value){
    return 'canonical';
  }

  function getSavedProjectShortcutMode(){
    try {
      return normalizeProjectShortcutMode(window.sessionStorage.getItem(PROJECT_SHORTCUT_MODE_STORAGE_KEY));
    } catch {
      return 'canonical';
    }
  }

  function saveProjectShortcutMode(value){
    const mode = normalizeProjectShortcutMode(value);
    try {
      window.sessionStorage.setItem(PROJECT_SHORTCUT_MODE_STORAGE_KEY, mode);
    } catch {}
    return mode;
  }

  function getProjectShortcutMode(){
    return normalizeProjectShortcutMode(projectsShortcutModeSelect ? projectsShortcutModeSelect.value : 'canonical');
  }

  function getProjectShortcutConfig(mode = getProjectShortcutMode()){
    return {
      mode: 'canonical',
      label: 'Canonical',
      audienceKey: '',
      slugPrefix: PROJECT_SLUG_PREFIX
    };
  }

  function normalizeSitePath(pathname){
    const raw = String(pathname || '').trim();
    if (!raw) return '/';
    const normalized = raw.replace(/\/+$/g, '');
    return normalized || '/';
  }

  function buildShareShortUrl(slug){
    const baseShortUrl = buildShortUrl(slug);
    return baseShortUrl || '';
  }

  function buildBaseSlugFromPath(pathname){
    const clean = normalizeSitePath(pathname).replace(/^\/+|\/+$/g, '');
    if (!clean) return 'home';
    const last = clean.split('/').filter(Boolean).slice(-1)[0] || '';
    return last.toLowerCase();
  }

  function isDevHost(hostname){
    const host = String(hostname || '').toLowerCase();
    return host === 'localhost' || host === '127.0.0.1';
  }

  function isPreviewHost(hostname){
    const host = String(hostname || '').toLowerCase();
    return isDevHost(host) || host.endsWith('.vercel.app');
  }

  function isProdHost(hostname){
    const host = String(hostname || '').toLowerCase();
    return host === 'danielshort.me' || host === 'www.danielshort.me';
  }

  function getCanonicalSiteOrigin(){
    const origin = destinationsManifest && destinationsManifest.origin ? String(destinationsManifest.origin) : '';
    if (isPreviewHost(window.location.hostname)) {
      return window.location.origin;
    }
    if (isProdHost(window.location.hostname)) {
      return origin || 'https://www.danielshort.me';
    }
    return origin || window.location.origin;
  }

  function joinOriginAndPath(origin, pathname){
    const base = String(origin || '').replace(/\/+$/g, '');
    const path = String(pathname || '');
    if (!base) return path;
    if (!path) return base;
    if (path.startsWith('/')) return `${base}${path}`;
    return `${base}/${path}`;
  }

  function normalizeDestinationForSave(value){
    const raw = String(value || '').trim();
    if (!raw) return '';
    if (raw.startsWith('/')) return joinOriginAndPath(getCanonicalSiteOrigin(), raw);
    return raw;
  }

  function formatAbsoluteUrl(input){
    const raw = typeof input === 'string' ? input.trim() : '';
    if (!raw) return '';
    try {
      return new URL(raw, window.location.origin).toString();
    } catch {
      return raw;
    }
  }

  function syncModalOpenState(){
    if (!document || !document.body) return;
    if (!document.querySelector('.modal.active')) {
      document.body.classList.remove('modal-open');
    }
  }

  function closeDestinationPicker(){
    if (!destinationModal) return;
    destinationModal.classList.remove('active');
    if (pickerPlaceholder?.parentNode) pickerPlaceholder.replaceWith(destinationModal);
    pickerPlaceholder = null;
    pickerRow = null;
    destinationModal.setAttribute('aria-hidden', 'true');
    syncModalOpenState();
    if (destinationSearch) destinationSearch.value = '';
    if (destinationResults) destinationResults.replaceChildren();
    if (destinationModalPrevFocus && document.contains(destinationModalPrevFocus)) {
      destinationModalPrevFocus.focus();
    }
    destinationModalPrevFocus = null;
  }

  async function loadDestinationsManifest(){
    if (destinationsManifest) return destinationsManifest;
    const fallback = { origin: 'https://www.danielshort.me', pages: FALLBACK_DESTINATIONS };
    try {
      const resp = await fetch(DESTINATIONS_MANIFEST_PATH, { method: 'GET', cache: 'no-store' });
      if (!resp.ok) throw new Error(`Manifest request failed (${resp.status})`);
      const data = await resp.json().catch(() => null);
      if (!data || typeof data !== 'object' || !Array.isArray(data.pages)) throw new Error('Invalid manifest');
      destinationsManifest = data;
      return destinationsManifest;
    } catch {
      destinationsManifest = fallback;
      return destinationsManifest;
    }
  }

  function getDestinationQuery(){
    if (!destinationSearch) return '';
    return String(destinationSearch.value || '').trim().toLowerCase();
  }

  function getFilteredDestinations(){
    const edition = destinationAudienceSelect.value === 'inherit' ? templateEdition.value : destinationAudienceSelect.value;
    const pages = editionCatalog?.editions[edition] || [];
    const query = getDestinationQuery();
    return pages.filter(page => page && typeof page.path === 'string' && typeof page.label === 'string'
      && (!query || (page.label + ' ' + page.path).toLowerCase().includes(query)));
  }

  function setProjectsMeta(text){
    if (!projectsMetaEl) return;
    projectsMetaEl.textContent = text || '';
  }

  function setProjectsBusy(isBusy){
    const busy = !!isBusy;
    if (projectsRefreshButton) projectsRefreshButton.disabled = busy;
    if (projectsEnsureButton) {
      projectsEnsureButton.disabled = busy || !canCompareProjectLinks();
      if (!canCompareProjectLinks()) {
        projectsEnsureButton.title = 'Load redirects with admin access before syncing.';
      } else {
        projectsEnsureButton.removeAttribute('title');
      }
    }
  }

  function buildProjectSlugFromPath(pathname, shortcutMode){
    const suffix = buildBaseSlugFromPath(pathname);
    if (!suffix) return '';
    const config = getProjectShortcutConfig(shortcutMode);
    const prefix = normalizeSlugInput(config.slugPrefix);
    return prefix ? `${prefix}/${suffix}` : suffix;
  }

  function buildProjectDestinationFromPath(pathname){
    return joinOriginAndPath(getCanonicalSiteOrigin(), pathname);
  }

  function getPortfolioProjectsFromManifest(){
    const manifest = destinationsManifest;
    const pages = manifest && Array.isArray(manifest.pages) ? manifest.pages : [];
    return pages
      .filter(item => item && item.group === 'Portfolio' && typeof item.path === 'string')
      .filter(item => item.path.startsWith('/portfolio/') && item.path !== '/portfolio')
      .map(item => ({
        path: item.path,
        label: typeof item.label === 'string' ? item.label : item.path
      }));
  }

  function rebuildProjectCatalog(){
    const shortcutConfig = getProjectShortcutConfig();
    const projects = getPortfolioProjectsFromManifest();
    projectCatalog = projects
      .map(project => {
        const path = String(project.path || '');
        const id = path.split('/').filter(Boolean).slice(-1)[0] || '';
        const slug = buildProjectSlugFromPath(path, shortcutConfig.mode);
        const destination = buildProjectDestinationFromPath(path, shortcutConfig.mode);
        const label = String(project.label || '').trim() || id || path;
        return { id, path, label, slug, destination, shortcutMode: shortcutConfig.mode, shortcutLabel: shortcutConfig.label };
      })
      .filter(project => project.slug && project.destination)
      .sort((a, b) => a.label.localeCompare(b.label));
  }

  function upsertLinkInMemory(link){
    if (!link || typeof link.slug !== 'string') return;
    const slug = normalizeSlugInput(link.slug);
    if (!slug) return;

    const normalized = {
      ...link,
      slug,
      destination: typeof link.destination === 'string' ? link.destination : '',
      permanent: !!link.permanent,
      expiresAt: Number.isFinite(Number(link.expiresAt)) ? Number(link.expiresAt) : 0,
      disabled: !!link.disabled,
      createdAt: typeof link.createdAt === 'string' ? link.createdAt : '',
      updatedAt: typeof link.updatedAt === 'string' ? link.updatedAt : '',
      clicks: Number.isFinite(Number(link.clicks)) ? Number(link.clicks) : 0,
      label: typeof link.label === 'string' ? link.label : '',
      templateId: typeof link.templateId === 'string' ? link.templateId : '',
      templateTitle: typeof link.templateTitle === 'string' ? link.templateTitle : '',
      batchId: typeof link.batchId === 'string' ? link.batchId : '',
      batchTitle: typeof link.batchTitle === 'string' ? link.batchTitle : '',
      contextType: typeof link.contextType === 'string' ? link.contextType : '',
      contextEntryId: typeof link.contextEntryId === 'string' ? link.contextEntryId : '',
      contextCompany: typeof link.contextCompany === 'string' ? link.contextCompany : '',
      contextTitle: typeof link.contextTitle === 'string' ? link.contextTitle : ''
    };

    const idx = allLinks.findIndex(item => normalizeSlugKey(item.slug) === normalizeSlugKey(slug));
    if (idx >= 0) allLinks[idx] = Object.assign({}, allLinks[idx], normalized);
    else allLinks.push(normalized);

    allLinks.sort((a, b) => normalizeSlugKey(a?.slug).localeCompare(normalizeSlugKey(b?.slug)) || String(a.slug || '').localeCompare(String(b.slug || '')));
  }

  function normalizeDestinationForCompare(value){
    const raw = typeof value === 'string' ? value.trim() : '';
    if (!raw) return '';
    return formatAbsoluteUrl(raw);
  }

  function renderProjectLinks(){
    if (!projectsListEl) return;
    projectsListEl.replaceChildren();

    if (!Array.isArray(projectCatalog) || projectCatalog.length === 0) {
      projectHealth = { total: 0, missing: 0, mismatched: 0, checked: false };
      setProjectsMeta('');
      const empty = document.createElement('p');
      empty.className = 'shortlinks-empty shortlinks-empty-state';
      empty.textContent = destinationsManifest ? 'No portfolio projects found.' : 'Loading projects…';
      projectsListEl.appendChild(empty);
      setProjectsBusy(ensuringProjectLinks);
      renderDashboardSummary();
      return;
    }

    const canCompare = canCompareProjectLinks();
    const linkMap = new Map();
    if (canCompare) {
      allLinks.forEach(link => {
        const slug = normalizeSlugKey(link && link.slug);
        if (!slug) return;
        linkMap.set(slug, link);
      });
    }

    const total = projectCatalog.length;
    let missing = 0;
    let mismatched = 0;

    projectCatalog.forEach(project => {
      const expectedSlug = normalizeSlugKey(project.slug);
      const expectedDestination = normalizeDestinationForCompare(project.destination);
      const link = canCompare && expectedSlug ? linkMap.get(expectedSlug) : null;
      const hasLink = !!(link && typeof link.destination === 'string');
      const destMatches = hasLink
        ? normalizeDestinationForCompare(link.destination) === expectedDestination
        : false;

      if (canCompare && !hasLink) missing += 1;
      else if (canCompare && !destMatches) mismatched += 1;

      const shortUrl = expectedSlug ? buildShortUrl(expectedSlug) : '';
      const destinationUrl = formatAbsoluteUrl(project.destination);

      const card = document.createElement('article');
      card.className = 'shortlinks-item shortlinks-project-item';
      if (canCompare && !hasLink) card.classList.add('shortlinks-item-missing');
      if (hasLink && link.disabled) card.classList.add('shortlinks-item-disabled');
      if (hasLink && !destMatches) card.classList.add('shortlinks-item-mismatch');

      const head = document.createElement('div');
      head.className = 'shortlinks-item-head';

      const titleWrap = document.createElement('div');
      titleWrap.className = 'shortlinks-item-title';

      const projectName = document.createElement('p');
      projectName.className = 'shortlinks-project-name';
      projectName.textContent = project.label || project.id || 'Project';

      const slugCode = document.createElement('code');
      slugCode.className = 'shortlinks-slug';
      slugCode.textContent = expectedSlug ? buildPublicPath(expectedSlug) : '';

      const meta = document.createElement('div');
      meta.className = 'shortlinks-item-meta';

      if (!canCompare) {
        const pendingPill = document.createElement('span');
        pendingPill.className = 'tool-pill';
        pendingPill.textContent = 'Not checked';
        meta.appendChild(pendingPill);
      } else if (!hasLink) {
        const missingPill = document.createElement('span');
        missingPill.className = 'tool-pill shortlinks-pill-missing';
        missingPill.textContent = 'Missing';
        meta.appendChild(missingPill);
      } else {
        const statusPill = document.createElement('span');
        statusPill.className = 'tool-pill';
        statusPill.textContent = link.permanent ? '301' : '302';
        meta.appendChild(statusPill);
      }

      if (hasLink && !destMatches) {
        const mismatchPill = document.createElement('span');
        mismatchPill.className = 'tool-pill shortlinks-pill-mismatch';
        mismatchPill.textContent = 'Destination differs';
        mismatchPill.title = project.destination;
        meta.appendChild(mismatchPill);
      }

      if (project.shortcutLabel) {
        const shortcutPill = document.createElement('span');
        shortcutPill.className = 'tool-pill shortlinks-click-pill-muted';
        shortcutPill.textContent = project.shortcutLabel;
        meta.appendChild(shortcutPill);
      }

      const clicksPill = document.createElement('button');
      clicksPill.type = 'button';
      clicksPill.className = 'tool-pill shortlinks-pill-button';
      clicksPill.textContent = `${hasLink ? (Number(link.clicks) || 0) : 0} clicks`;
      clicksPill.disabled = !hasLink;
      clicksPill.addEventListener('click', () => {
        if (!hasLink) return;
        openClicksModal(expectedSlug);
      });
      meta.appendChild(clicksPill);

      titleWrap.appendChild(projectName);
      titleWrap.appendChild(slugCode);
      titleWrap.appendChild(meta);

      const actions = document.createElement('div');
      actions.className = 'shortlinks-actions';

      const openShort = document.createElement('a');
      openShort.className = 'btn-secondary';
      openShort.href = shortUrl || destinationUrl;
      openShort.target = '_blank';
      openShort.rel = 'noopener noreferrer';
      openShort.textContent = hasLink ? 'Open' : 'Destination';
      if (!openShort.href) openShort.setAttribute('aria-disabled', 'true');
      actions.appendChild(openShort);

      if (canCompare && !hasLink) {
        const createButton = document.createElement('button');
        createButton.type = 'button';
        createButton.className = 'btn-primary';
        createButton.textContent = 'Create';
        createButton.addEventListener('click', async () => {
          await ensureProjectLinks({ only: [project], includeMismatched: true, silent: false });
        });
        actions.appendChild(createButton);
      } else if (canCompare && !destMatches) {
        const fixButton = document.createElement('button');
        fixButton.type = 'button';
        fixButton.className = 'btn-primary';
        fixButton.textContent = 'Fix destination';
        fixButton.addEventListener('click', async () => {
          await ensureProjectLinks({ only: [project], includeMismatched: true, silent: false });
        });
        actions.appendChild(fixButton);
      }

      const projectMenu = canCompare ? buildActionMenu([
        {
          label: 'Edit link',
          onSelect: async () => {
            openEditorForLink({ slug: expectedSlug, destination: destinationUrl, disabled: !!(link && link.disabled), expiresAt: Number(link && link.expiresAt) || 0 });
          }
        },
        hasLink ? {
          label: 'Copy short URL',
          onSelect: async () => {
            await copyTextToClipboard({
              text: shortUrl,
              statusTarget: projectsStatusEl,
              successMessage: `Copied: ${shortUrl}`
            });
          }
        } : null,
        hasLink ? {
          label: 'Test redirect',
          onSelect: async () => {
            const menuButton = actions.querySelector('.shortlinks-menu-trigger');
            await testRedirect(expectedSlug, menuButton, projectsStatusEl);
          }
        } : null
      ], {
        label: 'More',
        ariaLabel: `${project.label || project.id || 'Project'} actions`
      }) : null;
      if (projectMenu) actions.appendChild(projectMenu);

      head.appendChild(titleWrap);
      head.appendChild(actions);
      card.appendChild(head);

      const linksWrap = document.createElement('div');
      linksWrap.className = 'shortlinks-item-links';

      const shortRow = document.createElement('div');
      shortRow.className = 'shortlinks-link-row';
      const shortLabel = document.createElement('span');
      shortLabel.className = 'shortlinks-link-label';
      shortLabel.textContent = 'Short';
      const shortAnchor = document.createElement('a');
      shortAnchor.className = 'shortlinks-link-value';
      shortAnchor.href = shortUrl;
      shortAnchor.target = '_blank';
      shortAnchor.rel = 'noopener noreferrer';
      shortAnchor.textContent = shortUrl;
      shortRow.appendChild(shortLabel);
      shortRow.appendChild(shortAnchor);

      const destRow = document.createElement('div');
      destRow.className = 'shortlinks-link-row';
      const destLabel = document.createElement('span');
      destLabel.className = 'shortlinks-link-label';
      destLabel.textContent = 'To';
      const destAnchor = document.createElement('a');
      destAnchor.className = 'shortlinks-link-value';
      destAnchor.href = destinationUrl;
      destAnchor.target = '_blank';
      destAnchor.rel = 'noopener noreferrer';
      destAnchor.textContent = destinationUrl;
      destRow.appendChild(destLabel);
      destRow.appendChild(destAnchor);

      linksWrap.appendChild(shortRow);
      linksWrap.appendChild(destRow);

      card.appendChild(linksWrap);
      projectsListEl.appendChild(card);
    });

    const shortcutConfig = getProjectShortcutConfig();
    const bits = [`${total} project${total === 1 ? '' : 's'}`, `${shortcutConfig.label} set`];
    if (!canCompare) {
      bits.push(getProjectSyncPendingCopy().meta);
    } else {
      if (missing) bits.push(`${missing} missing`);
      if (mismatched) bits.push(`${mismatched} mismatch${mismatched === 1 ? '' : 'es'}`);
    }
    projectHealth = {
      total,
      missing: canCompare ? missing : 0,
      mismatched: canCompare ? mismatched : 0,
      checked: canCompare
    };
    setProjectsMeta(bits.join(' • '));
    setProjectsBusy(ensuringProjectLinks);
    renderDashboardSummary();
  }

  async function refreshProjectsSection({ ensureMissing } = {}){
    if (!projectsListEl) return;
    setStatus(projectsStatusEl, '');
    await loadDestinationsManifest();
    rebuildProjectCatalog();
    renderProjectLinks();
    if (ensureMissing && canCompareProjectLinks()) {
      void ensureProjectLinks({ silent: true });
    }
  }

  async function ensureProjectLinks(options = {}){
    if (!projectsListEl) return;
    if (ensuringProjectLinks) return;
    const silent = options && options.silent === true;
    const only = options && Array.isArray(options.only) ? options.only : null;
    const includeMismatched = options && options.includeMismatched === true;

    if (!requireToken(projectsStatusEl)) return;
    if (!canCompareProjectLinks()) {
      setStatus(projectsStatusEl, 'Load redirects before syncing project links.', 'warning');
      return;
    }
    ensuringProjectLinks = true;
    setProjectsBusy(true);

    try {
      if (!destinationsManifest) await loadDestinationsManifest();
      if (!Array.isArray(projectCatalog) || projectCatalog.length === 0) rebuildProjectCatalog();

      const targets = only && only.length ? only : projectCatalog.slice();
      if (!targets.length) {
        if (!silent) setStatus(projectsStatusEl, 'No portfolio projects found.', 'warning');
        return;
      }

      const linkMap = new Map();
      allLinks.forEach(link => {
        const slug = normalizeSlugKey(link && link.slug);
        if (!slug) return;
        linkMap.set(slug, link);
      });

      const missing = targets.filter(project => {
        const slug = normalizeSlugKey(project.slug);
        return slug && !linkMap.has(slug);
      });
      const mismatched = includeMismatched
        ? targets.filter((project) => {
          const slug = normalizeSlugKey(project.slug);
          if (!slug) return false;
          const existing = linkMap.get(slug);
          if (!existing || typeof existing.destination !== 'string') return false;
          const expectedDestination = normalizeDestinationForCompare(project.destination);
          const currentDestination = normalizeDestinationForCompare(existing.destination);
          return expectedDestination && currentDestination !== expectedDestination;
        })
        : [];

      if (!missing.length && !mismatched.length) {
        if (!silent) setStatus(projectsStatusEl, 'All selected project links are already in sync.', 'success');
        return;
      }

      if (!silent) {
        const totalCreates = missing.length;
        const totalFixes = mismatched.length;
        const bits = [];
        if (totalCreates) bits.push(`${totalCreates} missing`);
        if (totalFixes) bits.push(`${totalFixes} mismatched`);
        setStatus(projectsStatusEl, `Syncing project links (${bits.join(', ')})…`);
      }

      let createdCount = 0;
      let fixedCount = 0;
      const errors = [];

      for (const project of missing) {
        const slug = normalizeSlugInput(project.slug);
        const destination = normalizeDestinationForSave(project.destination);
        if (!slug || !destination) continue;
        try {
          const data = await api('/api/short-links', {
            method: 'POST',
            body: JSON.stringify({ slug, destination, permanent: true, expiresAt: 0 })
          });
          if (data && data.link) {
            upsertLinkInMemory(data.link);
            createdCount += 1;
          }
        } catch (err) {
          errors.push(`${slug}: ${err.message}`);
        }
      }

      for (const project of mismatched) {
        const slug = normalizeSlugInput(project.slug);
        const destination = normalizeDestinationForSave(project.destination);
        if (!slug || !destination) continue;
        try {
          const data = await api('/api/short-links', {
            method: 'POST',
            body: JSON.stringify({ slug, destination, permanent: true, expiresAt: 0 })
          });
          if (data && data.link) {
            upsertLinkInMemory(data.link);
            fixedCount += 1;
          }
        } catch (err) {
          errors.push(`${slug}: ${err.message}`);
        }
      }

      if (createdCount || fixedCount) {
        applyFilterAndRender();
        renderProjectLinks();
        markSessionDirty();
      }

      if (!silent) {
        const totalCreates = missing.length;
        const totalFixes = mismatched.length;
        const expectedTotal = totalCreates + totalFixes;
        const appliedTotal = createdCount + fixedCount;
        const detail = [];
        if (totalCreates) detail.push(`${createdCount}/${totalCreates} created`);
        if (totalFixes) detail.push(`${fixedCount}/${totalFixes} fixed`);
        const msg = appliedTotal === expectedTotal
          ? `Project links synced (${detail.join(', ')}).`
          : `Project links synced (${detail.join(', ')}). Updated ${appliedTotal} of ${expectedTotal}.`;
        setStatus(projectsStatusEl, errors.length ? `${msg} ${errors[0]}` : msg, errors.length ? 'warning' : 'success');
      }
    } finally {
      ensuringProjectLinks = false;
      setProjectsBusy(false);
    }
  }

  function renderDestinations(){
    if (!destinationResults) return;
    destinationResults.replaceChildren();

    const pages = getFilteredDestinations();
    const query = getDestinationQuery();
    const scope = destinationAudienceSelect.value;
    const edition = scope === 'inherit' ? templateEdition.value : scope;
    if (!pages.length) {
      const empty = document.createElement('p');
      empty.className = 'shortlinks-picker-empty';
      empty.textContent = editionCatalog?.unavailableEditions?.includes(edition)
        ? 'The ' + EDITIONS[edition] + ' page list is unavailable. Reopen the picker to retry.'
        : query ? `No matches for "${query}".` : 'No pages in this edition.';
      destinationResults.appendChild(empty);
      return;
    }

    const grouped = new Map();
    pages.forEach(item => {
      const group = item.group || 'Pages';
      if (!grouped.has(group)) grouped.set(group, []);
      grouped.get(group).push(item);
    });

    grouped.forEach((items, group) => {

      const section = document.createElement('section');
      section.className = 'shortlinks-picker-group';

      const title = document.createElement('h4');
      title.className = 'shortlinks-picker-group-title';
      title.textContent = group;
      section.appendChild(title);

      const list = document.createElement('div');
      list.className = 'shortlinks-picker-group-list';

      items.forEach(item => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'shortlinks-picker-item';
        const displayPath = item.path;

        const label = document.createElement('span');
        label.className = 'shortlinks-picker-item-label';
        label.textContent = item.label || item.path;

        const pathCode = document.createElement('code');
        pathCode.className = 'shortlinks-picker-item-path';
        pathCode.textContent = displayPath;

        button.appendChild(label);
        button.appendChild(pathCode);

        button.addEventListener('click', () => {
          const row = pickerRow;
          const current = row ? row.managedTarget : editorTarget;
          const target = current?.id === item.id ? { ...current, edition: scope } : { id: item.id, edition: scope };
          const absolute = targetUrl(target, edition);
          if (row) {
            row.managedTarget = target;
            row.querySelector('[data-set-row-field="destination"]').value = absolute;
            const label = row.querySelector('[data-set-row-field="label"]');
            if (!label.value.trim()) label.value = item.label;
            markTemplateChanged();
            refreshRowTarget(row);
          } else {
            editorTarget = target;
            destinationInput.value = absolute;
            setStatus(editorStatusEl, 'Selected ' + EDITIONS[edition] + ' · ' + item.label, 'success');
            markSessionDirty();
          }
          closeDestinationPicker();
        });

        list.appendChild(button);
      });

      section.appendChild(list);
      destinationResults.appendChild(section);
    });
  }

  async function openDestinationPicker(row = null){
    if (!destinationModal || destinationModal.classList.contains('active')) return;
    if (!requireToken(row ? setEditorStatusEl : editorStatusEl)) return;
    const epoch = workspaceEpoch;
    pickerRow = row;
    destinationModalPrevFocus = document.activeElement;
    pickerPlaceholder = document.createComment('destination-picker');
    destinationModal.before(pickerPlaceholder);
    document.body.appendChild(destinationModal);
    destinationModal.classList.add('active');
    destinationModal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');
    const scope = row ? row.managedTarget?.edition || 'inherit' : editorTarget?.edition || editionFromUrl(destinationInput.value);
    destinationAudienceSelect.replaceChildren();
    if (row) destinationAudienceSelect.add(new Option('Resume edition (' + EDITIONS[templateEdition.value] + ')', 'inherit'));
    Object.entries(EDITIONS).forEach(([key, name]) => destinationAudienceSelect.add(new Option(name, key)));
    destinationAudienceSelect.value = scope;
    destinationResults.textContent = 'Loading pages…';
    destinationModalClose.focus({ preventScroll: true });
    destinationAudienceSelect.disabled = true;
    destinationSearch.disabled = true;
    try {
      await loadEditionCatalog(true);
      if (epoch === workspaceEpoch && destinationModal.classList.contains('active')) {
        destinationAudienceSelect.disabled = false;
        destinationSearch.disabled = false;
        renderDestinations();
        destinationAudienceSelect.focus({ preventScroll: true });
      }
    } catch (error) {
      if (epoch === workspaceEpoch && destinationModal.classList.contains('active')) destinationResults.textContent = error.message || 'Could not load pages.';
    }
  }

  function closeClicksModal(){
    clickHistoryRequestId += 1;
    if (!clicksModal) return;
    clicksModal.classList.remove('active');
    clicksModal.setAttribute('aria-hidden', 'true');
    syncModalOpenState();
    if (clicksSlugEl) clicksSlugEl.textContent = '';
    if (clicksListEl) clicksListEl.replaceChildren();
    if (clicksMetaEl) clicksMetaEl.textContent = '';
    setStatus(clicksStatusEl, '');
    activeClicksSlug = '';
    if (clicksModalPrevFocus && document.contains(clicksModalPrevFocus)) {
      clicksModalPrevFocus.focus();
    }
    clicksModalPrevFocus = null;
  }

  function closeTemporaryModal(){
    if (!temporaryModal) return;
    temporaryModal.classList.remove('active');
    temporaryModal.setAttribute('aria-hidden', 'true');
    syncModalOpenState();
    pendingTemporaryPayload = null;
    setStatus(temporaryStatusEl, '');
    if (temporaryModalPrevFocus && document.contains(temporaryModalPrevFocus)) {
      temporaryModalPrevFocus.focus();
    }
    temporaryModalPrevFocus = null;
  }

  function openTemporaryModal(payload){
    if (!temporaryModal) return;
    pendingTemporaryPayload = payload || null;
    temporaryModalPrevFocus = document.activeElement;
    temporaryModal.classList.add('active');
    temporaryModal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');
    setStatus(temporaryStatusEl, '');
    if (temporaryValueInput) {
      temporaryValueInput.focus({ preventScroll: true });
      try { temporaryValueInput.select(); } catch {}
    }
  }

  function formatTimestamp(value){
    const raw = typeof value === 'string' ? value : '';
    if (!raw) return '';
    const dt = new Date(raw);
    if (!Number.isFinite(dt.getTime())) return raw;
    return dt.toLocaleString(undefined, {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit'
    });
  }

  function getClickString(item, field){
    return item && typeof item[field] === 'string' ? item[field].trim() : '';
  }

  function formatClickLocation(item){
    return ['city', 'region', 'country']
      .map((field) => getClickString(item, field))
      .filter(Boolean)
      .join(', ');
  }

  function formatClickCoordinates(item){
    const latitude = getClickString(item, 'latitude');
    const longitude = getClickString(item, 'longitude');
    return latitude && longitude ? `${latitude}, ${longitude}` : '';
  }

  function summarizeUserAgent(userAgent){
    const raw = String(userAgent || '');
    if (!raw) return { browser: '', os: '' };

    let browser = '';
    if (/Edg\//.test(raw)) browser = 'Microsoft Edge';
    else if (/Chrome\//.test(raw) && !/Chromium\//.test(raw)) browser = 'Chrome';
    else if (/Firefox\//.test(raw)) browser = 'Firefox';
    else if (/Safari\//.test(raw) && /Version\//.test(raw)) browser = 'Safari';
    else if (/Chromium\//.test(raw)) browser = 'Chromium';

    let os = '';
    if (/Windows NT/.test(raw)) os = 'Windows';
    else if (/Android/.test(raw)) os = 'Android';
    else if (/(iPhone|iPad|iPod)/.test(raw)) os = 'iOS';
    else if (/Mac OS X/.test(raw)) os = 'macOS';
    else if (/Linux/.test(raw)) os = 'Linux';

    return { browser, os };
  }

  function renderClickHistory(history){
    if (!clicksListEl) return;
    clicksListEl.replaceChildren();
    const normalized = normalizeClickHistoryPayload(history);
    const items = normalized.events;
    const historicalClicks = normalized.summary.historicalClicks;

    if (normalized.summary.baselineAvailable && historicalClicks !== null && historicalClicks > 0) {
      const baselineCard = document.createElement('article');
      baselineCard.className = 'shortlinks-click';
      const top = document.createElement('div');
      top.className = 'shortlinks-click-top';
      const title = document.createElement('strong');
      title.className = 'shortlinks-click-when';
      title.textContent = 'Historical baseline';
      const pills = document.createElement('div');
      pills.className = 'shortlinks-click-pills';
      const countPill = document.createElement('span');
      countPill.className = 'tool-pill shortlinks-click-pill-muted';
      countPill.textContent = `${formatCount(historicalClicks)} click${historicalClicks === 1 ? '' : 's'}`;
      pills.appendChild(countPill);
      top.appendChild(title);
      top.appendChild(pills);
      const explanation = document.createElement('p');
      explanation.className = 'shortlinks-clicks-meta';
      explanation.textContent = 'This is an aggregate carried forward from before detailed per-visit logging. It is not an individual visit.';
      baselineCard.appendChild(top);
      baselineCard.appendChild(explanation);
      clicksListEl.appendChild(baselineCard);
    }

    if (items.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'shortlinks-clicks-empty';
      empty.textContent = normalized.summary.baselineAvailable
        ? 'No detailed click events have been recorded since the historical baseline was reconciled.'
        : 'No detailed click events found. Detailed history begins when event logging is enabled.';
      clicksListEl.appendChild(empty);
      return;
    }

    items.forEach(item => {
      const card = document.createElement('article');
      card.className = 'shortlinks-click';

      const top = document.createElement('div');
      top.className = 'shortlinks-click-top';

      const when = document.createElement('time');
      const clickedAt = typeof item.clickedAt === 'string' ? item.clickedAt : '';
      when.className = 'shortlinks-click-when';
      if (clickedAt) when.dateTime = clickedAt;
      when.textContent = formatTimestamp(clickedAt) || clickedAt || 'Unknown time';

      const pills = document.createElement('div');
      pills.className = 'shortlinks-click-pills';

      const statusCode = Number.isFinite(Number(item.statusCode)) ? Number(item.statusCode) : 0;
      if (statusCode) {
        const statusPill = document.createElement('span');
        statusPill.className = 'tool-pill';
        statusPill.textContent = String(statusCode);
        pills.appendChild(statusPill);
      }

      const host = getClickString(item, 'host');
      if (host) {
        const hostPill = document.createElement('span');
        hostPill.className = 'tool-pill shortlinks-click-pill-muted';
        hostPill.textContent = host;
        pills.appendChild(hostPill);
      }

      const location = formatClickLocation(item);
      if (location) {
        const geoPill = document.createElement('span');
        geoPill.className = 'tool-pill shortlinks-click-pill-muted';
        geoPill.textContent = location;
        pills.appendChild(geoPill);
      }

      top.appendChild(when);
      top.appendChild(pills);

      const rows = document.createElement('div');
      rows.className = 'shortlinks-click-rows';

      function addRow(label, value, url){
        if (!value) return;
        const row = document.createElement('div');
        row.className = 'shortlinks-click-row';

        const labelEl = document.createElement('span');
        labelEl.className = 'shortlinks-click-label';
        labelEl.textContent = label;

        let valueEl;
        if (url) {
          const anchor = document.createElement('a');
          anchor.className = 'shortlinks-click-value';
          anchor.href = url;
          anchor.target = '_blank';
          anchor.rel = 'noopener noreferrer';
          anchor.textContent = value;
          valueEl = anchor;
        } else {
          const text = document.createElement('span');
          text.className = 'shortlinks-click-value';
          text.textContent = value;
          valueEl = text;
        }

        row.appendChild(labelEl);
        row.appendChild(valueEl);
        rows.appendChild(row);
      }

      const destination = getClickString(item, 'destination');
      const referer = getClickString(item, 'referer');
      const refererHost = getClickString(item, 'refererHost');
      const userAgent = getClickString(item, 'userAgent');
      const userAgentSummary = summarizeUserAgent(userAgent);
      const requestPath = getClickString(item, 'path');
      const timezone = getClickString(item, 'timezone');
      const coordinates = formatClickCoordinates(item);
      const clickId = getClickString(item, 'clickId');

      addRow('Click ID', clickId);
      addRow('Short host', host);
      addRow('Path', requestPath);
      addRow('Redirect', statusCode ? `${statusCode}` : '');
      addRow('To', destination, destination);
      addRow('Referrer host', refererHost);
      addRow('From', referer, referer);
      addRow('Location', location);
      addRow('Timezone', timezone);
      addRow('Coordinates', coordinates);
      addRow('Browser', userAgentSummary.browser);
      addRow('OS', userAgentSummary.os);
      addRow('User agent', userAgent);

      card.appendChild(top);
      card.appendChild(rows);

      clicksListEl.appendChild(card);
    });
  }

  async function refreshClickHistory(slug){
    if (!slug) return;
    if (!clicksModal) return;
    const requestId = ++clickHistoryRequestId;
    const epoch = workspaceEpoch;
    setStatus(clicksStatusEl, 'Loading click history…');
    if (clicksMetaEl) clicksMetaEl.textContent = '';

    try {
      const data = await api(`/api/short-links/clicks/${encodeURIComponent(slug)}?limit=${CLICK_HISTORY_LIMIT}`, { method: 'GET' });
      if (epoch !== workspaceEpoch || requestId !== clickHistoryRequestId || activeClicksSlug !== slug) return;
      const history = normalizeClickHistoryPayload(data);
      const events = history.events;
      renderClickHistory(history);
      const bits = [];
      const recordedTotal = history.summary.recordedEventCount;
      const countLabel = events.length === 1 ? 'detailed event' : 'detailed events';
      bits.push(`Showing ${formatCount(events.length)} ${countLabel}${recordedTotal !== null && recordedTotal > events.length ? ` of ${formatCount(recordedTotal)}` : ''}.`);
      const baselineCopy = getHistoricalBaselineCopy(history);
      if (baselineCopy) bits.push(baselineCopy);
      if (history.summary.aggregateClicks !== null) {
        bits.push(`${formatCount(history.summary.aggregateClicks)} all-time aggregate click${history.summary.aggregateClicks === 1 ? '' : 's'}.`);
      }
      bits.push(
        clickRetentionDurable
          ? 'Detailed click events are retained indefinitely; automatic expiration is disabled.'
          : 'Retention target: indefinite. System health will warn until automatic expiration is disabled.'
      );
      if (clicksMetaEl) clicksMetaEl.textContent = bits.join(' ');
      if (events.length) {
        setStatus(clicksStatusEl, '');
      } else {
        setStatus(
          clicksStatusEl,
          baselineCopy ? 'Historical total preserved; no detailed events yet.' : 'No detailed events yet.',
          'success'
        );
      }
    } catch (err) {
      if (epoch !== workspaceEpoch || requestId !== clickHistoryRequestId || activeClicksSlug !== slug) return;
      if (clicksListEl) clicksListEl.replaceChildren();
      setStatus(clicksStatusEl, err.message, 'error');
    }
  }

  async function openClicksModal(slug){
    if (!clicksModal) return;
    const cleanSlug = normalizeSlugInput(slug);
    if (!cleanSlug) return;
    clicksModalPrevFocus = document.activeElement;
    activeClicksSlug = cleanSlug;
    if (clicksSlugEl) clicksSlugEl.textContent = buildPublicPath(cleanSlug) || cleanSlug;

    clicksModal.classList.add('active');
    clicksModal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');

    await refreshClickHistory(cleanSlug);
  }

  function makeIcon(name){
    const paths = {
      copy: [
        '<rect x="9" y="9" width="10" height="10" rx="2"></rect>',
        '<path d="M5 15V5a2 2 0 0 1 2-2h10"></path>'
      ],
      test: [
        '<path d="M4 12h4l2-6 4 12 2-6h4"></path>'
      ],
      open: [
        '<path d="M14 3h7v7"></path>',
        '<path d="M10 14 21 3"></path>',
        '<path d="M21 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5"></path>'
      ]
    };
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    svg.innerHTML = (paths[name] || paths.open).join('');
    return svg;
  }

  function makeIconButton({ icon, label, href, onClick }){
    const control = href ? document.createElement('a') : document.createElement('button');
    control.className = 'shortlinks-icon-button';
    control.setAttribute('aria-label', label);
    control.title = label;
    if (href) {
      control.href = href;
      control.target = '_blank';
      control.rel = 'noopener noreferrer';
    } else {
      control.type = 'button';
      if (typeof onClick === 'function') control.addEventListener('click', onClick);
    }
    control.appendChild(makeIcon(icon));
    const text = document.createElement('span');
    text.className = 'visually-hidden';
    text.textContent = label;
    control.appendChild(text);
    return control;
  }

  function flashButtonText(button, text){
    if (!button) return;
    if (button.classList && (button.classList.contains('shortlinks-icon-button') || button.querySelector('svg'))) {
      const originalLabel = button.getAttribute('aria-label') || '';
      const originalTitle = button.title || '';
      button.setAttribute('aria-label', text);
      button.title = text;
      button.classList.add('is-flashing');
      window.setTimeout(() => {
        button.setAttribute('aria-label', originalLabel);
        button.title = originalTitle;
        button.classList.remove('is-flashing');
      }, 1200);
      return;
    }
    const original = button.textContent;
    button.textContent = text;
    window.setTimeout(() => {
      if (button.textContent === text) button.textContent = original;
    }, 1200);
  }

  function renderTestResult(statusEl, detail, tone, openTarget){
    if (!statusEl) return;
    statusEl.replaceChildren();
    if (tone) statusEl.dataset.tone = tone;
    else delete statusEl.dataset.tone;

    const wrap = document.createElement('div');
    wrap.className = 'shortlinks-test-result';
    const copy = document.createElement('span');
    copy.className = 'shortlinks-test-result-copy';
    copy.textContent = detail;
    wrap.appendChild(copy);

    if (openTarget) {
      const open = document.createElement('a');
      open.className = 'btn-secondary shortlinks-test-open';
      open.href = openTarget;
      open.target = '_blank';
      open.rel = 'noopener noreferrer';
      open.textContent = 'Open destination';
      wrap.appendChild(open);
    }

    statusEl.appendChild(wrap);
  }

  function recordLinkHealthFromResult(slug, data, elapsedMs){
    const key = normalizeSlugInput(slug);
    if (!key) return null;
    const redirect = data && typeof data.redirect === 'object' ? data.redirect : null;
    const redirectStatus = redirect && Number.isFinite(Number(redirect.statusCode)) ? Number(redirect.statusCode) : 0;
    const redirectDestination = redirect && typeof redirect.destination === 'string' ? redirect.destination : '';
    const redirectOk = !!redirectDestination || (redirectStatus >= 300 && redirectStatus < 400);
    const check = data && typeof data.check === 'object' ? data.check : null;
    const checkStatus = check && Number.isFinite(Number(check.status)) ? Number(check.status) : 0;
    const checkMethod = check && typeof check.method === 'string' ? check.method : '';
    const checkMs = check && Number.isFinite(Number(check.ms)) ? Number(check.ms) : 0;
    const checkUrl = check && typeof check.url === 'string' ? check.url : '';
    const checkError = check && typeof check.error === 'string' ? check.error : '';
    const tone = check && check.ok === false
      ? (redirectOk ? 'warning' : (checkStatus ? 'warning' : 'error'))
      : 'success';
    const warningNote = checkError || (checkStatus ? `Destination probe returned ${checkStatus}` : 'Destination probe was unreachable');
    const record = {
      key: tone === 'success' ? 'healthy' : (tone === 'error' ? 'broken' : 'warning'),
      label: tone === 'success' ? 'Healthy' : (tone === 'error' ? 'Broken' : (redirectOk ? 'Redirect OK' : 'Destination warning')),
      tone,
      note: tone === 'success'
        ? `${checkMethod || 'Check'} ${checkStatus || 200} in ${checkMs || elapsedMs}ms`
        : warningNote,
      status: checkStatus,
      method: checkMethod,
      finalUrl: checkUrl,
      checkedAt: new Date().toISOString()
    };
    linkHealth.set(key, record);
    return record;
  }

  function recordLinkHealthError(slug, err){
    const key = normalizeSlugInput(slug);
    if (!key) return null;
    const record = {
      key: 'broken',
      label: 'Broken',
      tone: 'error',
      note: err && err.message ? err.message : 'Redirect test failed',
      checkedAt: new Date().toISOString()
    };
    linkHealth.set(key, record);
    return record;
  }

  async function testRedirect(slug, button, statusTarget){
    const clean = normalizeSlugInput(slug);
    if (!clean) return;

    const label = buildPublicPath(clean) || clean;
    const statusEl = statusTarget || listStatusEl;
    const start = Date.now();

    const flashText = (text) => {
      if (!button) return;
      flashButtonText(button, text);
    };

    if (button) {
      button.disabled = true;
      if (button.classList && button.classList.contains('shortlinks-icon-button')) {
        button.classList.add('is-flashing');
      } else {
        button.dataset.originalText = button.textContent || '';
        button.textContent = 'Testing...';
      }
    }
    setStatus(statusEl, `Testing ${label}…`);

    try {
      const data = await api(`/api/short-links/test/${encodeURIComponent(clean)}`, { method: 'GET' });
      const ms = Date.now() - start;
      recordLinkHealthFromResult(clean, data, ms);

      const redirect = data && typeof data.redirect === 'object' ? data.redirect : null;
      const destination = redirect && typeof redirect.destination === 'string' ? redirect.destination : '';
      const code = redirect && Number.isFinite(Number(redirect.statusCode)) ? Number(redirect.statusCode) : 0;

      const check = data && typeof data.check === 'object' ? data.check : null;
      const checkOk = check && check.ok === true;
      const checkStatus = check && Number.isFinite(Number(check.status)) ? Number(check.status) : 0;
      const checkMethod = check && typeof check.method === 'string' ? check.method : '';
      const checkMs = check && Number.isFinite(Number(check.ms)) ? Number(check.ms) : 0;
      const checkUrl = check && typeof check.url === 'string' ? check.url : '';
      const checkError = check && typeof check.error === 'string' ? check.error : '';

      const displayDest = destination.length > 200 ? `${destination.slice(0, 197)}…` : destination;
      const redirectLine = code && destination ? `${code} → ${displayDest}` : (destination || 'Redirect configured');
      let detail = `Redirect OK: ${redirectLine} (${ms}ms)`;

      if (checkMethod) {
        if (checkOk) {
          const finalLabel = checkUrl ? (checkUrl.length > 200 ? `${checkUrl.slice(0, 197)}…` : checkUrl) : '';
          const finalBit = finalLabel ? ` → ${finalLabel}` : '';
          detail += ` • Destination ${checkMethod} ${checkStatus}${finalBit} (${checkMs || ms}ms)`;
        } else {
          const errorLabel = checkError || (checkStatus ? `Status ${checkStatus}` : 'Unreachable');
          detail += ` • Destination probe warning (${errorLabel})`;
        }
      }

      const tone = check && check.ok === false ? 'warning' : 'success';
      const openTarget = checkUrl || destination;
      renderTestResult(statusEl, detail, tone, openTarget);
      applyFilterAndRender();
      flashText(check && check.ok === false ? 'Warn' : 'OK');
    } catch (err) {
      recordLinkHealthError(clean, err);
      applyFilterAndRender();
      setStatus(statusEl, err && err.message ? err.message : 'Test failed.', 'error');
      flashText('Failed');
    } finally {
      if (button) {
        button.disabled = false;
        if (button.classList && button.classList.contains('shortlinks-icon-button')) {
          button.classList.remove('is-flashing');
        } else if (button.textContent === 'Testing...' && button.dataset.originalText) {
          button.textContent = button.dataset.originalText;
          delete button.dataset.originalText;
        }
      }
    }
  }

  async function testSelectedLinks(){
    const links = getSelectedLinks();
    if (!links.length) {
      setStatus(listStatusEl, 'Select at least one visible link to test.', 'warning');
      return;
    }
    const total = links.length;
    let healthy = 0;
    let warnings = 0;
    let skipped = 0;
    setStatus(listStatusEl, `Testing ${total} selected link${total === 1 ? '' : 's'}...`);
    for (let index = 0; index < links.length; index += 1) {
      const link = links[index];
      const slug = normalizeSlugInput(link && link.slug);
      if (!slug) continue;
      if (link.disabled || isLinkExpired(link)) {
        skipped += 1;
        continue;
      }
      try {
        const started = Date.now();
        const data = await api(`/api/short-links/test/${encodeURIComponent(slug)}`, { method: 'GET' });
        const record = recordLinkHealthFromResult(slug, data, Date.now() - started);
        if (record && record.tone === 'success') healthy += 1;
        else warnings += 1;
      } catch (err) {
        recordLinkHealthError(slug, err);
        warnings += 1;
      }
      setStatus(listStatusEl, `Tested ${index + 1}/${total} selected link${total === 1 ? '' : 's'}...`);
    }
    applyFilterAndRender();
    const skippedBit = skipped ? `, ${skipped} skipped` : '';
    setStatus(
      listStatusEl,
      warnings
        ? `Tested ${total} link${total === 1 ? '' : 's'}: ${healthy} healthy, ${warnings} warning${warnings === 1 ? '' : 's'}${skippedBit}.`
        : `Tested ${total} link${total === 1 ? '' : 's'}: ${healthy} healthy${skippedBit}.`,
      warnings ? 'warning' : 'success'
    );
  }

  function exportCurrentView(){
    const links = getFilteredLinks();
    if (!links.length) {
      setStatus(listStatusEl, 'Nothing in the current view to export.', 'warning');
      return;
    }
    exportRedirectsOnly(links);
  }

  async function api(path, options = {}){
    if (window.ShortLinksClient) {
      const epoch = workspaceEpoch;
      const data = await window.ShortLinksClient.request(path, options);
      if (epoch !== workspaceEpoch) throw new Error('Workspace access changed. Please try again.');
      return data;
    }
    const token = getSavedToken();
    const headers = Object.assign({}, options.headers || {});
    if (token) headers.Authorization = `Bearer ${token}`;

    const hasBody = typeof options.body !== 'undefined';
    if (hasBody && !headers['Content-Type']) headers['Content-Type'] = 'application/json';

    const resp = await fetch(path, Object.assign({}, options, { headers }));
    const isJson = (resp.headers.get('content-type') || '').includes('application/json');
    const data = isJson ? await resp.json().catch(() => null) : null;
    if (!resp.ok || !data || data.ok !== true) {
      const errMsg = (data && data.error) ? data.error : `Request failed (${resp.status})`;
      const err = new Error(errMsg);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  async function apiInspect(path){
    if (window.ShortLinksClient) {
      try { return { status: 200, data: await window.ShortLinksClient.request(path) }; }
      catch (error) { return { status: error.status || 502, data: error.data || { ok: false, error: error.message } }; }
    }
    const token = getSavedToken();
    const headers = {};
    if (token) headers.Authorization = `Bearer ${token}`;

    const resp = await fetch(path, { method: 'GET', headers });
    const isJson = (resp.headers.get('content-type') || '').includes('application/json');
    const data = isJson ? await resp.json().catch(() => null) : null;
    return { status: resp.status, data };
  }

  function formatHealthPayload(payload){
    if (!payload || typeof payload !== 'object') return '';
    const debugBits = [];
    const aws = payload.aws || {};
    if (aws.credentialSource === 'oidc') debugBits.push('Auth: Vercel OIDC.');
    else if (aws.accessKeyIdSource) debugBits.push(`Creds: ${aws.accessKeyIdSource}.`);
    if (aws.sessionTokenConfigured) {
      debugBits.push(`Session token: ${aws.sessionTokenUsed ? 'used' : 'ignored'}.`);
    }
    const debug = debugBits.length ? ` ${debugBits.join(' ')}` : '';

	    if (payload.ok === true) {
	      const keyId = payload.aws && payload.aws.accessKeyId ? payload.aws.accessKeyId : '';
	      const table = payload.table && payload.table.name ? payload.table.name : '';
	      const region = payload.aws && payload.aws.region ? payload.aws.region : '';
	      const status = payload.table && payload.table.status ? payload.table.status : '';
	      const billing = payload.table && payload.table.billingMode ? payload.table.billingMode : '';
	      const clicks = payload.clicks || {};
	      const bits = [
	        `Backend OK${table ? `: ${table}` : ''}${status ? ` (${status})` : ''}.`,
	        region ? `Region: ${region}.` : '',
	        billing ? `Billing: ${billing}.` : '',
	        keyId ? `Access key: ${keyId}.` : ''
	      ].filter(Boolean);
	      if (clicks && clicks.configured) {
	        const clicksName = clicks.table && clicks.table.name ? clicks.table.name : '';
	        const clicksStatus = clicks.table && clicks.table.status ? clicks.table.status : '';
	        bits.push(`Click log${clicksName ? `: ${clicksName}` : ''}${clicksStatus ? ` (${clicksStatus})` : ''}.`);
	        const retention = clicks.retention && typeof clicks.retention === 'object' ? clicks.retention : null;
	        if (retention) {
	          const ttlStatus = String(retention.ttlStatus || '').trim();
	          const ttlAttribute = String(retention.configuredAttribute || retention.ttlAttribute || '').trim();
	          if (retention.durable === true && retention.mode === 'indefinite') {
	            bits.push('Click retention: indefinite (automatic expiration disabled).');
	          } else if (retention.ttlEnabled) {
	            bits.push(`Click retention degraded: TTL is ${ttlStatus || 'enabled'}${ttlAttribute ? ` on ${ttlAttribute}` : ''}, so detailed events can still expire.`);
	          } else {
	            bits.push(`Click retention target: indefinite; durability is not verified${ttlStatus ? ` (TTL ${ttlStatus})` : ''}.`);
	          }
	        }
	        if (clicks.error && (clicks.error.name || clicks.error.message)) {
	          const errName = clicks.error.name ? String(clicks.error.name) : '';
	          const errMsg = clicks.error.message ? String(clicks.error.message) : '';
	          const compact = [errName, errMsg].filter(Boolean).join(': ');
	          const clipped = compact.length > 140 ? `${compact.slice(0, 137)}…` : compact;
	          if (clipped) bits.push(`Click log error: ${clipped}.`);
	        }
	        if (clicks.ttlError && (clicks.ttlError.name || clicks.ttlError.message)) {
	          const errName = clicks.ttlError.name ? String(clicks.ttlError.name) : '';
	          const errMsg = clicks.ttlError.message ? String(clicks.ttlError.message) : '';
	          const compact = [errName, errMsg].filter(Boolean).join(': ');
	          const clipped = compact.length > 140 ? `${compact.slice(0, 137)}…` : compact;
	          if (clipped) bits.push(`TTL status error: ${clipped}.`);
	        }
	      } else {
	        bits.push('Click log: not configured.');
	      }
	      return bits.join(' ') + debug;
	    }

    const details = payload.details || {};
    const name = details.name ? String(details.name) : '';
    const message = details.message ? String(details.message) : '';
    const base = payload.error ? String(payload.error) : 'Backend check failed';
    const extra = [name, message].filter(Boolean).join(': ');
    return (extra ? `${base} (${extra})` : base) + debug;
  }

  function isHealthPayloadDegraded(payload){
    if (!payload || typeof payload !== 'object') return true;
    if (payload.degraded === true) return true;
    const clicks = payload.clicks && typeof payload.clicks === 'object' ? payload.clicks : null;
    if (!clicks || !clicks.configured || clicks.ok === false || clicks.degraded === true) return true;
    if (clicks.error || clicks.ttlError) return true;
    const retention = clicks.retention && typeof clicks.retention === 'object' ? clicks.retention : null;
    return !retention || retention.mode !== 'indefinite' || retention.durable !== true || retention.ttlEnabled === true;
  }

  function healthHints(payload){
    if (!payload || typeof payload !== 'object') return '';
    const details = payload.details || {};
    const message = details.message ? String(details.message) : '';
    const name = details.name ? String(details.name) : '';

    if (payload.aws && payload.aws.secretTrimmed) {
      return 'Your AWS secret appears to have leading/trailing whitespace. Re-save it in Vercel (or redeploy after trimming).';
    }
    if (payload.aws && payload.aws.sessionTokenIgnored) {
      return 'AWS_SESSION_TOKEN is set, but your access key looks like a long-term key (AKIA). Remove AWS_SESSION_TOKEN in Vercel, or set SHORTLINKS_AWS_ACCESS_KEY_ID/SHORTLINKS_AWS_SECRET_ACCESS_KEY (preferred) and leave the session token unset.';
    }
    if (name === 'UnrecognizedClientException' || /security token.*invalid/i.test(message)) {
      return 'AWS rejected the key pair. Re-copy the access key + secret from the same CSV row (no quotes/whitespace) and redeploy. If you have duplicate AWS_* vars in Vercel, set SHORTLINKS_AWS_ACCESS_KEY_ID/SHORTLINKS_AWS_SECRET_ACCESS_KEY instead.';
    }
    if (name === 'AccessDeniedException') {
      return payload.aws && payload.aws.credentialSource === 'oidc'
        ? 'Vercel OIDC connected successfully, but the Short Links role lacks a required DynamoDB permission for this table.'
        : 'AWS credentials are valid but lack DynamoDB permissions for this table.';
    }
    if (name === 'ResourceNotFoundException') {
      return 'Table not found. Double-check AWS_REGION and SHORTLINKS_DDB_TABLE.';
    }
    return '';
  }

  function clearList(){
    while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
  }

  function normalizeOrigin(origin){
    const raw = typeof origin === 'string' ? origin.trim() : '';
    if (!raw) return '';
    try {
      const url = new URL(raw);
      return `${url.protocol}//${url.host}`;
    } catch {
      return raw.replace(/\/+$/g, '');
    }
  }

  function isShortDomainHost(hostname){
    const host = String(hostname || '').toLowerCase();
    return host === 'dshort.me' || host === 'www.dshort.me';
  }

  function getPublicOrigin(){
    if (isPreviewHost(window.location.hostname) || isShortDomainHost(window.location.hostname)) {
      return normalizeOrigin(window.location.origin) || window.location.origin;
    }
    return normalizeOrigin(DEFAULT_PUBLIC_ORIGIN) || window.location.origin;
  }

  function getPublicBasePath(){
    if (isPreviewHost(window.location.hostname)) return basePath;
    return '';
  }

  function buildPublicPath(slug){
    const clean = String(slug || '').replace(/^\/+|\/+$/g, '');
    if (!clean) return '';
    const prefix = String(getPublicBasePath() || '').replace(/^\/+|\/+$/g, '');
    return prefix ? `/${prefix}/${clean}` : `/${clean}`;
  }

  function buildShortUrl(slug){
    if (window.ShortLinksClient) return window.ShortLinksClient.publicUrl(slug);
    const origin = getPublicOrigin();
    const path = buildPublicPath(slug);
    return path ? `${origin}${path}` : origin;
  }

  function normalizeSlugInput(value){
    return String(value || '').trim().replace(/^\/+|\/+$/g, '');
  }

  function normalizeSlugKey(value){
    return normalizeSlugInput(value).toLowerCase();
  }

  function clampRandomLength(value, fallback = DEFAULT_RANDOM_LENGTH){
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return fallback;
    return Math.max(MIN_RANDOM_LENGTH, Math.min(MAX_RANDOM_LENGTH, Math.floor(numeric)));
  }

  function normalizeDurationValue(value, fallback = DEFAULT_SET_DURATION_VALUE){
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return fallback;
    return Math.max(1, Math.min(365, Math.floor(numeric)));
  }

  function normalizeDurationUnit(value){
    const raw = String(value || '').trim().toLowerCase();
    if (raw === 'hours' || raw === 'weeks') return raw;
    return DEFAULT_SET_DURATION_UNIT;
  }

  function normalizeExpirationMode(value){
    return String(value || '').trim().toLowerCase() === 'temporary' ? 'temporary' : 'permanent';
  }

  function getCreateExpirationMode(){
    return normalizeExpirationMode(expirationModeSelect?.value);
  }

  function syncCreateTimingVisibility(){
    const mode = getCreateExpirationMode();
    if (expirationDurationFields) expirationDurationFields.hidden = !!expiresAtInput || mode !== 'temporary';
    if (expirationDurationValueInput) expirationDurationValueInput.disabled = mode !== 'temporary';
    if (expirationDurationUnitSelect) expirationDurationUnitSelect.disabled = mode !== 'temporary';
    if (expiresAtInput) {
      const field = expiresAtInput.closest('[data-shortlinks="expires-at-field"]') || expiresAtInput.parentElement;
      field.hidden = mode !== 'temporary';
      expiresAtInput.disabled = mode !== 'temporary';
    }
  }

  function getCreateExpirationConfig(){
    const mode = getCreateExpirationMode();
    if (mode !== 'temporary') {
      return {
        permanent: false,
        expiresAt: 0
      };
    }

    if (expiresAtInput) {
      const selectedTime = new Date(expiresAtInput.value).getTime();
      const prior = Number(editingLink?.expiresAt) || 0;
      if (editingLink && expiresAtInput.value === toLocalDateInput(prior)) {
        return { permanent: false, expiresAt: prior };
      }
      if (!Number.isFinite(selectedTime) || selectedTime <= Date.now()) {
        setStatus(editorStatusEl, 'Choose an expiration date and time in the future.', 'error');
        expiresAtInput.focus();
        return null;
      }
      return { permanent: false, expiresAt: Math.floor(selectedTime / 1000) };
    }

    const rawValue = Number(expirationDurationValueInput?.value);
    const durationValue = Number.isFinite(rawValue) ? Math.floor(rawValue) : NaN;
    if (!Number.isFinite(durationValue) || durationValue <= 0) {
      setStatus(editorStatusEl, 'Enter a duration greater than 0.', 'error');
      return null;
    }

    const durationUnit = String(expirationDurationUnitSelect?.value || '').trim().toLowerCase();
    const secondsPerUnit = unitToSeconds(durationUnit);
    if (!secondsPerUnit) {
      setStatus(editorStatusEl, 'Select a valid duration unit.', 'error');
      return null;
    }

    const totalSeconds = durationValue * secondsPerUnit;
    const maxSeconds = 60 * 60 * 24 * 366;
    if (!Number.isFinite(totalSeconds) || totalSeconds > maxSeconds) {
      setStatus(editorStatusEl, 'Duration too long (max 1 year).', 'error');
      return null;
    }

    return {
      permanent: false,
      expiresAt: Math.floor(Date.now() / 1000) + totalSeconds
    };
  }

  function formatCountdown(ms){
    const seconds = Math.max(0, Math.floor(Number(ms) / 1000));
    if (!Number.isFinite(seconds)) return '';
    if (seconds < 60) return 'under 1m';
    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return `${minutes}m`;
    const hours = Math.floor(minutes / 60);
    if (hours < 48) return `${hours}h`;
    const days = Math.floor(hours / 24);
    if (days < 14) return `${days}d`;
    const weeks = Math.floor(days / 7);
    return `${weeks}w`;
  }

  async function copyTextToClipboard({ text, button, statusTarget, successMessage }){
    try {
      await navigator.clipboard.writeText(String(text || ''));
      flashButtonText(button, 'Copied');
      setStatus(statusTarget, successMessage || `Copied: ${text}`, 'success');
      return true;
    } catch {
      flashButtonText(button, 'Copy failed');
      setStatus(statusTarget, 'Copy failed (clipboard permission blocked).', 'error');
      return false;
    }
  }

  function toLocalDateInput(seconds){
    if (!seconds) return '';
    const date = new Date(seconds * 1000);
    return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  }

  function openEditorForLink(input){
    const { slug, destination, disabled, expiresAt } = input;
    clearEditor();
    const existing = getLinkBySlug(slug);
    editingLink = existing ? { ...existing, ...input } : null;
    if (slugModeSelect) slugModeSelect.value = 'custom';
    slugInput.value = slug || '';
    destinationInput.value = destination || '';
    if (labelInput) labelInput.value = editingLink?.label || '';
    if (tagsInput) tagsInput.value = (editingLink?.tags || []).join(', ');
    if (expirationModeSelect) expirationModeSelect.value = expiresAt ? 'temporary' : 'permanent';
    if (expiresAtInput) expiresAtInput.value = toLocalDateInput(expiresAt);
    if (createLinkButton) createLinkButton.textContent = existing ? 'Save changes' : 'Create link';
    const heading = document.getElementById('shortlinks-create-title');
    if (heading) heading.textContent = existing ? 'Edit link' : 'Create a link';
    syncSlugModeState();
    syncCreateTimingVisibility();
    editorTarget = editingLink?.target ? { ...editingLink.target } : null;
    if (editorTarget) void loadEditionCatalog().catch(() => {});
    setActiveMode('single');
    destinationInput.focus();
    if (editingLink) document.querySelector('[data-shortlinks="customize-link"] summary').textContent = 'Link settings';
    setStatus(editorStatusEl, '');
  }

  function startNewLinkFromList(){
    clearEditor();
    setActiveMode('single');
    setEditorMeta('New short link');
    setStatus(editorStatusEl, '');
    if (destinationInput && typeof destinationInput.focus === 'function') {
      destinationInput.focus({ preventScroll: false });
    }
  }

  async function setLinkDisabled(link, nextDisabled, statusTarget){
    if (!link || !normalizeSlugInput(link.slug)) return;
    if (nextDisabled) {
      const ok = window.confirm(`Disable ${buildPublicPath(link.slug)}?`);
      if (!ok) return;
    }
    try {
      await api(`/api/short-links/${encodeURIComponent(link.slug)}`, {
        method: 'PATCH',
        body: JSON.stringify({ disabled: nextDisabled })
      });
      setStatus(statusTarget || listStatusEl, `${nextDisabled ? 'Disabled' : 'Enabled'} ${link.slug}`, 'success');
      await refreshLinks();
    } catch (err) {
      setStatus(statusTarget || listStatusEl, err.message, 'error');
    }
  }

  async function deleteLinkEntry(link, statusTarget){
    if (!link || !normalizeSlugInput(link.slug)) return;
    const ok = window.confirm(`Delete ${buildPublicPath(link.slug)}?`);
    if (!ok) return;
    try {
      await api(`/api/short-links/${encodeURIComponent(link.slug)}`, { method: 'DELETE' });
      setStatus(statusTarget || listStatusEl, `Deleted ${link.slug}`, 'success');
      await refreshLinks();
    } catch (err) {
      setStatus(statusTarget || listStatusEl, err.message, 'error');
    }
  }

  function buildActionMenu(items, options = {}){
    const entries = Array.isArray(items) ? items.filter(Boolean) : [];
    if (!entries.length) return null;

    const details = document.createElement('details');
    details.className = 'shortlinks-menu';

    const summary = document.createElement('summary');
    summary.className = 'shortlinks-menu-trigger';
    summary.textContent = options.label || 'More';
    if (options.ariaLabel) summary.setAttribute('aria-label', options.ariaLabel);
    details.appendChild(summary);

    const popover = document.createElement('div');
    popover.className = 'shortlinks-menu-popover';

    entries.forEach((item) => {
      let control;
      if (item.href) {
        control = document.createElement('a');
        control.href = item.href;
        control.target = item.target || '_blank';
        control.rel = item.rel || 'noopener noreferrer';
        control.addEventListener('click', () => {
          details.open = false;
        });
      } else {
        control = document.createElement('button');
        control.type = 'button';
        control.disabled = !!item.disabled;
        control.addEventListener('click', async () => {
          details.open = false;
          if (typeof item.onSelect === 'function') await item.onSelect();
        });
      }
      control.className = `shortlinks-menu-item${item.danger ? ' shortlinks-menu-item-danger' : ''}`;
      control.textContent = item.label;
      if (item.title) control.title = item.title;
      popover.appendChild(control);
    });

    details.addEventListener('toggle', () => {
      if (!details.open) return;
      document.querySelectorAll('.shortlinks-menu[open]').forEach((menu) => {
        if (menu !== details) menu.open = false;
      });
    });

    details.appendChild(popover);
    return details;
  }

  function renderLinksTable(links){
    clearList();
    listEl.classList.add('shortlinks-list-table');

    if (!Array.isArray(links) || links.length === 0) {
      const empty = document.createElement('p');
      const query = getFilterQuery();
      empty.className = 'shortlinks-empty shortlinks-empty-state';
      empty.textContent = query ? `No matches for "${query}".` : 'No short links yet.';
      listEl.appendChild(empty);
      return;
    }

    const wrap = document.createElement('div');
    wrap.className = 'shortlinks-table-wrap shortlinks-table-wrap-main';

    const table = document.createElement('table');
    table.className = 'shortlinks-table shortlinks-table-main';

    const caption = document.createElement('caption');
    caption.className = 'shortlinks-table-caption';
    caption.textContent = 'Short links list';
    table.appendChild(caption);

    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    [
      { key: 'select', label: '' },
      { key: 'slug', label: 'Link' },
      { key: 'destination', label: 'Destination' },
      { key: 'clicks', label: 'Visits' },
      { key: 'status', label: 'Status' },
      { key: 'actions', label: 'Actions' }
    ].forEach(col => {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = col.label;
      if (col.key === 'select') th.className = 'shortlinks-table-cell-select';
      if (col.key === 'clicks') th.className = 'shortlinks-table-cell-clicks';
      if (col.key === 'status') th.className = 'shortlinks-table-cell-status';
      if (col.key === 'actions') th.className = 'shortlinks-table-cell-actions';
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);

    const tbody = document.createElement('tbody');

    links.forEach(link => {
      const shortUrl = buildShortUrl(link.slug);
      const destinationUrl = formatAbsoluteUrl(link.destination);
      const expiresAt = Number.isFinite(Number(link.expiresAt)) ? Number(link.expiresAt) : 0;
      const expiresMs = expiresAt ? expiresAt * 1000 - Date.now() : 0;
      const isExpired = expiresAt && expiresMs <= 0;

      const row = document.createElement('tr');
      row.className = 'shortlinks-row';
      row.setAttribute('data-shortlinks-link-slug', normalizeSlugInput(link.slug));
      if (link.disabled) row.classList.add('shortlinks-row-disabled');
      if (isExpired) row.classList.add('shortlinks-row-expired');

      const selectCell = document.createElement('td');
      selectCell.className = 'shortlinks-table-cell-select';
      selectCell.appendChild(makeSelectionControl(link));
      row.appendChild(selectCell);

      const slugCell = document.createElement('td');
      const slugAnchor = document.createElement('button');
      slugAnchor.type = 'button';
      slugAnchor.className = 'shortlinks-table-slug shortlinks-detail-trigger';
      slugAnchor.dataset.shortlinks = 'detail-trigger';
      slugAnchor.setAttribute('aria-controls', 'shortlinks-detail-panel');
      slugAnchor.setAttribute('aria-current', normalizeSlugInput(activeDetailSlug) === normalizeSlugInput(link.slug) ? 'true' : 'false');
      slugAnchor.setAttribute('aria-label', `Show details for ${buildPublicPath(link.slug)}`);
      slugAnchor.title = `Show details for ${shortUrl}`;
      slugAnchor.addEventListener('click', () => {
        detailSelectionDismissed = false;
        renderDetailPanel(link);
      });

      const slugCode = document.createElement('code');
      slugCode.className = 'shortlinks-table-slug-code';
      slugCode.textContent = getLinkTitle(link);
      slugCode.classList.add('shortlinks-link-title');

      slugAnchor.appendChild(slugCode);
      slugCell.appendChild(slugAnchor);
      const shortAddress = document.createElement('span');
      shortAddress.className = 'shortlinks-link-url';
      shortAddress.textContent = buildShortUrl(link.slug).replace('https://', '');
      slugCell.appendChild(shortAddress);

      const meta = document.createElement('div');
      meta.className = 'shortlinks-table-meta';

      const statusPill = document.createElement('span');
      statusPill.className = 'tool-pill';
      statusPill.textContent = link.qrDesign ? 'QR design saved' : '';
      if (link.qrDesign) meta.appendChild(statusPill);

      if (expiresAt) {
        const expiresPill = document.createElement('span');
        expiresPill.className = `tool-pill ${isExpired ? 'shortlinks-pill-expired' : 'shortlinks-pill-expiry'}`;
        expiresPill.textContent = isExpired ? 'Expired' : `Expires in ${formatCountdown(expiresMs)}`;
        expiresPill.title = `Expires ${new Date(expiresAt * 1000).toLocaleString()}`;
        meta.appendChild(expiresPill);
      }

      if (link.disabled) {
        const disabledPill = document.createElement('span');
        disabledPill.className = 'tool-pill shortlinks-pill-disabled';
        disabledPill.textContent = 'Disabled';
        meta.appendChild(disabledPill);
      }

      if (link.batchTitle || link.templateTitle) {
        const generatedPill = document.createElement('span');
        generatedPill.className = 'tool-pill shortlinks-click-pill-muted';
        generatedPill.textContent = link.batchTitle || link.templateTitle;
        generatedPill.title = link.contextCompany
          ? `${link.contextCompany}${link.contextTitle ? ` · ${link.contextTitle}` : ''}`
          : (link.templateTitle || link.batchTitle || '');
        meta.appendChild(generatedPill);
      }

      slugCell.appendChild(meta);
      row.appendChild(slugCell);

      const destCell = document.createElement('td');
      const destAnchor = document.createElement('a');
      destAnchor.className = 'shortlinks-table-destination';
      destAnchor.href = destinationUrl;
      destAnchor.target = '_blank';
      destAnchor.rel = 'noopener noreferrer';
      destAnchor.title = destinationUrl;
      destAnchor.textContent = destinationUrl;
      destCell.appendChild(destAnchor);
      row.appendChild(destCell);

      const clicksCell = document.createElement('td');
      clicksCell.className = 'shortlinks-table-cell-clicks';
      const clicksPill = document.createElement('button');
      clicksPill.type = 'button';
      clicksPill.className = 'tool-pill shortlinks-pill-button';
      clicksPill.textContent = String(Number(link.clicks) || 0);
      clicksPill.addEventListener('click', () => {
        openClicksModal(link.slug);
      });
      clicksCell.appendChild(clicksPill);
      row.appendChild(clicksCell);

      const statusCell = document.createElement('td');
      statusCell.className = 'shortlinks-table-cell-status';
      statusCell.appendChild(makeHealthPill(link));
      row.appendChild(statusCell);

      const actionsCell = document.createElement('td');
      actionsCell.className = 'shortlinks-table-cell-actions';

      const actions = document.createElement('div');
      actions.className = 'shortlinks-table-actions shortlinks-inline-actions';
      appendQuickActions(actions, link);
      const rowMenu = buildActionMenu([
        {
          label: 'View details',
          onSelect: async () => {
            detailSelectionDismissed = false;
            renderDetailPanel(link);
          }
        },
        {
          label: 'Edit link',
          onSelect: async () => {
            openEditorForLink({
              slug: link.slug,
              destination: link.destination,
              disabled: !!link.disabled,
              expiresAt: Number.isFinite(Number(link.expiresAt)) ? Number(link.expiresAt) : 0
            });
          }
        },
        {
          label: 'Open short link',
          href: shortUrl
        },
        {
          label: 'Open destination',
          href: destinationUrl
        },
        {
          label: 'Test redirect',
          onSelect: async () => {
            await testRedirect(link.slug, null);
          }
        },
        {
          label: link.disabled ? 'Enable link' : 'Disable link',
          onSelect: async () => {
            await setLinkDisabled(link, !link.disabled, listStatusEl);
          }
        },
        {
          label: 'Delete link',
          danger: true,
          onSelect: async () => {
            await deleteLinkEntry(link, listStatusEl);
          }
        }
      ], {
        label: 'More',
        ariaLabel: `${buildPublicPath(link.slug)} actions`
      });
      if (rowMenu) actions.appendChild(rowMenu);

      actionsCell.appendChild(actions);
      row.appendChild(actionsCell);

      tbody.appendChild(row);
    });

    table.appendChild(thead);
    table.appendChild(tbody);
    wrap.appendChild(table);
    listEl.appendChild(wrap);
  }

  function renderLinks(links){
    clearList();
    listEl.classList.remove('shortlinks-list-table');
    if (!Array.isArray(links) || links.length === 0) {
      const empty = document.createElement('p');
      const query = getFilterQuery();
      empty.className = 'shortlinks-empty shortlinks-empty-state';
      empty.textContent = query ? `No matches for "${query}".` : 'No short links yet.';
      listEl.appendChild(empty);
      return;
    }

    links.forEach(link => {
      const shortUrl = buildShortUrl(link.slug);
      const destinationUrl = formatAbsoluteUrl(link.destination);
      const expiresAt = Number.isFinite(Number(link.expiresAt)) ? Number(link.expiresAt) : 0;
      const expiresMs = expiresAt ? expiresAt * 1000 - Date.now() : 0;
      const isExpired = expiresAt && expiresMs <= 0;

      const card = document.createElement('article');
      card.className = 'shortlinks-item';
      card.setAttribute('data-shortlinks-link-slug', normalizeSlugInput(link.slug));
      if (link.disabled) card.classList.add('shortlinks-item-disabled');
      if (isExpired) card.classList.add('shortlinks-item-expired');

      const head = document.createElement('div');
      head.className = 'shortlinks-item-head';

      const titleWrap = document.createElement('div');
      titleWrap.className = 'shortlinks-item-title';

      titleWrap.appendChild(makeSelectionControl(link));

      const detailButton = document.createElement('button');
      detailButton.type = 'button';
      detailButton.className = 'shortlinks-detail-trigger shortlinks-mobile-detail-trigger';
      detailButton.dataset.shortlinks = 'detail-trigger';
      detailButton.setAttribute('aria-controls', 'shortlinks-detail-panel');
      detailButton.setAttribute('aria-current', normalizeSlugInput(activeDetailSlug) === normalizeSlugInput(link.slug) ? 'true' : 'false');
      detailButton.setAttribute('aria-label', `Show details for ${buildPublicPath(link.slug)}`);
      detailButton.addEventListener('click', () => {
        detailSelectionDismissed = false;
        renderDetailPanel(link);
      });
      const slugCode = document.createElement('code');
      slugCode.className = 'shortlinks-slug';
      slugCode.textContent = getLinkTitle(link);
      slugCode.classList.add('shortlinks-link-title');
      detailButton.appendChild(slugCode);

      const meta = document.createElement('div');
      meta.className = 'shortlinks-item-meta';

      const statusPill = document.createElement('span');
      statusPill.className = 'tool-pill';
      statusPill.textContent = link.qrDesign ? 'QR design saved' : '';
      if (link.qrDesign) meta.appendChild(statusPill);
      meta.appendChild(makeHealthPill(link));

      if (expiresAt) {
        const expiresPill = document.createElement('span');
        expiresPill.className = `tool-pill ${isExpired ? 'shortlinks-pill-expired' : 'shortlinks-pill-expiry'}`;
        expiresPill.textContent = isExpired ? 'Expired' : `Expires in ${formatCountdown(expiresMs)}`;
        expiresPill.title = `Expires ${new Date(expiresAt * 1000).toLocaleString()}`;
        meta.appendChild(expiresPill);
      }

      const clicksPill = document.createElement('button');
      clicksPill.type = 'button';
      clicksPill.className = 'tool-pill shortlinks-pill-button';
      clicksPill.textContent = `${Number(link.clicks) || 0} visits`;
      clicksPill.addEventListener('click', () => {
        openClicksModal(link.slug);
      });

      if (link.disabled) {
        const disabledPill = document.createElement('span');
        disabledPill.className = 'tool-pill shortlinks-pill-disabled';
        disabledPill.textContent = 'Disabled';
        meta.appendChild(disabledPill);
      }
      if (link.batchTitle || link.templateTitle) {
        const generatedPill = document.createElement('span');
        generatedPill.className = 'tool-pill shortlinks-click-pill-muted';
        generatedPill.textContent = link.batchTitle || link.templateTitle;
        generatedPill.title = link.contextCompany
          ? `${link.contextCompany}${link.contextTitle ? ` · ${link.contextTitle}` : ''}`
          : (link.templateTitle || link.batchTitle || '');
        meta.appendChild(generatedPill);
      }
      meta.appendChild(clicksPill);
      titleWrap.appendChild(detailButton);
      titleWrap.appendChild(meta);

      const actions = document.createElement('div');
      actions.className = 'shortlinks-actions shortlinks-inline-actions';

      const copyButton = makeIconButton({
        icon: 'copy',
        label: `Copy ${buildPublicPath(link.slug)}`,
        onClick: async () => {
          await copyTextToClipboard({
            text: shortUrl,
            button: copyButton,
            statusTarget: listStatusEl,
            successMessage: `Copied: ${shortUrl}`
          });
        }
      });

      const openButton = makeIconButton({
        icon: 'open',
        label: `Open ${buildPublicPath(link.slug)}`,
        href: shortUrl
      });

      const testButton = makeIconButton({
        icon: 'test',
        label: `Test ${buildPublicPath(link.slug)}`,
        onClick: () => {
          testRedirect(link.slug, testButton);
        }
      });

      appendQuickActions(actions, link);
      const cardMenu = buildActionMenu([
        {
          label: 'View details',
          onSelect: async () => {
            detailSelectionDismissed = false;
            renderDetailPanel(link);
          }
        },
        {
          label: 'Edit link',
          onSelect: async () => {
            openEditorForLink({
              slug: link.slug,
              destination: link.destination,
              disabled: !!link.disabled,
              expiresAt: Number.isFinite(Number(link.expiresAt)) ? Number(link.expiresAt) : 0
            });
          }
        },
        {
          label: 'Open short link',
          href: shortUrl
        },
        {
          label: 'Open destination',
          href: destinationUrl
        },
        {
          label: 'Test redirect',
          onSelect: async () => {
            await testRedirect(link.slug, testButton);
          }
        },
        {
          label: link.disabled ? 'Enable link' : 'Disable link',
          onSelect: async () => {
            await setLinkDisabled(link, !link.disabled, listStatusEl);
          }
        },
        {
          label: 'Delete link',
          danger: true,
          onSelect: async () => {
            await deleteLinkEntry(link, listStatusEl);
          }
        }
      ], {
        label: 'More',
        ariaLabel: `${buildPublicPath(link.slug)} actions`
      });
      if (cardMenu) actions.appendChild(cardMenu);

      head.appendChild(titleWrap);
      head.appendChild(actions);

      const linksWrap = document.createElement('div');
      linksWrap.className = 'shortlinks-item-links';

      const shortRow = document.createElement('div');
      shortRow.className = 'shortlinks-link-row';
      const shortLabel = document.createElement('span');
      shortLabel.className = 'shortlinks-link-label';
      shortLabel.textContent = 'Short';
      const shortAnchor = document.createElement('a');
      shortAnchor.className = 'shortlinks-link-value';
      shortAnchor.href = shortUrl;
      shortAnchor.target = '_blank';
      shortAnchor.rel = 'noopener noreferrer';
      shortAnchor.textContent = shortUrl;
      shortRow.appendChild(shortLabel);
      shortRow.appendChild(shortAnchor);

      const destRow = document.createElement('div');
      destRow.className = 'shortlinks-link-row';
      const destLabel = document.createElement('span');
      destLabel.className = 'shortlinks-link-label';
      destLabel.textContent = 'To';
      const destAnchor = document.createElement('a');
      destAnchor.className = 'shortlinks-link-value';
      destAnchor.href = destinationUrl;
      destAnchor.target = '_blank';
      destAnchor.rel = 'noopener noreferrer';
      destAnchor.textContent = destinationUrl;
      destRow.appendChild(destLabel);
      destRow.appendChild(destAnchor);

      linksWrap.appendChild(shortRow);
      linksWrap.appendChild(destRow);

      card.appendChild(head);
      card.appendChild(linksWrap);

      listEl.appendChild(card);
    });
  }

  function applyFilterAndRender(){
    const filtered = getFilteredLinks();
    visibleLinkSlugs = filtered.map(link => normalizeSlugInput(link && link.slug)).filter(Boolean);
    listEl.dataset.density = getDensityMode();
    if (prefersTableLayout()) {
      renderLinksTable(filtered);
    } else {
      renderLinks(filtered);
    }
    visibleLinksCount = filtered.length;
    setCount(filtered.length, allLinks.length);
    renderHealthStrip();
    updateSelectionControls();
    renderDetailPanel(activeDetailSlug ? getLinkBySlug(activeDetailSlug) : null);
    renderQrLibrary();
    renderDashboardSummary();
  }

  async function refreshLinks(){
    const epoch = workspaceEpoch;
    linksLoaded = false;
    setProjectsBusy(ensuringProjectLinks);
    if (Array.isArray(projectCatalog) && projectCatalog.length) renderProjectLinks();
    setStatus(listStatusEl, 'Loading…');
    setStatus(healthStatusEl, '');
    try {
      const data = await api('/api/short-links', { method: 'GET' });
      if (epoch !== workspaceEpoch) return;
      basePath = typeof data.basePath === 'string' && data.basePath.trim() ? data.basePath.trim() : DEFAULT_BASE_PATH;
      allLinks = Array.isArray(data.links) ? data.links : [];
      linksLoaded = true;
      renderActivityChoices();
      if (activityBatchId) void refreshBatchActivity();
      if (pendingInitialDetailSlug) {
        activeDetailSlug = pendingInitialDetailSlug;
        pendingInitialDetailSlug = '';
      }
      pruneSelectedSlugs();
      applyFilterAndRender();
      setSystemHealth('Links loaded', 'Primary table available', '');
      void refreshHealth();
      void refreshProjectsSection();
      setStatus(listStatusEl, `Loaded ${allLinks.length} link(s).`, 'success');
      markSessionDirty();
    } catch (err) {
      if (epoch !== workspaceEpoch) return;
      linksLoaded = false;
      allLinks = [];
      visibleLinkSlugs = [];
      selectedSlugs = new Set();
      activeDetailSlug = '';
      clearList();
      renderDetailPanel(null);
      visibleLinksCount = 0;
      setCount(0, 0);
      setStatus(listStatusEl, err.message, 'error');
      setSystemHealth('System issue', err.message || 'Unable to load links', 'error');
      renderProjectLinks();
      renderDashboardSummary();
      markSessionDirty();
    }
  }

  async function refreshHealth(){
    clickRetentionDurable = false;
    setSystemHealth('Checking system', 'Running backend health check', '');
    setStatus(healthStatusEl, 'Checking backend…');
    try {
      const result = await apiInspect('/api/short-links/health');
      const payload = result.data || {};
      const retention = payload?.clicks?.retention;
      clickRetentionDurable = Boolean(
        payload.ok === true &&
        retention &&
        retention.mode === 'indefinite' &&
        retention.durable === true &&
        retention.ttlDisabled === true
      );
      const msg = formatHealthPayload(payload) || `Backend check failed (${result.status})`;
      if (payload.ok === true) {
        if (isHealthPayloadDegraded(payload)) {
          const reasons = Array.isArray(payload.degradedReasons) ? payload.degradedReasons.filter(Boolean) : [];
          const summary = reasons[0] || 'Click history needs attention';
          setStatus(healthStatusEl, msg, 'warning');
          setSystemHealth('System degraded', summary, 'warning');
          return;
        }
        setStatus(healthStatusEl, msg, 'success');
        setSystemHealth('System healthy', 'Links and durable click history available', 'success');
        return;
      }
      const hint = healthHints(payload);
      setStatus(healthStatusEl, hint ? `${msg} ${hint}` : msg, 'error');
      setSystemHealth('System issue', hint || msg, 'error');
    } catch (err) {
      clickRetentionDurable = false;
      setStatus(healthStatusEl, err.message || 'Backend check failed.', 'error');
      setSystemHealth('System issue', err.message || 'Backend check failed', 'error');
    }
  }

  function updateShortUrlPreview(){
    if (!suggestedEnding) {
      const bytes = window.crypto.getRandomValues(new Uint8Array(DEFAULT_RANDOM_LENGTH));
      const alphabet = 'abcdefghijkmnpqrstuvwxyz23456789';
      suggestedEnding = Array.from(bytes, byte => alphabet[byte % alphabet.length]).join('');
    }
    const preview = editorForm.querySelector('[data-shortlinks="short-url-preview"]');
    preview.textContent = buildShortUrl(normalizeSlugInput(slugInput.value) || suggestedEnding);
  }

  slugInput.addEventListener('input', updateShortUrlPreview);

  function getSelectedSlugMode(){
    return normalizeSlugInput(slugInput?.value) ? 'custom' : 'random';
  }

  function syncSlugModeState(){
    const mode = getSelectedSlugMode();
    updateShortUrlPreview();
    if (slugModeSelect) slugModeSelect.value = mode;
    if (slugFieldEl) slugFieldEl.hidden = false;
    if (randomLengthFieldEl) randomLengthFieldEl.hidden = true;
    if (slugInput) {
      slugInput.disabled = false;
      slugInput.required = false;
      slugInput.readOnly = !!editingLink;
    }
    if (randomLengthInput) {
      randomLengthInput.disabled = mode !== 'random';
      randomLengthInput.value = String(clampRandomLength(randomLengthInput.value));
    }

    if (!String(editorStatusEl?.dataset?.tone || '').trim()) {
      setEditorMeta(editingLink ? 'Editing saved link' : 'New link');
    }
  }

  function getEditorPayload(){
    const slugMode = getSelectedSlugMode();
    const slug = normalizeSlugInput(slugInput.value);
    const randomLength = clampRandomLength(randomLengthInput?.value, DEFAULT_RANDOM_LENGTH);
    if (slugInput.value.trim() && !/^[a-z0-9_-]+(?:\/[a-z0-9_-]+)*$/i.test(slug)) {
      editorForm.querySelector('[data-shortlinks="customize-link"]').open = true;
      setStatus(editorStatusEl, 'Use letters, numbers, hyphens or underscores in the link ending. Use a slash between segments.', 'error');
      slugInput.focus();
      return null;
    }
    let rawDestination = String(destinationInput.value || '').trim();
    if (rawDestination && !rawDestination.startsWith('/') && !/^[a-z][a-z0-9+.-]*:/i.test(rawDestination)) {
      rawDestination = `https://${rawDestination}`;
    }
    let destination = rawDestination;

    if (slugMode === 'custom' && !slug) {
      setStatus(editorStatusEl, 'Enter a valid link ending or leave it blank for an automatic one.', 'error');
      return null;
    }
    if (!destination) {
      setStatus(editorStatusEl, 'Destination is required.', 'error');
      return null;
    }

    try {
      const parsed = new URL(destination, 'https://www.danielshort.me');
      if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('unsupported');
      ['source', 'medium', 'campaign'].forEach((key) => {
        const value = editorForm.querySelector(`[data-shortlinks="utm-${key}"]`)?.value.trim();
        if (value) parsed.searchParams.set(`utm_${key}`, value);
      });
      const hasCampaignEdits = ['source', 'medium', 'campaign'].some(key => editorForm.querySelector(`[data-shortlinks="utm-${key}"]`)?.value.trim());
      destination = editingLink && rawDestination === editingLink.destination && !hasCampaignEdits
        ? editingLink.destination : parsed.toString();
    } catch {
      setStatus(editorStatusEl, 'Enter a valid website URL.', 'error');
      return null;
    }
    if (!editingLink && slug && allLinks.some(link => normalizeSlugKey(link.slug) === normalizeSlugKey(slug))) {
      setStatus(editorStatusEl, 'That link ending is already in use. Choose another or leave it blank.', 'error');
      slugInput.focus();
      return null;
    }

    let target = editorTarget;
    if (target && editionCatalog) target = editedTarget(target, destination, 'personal');
    return { slug, slugMode, randomLength, destination, target,
      label: labelInput?.value.trim() || '',
      tags: (tagsInput?.value || '').split(',').map(tag => tag.trim()).filter(Boolean) };
  }

  function setEditorBusy(isBusy){
    const busy = !!isBusy;
    const controls = [
      editorForm.querySelector('[data-shortlinks="confirm-destination"]'),
      editorForm.querySelector('[data-shortlinks="cancel-review"]'),
      createLinkButton,
      getPermanentButton,
      getTemporaryButton,
      clearButton,
      editorCloseButton,
      destinationPickerOpen,
      slugModeSelect,
      slugInput,
      randomLengthInput,
      destinationInput,
      labelInput,
      tagsInput,
      expiresAtInput,
      expirationModeSelect,
      expirationDurationValueInput,
      expirationDurationUnitSelect
    ];
    controls.forEach(control => {
      if (!control) return;
      control.disabled = busy;
    });
  }

  async function createOrUpdateLink({ slug, slugMode, randomLength, destination, permanent, expiresAt, statusEl, target, label, tags }){
    const targetStatus = statusEl || editorStatusEl;

    if (createLinkButton?.dataset.saving === 'true') return null;
    setEditorBusy(true);
    if (createLinkButton) createLinkButton.dataset.saving = 'true';
    const creatingRandom = slugMode === 'random';
    const isEditing = !!editingLink;
    setStatus(targetStatus, isEditing ? 'Saving changes…' : 'Creating your link…');
    try {
      const body = {
        destination,
        permanent: !!permanent,
        label: typeof label === 'string' ? label : labelInput?.value.trim() || '',
        tags: Array.isArray(tags) ? tags : [],
        slug: creatingRandom ? suggestedEnding : slug,
        slugMode: 'custom'
      };
      if (target || (isEditing && editingLink.target)) body.target = target || null;
      if (typeof expiresAt !== 'undefined') body.expiresAt = expiresAt;
      if (!isEditing) body.intent = 'create';
      if (isEditing) {
        // Changing a destination must not rename a published link or discard its settings.
        delete body.slug;
        delete body.slugMode;
        if (destination === editingLink.destination) delete body.destination;
        if (JSON.stringify(body.target) === JSON.stringify(editingLink.target)) delete body.target;
        if (body.label === (editingLink.label || '')) delete body.label;
        if (JSON.stringify(body.tags) === JSON.stringify(editingLink.tags || [])) delete body.tags;
        body.expectedUpdatedAt = editingLink.updatedAt;
        if (Number(editingLink.expiresAt || 0) === Number(body.expiresAt || 0)) delete body.expiresAt;
        if ((!body.expiresAt && editingLink.permanent) || editingLink.permanent === body.permanent) delete body.permanent;
        if (Object.keys(body).length === 1) {
          setStatus(targetStatus, 'There are no changes to save.');
          return null;
        }
      }
      const data = await api(isEditing ? `/api/short-links/${encodeURIComponent(editingLink.slug)}` : '/api/short-links', {
        method: isEditing ? 'PATCH' : 'POST',
        body: JSON.stringify(body)
      });
      const savedLink = data.link;
      if (!savedLink?.slug) throw new Error('The server did not return the saved link.');
      if (savedLink && savedLink.slug) upsertLinkInMemory(savedLink);

      const resolvedSlug = normalizeSlugInput(savedLink?.slug || slug);
      const shortUrl = buildShareShortUrl(resolvedSlug);
      let copied = false;
      if (!isEditing) {
        try {
          await navigator.clipboard.writeText(shortUrl);
          copied = true;
        } catch {}
      }

      if (isEditing && editingLink.destination !== savedLink.destination) {
        lastDestinationChange = { slug: savedLink.slug, from: editingLink.destination, to: savedLink.destination };
      }
      setEditorMeta(`Saved ${buildPublicPath(resolvedSlug)}`);
      setStatus(editorStatusEl, `${isEditing ? 'Changes saved' : 'Link created'}${copied ? ' and copied' : ''}.`, 'success');
      if (isEditing) {
        cancelDestinationReview();
        detailTab = 'overview';
        activeDetailSlug = savedLink.slug;
        setActiveMode('links');
        applyFilterAndRender();
      } else {
        showCreateResult(savedLink, false);
      }
      markSessionDirty();
      await refreshLinks();
      if (isEditing) detailPanelEl.querySelector('.shortlinks-detail-title-row h1')?.focus();
      return shortUrl;
    } catch (err) {
      if (!isEditing && creatingRandom && err.status === 409) {
        suggestedEnding = '';
        updateShortUrlPreview();
        setStatus(targetStatus, 'That automatic ending was just taken. Review the new short URL and create the link again.', 'error');
      } else {
        setStatus(targetStatus, err.message, 'error');
      }
      markSessionDirty();
      return null;
    } finally {
      if (createLinkButton) delete createLinkButton.dataset.saving;
      setEditorBusy(false);
      syncSlugModeState();
      syncCreateTimingVisibility();
    }
  }

  function clearEditor(){
    editingLink = null;
    editorTarget = null;
    resultLink = null;
    editorForm.querySelector('[data-shortlinks="customize-link"] summary').textContent = 'Customize link';
    editorForm.hidden = false;
    cancelDestinationReview();
    suggestedEnding = '';
    editorForm.querySelectorAll('details[open]').forEach(details => { details.open = false; });
    if (resultEl) resultEl.hidden = true;
    if (labelInput) labelInput.value = '';
    if (tagsInput) tagsInput.value = '';
    if (expiresAtInput) expiresAtInput.value = '';
    editorForm.querySelectorAll('[data-shortlinks^="utm-"]').forEach(input => { input.value = ''; });
    if (createLinkButton) createLinkButton.textContent = 'Create link';
    const heading = document.getElementById('shortlinks-create-title');
    if (heading) heading.textContent = 'Create a link';
    slugInput.value = '';
    destinationInput.value = '';
    if (randomLengthInput) randomLengthInput.value = String(DEFAULT_RANDOM_LENGTH);
    if (expirationModeSelect) expirationModeSelect.value = 'permanent';
    if (expirationDurationValueInput) expirationDurationValueInput.value = String(DEFAULT_SET_DURATION_VALUE);
    if (expirationDurationUnitSelect) expirationDurationUnitSelect.value = DEFAULT_SET_DURATION_UNIT;
    if (slugModeSelect) slugModeSelect.value = 'random';
    if (slugInput) delete slugInput.dataset.autoSuggested;
    syncSlugModeState();
    syncCreateTimingVisibility();
    setEditorMeta('New short link');
    setStatus(editorStatusEl, '');
    markSessionDirty();
  }

  function getSetById(setId){
    const target = String(setId || '').trim();
    if (!target) return null;
    return allSets.find((item) => String(item?.setId || '').trim() === target) || null;
  }

  function sortSetsInMemory(){
    allSets.sort((a, b) => String(a?.title || '').localeCompare(String(b?.title || '')));
  }

  function getFilteredSets(){
    const query = String(setsFilterInput?.value || '').trim().toLowerCase();
    if (!query) return allSets.slice();
    return allSets.filter((item) => String(item?.title || '').toLowerCase().includes(query));
  }

  function syncSetDefaultTimingVisibility(){
    const mode = normalizeExpirationMode(setDefaultExpirationModeSelect?.value);
    if (setDefaultDurationFields) setDefaultDurationFields.hidden = mode !== 'temporary';
  }

  function syncBatchTimingVisibility(){
    const mode = normalizeExpirationMode(batchExpirationModeSelect?.value);
    if (batchDurationFields) batchDurationFields.hidden = mode !== 'temporary';
  }

  function syncBatchPreset(options = {}){
    const preset = String(batchPresetSelect?.value || 'standard').trim().toLowerCase();
    if (preset !== 'company-share') {
      syncBatchTimingVisibility();
      return;
    }
    if (batchExpirationModeSelect) batchExpirationModeSelect.value = 'temporary';
    if (batchDurationValueInput && !Number(batchDurationValueInput.value)) {
      batchDurationValueInput.value = String(DEFAULT_SET_DURATION_VALUE);
    }
    if (batchDurationUnitSelect && !batchDurationUnitSelect.value) {
      batchDurationUnitSelect.value = DEFAULT_SET_DURATION_UNIT;
    }
    const activeSet = getSetById(activeSetId);
    if (batchTitleInput && activeSet && batchTitleInput.value.trim() === String(activeSet.title || '').trim()) {
      batchTitleInput.value = '';
    }
    syncBatchTimingVisibility();
    if (options.focusCompany && batchCompanyInput) batchCompanyInput.focus({ preventScroll: true });
  }

  function createSetRow(entry = {}){
    if (!setRowsEl) return null;
    setRowCounter += 1;
    let rowId = entry.rowId || 'entry-' + setRowCounter;
    while (!entry.rowId && Array.from(setRowsEl.children).some(item => item.dataset.setRowId === rowId)) {
      setRowCounter += 1;
      rowId = 'entry-' + setRowCounter;
    }
    const labelId = `shortlinks-set-row-label-${setRowCounter}`;
    const destinationId = `shortlinks-set-row-destination-${setRowCounter}`;
    const enabledId = `shortlinks-set-row-enabled-${setRowCounter}`;

    const row = document.createElement('article');
    row.className = 'shortlinks-set-row';
    row.dataset.setRowId = rowId;
    row.managedTarget = entry.target?.id ? { ...entry.target } : null;

    const fields = document.createElement('div');
    fields.className = 'shortlinks-inline-grid shortlinks-set-row-grid';

    const labelField = document.createElement('div');
    labelField.className = 'form-field';
    const labelLabel = document.createElement('label');
    labelLabel.setAttribute('for', labelId);
    labelLabel.textContent = 'Label';
    const labelInput = document.createElement('input');
    labelInput.id = labelId;
    labelInput.type = 'text';
    labelInput.autocomplete = 'off';
    labelInput.spellcheck = false;
    labelInput.placeholder = 'Project portfolio';
    labelInput.value = String(entry.label || '');
    labelInput.dataset.setRowField = 'label';
    labelField.appendChild(labelLabel);
    labelField.appendChild(labelInput);

    const destinationField = document.createElement('div');
    destinationField.className = 'form-field';
    const destinationLabel = document.createElement('label');
    destinationLabel.setAttribute('for', destinationId);
    destinationLabel.textContent = 'Destination';
    const destinationEntry = document.createElement('input');
    destinationEntry.id = destinationId;
    destinationEntry.type = 'text';
    destinationEntry.autocomplete = 'off';
    destinationEntry.spellcheck = false;
    destinationEntry.placeholder = 'https://example.com or /portfolio';
    destinationEntry.value = String(entry.destination || '');
    destinationEntry.dataset.setRowField = 'destination';
    destinationField.appendChild(destinationLabel);
    destinationField.appendChild(destinationEntry);
    const targetInfo = document.createElement('small');
    targetInfo.id = destinationId + '-scope';
    targetInfo.dataset.setRowScope = '';
    targetInfo.className = 'shortlinks-row-scope';
    destinationEntry.setAttribute('aria-describedby', targetInfo.id);
    destinationField.appendChild(targetInfo);
    destinationEntry.addEventListener('input', () => {
      row.managedTarget = editedTarget(row.managedTarget, destinationEntry.value, templateEdition.value);
      refreshRowTarget(row, false);
    });

    fields.appendChild(labelField);
    fields.appendChild(destinationField);
    row.appendChild(fields);

    const actions = document.createElement('div');
    actions.className = 'shortlinks-action-row shortlinks-set-row-actions';

    const enabledWrap = document.createElement('label');
    enabledWrap.className = 'shortlinks-set-row-toggle';
    const enabledInput = document.createElement('input');
    enabledInput.id = enabledId;
    enabledInput.type = 'checkbox';
    enabledInput.checked = entry.enabled !== false;
    enabledInput.dataset.setRowField = 'enabled';
    enabledWrap.appendChild(enabledInput);
    enabledWrap.appendChild(document.createTextNode(' Include in generated batches'));
    enabledInput.addEventListener('change', () => refreshRowTarget(row));
    actions.appendChild(enabledWrap);

    const choose = document.createElement('button');
    choose.type = 'button';
    choose.className = 'btn-secondary';
    choose.textContent = 'Choose a website page';
    choose.setAttribute('aria-haspopup', 'dialog');
    choose.dataset.setRowPicker = '';
    choose.addEventListener('click', () => { void openDestinationPicker(row); });
    actions.appendChild(choose);
    const removeButton = document.createElement('button');
    removeButton.type = 'button';
    removeButton.className = 'btn-ghost';
    removeButton.textContent = 'Remove row';
    removeButton.addEventListener('click', () => {
      row.remove();
      markTemplateChanged();
      if (!setRowsEl.querySelector('[data-set-row-id]')) {
        const blank = createSetRow();
        if (blank) setRowsEl.appendChild(blank);
      }
    });
    actions.appendChild(removeButton);

    row.appendChild(actions);
    refreshRowTarget(row);
    return row;
  }

  function markTemplateChanged(){
    templateDirty = true;
    markSessionDirty();
    updateBatchPreview();
  }

  function refreshRowTarget(row, updateUrl = true){
    const input = row.querySelector('[data-set-row-field="destination"]');
    const info = row.querySelector('[data-set-row-scope]');
    const target = row.managedTarget;
    let problem = '';
    if (target) {
      const edition = editionOf(target, templateEdition.value);
      problem = editionProblem(target, templateEdition.value);
      const address = targetUrl(target, templateEdition.value);
      if (address && updateUrl) input.value = address;
      const scope = target.edition === 'inherit' ? 'Resume edition (' + EDITIONS[edition] + ')' : 'Fixed edition (' + EDITIONS[edition] + ')';
      info.textContent = problem || scope;
    } else {
      info.textContent = input.value.trim() ? 'Fixed URL' : '';
    }
    const invalid = !!problem && row.querySelector('[data-set-row-field="enabled"]').checked;
    info.dataset.tone = invalid ? 'error' : '';
    input.setCustomValidity(invalid ? problem : '');
    input.setAttribute('aria-invalid', String(invalid));
  }

  function refreshTemplateTargets(){
    setRowsEl?.querySelectorAll('[data-set-row-id]').forEach(row => refreshRowTarget(row));
    updateBatchPreview();
  }

  function updateBatchPreview(){
    if (!batchPreview || !setGenerateForm) return;
    const set = getSetById(activeSetId);
    const entries = (set?.entries || []).filter(entry => entry.enabled !== false);
    let invalid = !entries.length || templateDirty;
    batchPreview.replaceChildren();
    if (set && templateDirty) {
      batchPreview.textContent = 'Save your template changes to generate links.';
    } else if (set && entries.length) {
      const list = document.createElement('ul');
      list.setAttribute('aria-label', 'Destinations for this resume');
      entries.forEach(entry => {
        const item = document.createElement('li');
        const target = entry.target;
        let problem = target ? editionProblem(target, batchEdition.value) : '';
        let destination = '';
        if (target) destination = targetUrl(target, batchEdition.value);
        else {
          try {
            const url = new URL(entry.destination, 'https://www.danielshort.me');
            if (['http:', 'https:'].includes(url.protocol)) destination = url.href;
          } catch {}
          if (!destination) problem = 'Enter a valid website URL for this row.';
        }
        if (problem) {
          invalid = true;
          item.dataset.tone = 'error';
        }
        const name = document.createElement('strong');
        name.textContent = entry.label;
        const address = document.createElement('span');
        address.textContent = problem || destination;
        item.append(name, address);
        list.appendChild(item);
      });
      batchPreview.appendChild(list);
    }
    setGenerateForm.querySelector('[data-shortlinks="batch-generate"]').disabled = invalid || generatingBatch;
  }

  function renderSetRows(entries){
    if (!setRowsEl) return;
    setRowsEl.replaceChildren();
    const items = Array.isArray(entries) && entries.length ? entries : [{}];
    items.forEach((entry) => {
      const row = createSetRow(entry);
      if (row) setRowsEl.appendChild(row);
    });
  }

  function collectSetEntries(){
    if (!setRowsEl) return [];
    return [...setRowsEl.querySelectorAll('[data-set-row-id]')]
      .map((row, index) => ({
        rowId: String(row.dataset.setRowId || `entry-${index + 1}`),
        label: String(row.querySelector('[data-set-row-field="label"]')?.value || '').trim(),
        destination: String(row.querySelector('[data-set-row-field="destination"]')?.value || '').trim(),
        enabled: !!row.querySelector('[data-set-row-field="enabled"]')?.checked,
        ...(row.managedTarget ? { target: { ...row.managedTarget } } : {})
      }))
      .filter((entry) => entry.label && entry.destination);
  }

  function resetSetEditor(options = {}){
    activeSetId = '';
    templateDirty = false;
    templateEdition.value = 'personal';
    batchEdition.value = templateEdition.value;
    if (setTitleInput) setTitleInput.value = '';
    if (setDefaultRandomLengthInput) setDefaultRandomLengthInput.value = String(DEFAULT_RANDOM_LENGTH);
    if (setDefaultExpirationModeSelect) setDefaultExpirationModeSelect.value = 'permanent';
    if (setDefaultDurationValueInput) setDefaultDurationValueInput.value = String(DEFAULT_SET_DURATION_VALUE);
    if (setDefaultDurationUnitSelect) setDefaultDurationUnitSelect.value = DEFAULT_SET_DURATION_UNIT;
    if (batchTitleInput) batchTitleInput.value = '';
    if (batchPresetSelect) batchPresetSelect.value = 'standard';
    if (batchCompanyInput) batchCompanyInput.value = '';
    if (batchRoleInput) batchRoleInput.value = '';
    if (batchRandomLengthInput) batchRandomLengthInput.value = String(DEFAULT_RANDOM_LENGTH);
    if (batchExpirationModeSelect) batchExpirationModeSelect.value = 'permanent';
    if (batchDurationValueInput) batchDurationValueInput.value = String(DEFAULT_SET_DURATION_VALUE);
    if (batchDurationUnitSelect) batchDurationUnitSelect.value = DEFAULT_SET_DURATION_UNIT;
    if (setDeleteButton) setDeleteButton.disabled = true;
    renderSetRows([{}]);
    updateBatchPreview();
    syncSetDefaultTimingVisibility();
    syncBatchTimingVisibility();
    renderSetLibrary();
    clearBatchResults();
    setStatus(batchStatusEl, '');
    if (!options.keepStatus) setStatus(setEditorStatusEl, '');
  }

  function populateSetEditor(setRecord){
    const item = setRecord && typeof setRecord === 'object' ? setRecord : null;
    if (!item) {
      resetSetEditor();
      return;
    }
    activeSetId = String(item.setId || '').trim();
    templateDirty = false;
    templateEdition.value = EDITIONS[item.defaultEdition] ? item.defaultEdition : 'personal';
    batchEdition.value = templateEdition.value;
    if (setTitleInput) setTitleInput.value = String(item.title || '');
    if (setDefaultRandomLengthInput) setDefaultRandomLengthInput.value = String(clampRandomLength(item.defaultRandomLength, DEFAULT_RANDOM_LENGTH));
    if (setDefaultExpirationModeSelect) setDefaultExpirationModeSelect.value = normalizeExpirationMode(item.defaultExpirationMode);
    if (setDefaultDurationValueInput) setDefaultDurationValueInput.value = String(normalizeDurationValue(item.defaultDurationValue, DEFAULT_SET_DURATION_VALUE));
    if (setDefaultDurationUnitSelect) setDefaultDurationUnitSelect.value = normalizeDurationUnit(item.defaultDurationUnit);
    if (batchTitleInput) batchTitleInput.value = String(item.title || '');
    if (batchPresetSelect) batchPresetSelect.value = 'standard';
    if (batchCompanyInput) batchCompanyInput.value = '';
    if (batchRoleInput) batchRoleInput.value = '';
    if (batchRandomLengthInput) batchRandomLengthInput.value = String(clampRandomLength(item.defaultRandomLength, DEFAULT_RANDOM_LENGTH));
    if (batchExpirationModeSelect) batchExpirationModeSelect.value = normalizeExpirationMode(item.defaultExpirationMode);
    if (batchDurationValueInput) batchDurationValueInput.value = String(normalizeDurationValue(item.defaultDurationValue, DEFAULT_SET_DURATION_VALUE));
    if (batchDurationUnitSelect) batchDurationUnitSelect.value = normalizeDurationUnit(item.defaultDurationUnit);
    if (setDeleteButton) setDeleteButton.disabled = false;
    renderSetRows(item.entries);
    updateBatchPreview();
    if (item.entries?.some(entry => entry.target)) void loadEditionCatalog().catch(() => {});
    syncSetDefaultTimingVisibility();
    syncBatchTimingVisibility();
    renderSetLibrary();
    clearBatchResults();
    setStatus(batchStatusEl, '');
    setStatus(setEditorStatusEl, `Editing template "${item.title}".`, 'success');
  }

  function renderSetLibrary(){
    if (!setsListEl) return;
    setsListEl.replaceChildren();

    const sets = getFilteredSets();
    const query = String(setsFilterInput?.value || '').trim();
    if (!sets.length) {
      const empty = document.createElement('p');
      empty.className = 'shortlinks-empty shortlinks-empty-state';
      empty.textContent = query ? `No templates match "${query}".` : 'No templates saved yet.';
      setsListEl.appendChild(empty);
      return;
    }

    sets.forEach((item) => {
      const card = document.createElement('article');
      card.className = 'shortlinks-item shortlinks-set-item';
      if (String(item.setId || '') === activeSetId) card.classList.add('shortlinks-set-item-active');

      const head = document.createElement('div');
      head.className = 'shortlinks-item-head';

      const titleWrap = document.createElement('div');
      titleWrap.className = 'shortlinks-item-title';
      const title = document.createElement('p');
      title.className = 'shortlinks-project-name';
      title.textContent = item.title || 'Untitled template';
      titleWrap.appendChild(title);

      const meta = document.createElement('div');
      meta.className = 'shortlinks-item-meta';
      const linksPill = document.createElement('span');
      linksPill.className = 'tool-pill';
      linksPill.textContent = `${Array.isArray(item.entries) ? item.entries.length : 0} URLs`;
      meta.appendChild(linksPill);

      const lengthPill = document.createElement('span');
      lengthPill.className = 'tool-pill shortlinks-click-pill-muted';
      lengthPill.textContent = `${clampRandomLength(item.defaultRandomLength, DEFAULT_RANDOM_LENGTH)} chars`;
      meta.appendChild(lengthPill);

      const expiryPill = document.createElement('span');
      expiryPill.className = 'tool-pill shortlinks-click-pill-muted';
      expiryPill.textContent = normalizeExpirationMode(item.defaultExpirationMode) === 'temporary'
        ? `Default ${normalizeDurationValue(item.defaultDurationValue, DEFAULT_SET_DURATION_VALUE)} ${normalizeDurationUnit(item.defaultDurationUnit)}`
        : 'Permanent';
      meta.appendChild(expiryPill);

      titleWrap.appendChild(meta);

      const actions = document.createElement('div');
      actions.className = 'shortlinks-actions shortlinks-inline-actions';
      const loadButton = document.createElement('button');
      loadButton.type = 'button';
      loadButton.className = 'btn-secondary';
      loadButton.textContent = String(item.setId || '') === activeSetId ? 'Selected' : 'Use';
      loadButton.disabled = String(item.setId || '') === activeSetId;
      loadButton.addEventListener('click', () => {
        populateSetEditor(item);
      });
      actions.appendChild(loadButton);

      head.appendChild(titleWrap);
      head.appendChild(actions);
      card.appendChild(head);

      const note = document.createElement('p');
      note.className = 'shortlinks-panel-lead';
      note.textContent = `Updated ${formatTimestamp(item.updatedAt) || 'recently'}`;
      card.appendChild(note);

      setsListEl.appendChild(card);
    });
  }

  function renderActivityChoices(extraId, extraTitle){
    if (!activityPanel) return;
    const options = new Map();
    const newest = allLinks.filter(link => link.batchId).sort((a, b) => String(b.createdAt).localeCompare(String(a.createdAt)));
    newest.forEach(link => {
      if (options.has(link.batchId)) return;
      const label = [link.batchTitle || link.templateTitle || 'Resume', formatTimestamp(link.createdAt), link.batchId.slice(-6)].filter(Boolean).join(' · ');
      options.set(link.batchId, label);
    });
    if (extraId && !options.has(extraId)) options.set(extraId, extraTitle || extraId);
    if (activityBatchId && !options.has(activityBatchId)) options.set(activityBatchId, activityBatchId);
    activityBatches.replaceChildren(new Option('Choose a generated resume', ''));
    options.forEach((label, id) => activityBatches.add(new Option(label, id)));
    activityBatches.value = activityBatchId;
    activityPanel.hidden = !options.size || !hasWorkspaceAccess();
    activityPanel.querySelector('[data-shortlinks="activity-refresh"]').disabled = !activityBatchId;
  }

  function viewBatchActivity(id, title){
    activityBatchId = id;
    const url = new URL(location.href);
    if (id) url.searchParams.set('batch', id);
    else url.searchParams.delete('batch');
    window.history.replaceState(window.history.state, '', url);
    renderActivityChoices(id, title);
    void refreshBatchActivity();
    if (id) activityPanel.querySelector('h3').focus();
  }

  async function refreshBatchActivity(){
    const request = ++activityRequest;
    activityLinks.replaceChildren();
    setStatus(activityStatus, '');
    if (!activityBatchId || !hasWorkspaceAccess()) return;
    setStatus(activityStatus, 'Loading resume activity…');
    try {
      const data = await api('/api/short-links?batchId=' + encodeURIComponent(activityBatchId));
      if (request !== activityRequest || workspaceDisposed) return;
      const list = document.createElement('ul');
      list.className = 'shortlinks-resume-links';
      (data.links || []).filter(link => link.batchId === activityBatchId).forEach(link => {
        const item = document.createElement('li');
        const label = document.createElement('strong');
        label.textContent = (link.label || link.slug) + ' · ' + buildShortUrl(link.slug);
        const address = document.createElement('span');
        address.textContent = link.destination;
        const count = document.createElement('span');
        const clicks = Number(link.clicks) || 0;
        const latest = link.lastClickedAt ? 'Last clicked ' + formatTimestamp(link.lastClickedAt)
          : (clicks ? 'Latest time unavailable' : 'Never opened');
        count.textContent = formatCount(clicks) + (clicks === 1 ? ' click' : ' clicks') + ' · ' + latest;
        item.append(label, address, count);
        list.appendChild(item);
      });
      activityLinks.appendChild(list);
      setStatus(activityStatus, list.children.length ? '' : 'No links in this resume.');
    } catch (error) {
      if (request === activityRequest) setStatus(activityStatus, error.message || 'Unable to load resume activity.', 'error');
    }
  }

  function clearBatchResults(){
    if (!batchResultsEl) return;
    batchResultsEl.replaceChildren();
  }

  function buildBatchCopyText(links){
    return (Array.isArray(links) ? links : [])
      .map((link) => {
        const label = String(link?.label || '').trim();
        const url = String(link?.shortUrl || '').trim();
        return label && url ? `${label}: ${url}` : url;
      })
      .filter(Boolean)
      .join('\n');
  }

  function renderBatchResults(payload){
    if (!batchResultsEl) return;
    batchResultsEl.replaceChildren();

    const links = Array.isArray(payload?.links) ? payload.links : [];
    if (!links.length) return;

    const head = document.createElement('div');
    head.className = 'shortlinks-card-head shortlinks-card-head-tight';

    const copy = document.createElement('div');
    copy.className = 'shortlinks-card-copy';
    const kicker = document.createElement('p');
    kicker.className = 'shortlinks-kicker';
    kicker.textContent = 'Generated set';
    const title = document.createElement('h3');
    title.className = 'shortlinks-output-title';
    title.textContent = payload?.batch?.batchTitle || 'Generated links';
    const subtitle = document.createElement('p');
    subtitle.className = 'shortlinks-output-meta';
    subtitle.textContent = payload?.batch?.permanent
      ? 'Permanent links'
      : `Expires ${payload?.batch?.expiresAt ? new Date(Number(payload.batch.expiresAt) * 1000).toLocaleString() : ''}`;
    copy.appendChild(kicker);
    copy.appendChild(title);
    copy.appendChild(subtitle);

    const actions = document.createElement('div');
    actions.className = 'shortlinks-action-row';
    const copyAllButton = document.createElement('button');
    copyAllButton.type = 'button';
    copyAllButton.className = 'btn-secondary';
    copyAllButton.textContent = 'Copy all';
    copyAllButton.addEventListener('click', async () => {
      await copyTextToClipboard({
        text: buildBatchCopyText(links),
        button: copyAllButton,
        statusTarget: batchStatusEl,
        successMessage: 'Copied all generated short links.'
      });
    });
    actions.appendChild(copyAllButton);
    if (payload.batch?.batchId) {
      const view = makeLinkAction('View this resume’s activity', () => {
        viewBatchActivity(payload.batch.batchId, payload.batch.batchTitle);
      });
      actions.appendChild(view);
    }

    head.appendChild(copy);
    head.appendChild(actions);
    batchResultsEl.appendChild(head);

    const wrap = document.createElement('div');
    wrap.className = 'shortlinks-table-wrap';
    const table = document.createElement('table');
    table.className = 'shortlinks-table';

    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    ['Label', 'Short URL', 'Destination'].forEach((label) => {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = label;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    links.forEach((link) => {
      const row = document.createElement('tr');

      const labelCell = document.createElement('td');
      labelCell.textContent = String(link?.label || '');

      const shortCell = document.createElement('td');
      const shortAnchor = document.createElement('a');
      shortAnchor.className = 'shortlinks-table-destination';
      shortAnchor.href = String(link?.shortUrl || '');
      shortAnchor.target = '_blank';
      shortAnchor.rel = 'noopener noreferrer';
      shortAnchor.textContent = String(link?.shortUrl || '');
      shortCell.appendChild(shortAnchor);

      const destinationCell = document.createElement('td');
      const destinationAnchor = document.createElement('a');
      destinationAnchor.className = 'shortlinks-table-destination';
      destinationAnchor.href = String(link?.destination || '');
      destinationAnchor.target = '_blank';
      destinationAnchor.rel = 'noopener noreferrer';
      destinationAnchor.textContent = String(link?.destination || '');
      destinationCell.appendChild(destinationAnchor);

      row.appendChild(labelCell);
      row.appendChild(shortCell);
      row.appendChild(destinationCell);
      tbody.appendChild(row);
    });

    table.appendChild(tbody);
    wrap.appendChild(table);
    batchResultsEl.appendChild(wrap);
  }

  async function refreshSets(options = {}){
    if (!setsListEl) return;
    const epoch = workspaceEpoch;
    const preserveSelection = options.preserveSelection !== false;
    const preferredSetId = String(options.preferredSetId || '').trim();
    if (!hasWorkspaceAccess()) {
      allSets = [];
      renderSetLibrary();
      if (!options.silent) setStatus(setsStatusEl, 'Admin token required.', 'error');
      resetSetEditor({ keepStatus: true });
      return;
    }

    setStatus(setsStatusEl, 'Loading templates…');
    try {
      const data = await api('/api/short-links/sets', { method: 'GET' });
      if (epoch !== workspaceEpoch) return;
      allSets = Array.isArray(data?.sets) ? data.sets.slice() : [];
      sortSetsInMemory();

      const nextId = preferredSetId
        || (preserveSelection && getSetById(activeSetId) ? activeSetId : '')
        || (allSets[0] && allSets[0].setId ? String(allSets[0].setId) : '');

      renderSetLibrary();
      if (!options.preserveDraft || (!templateDirty && !pickerRow)) {
        if (nextId) {
          const next = getSetById(nextId);
          if (next) populateSetEditor(next);
        } else {
          resetSetEditor({ keepStatus: true });
        }
      }
      setStatus(setsStatusEl, `Loaded ${allSets.length} template(s).`, 'success');
    } catch (err) {
      if (epoch !== workspaceEpoch) return;
      allSets = [];
      renderSetLibrary();
      resetSetEditor({ keepStatus: true });
      setStatus(setsStatusEl, err.message || 'Unable to load templates.', 'error');
    }
  }

  function buildSetEditorPayload(){
    const title = String(setTitleInput?.value || '').trim();
    const defaultRandomLength = clampRandomLength(setDefaultRandomLengthInput?.value, DEFAULT_RANDOM_LENGTH);
    const defaultExpirationMode = normalizeExpirationMode(setDefaultExpirationModeSelect?.value);
    const payload = {
      title,
      defaultEdition: templateEdition.value,
      defaultRandomLength,
      defaultExpirationMode,
      defaultDurationValue: normalizeDurationValue(setDefaultDurationValueInput?.value, DEFAULT_SET_DURATION_VALUE),
      defaultDurationUnit: normalizeDurationUnit(setDefaultDurationUnitSelect?.value),
      entries: collectSetEntries()
    };
    return payload;
  }

  async function saveSetFromEditor(){
    if (!requireToken(setEditorStatusEl)) return;
    if (!setEditorForm) return;
    if (!setEditorForm.reportValidity()) return;
    for (const row of setRowsEl.querySelectorAll('[data-set-row-id]')) {
      const label = row.querySelector('[data-set-row-field="label"]');
      const url = row.querySelector('[data-set-row-field="destination"]');
      if (!!label.value.trim() !== !!url.value.trim()) {
        setStatus(setEditorStatusEl, 'Give each URL row a label and a destination.', 'error');
        (label.value.trim() ? url : label).focus();
        return;
      }
    }
    const payload = buildSetEditorPayload();
    if (!payload.title) {
      setStatus(setEditorStatusEl, 'Template title is required.', 'error');
      return;
    }
    if (!Array.isArray(payload.entries) || payload.entries.length === 0) {
      setStatus(setEditorStatusEl, 'Add at least one complete URL row before saving.', 'error');
      return;
    }

    setStatus(setEditorStatusEl, activeSetId ? 'Saving template…' : 'Creating template…');
    try {
      const endpoint = activeSetId
        ? `/api/short-links/sets/${encodeURIComponent(activeSetId)}`
        : '/api/short-links/sets';
      const method = activeSetId ? 'PATCH' : 'POST';
      const data = await api(endpoint, {
        method,
        body: JSON.stringify(payload)
      });
      const savedSet = data?.set || null;
      if (savedSet?.setId) {
        await refreshSets({ preserveSelection: false, preferredSetId: savedSet.setId, silent: true });
      } else {
        await refreshSets({ preserveSelection: true, silent: true });
      }
      setStatus(setEditorStatusEl, `Saved template "${savedSet?.title || payload.title}".`, 'success');
      markSessionDirty();
    } catch (err) {
      setStatus(setEditorStatusEl, err.message || 'Unable to save template.', 'error');
    }
  }

  async function deleteActiveSet(){
    if (!requireToken(setEditorStatusEl)) return;
    if (!activeSetId) {
      setStatus(setEditorStatusEl, 'Select a template first.', 'error');
      return;
    }
    const current = getSetById(activeSetId);
    const ok = window.confirm(`Delete template "${current?.title || activeSetId}"?`);
    if (!ok) return;
    try {
      await api(`/api/short-links/sets/${encodeURIComponent(activeSetId)}`, { method: 'DELETE' });
      const deletedId = activeSetId;
      resetSetEditor({ keepStatus: true });
      await refreshSets({ preserveSelection: false, silent: true });
      setStatus(setEditorStatusEl, `Deleted template "${current?.title || deletedId}".`, 'success');
      markSessionDirty();
    } catch (err) {
      setStatus(setEditorStatusEl, err.message || 'Unable to delete template.', 'error');
    }
  }

  async function generateBatchFromEditor(){
    if (!requireToken(batchStatusEl)) return;
    if (generatingBatch) return;
    if (!activeSetId) {
      setStatus(batchStatusEl, 'Select a template before generating links.', 'error');
      return;
    }

    const preset = String(batchPresetSelect?.value || 'standard').trim().toLowerCase();
    const company = String(batchCompanyInput?.value || '').trim();
    const title = String(batchRoleInput?.value || '').trim();
    const isCompanyShare = preset === 'company-share' || Boolean(company || title);
    if (isCompanyShare && (!company || !title)) {
      setStatus(batchStatusEl, 'Company shares require both a company and role.', 'error');
      return;
    }

    if (templateDirty) {
      setStatus(batchStatusEl, 'Save your template changes to generate links.', 'error');
      return;
    }
    const saved = getSetById(activeSetId);
    const invalid = saved?.entries?.find(entry => entry.enabled !== false && entry.target && editionProblem(entry.target, batchEdition.value));
    if (invalid) {
      setStatus(batchStatusEl, invalid.label + ' · ' + editionProblem(invalid.target, batchEdition.value), 'error');
      return;
    }
    const payload = {
      edition: batchEdition.value,
      batchTitle: String(batchTitleInput?.value || '').trim(),
      randomLength: clampRandomLength(batchRandomLengthInput?.value, DEFAULT_RANDOM_LENGTH),
      expirationMode: normalizeExpirationMode(batchExpirationModeSelect?.value),
      durationValue: normalizeDurationValue(batchDurationValueInput?.value, DEFAULT_SET_DURATION_VALUE),
      durationUnit: normalizeDurationUnit(batchDurationUnitSelect?.value),
      context: isCompanyShare ? {
        type: 'company-share',
        company,
        title
      } : {}
    };

    const setId = activeSetId;
    const epoch = workspaceEpoch;
    generatingBatch = true;
    updateBatchPreview();
    setStatus(batchStatusEl, 'Generating short links…');
    try {
      const input = JSON.stringify([setId, saved?.updatedAt, payload]);
      payload.requestId = await generationId(input);
      if (workspaceDisposed || epoch !== workspaceEpoch) return;
      const data = await api(`/api/short-links/sets/${encodeURIComponent(setId)}/generate`, {
        method: 'POST',
        body: JSON.stringify(payload)
      });
      if (epoch !== workspaceEpoch || workspaceDisposed) return;
      clearPendingGeneration();
      if (setId !== activeSetId) {
        await refreshLinks();
        return;
      }
      renderBatchResults(data);
      setStatus(batchStatusEl, `Generated ${Array.isArray(data?.links) ? data.links.length : 0} short link(s).`, 'success');
      await refreshLinks();
      markSessionDirty();
    } catch (err) {
      if (epoch === workspaceEpoch && setId === activeSetId) {
        setStatus(batchStatusEl, err.message || 'Unable to generate short links. Retry to recover this batch.', 'error');
      }
    } finally {
      if (epoch === workspaceEpoch) {
        generatingBatch = false;
        updateBatchPreview();
      }
    }
  }

  async function generationId(input){
    const epoch = workspaceEpoch;
    const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(input));
    if (workspaceDisposed || epoch !== workspaceEpoch) return '';
    const signature = Array.from(new Uint8Array(bytes), byte => byte.toString(16).padStart(2, '0')).join('');
    if (!pendingGeneration) {
      try { pendingGeneration = JSON.parse(sessionTokenStorage?.getItem(PENDING_GENERATION_KEY) || 'null'); } catch {}
    }
    if (pendingGeneration?.signature !== signature || !pendingGeneration.id) {
      pendingGeneration = { signature, id: crypto.randomUUID() };
      try { sessionTokenStorage?.setItem(PENDING_GENERATION_KEY, JSON.stringify(pendingGeneration)); } catch {}
    }
    return pendingGeneration.id;
  }

  function clearPendingGeneration(){
    pendingGeneration = null;
    try { sessionTokenStorage?.removeItem(PENDING_GENERATION_KEY); } catch {}
  }

  authForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    const token = tokenInput.value.trim();
    if (!token) {
      if (getSavedToken()) {
        setStatus(statusEl, 'Token already stored. Paste a token to replace, or click "Forget token".', 'success');
      } else {
        setStatus(statusEl, 'Paste your admin token to unlock this dashboard.', 'error');
      }
      return;
    }
    const remember = !!(rememberTokenInput && rememberTokenInput.checked);
    saveToken(token, remember);
    updateAccessMeta();
    tokenInput.value = '';
    setStatus(statusEl, remember ? 'Token remembered. Loading links...' : 'Token saved for this session. Loading links...');
    if (accessCard) accessCard.classList.remove('is-attention');
    const accountMenu = authForm.closest('.shortlinks-account-menu');
    if (accountMenu) accountMenu.open = false;
    setActiveMode(getInitialMode(), { initial: true });
    await refreshWorkspaceAccess();
  });

  refreshButton.addEventListener('click', async () => {
    if (!hasWorkspaceAccess()) {
      setStatus(statusEl, 'Admin token required.', 'error');
      setStatus(listStatusEl, 'Admin token required.', 'error');
      revealAccessCard({ focusInput: true });
      return;
    }
    if (document.body.dataset.shortlinksMode === 'resumes') {
      await resumeWorkspace?.refresh();
      return;
    }
    await refreshLinks();
    await refreshSets({ preserveSelection: true, silent: true });
  });

  if (projectsRefreshButton) {
    projectsRefreshButton.addEventListener('click', () => {
      if (!requireToken(projectsStatusEl)) return;
      refreshLinks();
    });
  }

  if (projectsEnsureButton) {
    projectsEnsureButton.addEventListener('click', () => {
      void ensureProjectLinks({ includeMismatched: true, silent: false });
    });
  }

  if (projectsShortcutModeSelect) {
    projectsShortcutModeSelect.addEventListener('change', () => {
      const mode = saveProjectShortcutMode(projectsShortcutModeSelect.value);
      projectsShortcutModeSelect.value = mode;
      rebuildProjectCatalog();
      renderProjectLinks();
      setStatus(projectsStatusEl, `Showing ${getProjectShortcutConfig(mode).label.toLowerCase()} project shortcuts.`, 'success');
    });
  }

  if (healthButton) {
    healthButton.addEventListener('click', () => {
      if (!hasWorkspaceAccess()) {
        setStatus(healthStatusEl, 'Admin token required.', 'error');
        revealAccessCard({ focusInput: true });
        return;
      }
      refreshHealth();
    });
  }

  if (forgetButton) {
    forgetButton.addEventListener('click', () => {
      saveToken('');
      updateAccessMeta();
      tokenInput.value = '';
      linksLoaded = false;
      allLinks = [];
      clearList();
      visibleLinksCount = 0;
      setStatus(statusEl, 'Token forgotten on this device.', 'success');
      setStatus(healthStatusEl, '');
      setStatus(listStatusEl, '');
      setStatus(setsStatusEl, '');
      setCount(0, 0);
      revealAccessCard({ focusInput: true });
      renderProjectLinks();
      allSets = [];
      renderSetLibrary();
      resetSetEditor({ keepStatus: true });
    });
  }

  clearButton.addEventListener('click', () => {
    if (editingLink) openEditorForLink(editingLink);
    else {
      clearEditor();
      destinationInput.focus();
    }
  });

  if (editorCloseButton) {
    editorCloseButton.addEventListener('click', () => {
      closeEditorOverlay({ restoreFocus: true });
    });
  }

  if (editorPanelEl) {
    editorPanelEl.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (createLinkButton?.dataset.saving === 'true') return;
        if (pendingDestinationChange) {
          cancelDestinationReview();
          destinationInput.focus();
          return;
        }
        closeEditorOverlay({ restoreFocus: true });
        return;
      }
      if (event.key !== 'Tab') return;
      const focusable = Array.from(editorPanelEl.querySelectorAll('button, input, select, textarea, summary, a[href], [tabindex]:not([tabindex="-1"])'))
        .filter((control) => !control.disabled && control.getClientRects().length > 0);
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    });
  }

  if (destinationPickerOpen && destinationModal) {
    destinationPickerOpen.addEventListener('click', () => {
      openDestinationPicker();
    });
  }

  if (destinationModalClose) {
    destinationModalClose.addEventListener('click', () => {
      closeDestinationPicker();
    });
  }

  if (destinationModal) {
    destinationModal.addEventListener('click', (event) => {
      if (event.target === destinationModal) closeDestinationPicker();
    });
    destinationModal.addEventListener('keydown', event => {
      if (event.key !== 'Tab') return;
      const controls = destinationModal.querySelectorAll('button:not(:disabled), select:not(:disabled), input:not(:disabled)');
      const edge = event.shiftKey ? controls[0] : controls[controls.length - 1];
      if (document.activeElement === edge) {
        event.preventDefault();
        (event.shiftKey ? controls[controls.length - 1] : controls[0]).focus();
      }
    });
  }

  if (destinationSearch) {
    destinationSearch.addEventListener('input', () => {
      renderDestinations();
    });
  }

  if (destinationAudienceSelect) {
    destinationAudienceSelect.addEventListener('change', () => {
      renderDestinations();
    });
  }

  if (clicksModalClose) {
    clicksModalClose.addEventListener('click', () => {
      closeClicksModal();
    });
  }

  if (clicksRefreshButton) {
    clicksRefreshButton.addEventListener('click', () => {
      if (!activeClicksSlug) {
        setStatus(clicksStatusEl, 'No link selected.', 'error');
        return;
      }
      refreshClickHistory(activeClicksSlug);
    });
  }

  if (clicksModal) {
    clicksModal.addEventListener('click', (event) => {
      if (event.target === clicksModal) closeClicksModal();
    });
  }

  if (temporaryModalClose) {
    temporaryModalClose.addEventListener('click', () => {
      closeTemporaryModal();
    });
  }

  if (temporaryCancel) {
    temporaryCancel.addEventListener('click', () => {
      closeTemporaryModal();
    });
  }

  if (temporaryModal) {
    temporaryModal.addEventListener('click', (event) => {
      if (event.target === temporaryModal) closeTemporaryModal();
    });
  }

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    document.querySelectorAll('.shortlinks-menu[open]').forEach((menu) => {
      menu.open = false;
    });
    if (temporaryModal && temporaryModal.classList.contains('active')) {
      closeTemporaryModal();
      return;
    }
    if (destinationModal && destinationModal.classList.contains('active')) {
      closeDestinationPicker();
      return;
    }
    if (clicksModal && clicksModal.classList.contains('active')) {
      closeClicksModal();
    }
  });

  document.addEventListener('click', (event) => {
    document.querySelectorAll('.shortlinks-menu[open]').forEach((menu) => {
      if (!menu.contains(event.target)) menu.open = false;
    });
  });

  function requireToken(target){
    if (hasWorkspaceAccess()) return true;
    setStatus(target || editorStatusEl, 'Sign in with an authorized account or connect workspace access to create and manage links.', 'error');
    revealAccessCard({ focusInput: true });
    return false;
  }

  async function handleCreateLink(){
    if (!requireToken(editorStatusEl)) return;
    const payload = getEditorPayload();
    if (!payload) return;
    const expiration = getCreateExpirationConfig();
    if (!expiration) return;
    if (editingLink && payload.destination !== editingLink.destination) {
      showDestinationReview({ ...payload, ...expiration });
      return;
    }
    await createOrUpdateLink({ ...payload, ...expiration });
  }

  async function handleGetPermanent(){
    if (!requireToken(editorStatusEl)) return;
    const payload = getEditorPayload();
    if (!payload) return;
    await createOrUpdateLink(Object.assign({}, payload, { permanent: true, expiresAt: 0 }));
  }

  function handleGetTemporary(){
    if (!requireToken(editorStatusEl)) return;
    const payload = getEditorPayload();
    if (!payload) return;
    openTemporaryModal(payload);
  }

  function unitToSeconds(unit){
    switch (String(unit || '').toLowerCase()) {
      case 'minutes':
        return 60;
      case 'hours':
        return 60 * 60;
      case 'days':
        return 60 * 60 * 24;
      case 'weeks':
        return 60 * 60 * 24 * 7;
      default:
        return 0;
    }
  }

  function setTemporaryBusy(isBusy){
    const busy = !!isBusy;
    const controls = [
      temporaryValueInput,
      temporaryUnitSelect,
      temporaryCancel,
      temporaryModalClose
    ];
    if (temporaryForm) {
      const submitButton = temporaryForm.querySelector('button[type="submit"]');
      if (submitButton) controls.push(submitButton);
    }
    controls.forEach(control => {
      if (!control) return;
      control.disabled = busy;
    });
  }

  async function submitTemporary(event){
    event.preventDefault();
    if (!requireToken(temporaryStatusEl)) return;
    if (!pendingTemporaryPayload) {
      setStatus(temporaryStatusEl, 'Missing link details. Close this dialog and try again.', 'error');
      return;
    }

    const rawValue = temporaryValueInput ? Number(temporaryValueInput.value) : NaN;
    const value = Number.isFinite(rawValue) ? Math.floor(rawValue) : NaN;
    if (!Number.isFinite(value) || value <= 0) {
      setStatus(temporaryStatusEl, 'Enter a duration greater than 0.', 'error');
      return;
    }

    const unit = temporaryUnitSelect ? String(temporaryUnitSelect.value) : '';
    const unitSeconds = unitToSeconds(unit);
    if (!unitSeconds) {
      setStatus(temporaryStatusEl, 'Select a valid duration unit.', 'error');
      return;
    }

    const seconds = value * unitSeconds;
    const maxSeconds = 60 * 60 * 24 * 366;
    if (!Number.isFinite(seconds) || seconds > maxSeconds) {
      setStatus(temporaryStatusEl, 'Duration too long (max 1 year).', 'error');
      return;
    }

    const expiresAt = Math.floor(Date.now() / 1000) + seconds;
    setTemporaryBusy(true);
    try {
      const shortUrl = await createOrUpdateLink(Object.assign({}, pendingTemporaryPayload, {
        permanent: false,
        expiresAt,
        statusEl: temporaryStatusEl
      }));
      if (shortUrl) closeTemporaryModal();
    } finally {
      setTemporaryBusy(false);
    }
  }

  if (getPermanentButton) {
    getPermanentButton.addEventListener('click', () => {
      void handleGetPermanent();
    });
  }

  if (getTemporaryButton) {
    getTemporaryButton.addEventListener('click', () => {
      handleGetTemporary();
    });
  }

  editorForm.addEventListener('submit', (event) => {
    event.preventDefault();
    void handleCreateLink();
  });

  if (temporaryForm) {
    temporaryForm.addEventListener('submit', submitTemporary);
  }

  const resumeRoot = document.querySelector('[data-resumes-root]');
  if (resumeRoot) {
    resumeWorkspace = window.ShortLinksResumes?.mount({
      root: resumeRoot, request: api, loadCatalog: loadEditionCatalog, pageUrl,
      drawQr: drawBasicQr, copy: copyTextToClipboard,
      hasAccess: hasWorkspaceAccess, getCredential: getWorkspaceCredential
    });
    if (!resumeWorkspace) resumeRoot.textContent = 'The resume workspace could not load. Reload this page to try again.';
  }
  let activeCredential = getWorkspaceCredential();
  updateAccessMeta();
  if (projectsShortcutModeSelect) {
    projectsShortcutModeSelect.value = getSavedProjectShortcutMode();
  }
  syncSlugModeState();
  syncCreateTimingVisibility();
  setActiveMode(getInitialMode(), { initial: true });
  setEditorMeta('New short link');
  syncExportControls();
  renderSavedViewOptions('');
  renderHealthStrip();
  updateSelectionControls();
  resetSetEditor({ keepStatus: true });
  async function refreshWorkspaceAccess(){
    if (workspaceDisposed || !editorForm.isConnected) return;
    if (accessRefreshPromise) return accessRefreshPromise;
    const epoch = workspaceEpoch;
    accessRefreshPromise = (async () => {
      if (!window.ToolsAuth && document.readyState === 'loading') {
        await new Promise(resolve => document.addEventListener('DOMContentLoaded', resolve, { once: true }));
      }
      await window.ToolsAuth?.ensureFreshAuth?.();
      if (epoch !== workspaceEpoch || !editorForm.isConnected) return;
      if (getWorkspaceCredential() !== activeCredential) {
        handleWorkspaceAccessChange();
        if (epoch !== workspaceEpoch) return;
      }
      updateAccessMeta();
      if (hasWorkspaceAccess()) {
        if (document.body.dataset.shortlinksMode === 'resumes') {
          resumeWorkspace?.activate();
          return;
        }
        await refreshLinks();
        if (epoch !== workspaceEpoch) return;
        await refreshSets({ preserveSelection: true, preserveDraft: true, silent: true });
      } else {
        linksLoaded = false;
        allLinks = [];

        renderDetailPanel(null);
        renderQrLibrary();
        clearList();

      }
    })().finally(() => { if (epoch === workspaceEpoch) accessRefreshPromise = null; });
    return accessRefreshPromise;
  }
  function handleWorkspaceAccessChange(){
    if (!editorForm.isConnected) return;
    const credential = getWorkspaceCredential();
    if (credential === activeCredential) return;
    const hadAccess = !!activeCredential;
    activeCredential = credential;
    if (!hadAccess) {
      void refreshWorkspaceAccess();
      return;
    }
    workspaceEpoch += 1;
    resumeWorkspace?.resetAccess();
    accessRefreshPromise = null;
    editionCatalog = null;
    editionCatalogRequest = null;
    activityRequest += 1;
    activityBatchId = '';
    activityBatches.replaceChildren();
    activityLinks.replaceChildren();
    setStatus(activityStatus, '');
    activityPanel.hidden = true;
    generatingBatch = false;
    clearPendingGeneration();
    if (destinationModal?.classList.contains('active')) closeDestinationPicker();
    analyticsContent?.replaceChildren();

    linksLoaded = false;
    allLinks = [];
    allSets = [];
    selectedSlugs.clear();
    linkHealth.clear();
    lastDestinationChange = null;
    pendingInitialDetailSlug = '';
    activeDetailSlug = '';
    const url = new URL(window.location.href);
    for (const key of ['batch', 'link', 'section', 'resume', 'view']) url.searchParams.delete(key);
    if (url.href !== window.location.href) window.history.replaceState(window.history.state, '', url);
    renderDetailPanel(null);
    clearList();
    renderQrLibrary();
    renderSetLibrary();
    clearEditor();
    closeEditorOverlay();
    closeClicksModal();
    closeTemporaryModal();
    resetSetEditor();
    updateAccessMeta();
    void refreshWorkspaceAccess();
  }
  document.querySelector('[data-shortlinks="sign-in"]')?.addEventListener('click', () => window.ToolsAuth?.signIn?.());
  document.querySelector('[data-shortlinks="connect-access"]')?.addEventListener('click', () => revealAccessCard({ focusInput: true }));
  document.addEventListener('tools:auth-changed', handleWorkspaceAccessChange);
  window.addEventListener('shortlinks:access-changed', handleWorkspaceAccessChange);
  window.addEventListener('storage', (event) => {
    if (event.key === STORAGE_KEY || event.key === null) handleWorkspaceAccessChange();
  });
  void refreshWorkspaceAccess();

  resultEl?.querySelector('[data-shortlinks="result-copy"]')?.addEventListener('click', (event) => {
    if (resultLink) void copyTextToClipboard({ text: buildShortUrl(resultLink.slug), button: event.currentTarget, statusTarget: resultEl.querySelector('[data-shortlinks="result-status"]'), successMessage: 'Link copied.' });
  });
  resultEl?.querySelector('[data-shortlinks="result-download"]')?.addEventListener('click', () => {
    if (resultLink) downloadQr(resultLink);
  });
  resultEl?.querySelector('[data-shortlinks="result-new"]')?.addEventListener('click', startNewLinkFromList);



  if (modeTabEls.length) {
    const orderedTabs = modeTabEls.slice();
    const getTabGroup = currentTab => orderedTabs.filter(tab => tab.closest('[role="tablist"]') === currentTab.closest('[role="tablist"]'));
    const focusModeTabByOffset = (currentTab, offset) => {
      const group = getTabGroup(currentTab);
      const currentIndex = group.indexOf(currentTab);
      if (currentIndex === -1) return;
      const nextIndex = (currentIndex + offset + group.length) % group.length;
      const nextTab = group[nextIndex];
      if (!nextTab) return;
      setActiveMode(nextTab.dataset.shortlinksMode, { focusTab: true });
    };

    const chooseMode = (tab) => {
      setActiveMode(tab.dataset.shortlinksMode);
      const menu = tab.closest('details');
      if (menu) {
        menu.open = false;
        menu.querySelector('summary')?.focus({ preventScroll: true });
      }
    };
    orderedTabs.forEach((tab) => {
      tab.addEventListener('click', () => chooseMode(tab));
      tab.addEventListener('keydown', (event) => {
        switch (event.key) {
          case 'ArrowLeft':
          case 'ArrowUp':
            event.preventDefault();
            focusModeTabByOffset(tab, -1);
            break;
          case 'ArrowRight':
          case 'ArrowDown':
            event.preventDefault();
            focusModeTabByOffset(tab, 1);
            break;
          case 'Home':
            event.preventDefault();
            setActiveMode(getTabGroup(tab)[0]?.dataset.shortlinksMode, { focusTab: true });
            break;
          case 'End':
            event.preventDefault();
            setActiveMode(getTabGroup(tab).slice(-1)[0]?.dataset.shortlinksMode, { focusTab: true });
            break;
          case 'Enter':
          case ' ':
            event.preventDefault();
            chooseMode(tab);
            break;
          default:
            break;
        }
      });
    });
  }

  if (filterInput) {
    filterInput.addEventListener('input', () => {
      if (savedViewSelect) savedViewSelect.value = '';
      if (deleteViewButton) deleteViewButton.disabled = true;
      applyFilterAndRender();
    });
  }

  [statusFilterSelect, sortSelect, densitySelect].forEach((control) => {
    if (!control) return;
    control.addEventListener('change', () => {
      if (savedViewSelect) savedViewSelect.value = '';
      if (deleteViewButton) deleteViewButton.disabled = true;
      applyFilterAndRender();
      markSessionDirty();
    });
  });

  if (savedViewSelect) {
    savedViewSelect.addEventListener('change', () => {
      if (savedViewSelect.value) applySavedView(savedViewSelect.value);
      if (deleteViewButton) deleteViewButton.disabled = !savedViewSelect.value;
    });
  }

  if (saveViewButton) {
    saveViewButton.addEventListener('click', () => {
      saveCurrentView();
    });
  }

  if (deleteViewButton) {
    deleteViewButton.addEventListener('click', () => {
      deleteCurrentView();
    });
  }

  if (selectVisibleInput) {
    selectVisibleInput.addEventListener('change', () => {
      const shouldSelect = selectVisibleInput.checked;
      visibleLinkSlugs.forEach((slug) => {
        if (shouldSelect) selectedSlugs.add(slug);
        else selectedSlugs.delete(slug);
      });
      applyFilterAndRender();
    });
  }

  if (clearSelectionButton) {
    clearSelectionButton.addEventListener('click', () => {
      selectedSlugs = new Set();
      applyFilterAndRender();
    });
  }

  if (testSelectedButton) {
    testSelectedButton.addEventListener('click', () => {
      void testSelectedLinks();
    });
  }

  if (exportViewButton) {
    exportViewButton.addEventListener('click', () => {
      exportCurrentView();
    });
  }

  if (newLinkFromListButton) {
    newLinkFromListButton.addEventListener('click', () => {
      startNewLinkFromList();
    });
  }

  if (slugModeSelect) {
    slugModeSelect.addEventListener('change', () => {
      syncSlugModeState();
      markSessionDirty();
    });
  }

  if (expirationModeSelect) {
    expirationModeSelect.addEventListener('change', () => {
      syncCreateTimingVisibility();
      markSessionDirty();
    });
  }

  if (destinationInput) {
    destinationInput.addEventListener('input', () => {
      if (editorTarget) editorTarget = editedTarget(editorTarget, destinationInput.value, 'personal');
      markSessionDirty();
    });
  }

  if (tableLayoutQuery) {
    const handleLayoutChange = () => applyFilterAndRender();
    if (typeof tableLayoutQuery.addEventListener === 'function') {
      tableLayoutQuery.addEventListener('change', handleLayoutChange);
    } else {
      tableLayoutQuery.addListener?.(handleLayoutChange);
    }
  }

  if (exportModeSelect) {
    exportModeSelect.addEventListener('change', () => {
      syncExportControls();
    });
  }

  if (exportClickLimitInput) {
    exportClickLimitInput.addEventListener('input', () => {
      updateAdminSummary();
    });
  }

  if (exportButton) {
    exportButton.addEventListener('click', () => {
      void handleExport();
    });
  }

  if (setsFilterInput) {
    setsFilterInput.addEventListener('input', () => {
      renderSetLibrary();
    });
  }

  if (setsRefreshButton) {
    setsRefreshButton.addEventListener('click', () => {
      void refreshSets({ preserveSelection: true });
    });
  }

  if (setsNewButton) {
    setsNewButton.addEventListener('click', () => {
      resetSetEditor();
      setStatus(setEditorStatusEl, 'Starting a new template.', 'success');
      markSessionDirty();
    });
  }

  if (setDefaultExpirationModeSelect) {
    setDefaultExpirationModeSelect.addEventListener('change', () => {
      syncSetDefaultTimingVisibility();
      markSessionDirty();
    });
  }

  if (batchExpirationModeSelect) {
    batchExpirationModeSelect.addEventListener('change', () => {
      syncBatchTimingVisibility();
      markSessionDirty();
    });
  }

  if (batchPresetSelect) {
    batchPresetSelect.addEventListener('change', () => {
      syncBatchPreset({ focusCompany: batchPresetSelect.value === 'company-share' });
      markSessionDirty();
    });
  }

  if (setAddRowButton) {
    setAddRowButton.addEventListener('click', () => {
      const row = createSetRow();
      if (row && setRowsEl) setRowsEl.appendChild(row);
      markTemplateChanged();
    });
  }

  templateEdition.addEventListener('change', () => {
    batchEdition.value = templateEdition.value;
    refreshTemplateTargets();
  });
  batchEdition.addEventListener('change', updateBatchPreview);
  activityBatches.addEventListener('change', () => viewBatchActivity(activityBatches.value));
  activityPanel.querySelector('[data-shortlinks="activity-refresh"]').addEventListener('click', refreshBatchActivity);

  if (setEditorForm) {
    setEditorForm.addEventListener('input', markTemplateChanged);
    setEditorForm.addEventListener('change', markTemplateChanged);
    setEditorForm.addEventListener('submit', (event) => {
      event.preventDefault();
      void saveSetFromEditor();
    });
  }

  if (setDeleteButton) {
    setDeleteButton.addEventListener('click', () => {
      void deleteActiveSet();
    });
  }

  if (setGenerateForm) {
    setGenerateForm.addEventListener('input', () => {
      markSessionDirty();
    });
    setGenerateForm.addEventListener('change', () => {
      markSessionDirty();
    });
    setGenerateForm.addEventListener('submit', (event) => {
      event.preventDefault();
      void generateBatchFromEditor();
    });
  }

  document.addEventListener('tools:session-capture', (event) => {
    const detail = event?.detail;
    if (!detail || detail.toolId !== TOOL_ID) return;

    const payload = detail.payload;
    if (!payload || typeof payload !== 'object') return;

    const slugMode = getSelectedSlugMode();
    const slug = normalizeSlugInput(slugInput?.value);
    const destination = normalizeDestinationForSave(destinationInput?.value);
    const expirationMode = getCreateExpirationMode();
    const expirationSummary = expirationMode === 'temporary'
      ? `Temporary (${normalizeDurationValue(expirationDurationValueInput?.value, DEFAULT_SET_DURATION_VALUE)} ${String(expirationDurationUnitSelect?.value || DEFAULT_SET_DURATION_UNIT)})`
      : 'Permanent';
    const shortUrl = slugMode === 'custom' && slug ? buildShareShortUrl(slug) : '';
    const activeSet = getSetById(activeSetId);

    const outputSummary = (() => {
      if (slugMode === 'custom' && slug) return `Editing ${buildPublicPath(slug)}`;
      if (activeSet) return `Editing template "${activeSet.title}"`;
      if (allLinks.length) return `${allLinks.length} saved link${allLinks.length === 1 ? '' : 's'}`;
      return 'Short links';
    })();

    payload.inputs = {
      ...(editorTarget ? { 'Website edition': EDITIONS[editorTarget.edition] } : {}),
      'Short code type': slugMode === 'random' ? `Random (${clampRandomLength(randomLengthInput?.value)} chars)` : 'Custom',
      Expiration: expirationSummary,
      ...(slugMode === 'custom' && slug ? { Slug: slug } : {}),
      ...(destination ? { Destination: destination } : {})
    };
    if (activeSet) payload.inputs['Active template'] = activeSet.title || activeSet.setId;

    payload.outputSummary = outputSummary;

    const lines = [];
    if (shortUrl) lines.push(`Short URL: ${shortUrl}`);
    if (destination) lines.push(`Destination: ${destination}`);
    if (activeSet) {
      lines.push('');
      lines.push(`Active template: ${activeSet.title}`);
      lines.push(`Template URLs: ${Array.isArray(activeSet.entries) ? activeSet.entries.length : 0}`);
    }

    if (allLinks.length) {
      if (lines.length) lines.push('');
      lines.push(`Saved links (${allLinks.length}):`);
      allLinks.slice(0, MAX_SAVED_LINK_LINES).forEach((link) => {
        const linkSlug = normalizeSlugInput(link?.slug);
        if (!linkSlug) return;
        const dest = String(link?.destination || '').trim();
        lines.push(`${buildPublicPath(linkSlug)} → ${dest}`);
      });
      if (allLinks.length > MAX_SAVED_LINK_LINES) {
        lines.push(`…and ${allLinks.length - MAX_SAVED_LINK_LINES} more`);
      }
    }

    if (!lines.length) return;

    payload.output = {
      kind: 'text',
      summary: outputSummary,
      text: lines.join('\n')
    };
  });
})();
