(() => {
  'use strict';

  const TOOL_ID = 'transcribe';
  const API_BASE = '/api/tools/transcribe';
  const AWS_FILENAME_LIMIT = 120;
  const DEFAULT_CONFIG = {
    configured: false,
    service: 'Amazon Transcribe',
    region: 'us-east-2',
    languageCode: 'en-US',
    pricePerSecond: 0.0001,
    pricePerMinute: 0.006,
    minDurationSeconds: 1,
    minBillableSeconds: 1,
    maxFilesPerRun: 10,
    maxFileBytes: 500 * 1024 * 1024,
    maxTotalCostUsd: 100,
    maxServiceDurationSeconds: 8 * 60 * 60,
    supportedFormats: ['amr', 'flac', 'm4a', 'mp3', 'mp4', 'ogg', 'wav', 'webm']
  };
  const PROVIDER_AWS = 'aws';
  const PROVIDER_LOCAL = 'local';
  const LOCAL_POLL_INTERVAL_MS = 2000;
  const LOCAL_UPLOAD_RETRIES = 2;
  const DEFAULT_LOCAL_CHUNK_BYTES = 8 * 1024 * 1024;
  const LARGE_UPLOAD_BYTES = 20 * 1024 ** 3;

  /*
   * Admin Local GPU integration contract:
   * - GET /api/tools/transcribe/local-config
   *   { ok, enabled, configured, service, workerOrigin, chunkBytes,
   *     maxFilesPerRun, maxFileBytes, maxServiceDurationSeconds,
   *     minDurationSeconds, supportedFormats, urlImportEnabled, pageImportEnabled, historyStored:false }
   * - POST /api/tools/transcribe/local-accepted with { jobId } once the worker
   *   accepts a transcription. No worker ticket or file metadata is included.
   * - POST /api/tools/transcribe/local-ticket, once per file, with
   *   { filename, format, contentType, bytes, durationSeconds }
   *   => { ok, enabled, configured, workerOrigin, chunkBytes, ticket,
   *        expiresAt, job:{ id, filename, format, contentType, bytes,
   *        durationSeconds } }
   * - POST /api/tools/transcribe/local-url-ticket with { sourceUrl }
   *   => { ok, enabled, configured, workerOrigin, ticket, expiresAt,
   *        job:{ id, sourceKind:'url', sourceUrl, maxFileBytes, maxDurationSeconds } }
   * - POST /api/tools/transcribe/local-page-ticket with { pageUrl }
   *   => { ok, workerOrigin, ticket, expiresAt, scan:{ id, pageUrl } }
   * - GET /v1/health is an unauthenticated readiness check. Worker job
   *   routes receive Authorization: Bearer <ticket>:
   *   POST /v1/jobs with
   *     { id, filename, format, contentType, bytes, durationSeconds,
   *       chunkBytes, chunkCount }
   *   POST /v1/url-jobs with { id, sourceUrl } to download audio on the worker
   *   POST /v1/page-scans with { id, pageUrl } to discover candidates
   *   POST /v1/page-jobs with { id, scanId, candidateId } to import one candidate
   *   PUT /v1/jobs/{id}/chunks/{index} with Content-Range and
   *     X-Chunk-SHA256
   *   POST /v1/jobs/{id}/complete with { chunkCount }
   *   GET /v1/jobs/{id}
   *   POST /v1/jobs/{id}/cancel
   *   POST /v1/jobs/{id}/ack
   * - Worker job reads return top-level
   *   { ok, id, status, stage, progress, filename, error, transcript,
   *     durationSeconds, coverageStatus }.
   */
  // MOV is a browser input only. Both services receive its extracted audio.
  const FILE_INPUT_FORMATS = new Set([...DEFAULT_CONFIG.supportedFormats, 'mov']);
  const VIDEO_FORMATS = new Set(['mov', 'mp4', 'webm']);
  const POLL_INTERVAL_MS = 5000;
  const POLL_MEDIUM_INTERVAL_MS = 15000;
  const POLL_MAX_INTERVAL_MS = 30000;
  const MAX_TRANSIENT_RETRIES = 5;
  const ACTIVE_RUNS_STORAGE_KEY = 'tools:transcribe:active-runs:v1';
  const ACTIVE_RUNS_MAX_ITEMS = 10;
  const ACTIVE_RUNS_MAX_TOKEN_CHARS = 8192;
  const HISTORY_PAGE_SIZE = 20;
  const DURATION_TIMEOUT_MS = 10000;
  const MAX_CONTAINER_SCAN_BYTES = 8 * 1024 * 1024;
  const MP4_SUSPICIOUS_STTS_DELTA_SECONDS = 120;
  const MP4_TIMELINE_OVERFLOW_SECONDS = 120;
  const MP4_CONTAINER_BOXES = new Set(['moov', 'trak', 'mdia', 'minf', 'dinf', 'stbl', 'edts', 'udta', 'meta']);
  const WEBM_CONTAINER_IDS = new Set([0x18538067, 0x1654AE6B, 0xAE]);

  const isMp4TimelineSuspicious = ({ maxDeltaSeconds, timelineSeconds, mediaDurationSeconds }) =>
    Number(maxDeltaSeconds) >= MP4_SUSPICIOUS_STTS_DELTA_SECONDS &&
    Number(timelineSeconds) - Number(mediaDurationSeconds) >= MP4_TIMELINE_OVERFLOW_SECONDS;

  const isRecoverableItem = (item) =>
    item?.provider !== PROVIDER_LOCAL &&
    ['failed', 'canceled'].includes(String(item?.status || '')) &&
    item?.runErrorType !== 'service' &&
    (Boolean(item?.runToken) || (Boolean(item?.quoteToken) && item?.uploadComplete === true));

  const normalizeYouTubeUrl = (value) => {
    const invalid = () => new Error('Paste a single public YouTube video URL. Playlists and other websites are not supported.');
    if (typeof value !== 'string' || value.length > 2048 || /[\u0000-\u001f\u007f\\]/.test(value)) throw invalid();
    let url;
    try {
      url = new URL(String(value || '').trim());
    } catch {
      throw invalid();
    }
    if (url.protocol !== 'https:' || url.username || url.password || url.port || url.searchParams.has('list')) throw invalid();
    const host = url.hostname.toLowerCase();
    let videoId = '';
    if (host === 'youtu.be') {
      videoId = url.pathname.match(/^\/([A-Za-z0-9_-]{11})\/?$/)?.[1] || '';
    } else if (['youtube.com', 'www.youtube.com', 'm.youtube.com'].includes(host)) {
      videoId = url.pathname === '/watch'
        ? (url.searchParams.getAll('v').length === 1 ? url.searchParams.get('v') : '')
        : url.pathname.match(/^\/(?:shorts|live|embed)\/([A-Za-z0-9_-]{11})\/?$/)?.[1] || '';
    }
    if (!/^[A-Za-z0-9_-]{11}$/.test(videoId)) throw invalid();
    return `https://www.youtube.com/watch?v=${videoId}`;
  };

  const normalizePageUrl = (value) => {
    const invalid = () => new Error('Paste a public HTTPS web page URL.');
    if (typeof value !== 'string' || value.length > 2048 || /[\u0000-\u001f\u007f\\]/.test(value)) throw invalid();
    const normalized = value.trim();
    const authority = normalized.match(/^https:\/\/([^/?#]+)/i)?.[1];
    if (!authority || authority.includes('@')) throw invalid();
    let url;
    try {
      url = new URL(normalized);
    } catch {
      throw invalid();
    }
    const host = url.hostname;
    const labels = host.split('.');
    if (url.protocol !== 'https:' || url.username || url.password || url.port ||
        host.length > 253 || labels.length < 2 || /^\d+\.\d+\.\d+\.\d+$/.test(host) ||
        labels.some((label) => !/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(label)) ||
        ['localhost', 'local', 'internal'].includes(labels[labels.length - 1])) throw invalid();
    url.hash = '';
    if (url.href.length > 2048) throw invalid();
    return url.href;
  };

  const normalizePageCandidates = (candidates) => {
    const seen = new Set();
    return (Array.isArray(candidates) ? candidates : []).flatMap((candidate) => {
      const id = String(candidate?.id || '');
      if (!/^[a-f0-9]{32}$/.test(id) || seen.has(id)) return [];
      seen.add(id);
      const duration = Number(candidate.durationSeconds);
      return [{
        id,
        title: String(candidate.title || '').trim().slice(0, 180) || 'Video',
        provider: String(candidate.provider || '').trim().slice(0, 60),
        durationSeconds: Number.isFinite(duration) && duration > 0 ? duration : null
      }];
    });
  };

  const isImportedSource = (item) => ['url', 'page'].includes(item?.sourceKind);

  const updateLocalSourceMetadata = (item, data) => {
    if (!isImportedSource(item)) return;
    const title = String(data?.title || '').trim().slice(0, 180);
    const filename = String(data?.filename || '').trim().slice(0, 180);
    if (title || filename) item.name = title || filename;
    if (filename) item.downloadName = filename;
    const duration = Number(data?.durationSeconds);
    if (Number.isFinite(duration) && duration > 0) item.durationSeconds = duration;
    const bytes = Number(data?.bytes);
    if (Number.isFinite(bytes) && bytes > 0) item.bytes = bytes;
  };

  const captureUrlSources = (items) => items.filter((item) => item.sourceKind === 'url').map((item) => ({
    sourceKind: 'url',
    sourceUrl: normalizeYouTubeUrl(item.sourceUrl),
    title: item.name,
    durationSeconds: item.durationSeconds || null,
    status: item.status
  }));

  // In-memory only. A checkbox must describe this account, destination, exact
  // files, staged job IDs and estimate, even if preparation finishes mid-review.
  const approvalKey = (owner, provider, worker, files) => JSON.stringify([
    owner, provider, provider === PROVIDER_LOCAL ? worker : null,
    files.map((item) => [
      item.id, item.fingerprint, item.sourceKind, item.preparation?.localJobId,
      item.mediaFilename || item.name, item.bytes, item.durationSeconds, item.contentType,
      item.billableSeconds, item.estimatedCostUsd
    ])
  ]);

  const quoteMatchesApproval = (item, presign) => Boolean(
    item.provider === PROVIDER_AWS && presign?.quoteToken &&
    presign.quote?.billableSeconds === item.billableSeconds &&
    presign.quote.estimatedCostUsd === item.estimatedCostUsd &&
    Number.isFinite(item.estimatedCostUsd) && item.estimatedCostUsd >= 0
  );

  const canOfferAws = (files, mediaAvailable) => files.every((item) =>
    item.status === 'skipped' || (item.status === 'ready' && !item.runToken && !item.quoteToken && !item.localJobId &&
      (!isImportedSource(item) || (mediaAvailable && Boolean(item.preparation?.media)))));

  async function reportLocalAcceptance(jobId, send){
    if (typeof jobId !== 'string' || !/^[a-f0-9]{32}$/.test(jobId)) return;
    try {
      await send(`${API_BASE}/local-accepted`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jobId }),
        redirect: 'error',
        keepalive: true
      });
    } catch { /* Reporting is optional and cannot stop the PC job. */ }
  }

  if (typeof module !== 'undefined' && module.exports && typeof document === 'undefined') {
    module.exports = {
      isMp4TimelineSuspicious, isRecoverableItem, normalizeYouTubeUrl, normalizePageUrl,
      normalizePageCandidates, updateLocalSourceMetadata, captureUrlSources,
      approvalKey, quoteMatchesApproval, canOfferAws, reportLocalAcceptance
    };
    return;
  }

  const $id = (id) => document.getElementById(id);

  const shellEl = $id('transcribe-shell');
  const uploadViewEl = $id('transcribe-upload-view');
  const processingViewEl = $id('transcribe-processing-view');
  const resultsViewEl = $id('transcribe-results-view');
  const dropzoneEl = $id('transcribe-dropzone');
  const uploadLimitEl = $id('transcribe-upload-limit');
  const uploadLimitNoteEl = $id('transcribe-upload-limit-note');
  const largeUploadBtn = $id('transcribe-large-upload');
  const dropzoneTitleEl = dropzoneEl?.querySelector('.transcribe-dropzone-title');
  const addFilesBtn = $id('transcribe-add-files');
  const addMoreFilesBtn = $id('transcribe-add-more-files');
  const formEl = $id('transcribe-form');
  const fileEl = $id('transcribe-files');
  const sourcePickerEl = $id('transcribe-source-picker');
  const sourceInputs = Array.from(document.querySelectorAll('input[name="transcribe-source"]'));
  const urlPanelEl = $id('transcribe-url-panel');
  const urlEl = $id('transcribe-url');
  const addUrlBtn = $id('transcribe-add-url');
  const urlStatusEl = $id('transcribe-url-status');
  const urlAvailabilityEl = $id('transcribe-url-availability');
  const pagePanelEl = $id('transcribe-page-panel');
  const pageUrlEl = $id('transcribe-page-url');
  const findVideosBtn = $id('transcribe-find-videos');
  const pageAvailabilityEl = $id('transcribe-page-availability');
  const pageStatusEl = $id('transcribe-page-status');
  const pageVideosEl = $id('transcribe-page-videos');
  const pageCandidatesEl = $id('transcribe-page-candidates');
  const preparationStatusEl = $id('transcribe-preparation-status');
  const retryPreparationBtn = $id('transcribe-retry-preparation');
  const addPageVideosBtn = $id('transcribe-add-page-videos');
  const uploadTitleEl = $id('transcribe-upload-title');
  const summaryEl = $id('transcribe-summary');
  const emptyBatchEl = $id('transcribe-empty-batch');
  const tableWrapEl = $id('transcribe-table-wrap');
  const fileRowsEl = $id('transcribe-file-rows');
  const totalEl = $id('transcribe-total');
  const approveEl = $id('transcribe-approve');
  const startBtn = $id('transcribe-start');
  const cancelBtn = $id('transcribe-cancel');
  const resetBtn = $id('transcribe-reset');
  const newBtn = $id('transcribe-new');
  const resumeAllBtn = $id('transcribe-resume-all');
  const runStatusEl = $id('transcribe-run-status');
  const processingCopyEl = $id('transcribe-processing-copy');
  const processingRowsEl = $id('transcribe-processing-rows');
  const resultsSummaryEl = $id('transcribe-results-summary');
  const progressWrapEl = $id('transcribe-progress-wrap');
  const progressLabelEl = $id('transcribe-progress-label');
  const progressBarEl = $id('transcribe-progress');
  const resultsEl = $id('transcribe-results');
  const resultPickerEl = $id('transcribe-result-picker');
  const usageEl = $id('transcribe-usage');
  const usageValueEl = $id('transcribe-usage-value');
  const usageProgressEl = $id('transcribe-usage-progress');
  const usageTooltipEl = $id('transcribe-usage-tooltip');
  const historyOpenBtn = $id('transcribe-history-open');
  const historyDialogEl = $id('transcribe-history-dialog');
  const historyCloseBtn = $id('transcribe-history-close');
  const historyRefreshBtn = $id('transcribe-history-refresh');
  const historyStatusEl = $id('transcribe-history-status');
  const historyListEl = $id('transcribe-history-list');
  const historyLoadMoreBtn = $id('transcribe-history-load-more');
  const historyDetailEl = $id('transcribe-history-detail');
  const historyEmptyDetailEl = $id('transcribe-history-empty-detail');
  const historyBackBtn = $id('transcribe-history-back');
  const historyDetailNameEl = $id('transcribe-history-detail-name');
  const historyDetailMetaEl = $id('transcribe-history-detail-meta');
  const historyTranscriptEl = $id('transcribe-history-transcript');
  const historyCopyBtn = $id('transcribe-history-copy');
  const historyDownloadBtn = $id('transcribe-history-download');
  const historyDeleteBtn = $id('transcribe-history-delete');
  const historyMenuEl = $id('transcribe-history-menu');
  const historyMenuTrigger = $id('transcribe-history-menu-trigger');
  const historyPrivacyEl = $id('transcribe-history-privacy');
  const methodEl = $id('transcribe-method');
  const providerControlsEl = $id('transcribe-provider-controls');
  const methodHelpEl = $id('transcribe-method-help');
  const methodInputs = Array.from(document.querySelectorAll('input[name="transcribe-provider"]'));
  const localStateEl = $id('transcribe-local-state');
  const localStateCopyEl = $id('transcribe-local-state-copy');
  const localRefreshBtn = $id('transcribe-local-refresh');
  const providerKickerEl = $id('transcribe-provider-kicker');
  const uploadCopyEl = $id('transcribe-upload-copy');
  const costReviewEl = $id('transcribe-cost-review');
  const approvalCopyEl = $id('transcribe-approval-copy');
  const processingDetailsEl = $id('transcribe-processing-details');
  const detailsSummaryEl = $id('transcribe-details-summary');
  const detailServiceEl = $id('transcribe-stat-service');
  const detailMinimumEl = $id('transcribe-stat-minimum');
  const detailPriceEl = $id('transcribe-stat-price');
  const providerPanels = Array.from(document.querySelectorAll('[data-transcribe-provider-panel]'));
  const uploadActionsEl = startBtn?.closest('.transcribe-actions') || null;

  if (!formEl || !fileEl || !startBtn || !fileRowsEl) return;

  const state = {
    config: { ...DEFAULT_CONFIG },
    provider: PROVIDER_AWS,
    providerChoice: '',
    sourceKind: 'file',
    localUrlImportReady: false,
    localPageImportReady: false,
    mediaPreparation: false,
    pageScan: null,
    pageScanController: null,
    localConfig: null,
    localConfigLoading: false,
    localConfigRequestId: 0,
    largeUpload: false,
    largeUploadWorkerReady: false,
    localStatus: 'checking',
    localStatusMessage: 'Checking Home GPU...',
    admin: false,
    files: [],
    busy: false,
    canceled: false,
    activeXhr: null,
    activeController: null,
    analyzing: false,
    view: 'upload',
    selectedResultId: '',
    accountSub: '',
    usage: null,
    usageLoading: false,
    usageRequestId: 0,
    historyItems: [],
    historyDeletedIds: new Set(),
    historyNextCursor: '',
    historyLoading: false,
    historyDetail: null,
    historyRequestId: 0,
    historyDetailRequestId: 0
  };

  const getAuthSub = () => {
    try {
      const authApi = window.ToolsAuth;
      const auth = authApi?.getAuth?.();
      if (!authApi?.authIsValid?.(auth)) return '';
      return String(authApi?.getUser?.(auth)?.sub || '').trim();
    } catch {
      return '';
    }
  };

  const isAdminUser = () => {
    try {
      const authApi = window.ToolsAuth;
      const auth = authApi?.getAuth?.();
      return Boolean(authApi?.authIsValid?.(auth) && authApi?.isAdmin?.(auth));
    } catch {
      return false;
    }
  };

  const isLocalProvider = () => state.provider === PROVIDER_LOCAL;

  const standardFileLimit = () => Math.max(
    Number(state.config.maxFileBytes) || DEFAULT_CONFIG.maxFileBytes,
    Number(state.localConfig?.maxFileBytes) || DEFAULT_CONFIG.maxFileBytes
  );
  const canIncreaseLimit = () => state.admin && isAdminUser() && Boolean(state.accountSub) &&
    state.accountSub === getAuthSub() && state.localConfig?.largeUploadMaxBytes === LARGE_UPLOAD_BYTES;
  const largeUploadEnabled = () => state.largeUpload && canIncreaseLimit();

  const urlImportIsReady = () => isAdminUser() &&
    state.localConfig?.urlImportEnabled === true && state.localUrlImportReady;

  const pageImportIsReady = () => isAdminUser() &&
    state.localConfig?.pageImportEnabled === true && state.localPageImportReady;

  const scanIsCurrent = (scan) => scan?.expiresAt > Date.now();

  const selectedPageCandidateIds = () => Array.from(
    pageCandidatesEl?.querySelectorAll('input:checked:not(:disabled)') || [],
    (input) => input.dataset.transcribePageCandidate
  );

  const activeConfig = () => isLocalProvider()
    ? (state.localConfig || {})
    : state.config;

  const tokenExpiryMs = (token) => {
    try {
      const body = String(token || '').split('.')[0];
      if (!body) return 0;
      const normalized = body.replace(/-/g, '+').replace(/_/g, '/');
      const decoded = atob(normalized.padEnd(Math.ceil(normalized.length / 4) * 4, '='));
      const bytes = Uint8Array.from(decoded, (character) => character.charCodeAt(0));
      const json = typeof TextDecoder === 'function' ? new TextDecoder().decode(bytes) : decoded;
      const payload = JSON.parse(json);
      const expiresAt = Number(payload?.exp) * 1000;
      return Number.isFinite(expiresAt) ? expiresAt : 0;
    } catch {
      return 0;
    }
  };

  const clearActiveRunRecovery = () => {
    try {
      window.sessionStorage.removeItem(ACTIVE_RUNS_STORAGE_KEY);
    } catch {}
  };

  const persistActiveRunRecovery = () => {
    const ownerSub = getAuthSub();
    if (!ownerSub || state.accountSub !== ownerSub) return;
    const now = Date.now();
    const items = state.files
      .filter((item) => {
        if (item?.provider === PROVIDER_LOCAL) return false;
        if (['complete', 'partial'].includes(item?.status) || item?.runErrorType === 'service') return false;
        return Boolean(item?.runToken) || (Boolean(item?.quoteToken) && item?.uploadComplete === true);
      })
      .slice(0, ACTIVE_RUNS_MAX_ITEMS)
      .map((item) => {
        const runToken = String(item.runToken || '').slice(0, ACTIVE_RUNS_MAX_TOKEN_CHARS);
        const quoteToken = String(item.quoteToken || '').slice(0, ACTIVE_RUNS_MAX_TOKEN_CHARS);
        const expiresAt = tokenExpiryMs(runToken || quoteToken);
        if (!expiresAt || expiresAt <= now) return null;
        return {
          id: String(item.id || '').slice(0, 120),
          name: String(item.name || 'media').slice(0, 180),
          extension: String(item.extension || '').slice(0, 16),
          contentType: String(item.contentType || '').slice(0, 120),
          bytes: Math.max(0, Number(item.bytes) || 0),
          durationSeconds: Math.max(0, Number(item.durationSeconds) || 0),
          billableSeconds: Math.max(0, Number(item.billableSeconds) || 0),
          estimatedCostUsd: Math.max(0, Number(item.estimatedCostUsd) || 0),
          provider: PROVIDER_AWS,
          runToken,
          quoteToken,
          uploadComplete: item.uploadComplete === true,
          pollStartedAt: Math.max(0, Number(item.pollStartedAt) || 0),
          expiresAt
        };
      })
      .filter(Boolean);
    if (!items.length) {
      clearActiveRunRecovery();
      return;
    }
    try {
      window.sessionStorage.setItem(ACTIVE_RUNS_STORAGE_KEY, JSON.stringify({ ownerSub, items }));
    } catch {}
  };

  const restoreActiveRunRecovery = () => {
    if (state.files.length) return 0;
    const ownerSub = getAuthSub();
    if (!ownerSub) return 0;
    let stored;
    try {
      stored = JSON.parse(window.sessionStorage.getItem(ACTIVE_RUNS_STORAGE_KEY) || 'null');
    } catch {
      clearActiveRunRecovery();
      return 0;
    }
    if (!stored || stored.ownerSub !== ownerSub || !Array.isArray(stored.items)) {
      if (stored?.ownerSub && stored.ownerSub !== ownerSub) clearActiveRunRecovery();
      return 0;
    }
    const now = Date.now();
    const restored = stored.items.slice(0, ACTIVE_RUNS_MAX_ITEMS).map((item, index) => {
      const runToken = String(item?.runToken || '').slice(0, ACTIVE_RUNS_MAX_TOKEN_CHARS);
      const quoteToken = String(item?.quoteToken || '').slice(0, ACTIVE_RUNS_MAX_TOKEN_CHARS);
      const expiresAt = tokenExpiryMs(runToken || quoteToken);
      if (!expiresAt || expiresAt <= now) return null;
      if (!runToken && (!quoteToken || item?.uploadComplete !== true)) return null;
      return {
        id: String(item?.id || `recovered-${index}-${Date.now()}`).slice(0, 120),
        fingerprint: '',
        file: null,
        name: String(item?.name || `Recovered file ${index + 1}`).slice(0, 180),
        extension: String(item?.extension || '').slice(0, 16),
        contentType: String(item?.contentType || 'application/octet-stream').slice(0, 120),
        bytes: Math.max(0, Number(item?.bytes) || 0),
        durationSeconds: Math.max(0, Number(item?.durationSeconds) || 0),
        billableSeconds: Math.max(0, Number(item?.billableSeconds) || 0),
        estimatedCostUsd: Math.max(0, Number(item?.estimatedCostUsd) || 0),
        provider: PROVIDER_AWS,
        costUsd: 0,
        progress: 0,
        status: 'failed',
        error: 'Recovered after this tab reloaded. Select Resume to continue the existing job.',
        runErrorType: 'network',
        transcript: '',
        runToken,
        quoteToken,
        uploadComplete: item?.uploadComplete === true,
        pollStartedAt: Math.max(0, Number(item?.pollStartedAt) || 0)
      };
    }).filter(Boolean);
    state.files = restored;
    if (!restored.length) clearActiveRunRecovery();
    else {
      state.provider = PROVIDER_AWS;
      persistActiveRunRecovery();
    }
    return restored.length;
  };

  const markSessionDirty = () => {
    try {
      document.dispatchEvent(new CustomEvent('tools:session-dirty', { detail: { toolId: TOOL_ID } }));
    } catch {}
  };

  const reportRunComplete = (resultBucket) => {
    try {
      document.dispatchEvent(new CustomEvent('tools:run-complete', {
        detail: { toolId: TOOL_ID, resultBucket }
      }));
    } catch {}
  };

  const reportRunError = (errorType) => {
    try {
      document.dispatchEvent(new CustomEvent('tools:run-error', {
        detail: { toolId: TOOL_ID, errorType }
      }));
    } catch {}
  };

  const reportRunCancel = () => {
    try {
      document.dispatchEvent(new CustomEvent('tools:run-cancel', {
        detail: { toolId: TOOL_ID }
      }));
    } catch {}
  };

  const escapeHtml = (value) => String(value || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');

  const cleanText = (value) => String(value || '').replace(/\s+/g, ' ').trim();

  const classifyRunError = (error) => {
    const status = Number(error?.status || 0);
    const message = cleanText(error?.message).toLowerCase();
    const terminalStatus = cleanText(error?.data?.status).toUpperCase();
    if (terminalStatus === 'MISSING' || status === 404 || status === 410) return 'service';
    if (status === 401 || status === 403 || /sign in|not authorized|forbidden/.test(message)) return 'permission';
    if (status === 408 || status === 504 || /timed? out|timeout/.test(message)) return 'timeout';
    if (status >= 500 || /service|transcription failed|request failed/.test(message)) return 'service';
    if (/failed to fetch|network|connection|offline|upload failed|load failed/.test(message)) return 'network';
    return 'processing';
  };

  const setText = (el, value) => {
    if (el) el.textContent = value || '';
  };

  const setStatus = (el, message, tone) => {
    if (!el) return;
    el.textContent = message || '';
    el.dataset.tone = tone || '';
  };

  const setLocalStatus = (status, message) => {
    state.localStatus = status || 'offline';
    state.localStatusMessage = message || '';
    if (localStateEl) localStateEl.dataset.state = state.localStatus;
    setText(localStateCopyEl, state.localStatusMessage);
  };

  const normalizeWorkerOrigin = (value) => {
    const parsed = new URL(String(value || ''));
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      throw new Error('The home PC worker address must use HTTP or HTTPS.');
    }
    return parsed.origin;
  };

  const isLoopbackWorkerOrigin = (value) => {
    try {
      const hostname = new URL(value).hostname.toLowerCase().replace(/^\[|\]$/g, '');
      return hostname === 'localhost' || hostname === '::1' || /^127(?:\.\d{1,3}){3}$/.test(hostname);
    } catch {
      return false;
    }
  };

  const formatNumber = (value, digits = 2) => {
    const num = Number(value);
    if (!Number.isFinite(num)) return '--';
    return num.toFixed(digits).replace(/\.00$/, '');
  };

  const formatBytes = (bytes) => {
    const value = Number(bytes);
    if (!Number.isFinite(value) || value <= 0) return '--';
    const mb = value / (1024 * 1024);
    if (mb >= 1024) return `${formatNumber(mb / 1024, 2)} GB`;
    if (mb >= 1) return `${formatNumber(mb, 2)} MB`;
    return `${formatNumber(value / 1024, 1)} KB`;
  };

  const formatClock = (totalSeconds) => {
    const seconds = Math.max(0, Math.round(Number(totalSeconds) || 0));
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const secs = seconds % 60;
    const pad = (value) => String(value).padStart(2, '0');
    if (hours > 0) return `${hours}:${pad(minutes)}:${pad(secs)}`;
    return `${pad(minutes)}:${pad(secs)}`;
  };

  const formatUsd = (value) => {
    const num = Number(value);
    if (!Number.isFinite(num) || num <= 0) return '$0.00';
    const digits = num < 0.01 ? 4 : 2;
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: digits,
      maximumFractionDigits: digits
    }).format(num);
  };

  const formatUsageUsd = (value) => new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  }).format(Math.max(0, Number(value) || 0));

  const historyDate = (value) => {
    if (typeof value === 'number' || /^\d+$/.test(String(value || ''))) {
      const numeric = Number(value);
      return new Date(numeric > 10_000_000_000 ? numeric : numeric * 1000);
    }
    return new Date(String(value || ''));
  };

  const formatHistoryDate = (value) => {
    const date = historyDate(value);
    if (!Number.isFinite(date.getTime())) return 'Date unavailable';
    return new Intl.DateTimeFormat('en-US', {
      dateStyle: 'medium',
      timeStyle: 'short'
    }).format(date);
  };

  const formatUtcReset = (value) => {
    const date = historyDate(value);
    if (!Number.isFinite(date.getTime())) return 'Resets at 00:00 UTC.';
    return `Resets ${new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      timeZone: 'UTC',
      timeZoneName: 'short'
    }).format(date)}.`;
  };

  const getExtension = (name) => {
    const match = String(name || '').toLowerCase().match(/\.([a-z0-9]+)$/);
    return match ? match[1] : '';
  };

  const preparedFilename = (filename, format) => {
    const suffix = `.${format}`;
    const stem = filename.replace(/\.[^.]+$/, '')
      .replace(/[^a-zA-Z0-9._ -]+/g, '_')
      .replace(/\s+/g, ' ')
      .slice(0, AWS_FILENAME_LIMIT - suffix.length)
      .trim();
    return `${stem || 'Prepared media'}${suffix}`;
  };

  const safeDownloadName = (name) => {
    const base = String(name || 'transcript').replace(/\.[^.]+$/, '') || 'transcript';
    return `${base.replace(/[^a-zA-Z0-9._-]+/g, '_') || 'transcript'}-transcript.txt`;
  };

  const downloadTranscript = (name, transcript) => {
    const blob = new Blob([String(transcript || '')], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = safeDownloadName(name);
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const fileFingerprint = (file) => [
    String(file?.name || ''),
    String(Number(file?.size) || 0),
    String(Number(file?.lastModified) || 0)
  ].join('\u0001');

  const createFileItem = (file, index) => ({
    id: `${Date.now()}-${index}-${Math.random().toString(36).slice(2)}`,
    fingerprint: fileFingerprint(file),
    file,
    sourceKind: 'file',
    name: file.name || `file-${index + 1}`,
    extension: getExtension(file.name || ''),
    contentType: file.type || 'application/octet-stream',
    bytes: Number(file.size) || 0,
    durationSeconds: null,
    billableSeconds: 0,
    estimatedCostUsd: 0,
    costUsd: 0,
    provider: state.provider,
    progress: 0,
    status: 'checking',
    skipReason: '',
    transcript: ''
  });

  const supportedFormats = () => new Set(
    Array.isArray(activeConfig().supportedFormats)
      ? activeConfig().supportedFormats.map((item) => String(item).toLowerCase())
      : DEFAULT_CONFIG.supportedFormats
  );

  const readAscii = (view, offset, length) => {
    if (!view || offset < 0 || offset + length > view.byteLength) return '';
    let value = '';
    for (let i = 0; i < length; i += 1) {
      value += String.fromCharCode(view.getUint8(offset + i));
    }
    return value;
  };

  const readSlice = async (file, start, length) => {
    const safeStart = Math.max(0, Number(start) || 0);
    const safeLength = Math.max(0, Math.min(Number(length) || 0, file.size - safeStart));
    if (!safeLength || typeof file.slice !== 'function' || typeof file.slice(safeStart, safeStart + safeLength).arrayBuffer !== 'function') {
      return null;
    }
    return file.slice(safeStart, safeStart + safeLength).arrayBuffer();
  };

  const readMp4BoxHeader = (view, offset) => {
    if (!view || offset + 8 > view.byteLength) return null;
    let size = view.getUint32(offset);
    const type = readAscii(view, offset + 4, 4);
    let headerSize = 8;
    if (size === 1) {
      if (offset + 16 > view.byteLength) return null;
      const high = view.getUint32(offset + 8);
      const low = view.getUint32(offset + 12);
      size = high * 4294967296 + low;
      headerSize = 16;
    } else if (size === 0) {
      size = view.byteLength - offset;
    }
    if (!type || !Number.isFinite(size) || size < headerSize) return null;
    return { type, size, headerSize };
  };

  const listMp4ChildBoxes = (view, start, end) => {
    const children = [];
    let offset = start;
    while (offset + 8 <= end && offset + 8 <= view.byteLength) {
      const box = readMp4BoxHeader(view, offset);
      if (!box || offset + box.size > end || offset + box.size > view.byteLength) break;
      children.push({
        ...box,
        offset,
        payloadStart: offset + box.headerSize,
        payloadEnd: offset + box.size
      });
      offset += box.size;
    }
    return children;
  };

  const findMp4ChildBox = (view, parent, type) => listMp4ChildBoxes(
    view,
    parent.payloadStart,
    parent.payloadEnd
  ).find((box) => box.type === type) || null;

  const readMp4AudioTimeline = (view, audioMdia) => {
    const mdhd = findMp4ChildBox(view, audioMdia, 'mdhd');
    const minf = findMp4ChildBox(view, audioMdia, 'minf');
    const stbl = minf ? findMp4ChildBox(view, minf, 'stbl') : null;
    const stts = stbl ? findMp4ChildBox(view, stbl, 'stts') : null;
    if (!mdhd || !stts || mdhd.payloadStart + 20 > mdhd.payloadEnd || stts.payloadStart + 8 > stts.payloadEnd) {
      return { checked: false, malformedTimeline: false };
    }

    const mdhdVersion = view.getUint8(mdhd.payloadStart);
    const timescaleOffset = mdhdVersion === 1 ? mdhd.payloadStart + 20 : mdhd.payloadStart + 12;
    const durationOffset = mdhdVersion === 1 ? mdhd.payloadStart + 24 : mdhd.payloadStart + 16;
    const durationBytes = mdhdVersion === 1 ? 8 : 4;
    if (timescaleOffset + 4 > mdhd.payloadEnd || durationOffset + durationBytes > mdhd.payloadEnd) {
      return { checked: false, malformedTimeline: false };
    }

    const timescale = view.getUint32(timescaleOffset);
    const mediaDurationTicks = mdhdVersion === 1
      ? view.getUint32(durationOffset) * 4294967296 + view.getUint32(durationOffset + 4)
      : view.getUint32(durationOffset);
    const entryCount = view.getUint32(stts.payloadStart + 4);
    const entriesStart = stts.payloadStart + 8;
    if (!timescale || entryCount > Math.floor((stts.payloadEnd - entriesStart) / 8)) {
      return { checked: false, malformedTimeline: false };
    }

    let timelineTicks = 0;
    let maxDeltaTicks = 0;
    for (let index = 0; index < entryCount; index += 1) {
      const entryOffset = entriesStart + index * 8;
      const sampleCount = view.getUint32(entryOffset);
      const sampleDelta = view.getUint32(entryOffset + 4);
      timelineTicks += sampleCount * sampleDelta;
      maxDeltaTicks = Math.max(maxDeltaTicks, sampleDelta);
    }

    const mediaDurationSeconds = mediaDurationTicks / timescale;
    const timelineSeconds = timelineTicks / timescale;
    const maxDeltaSeconds = maxDeltaTicks / timescale;
    const malformedTimeline = isMp4TimelineSuspicious({
      maxDeltaSeconds,
      timelineSeconds,
      mediaDurationSeconds
    });
    return {
      checked: true,
      malformedTimeline,
      mediaDurationSeconds,
      timelineSeconds,
      maxDeltaSeconds
    };
  };

  const inspectMp4Structure = (view) => {
    const moov = listMp4ChildBoxes(view, 0, view.byteLength).find((box) => box.type === 'moov');
    if (!moov) return { checked: false, hasAudio: true, malformedTimeline: false };
    const tracks = listMp4ChildBoxes(view, moov.payloadStart, moov.payloadEnd)
      .filter((box) => box.type === 'trak');
    let hasAudio = false;
    for (const track of tracks) {
      const mdia = findMp4ChildBox(view, track, 'mdia');
      const hdlr = mdia ? findMp4ChildBox(view, mdia, 'hdlr') : null;
      if (!mdia || !hdlr || readAscii(view, hdlr.payloadStart + 8, 4) !== 'soun') continue;
      hasAudio = true;
      const timeline = readMp4AudioTimeline(view, mdia);
      if (timeline.malformedTimeline) {
        return { checked: true, hasAudio: true, ...timeline };
      }
    }
    return { checked: true, hasAudio, malformedTimeline: false };
  };

  const mp4BoxesContainAudio = (view, start, end, depth = 0) => {
    if (!view || depth > 8) return false;
    let offset = start;
    while (offset + 8 <= end && offset + 8 <= view.byteLength) {
      const box = readMp4BoxHeader(view, offset);
      if (!box || offset + box.size > end || offset + box.size > view.byteLength) return false;
      const payloadStart = offset + box.headerSize;
      const payloadEnd = offset + box.size;
      if (box.type === 'hdlr') {
        const handlerType = readAscii(view, payloadStart + 8, 4);
        if (handlerType === 'soun') return true;
      }
      if (MP4_CONTAINER_BOXES.has(box.type)) {
        const childStart = box.type === 'meta' ? payloadStart + 4 : payloadStart;
        if (childStart < payloadEnd && mp4BoxesContainAudio(view, childStart, payloadEnd, depth + 1)) return true;
      }
      offset += box.size;
    }
    return false;
  };

  const inspectMp4AudioTrack = async (file) => {
    let offset = 0;
    while (offset + 8 <= file.size) {
      const headerBuffer = await readSlice(file, offset, 16);
      if (!headerBuffer) return { checked: false, hasAudio: true };
      const headerView = new DataView(headerBuffer);
      const box = readMp4BoxHeader(headerView, 0);
      if (!box) return { checked: false, hasAudio: true };
      if (box.type === 'moov') {
        if (box.size > MAX_CONTAINER_SCAN_BYTES) return { checked: false, hasAudio: true };
        const moovBuffer = await readSlice(file, offset, box.size);
        if (!moovBuffer) return { checked: false, hasAudio: true };
        const moovView = new DataView(moovBuffer);
        const structure = inspectMp4Structure(moovView);
        if (structure.checked) return structure;
        return { checked: true, hasAudio: mp4BoxesContainAudio(moovView, 0, moovView.byteLength) };
      }
      if (!Number.isFinite(box.size) || box.size <= 0) break;
      offset += box.size;
    }
    return { checked: false, hasAudio: true };
  };

  const readEbmlVint = (view, offset, stripMarker) => {
    if (!view || offset >= view.byteLength) return null;
    const first = view.getUint8(offset);
    let mask = 0x80;
    let length = 1;
    while (length <= 8 && !(first & mask)) {
      mask >>= 1;
      length += 1;
    }
    if (length > 8 || offset + length > view.byteLength) return null;
    let value = stripMarker ? first & (mask - 1) : first;
    for (let i = 1; i < length; i += 1) {
      value = value * 256 + view.getUint8(offset + i);
    }
    return { value, length };
  };

  const webmElementsContainAudio = (view, start, end, depth = 0) => {
    if (!view || depth > 6) return false;
    let offset = start;
    while (offset + 2 <= end && offset + 2 <= view.byteLength) {
      const id = readEbmlVint(view, offset, false);
      if (!id) return false;
      const size = readEbmlVint(view, offset + id.length, true);
      if (!size) return false;
      const payloadStart = offset + id.length + size.length;
      let payloadEnd = payloadStart + size.value;
      if (payloadEnd > end || payloadEnd > view.byteLength) {
        if (!WEBM_CONTAINER_IDS.has(id.value)) return false;
        payloadEnd = Math.min(end, view.byteLength);
      }
      if (id.value === 0x83 && size.value >= 1 && view.getUint8(payloadStart) === 2) return true;
      if (WEBM_CONTAINER_IDS.has(id.value) && webmElementsContainAudio(view, payloadStart, payloadEnd, depth + 1)) return true;
      offset = payloadEnd;
    }
    return false;
  };

  const inspectWebmAudioTrack = async (file) => {
    const buffer = await readSlice(file, 0, Math.min(file.size, MAX_CONTAINER_SCAN_BYTES));
    if (!buffer) return { checked: false, hasAudio: true };
    const view = new DataView(buffer);
    return { checked: true, hasAudio: webmElementsContainAudio(view, 0, view.byteLength) };
  };

  const inspectAudioTrack = async (file, extension) => {
    try {
      if (extension === 'mp4' || extension === 'mov') return await inspectMp4AudioTrack(file);
      if (extension === 'webm') return await inspectWebmAudioTrack(file);
    } catch {}
    return { checked: false, hasAudio: true };
  };

  const friendlyTranscribeError = (message) => {
    const text = cleanText(message);
    if (/failed to parse audio file/i.test(text)) {
      return 'No readable audio track found. Upload a file that includes audio or export an audio-only file.';
    }
    return text || 'Transcription failed.';
  };

  const responseErrorMessage = (data, fallback = '') => {
    const error = data?.error;
    if (typeof error === 'string') return cleanText(error) || cleanText(fallback);
    if (error && typeof error === 'object') {
      return cleanText(error.message || error.detail || error.code) || cleanText(fallback);
    }
    return cleanText(data?.message || fallback);
  };

  const billableSeconds = (durationSeconds) => {
    const duration = Number(durationSeconds);
    if (!Number.isFinite(duration) || duration <= 0) return 0;
    if (isLocalProvider()) return Math.ceil(duration);
    return Math.max(Number(state.config.minBillableSeconds) || 1, Math.ceil(duration));
  };

  const estimatedCost = (durationSeconds) => {
    if (isLocalProvider()) return 0;
    const cost = billableSeconds(durationSeconds) * Number(state.config.pricePerSecond || DEFAULT_CONFIG.pricePerSecond);
    return Number(cost.toFixed(6));
  };

  const acceptedFiles = () => state.files.filter((item) => item.status !== 'skipped' && !item.providerIssue);

  const readyFiles = () => acceptedFiles().filter((item) => item.status === 'ready');
  let approvedBatch = '';
  const currentBatch = () => approvalKey(getAuthSub(), state.provider, state.localConfig?.workerOrigin, readyFiles());

  const preparationIsCurrent = (item) => Boolean(item.preparation?.media &&
    item.preparation.ownerSub === getAuthSub() && item.preparation.expiresAt > Date.now());

  const needsPreparation = (item) => isImportedSource(item) &&
    (['preparing', 'prepare-error'].includes(item.status) ||
      (item.status === 'ready' && (item.preparation || !isLocalProvider()) && !preparationIsCurrent(item)));

  const queueLimit = () => Math.max(
    Number(state.config.maxFilesPerRun) || DEFAULT_CONFIG.maxFilesPerRun,
    Number(state.localConfig?.maxFilesPerRun) || DEFAULT_CONFIG.maxFilesPerRun
  );

  const completedFiles = () => state.files.filter((item) => item.status === 'complete');

  const partialFiles = () => state.files.filter((item) => item.status === 'partial');

  const estimatedTotal = () => acceptedFiles().reduce((sum, item) => sum + Number(item.estimatedCostUsd || 0), 0);

  const finalTotal = () => [...completedFiles(), ...partialFiles()]
    .reduce((sum, item) => sum + Number(item.costUsd || item.estimatedCostUsd || 0), 0);

  const countedForRunLimit = () => state.files.filter((item) => item.status !== 'skipped').length;

  const authIsReady = () => {
    const authApi = window.ToolsAuth;
    if (!authApi || !authApi.getAuth || !authApi.authIsValid) return false;
    return authApi.authIsValid(authApi.getAuth());
  };

  const runConfigIsValid = () => {
    if (isLocalProvider()) {
      const config = state.localConfig || {};
      const numericValues = [
        config.chunkBytes,
        config.maxFilesPerRun,
        config.maxFileBytes,
        config.maxServiceDurationSeconds,
        config.minDurationSeconds
      ].map(Number);
      return isAdminUser() &&
        config.enabled === true &&
        config.configured === true &&
        state.localStatus === 'online' &&
        Boolean(cleanText(config.workerOrigin)) &&
        Array.isArray(config.supportedFormats) &&
        config.supportedFormats.length > 0 &&
        numericValues.every((value) => Number.isFinite(value) && value > 0);
    }
    const numericValues = [
      state.config.pricePerSecond,
      state.config.minDurationSeconds,
      state.config.maxFilesPerRun,
      state.config.maxFileBytes,
      state.config.maxTotalCostUsd,
      state.config.maxServiceDurationSeconds
    ].map(Number);
    return state.config.configured === true &&
      Boolean(cleanText(state.config.service)) &&
      Array.isArray(state.config.supportedFormats) &&
      state.config.supportedFormats.length > 0 &&
      numericValues.every((value) => Number.isFinite(value) && value > 0);
  };

  const syncProviderUi = () => {
    const admin = state.admin && isAdminUser();
    const localActive = admin && isLocalProvider();
    const hasFiles = state.files.length > 0;

    if (shellEl) {
      shellEl.dataset.transcribeProvider = state.provider;
      shellEl.dataset.transcribeHasFiles = hasFiles ? 'true' : 'false';
    }
    if (dropzoneEl) dropzoneEl.dataset.compact = hasFiles ? 'true' : 'false';
    setText(dropzoneTitleEl, hasFiles ? 'Drop more files here' : 'Drop files here');
    const source = admin ? state.sourceKind : 'file';
    const urlSelected = source === 'url';
    const pageSelected = source === 'page';
    if (sourcePickerEl) sourcePickerEl.hidden = !admin;
    if (dropzoneEl) dropzoneEl.hidden = source !== 'file';
    if (uploadLimitEl && largeUploadBtn) {
      uploadLimitEl.hidden = source !== 'file' || !canIncreaseLimit();
      largeUploadBtn.disabled = state.busy || state.analyzing || uploadLimitEl.hidden;
      const normalLimit = formatBytes(standardFileLimit());
      const awsLimit = formatBytes(state.config.maxFileBytes);
      const note = state.largeUploadWorkerReady
        ? `Home GPU accepts up to 20 GB per file. AWS accepts up to ${awsLimit} of audio.`
        : `Videos up to 20 GB. Reconnect Home GPU for audio over ${awsLimit}.`;
      const limitText = state.largeUpload ? note : `${normalLimit} per file for this batch.`;
      if (uploadLimitNoteEl?.textContent !== limitText) setText(uploadLimitNoteEl, limitText);
      setText(largeUploadBtn, state.largeUpload ? `Restore ${normalLimit} limit` : 'Increase limit to 20 GB');
    }
    if (addFilesBtn) addFilesBtn.hidden = hasFiles;
    if (addMoreFilesBtn) addMoreFilesBtn.hidden = !hasFiles || source !== 'file';
    if (urlPanelEl) urlPanelEl.hidden = !urlSelected;
    if (pagePanelEl) pagePanelEl.hidden = !pageSelected;
    sourceInputs.forEach((input) => {
      input.checked = input.value === source;
      input.disabled = state.busy || state.analyzing || !admin;
    });
    setText(uploadTitleEl, admin ? 'Add media' : hasFiles ? 'Files' : 'Upload files');
    setText(urlAvailabilityEl, state.localConfigLoading
      ? 'Checking URL import availability...'
      : urlImportIsReady()
        ? 'The home PC prepares the audio before transcription.'
        : 'URL import is unavailable. Start or update the Home GPU worker, then retry its connection.');
    setText(pageAvailabilityEl, state.localConfigLoading
      ? 'Checking web page import availability...'
      : pageImportIsReady()
        ? ''
        : 'Web page import is unavailable. Check that the Home GPU worker is online and up to date.');

    providerPanels.forEach((panel) => {
      const provider = cleanText(panel.dataset.transcribeProviderPanel).toLowerCase();
      const providerMatches = provider === 'all' || provider === state.provider;
      const requiresFiles = panel.hasAttribute('data-transcribe-requires-files');
      panel.hidden = !providerMatches || (requiresFiles && !hasFiles);
    });

    if (localStateEl) {
      localStateEl.hidden = !admin;
      localStateEl.setAttribute('aria-live', admin ? 'polite' : 'off');
      localStateEl.setAttribute('aria-atomic', 'true');
    }
    if (localRefreshBtn) {
      localRefreshBtn.hidden = !admin || (!['offline', 'unavailable'].includes(state.localStatus) &&
        !(source === 'file' && largeUploadEnabled() && !state.largeUploadWorkerReady) &&
        !(urlSelected && !urlImportIsReady()) && !(pageSelected && !pageImportIsReady()));
    }
    if (usageEl) usageEl.hidden = isLocalProvider();
    if (historyOpenBtn) {
      historyOpenBtn.hidden = isLocalProvider() || !authIsReady();
      historyOpenBtn.disabled = isLocalProvider() || !authIsReady();
    }
    if (isLocalProvider() && historyDialogEl?.open) closeHistory();

    setText(detailsSummaryEl, isLocalProvider() ? 'Home GPU' : 'AWS');
    const config = activeConfig();
    const minimumSeconds = Math.max(0, Number(config.minDurationSeconds) || DEFAULT_CONFIG.minDurationSeconds);
    const serviceName = cleanText(config.service) || (isLocalProvider() ? 'Home GPU' : 'Amazon Transcribe');
    setText(detailServiceEl, serviceName);
    const minimumLabel = minimumSeconds < 60 ? `${Math.round(minimumSeconds)} sec` : formatClock(minimumSeconds);
    setText(detailMinimumEl, localActive ? `${minimumLabel} for files` : minimumLabel);
    setText(detailPriceEl, `$${Number(state.config.pricePerMinute || DEFAULT_CONFIG.pricePerMinute).toFixed(3)} / min`);
    if (summaryEl) summaryEl.hidden = !hasFiles;
    if (emptyBatchEl) emptyBatchEl.hidden = hasFiles;
    if (costReviewEl) {
      const reviewProvider = cleanText(costReviewEl.dataset.transcribeProviderPanel).toLowerCase();
      const reviewMatches = !reviewProvider || reviewProvider === 'all' || reviewProvider === state.provider;
      costReviewEl.hidden = !hasFiles || !reviewMatches;
    }
    if (uploadActionsEl) uploadActionsEl.hidden = !hasFiles;
  };

  const updateMethodUi = () => {
    const admin = state.admin && isAdminUser();
    const locked = state.busy || state.analyzing || state.view !== 'upload';
    if (providerControlsEl) providerControlsEl.hidden = !admin;
    if (methodEl) methodEl.hidden = !admin;
    methodInputs.forEach((input) => {
      const isLocal = input.value === PROVIDER_LOCAL;
      const localUnavailable = isLocal && (
        state.localConfigLoading ||
        (state.localConfig !== null && (
          state.localConfig?.enabled !== true ||
          state.localConfig?.configured !== true
        ))
      );
      input.disabled = !admin || locked || localUnavailable;
      input.checked = input.value === state.provider;
    });
    if (localRefreshBtn) localRefreshBtn.disabled = !admin || state.localConfigLoading || state.busy;
    setText(methodHelpEl, locked ? 'The service is locked while the batch is running.' : '');
    if (methodHelpEl) methodHelpEl.hidden = !locked;

    if (isLocalProvider()) {
      setText(providerKickerEl, 'Home GPU');
      setText(uploadCopyEl, 'Add media, then choose a transcription service.');
      if (costReviewEl) costReviewEl.dataset.provider = PROVIDER_LOCAL;
      setText(approvalCopyEl, 'Process this media temporarily on my home PC.');
    } else {
      setText(providerKickerEl, 'Amazon Transcribe');
      setText(uploadCopyEl, admin ? 'Add media, then choose a transcription service.' : 'Add audio or video, then review the estimate.');
      if (costReviewEl) costReviewEl.dataset.provider = PROVIDER_AWS;
      setText(approvalCopyEl, 'Upload these files to AWS and approve the estimated Amazon Transcribe charge shown above.');
    }
    syncProviderUi();
  };

  const setView = (view) => {
    const next = ['upload', 'processing', 'results'].includes(view) ? view : 'upload';
    state.view = next;
    if (shellEl) shellEl.dataset.transcribeViewState = next;
    if (uploadViewEl) uploadViewEl.hidden = next !== 'upload';
    if (processingViewEl) processingViewEl.hidden = next !== 'processing';
    if (resultsViewEl) resultsViewEl.hidden = next !== 'results';
  };

  const updateLayoutState = () => {
    const hasResults = state.files.some((item) =>
      item.transcript || ['complete', 'partial', 'failed'].includes(item.status));
    const hasFiles = state.files.length > 0;
    const nextState = state.view === 'processing' || state.busy
      ? 'working'
      : state.view === 'results' || hasResults
        ? 'results'
        : hasFiles
          ? 'ready'
          : 'empty';
    if (document.body) document.body.dataset.toolsState = nextState;
  };

  const setBusy = (busy) => {
    state.busy = Boolean(busy);
    if (fileEl) fileEl.disabled = state.busy || state.analyzing;
    if (addFilesBtn) addFilesBtn.disabled = state.busy || state.analyzing;
    if (dropzoneEl) dropzoneEl.dataset.disabled = state.busy || state.analyzing ? 'true' : 'false';
    if (resetBtn) resetBtn.disabled = state.busy || state.analyzing;
    if (newBtn) newBtn.disabled = state.busy || state.analyzing;
    if (cancelBtn) cancelBtn.disabled = !state.busy;
    if (startBtn) {
      startBtn.classList.toggle('is-busy', state.busy);
    }
    updateMethodUi();
    updateControls();
    updateLayoutState();
  };

  const updateProgress = ({ stateName = 'hidden', ratio = 0, label = '' } = {}) => {
    if (!progressWrapEl || !progressBarEl) return;
    progressWrapEl.dataset.state = stateName;
    if (stateName === 'hidden') {
      progressBarEl.value = 0;
      setText(progressLabelEl, 'Progress');
      return;
    }
    const safeRatio = Math.min(1, Math.max(0, Number(ratio) || 0));
    progressBarEl.value = safeRatio;
    setText(progressLabelEl, label || 'Progress');
  };

  const updateAuthUi = () => {
    if (!window.ToolsAuth) {
      state.admin = false;
      if (isLocalProvider() && !state.files.length && !state.busy) {
        state.provider = PROVIDER_AWS;
      }
      updateMethodUi();
      renderUsage();
      updateControls();
      return;
    }

    const authed = authIsReady();
    const accountSub = authed ? getAuthSub() : '';
    const wasAdmin = state.admin && state.accountSub === accountSub;
    state.admin = authed && isAdminUser();
    if (!state.admin && isLocalProvider() && !state.busy) {
      state.provider = PROVIDER_AWS;
      if (approveEl) approveEl.checked = false;
    }
    if (state.accountSub !== accountSub || (wasAdmin && !state.admin)) {
      state.localConfigRequestId += 1;
      state.localConfig = null;
      state.localConfigLoading = false;
      state.largeUpload = false;
      state.largeUploadWorkerReady = false;
      if (state.busy) {
        state.canceled = true;
        abortActive();
      }
      clearPageScan();
      if (pageUrlEl) pageUrlEl.value = '';
      if (approveEl) approveEl.checked = false;
      const accountBound = (item) => isImportedSource(item) || item.largeSource;
      if (!state.busy && state.view === 'upload' && state.files.some(accountBound)) {
        state.files.filter(accountBound).forEach(discardPreparation);
        state.files = state.files.filter((item) => !accountBound(item));
        renderTable();
        renderResults();
      }
      state.accountSub = accountSub;
      state.usageRequestId += 1;
      state.historyRequestId += 1;
      state.usage = null;
      state.usageLoading = false;
      state.historyItems = [];
      state.historyDeletedIds.clear();
      state.historyNextCursor = '';
      state.historyLoading = false;
      state.historyDetail = null;
      if (historyDialogEl?.open) closeHistory();
      showHistoryList();
    }

    const shouldPreferLocal = state.admin && !wasAdmin && state.providerChoice !== PROVIDER_AWS &&
      state.view === 'upload' && !state.busy;
    if (shouldPreferLocal) {
      const localKnownUnavailable = state.localConfig !== null && (
        state.localConfig?.enabled !== true || state.localConfig?.configured !== true
      );
      state.provider = localKnownUnavailable ? PROVIDER_AWS : PROVIDER_LOCAL;
      if (approveEl) approveEl.checked = false;
      if (processingDetailsEl) processingDetailsEl.open = false;
    }

    updateMethodUi();
    updateSummary();
    if (state.admin && !wasAdmin) void refreshLocalWorkerStatus();
    renderUsage();
    updateControls();
  };

  const reviewQueuedMedia = () => {
    if (state.busy || state.view !== 'upload') return;
    const config = activeConfig();
    const limit = Number(config.maxFilesPerRun) || DEFAULT_CONFIG.maxFilesPerRun;
    const maxBytes = Number(config.maxFileBytes) || DEFAULT_CONFIG.maxFileBytes;
    const increased = largeUploadEnabled();
    const fileLimit = increased && isLocalProvider() && state.largeUploadWorkerReady ? LARGE_UPLOAD_BYTES : maxBytes;
    const maxDuration = Number(config.maxServiceDurationSeconds) || DEFAULT_CONFIG.maxServiceDurationSeconds;
    const formats = supportedFormats();
    let readyCount = 0;
    let estimate = 0;
    for (const item of state.files) {
      if (item.status !== 'ready') continue;
      item.provider = state.provider;
      item.providerIssue = '';
      item.estimatedCostUsd = 0;
      item.billableSeconds = 0;
      if (needsPreparation(item)) continue;
      if (readyCount >= limit) {
        item.providerIssue = `This service accepts up to ${limit} items per batch.`;
        continue;
      }
      if (!isImportedSource(item) || item.preparation) {
        const minimum = isImportedSource(item) && isLocalProvider() ? 0 : Number(config.minDurationSeconds) || 1;
        const uploadLimit = isImportedSource(item) ? maxBytes : fileLimit;
        if (item.largeSource && !increased) item.providerIssue = `File exceeds ${formatBytes(standardFileLimit())}.`;
        else if (!formats.has(item.extension)) item.providerIssue = 'This service does not support the media format.';
        else if (item.bytes > uploadLimit) {
          item.providerIssue = `File exceeds ${formatBytes(uploadLimit)} for this service.`;
          if (increased && !isImportedSource(item)) {
            item.providerIssue = isLocalProvider()
              ? 'Reconnect an updated Home GPU worker for large files.'
              : `AWS limit is ${formatBytes(maxBytes)}. Use Home GPU for larger files.`;
          }
        }
        else if (item.durationSeconds < minimum) item.providerIssue = `Under ${minimum} second${minimum === 1 ? '' : 's'} for this service.`;
        else if (item.durationSeconds > maxDuration) item.providerIssue = `Exceeds this service's ${formatClock(maxDuration)} media limit.`;
        if (item.providerIssue) continue;
      }
      const cost = estimatedCost(item.durationSeconds);
      if (!isLocalProvider() && estimate + cost > Number(config.maxTotalCostUsd || DEFAULT_CONFIG.maxTotalCostUsd)) {
        item.providerIssue = `Total estimate cap is ${formatUsd(config.maxTotalCostUsd || DEFAULT_CONFIG.maxTotalCostUsd)}.`;
        continue;
      }
      readyCount += 1;
      estimate += cost;
      item.billableSeconds = billableSeconds(item.durationSeconds);
      item.estimatedCostUsd = cost;
    }
  };

  const updateSummary = () => {
    const totalCount = state.files.length;
    const readyCount = readyFiles().filter((item) => !needsPreparation(item)).length;
    const skippedCount = state.files.filter((item) => item.status === 'skipped' || item.providerIssue).length;
    const completedCount = completedFiles().length;
    const partialCount = partialFiles().length;
    const failedCount = state.files.filter((item) => item.status === 'failed').length;
    const totalCost = estimatedTotal();
    const runCost = finalTotal();

    if (!totalCount) {
      setStatus(summaryEl, '', '');
      if (summaryEl) summaryEl.hidden = true;
      setText(totalEl, '');
      syncProviderUi();
      return;
    }

    const parts = [];
    if (readyCount) parts.push(`${readyCount} ready`);
    const awaiting = state.files.filter(needsPreparation).length;
    if (awaiting) parts.push(`${awaiting} awaiting preparation`);
    if (skippedCount) parts.push(`${skippedCount} skipped`);
    if (completedCount) parts.push(`${completedCount} complete`);
    if (partialCount) parts.push(`${partialCount} partial`);
    if (failedCount) parts.push(`${failedCount} failed`);
    if (!parts.length) parts.push(`${totalCount} selected`);
    if (summaryEl) summaryEl.hidden = false;
    setStatus(
      summaryEl,
      parts.join(' · '),
      skippedCount || partialCount || failedCount ? 'warning' : 'success'
    );
    setText(totalEl, awaiting ? 'Pending preparation' : formatUsd(completedCount || partialCount ? runCost : totalCost));
    syncProviderUi();
  };

  const statusLabel = (item) => {
    if (item.providerIssue) return item.providerIssue;
    if (item.status === 'checking') return 'Checking';
    if (item.status === 'preparing') return 'Preparing media';
    if (item.status === 'prepare-error') return item.prepareError || 'Preparation failed';
    if (needsPreparation(item)) return 'Media must be prepared';
    if (item.status === 'skipped') return `Skipped: ${item.skipReason || 'Not eligible'}`;
    if (item.status === 'ready') return 'Ready';
    if (item.status === 'presigning') return item.provider === PROVIDER_LOCAL ? 'Requesting secure ticket' : 'Preparing upload';
    if (item.status === 'uploading') return `Uploading ${Math.round((Number(item.progress) || 0) * 100)}%`;
    if (item.status === 'starting') return item.provider === PROVIDER_LOCAL ? 'Starting home PC job' : 'Starting job';
    if (item.status === 'transcribing') {
      if (item.provider === PROVIDER_LOCAL && item.localStage) {
        const progress = Math.round(Math.min(1, Math.max(0, Number(item.localProgress) || 0)) * 100);
        return `${item.localStage}${progress ? ` ${progress}%` : ''}`;
      }
      return 'Transcribing';
    }
    if (item.status === 'complete') return 'Complete';
    if (item.status === 'partial') {
      const endedAt = Number(item.transcriptEndSeconds);
      return endedAt > 0 ? `Partial: ended near ${formatClock(endedAt)}` : 'Partial transcript';
    }
    if (item.status === 'failed') return `Failed: ${item.error || 'Transcription failed'}`;
    if (item.status === 'canceled') return 'Canceled';
    return cleanText(item.status) || 'Pending';
  };

  const rowTone = (item) => {
    if (item.status === 'skipped' || item.providerIssue || item.status === 'prepare-error') return 'warning';
    if (item.status === 'partial') return 'warning';
    if (item.status === 'failed') return 'error';
    if (item.status === 'complete') return 'success';
    if (item.status === 'uploading' || item.status === 'transcribing') return 'active';
    return '';
  };

  const canRemoveItem = (item) => !state.busy &&
    !state.analyzing &&
    !['presigning', 'uploading', 'starting', 'transcribing'].includes(String(item?.status || ''));

  const canResumeItem = (item) => !state.busy && !state.analyzing && isRecoverableItem(item);

  const resumableFiles = () => state.files.filter(isRecoverableItem);

  const renderTable = () => {
    reviewQueuedMedia();
    if (tableWrapEl) tableWrapEl.hidden = state.files.length === 0;
    fileRowsEl.innerHTML = state.files.map((item) => {
      const removable = canRemoveItem(item);
      const resumable = canResumeItem(item);
      const metadata = [
        item.sourceKind === 'page' ? 'Web page' : item.sourceKind === 'url' ? 'YouTube' : '',
        !isImportedSource(item) || item.bytes > 0 ? formatBytes(item.bytes) : '',
        item.extension ? item.extension.toUpperCase() : '',
        item.sourceKind === 'file' && item.mediaFilename ? 'Audio only' : '',
        !item.durationSeconds && isImportedSource(item) ? 'Duration checked on home PC' : ''
      ].filter(Boolean).join(' · ');
      const showStatus = item.status !== 'ready' || Boolean(item.providerIssue) || needsPreparation(item);
      return `
      <article class="transcribe-file-card" data-tone="${escapeHtml(rowTone(item))}">
        <div class="transcribe-file-main">
          <span class="transcribe-file-name">${escapeHtml(item.name)}</span>
          <span class="transcribe-file-meta">${escapeHtml(metadata)}</span>
        </div>
        <span class="transcribe-file-duration">${escapeHtml(item.durationSeconds ? formatClock(item.durationSeconds) : '—')}</span>
        ${showStatus ? `<span class="transcribe-file-status">${escapeHtml(statusLabel(item))}</span>` : ''}
        <div class="transcribe-file-actions">
          ${resumable ? `
            <button
              type="button"
              class="transcribe-file-resume"
              data-transcribe-file-resume
              data-id="${escapeHtml(item.id)}"
            >Resume</button>
          ` : ''}
          <button
            type="button"
            class="transcribe-file-remove"
            data-transcribe-file-remove
            data-id="${escapeHtml(item.id)}"
            aria-label="Remove ${escapeHtml(item.name)} from queue"
            ${removable ? '' : 'disabled'}
          ><span aria-hidden="true">×</span></button>
        </div>
      </article>
    `;
    }).join('');
    updateSummary();
    updateControls();
    updateLayoutState();
    renderProcessingList();
  };

  const renderProcessingList = () => {
    if (!processingRowsEl) return;
    const processItems = acceptedFiles().filter((item) => item.status !== 'skipped');
    if (!processItems.length) {
      processingRowsEl.innerHTML = '<p class="transcribe-empty">Waiting for eligible files.</p>';
      return;
    }
    processingRowsEl.innerHTML = processItems.map((item) => `
      <article class="transcribe-process-card" data-tone="${escapeHtml(rowTone(item))}">
        <div>
          <span class="transcribe-file-name">${escapeHtml(item.name)}</span>
          <span class="transcribe-file-meta">${escapeHtml(item.durationSeconds ? formatClock(item.durationSeconds) : isImportedSource(item) ? 'Checking duration on home PC' : '')}</span>
        </div>
        <span class="transcribe-file-status">${escapeHtml(statusLabel(item))}</span>
      </article>
    `).join('');
  };

  const renderResults = () => {
    if (!resultsEl) return;
    const resultItems = state.files.filter((item) =>
      item.transcript || ['complete', 'partial', 'failed', 'canceled'].includes(item.status));
    const completedCount = completedFiles().length;
    const partialCount = partialFiles().length;
    const failedCount = state.files.filter((item) => item.status === 'failed').length;
    const canceledCount = state.files.filter((item) => item.status === 'canceled').length;
    const skippedCount = state.files.filter((item) => item.status === 'skipped').length;
    const resumeCount = resumableFiles().length;
    if (resumeAllBtn) {
      resumeAllBtn.hidden = resumeCount === 0;
      resumeAllBtn.disabled = state.busy || state.analyzing || resumeCount === 0;
      setText(resumeAllBtn, `Resume all ${resumeCount} pending`);
    }
    if (resultsSummaryEl) {
      const summaryParts = [];
      if (completedCount) summaryParts.push(`${completedCount} complete`);
      if (partialCount) summaryParts.push(`${partialCount} partial`);
      if (failedCount) summaryParts.push(`${failedCount} failed`);
      if (canceledCount) summaryParts.push(`${canceledCount} canceled`);
      if (skippedCount) summaryParts.push(`${skippedCount} skipped`);
      if (!isLocalProvider() && resultItems.length) summaryParts.push(`${formatUsd(finalTotal())} estimated`);
      setText(
        resultsSummaryEl,
        resultItems.length
          ? summaryParts.join(' · ')
          : 'Completed transcripts will appear below.'
      );
    }
    if (!resultItems.length) {
      state.selectedResultId = '';
      if (resultPickerEl) resultPickerEl.textContent = '';
      resultsEl.innerHTML = '<p class="transcribe-empty">Completed transcripts will appear here.</p>';
      return;
    }
    const selected = resultItems.find((item) => item.id === state.selectedResultId) ||
      resultItems.find((item) => item.transcript) || resultItems[0];
    state.selectedResultId = selected.id;
    if (resultPickerEl) {
      resultPickerEl.innerHTML = `<ul class="transcribe-result-picker-list">${resultItems.map((item) => `
        <li>
          <button type="button" class="transcribe-result-option" data-transcribe-result-id="${escapeHtml(item.id)}"
            data-tone="${escapeHtml(rowTone(item))}" aria-controls="transcribe-results" aria-pressed="${item === selected}">
            <span class="transcribe-result-option-name">${escapeHtml(item.name)}</span>
            <span class="transcribe-result-option-status">${escapeHtml(item.status === 'failed' ? 'Failed' : statusLabel(item))}</span>
          </button>
        </li>`).join('')}</ul>`;
    }
    resultsEl.innerHTML = (resultPickerEl ? [selected] : resultItems).map((item) => {
      const transcript = String(item.transcript || '').trim();
      const isComplete = item.status === 'complete';
      const isPartial = item.status === 'partial';
      const resumable = canResumeItem(item);
      const status = isComplete
        ? item.provider === PROVIDER_LOCAL
          ? 'Completed on Home GPU'
          : `Estimated charge: ${formatUsd(item.costUsd || item.estimatedCostUsd || 0)} · ${item.billableSeconds || 0} billable sec`
        : isPartial
          ? item.provider === PROVIDER_LOCAL
            ? item.error || 'The transcript may have ended before the source media.'
            : `${item.error || 'The transcript may have ended before the source media.'} Estimated charge: ${formatUsd(item.costUsd || item.estimatedCostUsd || 0)}.`
          : item.error || (item.status === 'canceled' ? 'Canceled' : 'Transcription failed.');
      return `
        <article class="transcribe-result" data-status="${escapeHtml(item.status)}" data-id="${escapeHtml(item.id)}">
          <div class="transcribe-result-header">
            <div>
              <h3 tabindex="-1">${escapeHtml(item.name)}</h3>
              ${item.durationSeconds ? `<p>${escapeHtml(formatClock(item.durationSeconds))} · ${escapeHtml(item.status === 'failed' ? 'Failed' : statusLabel(item))}</p>` : ''}
              <p>${escapeHtml(status)}</p>
            </div>
            ${transcript || resumable ? `
              <div class="transcribe-result-actions">
                ${resumable ? `<button type="button" class="btn-secondary" data-transcribe-action="resume" data-id="${escapeHtml(item.id)}">Resume</button>` : ''}
                ${transcript ? `<button type="button" class="btn-secondary" data-transcribe-action="copy" data-id="${escapeHtml(item.id)}">Copy</button>` : ''}
                ${transcript ? `<button type="button" class="btn-secondary" data-transcribe-action="download" data-id="${escapeHtml(item.id)}">Download .txt</button>` : ''}
              </div>
            ` : ''}
          </div>
          ${transcript
            ? `<textarea readonly aria-label="${escapeHtml(`Transcript for ${item.name}`)}">${escapeHtml(transcript)}</textarea>`
            : '<p class="transcribe-result-error">No transcript was produced for this file.</p>'}
        </article>
      `;
    }).join('');
  };

  const updateControls = () => {
    updateMethodUi();
    const readyCount = readyFiles().length;
    const preparing = state.files.some((item) => item.status === 'preparing');
    const needsMedia = state.files.some(needsPreparation);
    if (preparationStatusEl) {
      const message = preparing ? 'Preparing media for either transcription service…' : needsMedia
        ? state.mediaPreparation
          ? 'Retry preparation or remove the item before starting.'
          : 'Imported videos need the home PC. Retry when it is online or remove the video and add a file.'
        : '';
      setStatus(preparationStatusEl, message, needsMedia && !preparing ? 'warning' : '');
      preparationStatusEl.hidden = !message;
    }
    if (retryPreparationBtn) retryPreparationBtn.hidden = preparing || !needsMedia || !state.mediaPreparation;
    if (!state.busy && approveEl?.checked && (needsMedia || approvedBatch !== currentBatch())) approveEl.checked = false;
    const approved = Boolean(approveEl?.checked && approvedBatch);
    const pickerDisabled = state.busy || state.analyzing;
    if (fileEl) fileEl.disabled = pickerDisabled;
    if (addFilesBtn) addFilesBtn.disabled = pickerDisabled;
    if (addMoreFilesBtn) addMoreFilesBtn.disabled = pickerDisabled;
    if (urlEl) urlEl.disabled = pickerDisabled || !urlImportIsReady();
    if (addUrlBtn) addUrlBtn.disabled = pickerDisabled || !urlImportIsReady() || !String(urlEl?.value || '').trim();
    const pageDisabled = pickerDisabled || state.sourceKind !== 'page' || !pageImportIsReady();
    if (pageUrlEl) pageUrlEl.disabled = pageDisabled;
    if (findVideosBtn) {
      findVideosBtn.disabled = pageDisabled || Boolean(state.pageScanController) || !String(pageUrlEl?.value || '').trim();
    }
    if (pageVideosEl) pageVideosEl.disabled = pageDisabled || Boolean(state.pageScanController);
    if (addPageVideosBtn) addPageVideosBtn.disabled = pageDisabled || !selectedPageCandidateIds().length;
    if (dropzoneEl) {
      dropzoneEl.dataset.disabled = pickerDisabled ? 'true' : 'false';
      dropzoneEl.setAttribute('aria-disabled', pickerDisabled ? 'true' : 'false');
    }
    if (approveEl) approveEl.disabled = state.busy || state.analyzing || needsMedia || readyCount === 0;
    if (startBtn) {
      const urlsReady = !readyFiles().some((item) => item.sourceKind === 'url' && !item.preparation) || urlImportIsReady();
      const pagesReady = !readyFiles().some((item) => item.sourceKind === 'page' && !item.preparation) || pageImportIsReady();
      const ready = authIsReady() && runConfigIsValid() && !needsMedia && urlsReady && pagesReady && approved && readyCount > 0;
      startBtn.disabled = state.busy || state.analyzing || !ready;
      startBtn.dataset.ready = ready ? 'true' : 'false';
    }
    if (resumeAllBtn) {
      const count = resumableFiles().length;
      resumeAllBtn.hidden = count === 0;
      resumeAllBtn.disabled = state.busy || state.analyzing || count === 0;
      setText(resumeAllBtn, `Resume all ${count} pending`);
    }
  };

  const readJson = async (res) => {
    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }
    if (!res.ok || data?.ok === false) {
      const err = new Error(responseErrorMessage(data, `Request failed (${res.status}).`));
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  };

  const authFetchJson = async (url, options = {}) => {
    if (!window.ToolsAuth || !window.ToolsAuth.fetchWithAuth) {
      throw new Error('Sign in before starting transcription jobs.');
    }
    const res = await window.ToolsAuth.fetchWithAuth(url, options);
    return readJson(res);
  };

  const workerFetch = (workerOrigin, path, ticket = '', options = {}) => {
    const origin = normalizeWorkerOrigin(workerOrigin);
    const headers = new Headers(options.headers || {});
    if (ticket) headers.set('Authorization', `Bearer ${ticket}`);
    const requestOptions = {
      ...options,
      headers,
      redirect: 'error',
      credentials: 'omit',
      cache: options.cache || 'no-store'
    };
    if (isLoopbackWorkerOrigin(origin)) requestOptions.targetAddressSpace = 'loopback';
    const request = new Request(new URL(path, `${origin}/`), requestOptions);
    return fetch(request);
  };

  const workerFetchJson = async (...args) => readJson(await workerFetch(...args));

  const refreshLocalWorkerStatus = async () => {
    if (!isAdminUser() || state.localConfigLoading) return;
    const requestId = ++state.localConfigRequestId;
    state.localConfigLoading = true;
    state.localUrlImportReady = false;
    state.localPageImportReady = false;
    state.mediaPreparation = false;
    const ownerSub = getAuthSub();
    const isCurrent = () => requestId === state.localConfigRequestId && ownerSub === getAuthSub() && isAdminUser();
    setLocalStatus('checking', 'Checking Home GPU...');
    updateMethodUi();
    const fallbackToAws = (message, status = 'unavailable') => {
      if (!isCurrent()) return;
      state.largeUploadWorkerReady = false;
      const canSwitch = !state.busy && state.view === 'upload' && canOfferAws(state.files, state.mediaPreparation);
      if (canSwitch && isLocalProvider() && state.providerChoice !== PROVIDER_LOCAL) {
        state.provider = PROVIDER_AWS;
        if (approveEl) approveEl.checked = false;
        if (processingDetailsEl) processingDetailsEl.open = false;
      }
      if (canSwitch) message += ' Review and approve the AWS upload and price before starting.';
      else if (state.files.some(isImportedSource) && !state.mediaPreparation) {
        message += ' Reconnect to retrieve imported media or add a file.';
      }
      setLocalStatus(status, message);
    };

    try {
      let config;
      try {
        config = await authFetchJson(`${API_BASE}/local-config`, { method: 'GET', signal: AbortSignal.timeout(5000) });
      } catch {
        fallbackToAws('Home GPU availability could not be checked.', 'offline');
        return;
      }

      if (!isCurrent()) return;
      state.localConfig = { ...config };
      if (!canIncreaseLimit()) state.largeUpload = false;
      if (config.enabled !== true || config.configured !== true) {
        const message = cleanText(config.disabledReason) || (config.enabled !== true
          ? 'Home GPU processing is disabled.'
          : 'Home GPU is not configured.');
        fallbackToAws(message);
        return;
      }
      let workerOrigin;
      try {
        workerOrigin = normalizeWorkerOrigin(config.workerOrigin);
      } catch {
        fallbackToAws('Home GPU is not configured correctly.');
        return;
      }
      state.localConfig.workerOrigin = workerOrigin;

      try {
        const health = await workerFetchJson(workerOrigin, '/v1/health', '', {
          method: 'GET', signal: AbortSignal.timeout(2500), redirect: 'error', credentials: 'omit'
        });
        if (!isCurrent()) return;
        const capabilities = health?.capabilities || {};
        state.mediaPreparation = capabilities.mediaPreparation === true;
        state.localUrlImportReady = state.mediaPreparation ? capabilities.urlPreparation === true : capabilities.urlImport === true;
        state.localPageImportReady = state.mediaPreparation ? capabilities.pagePreparation === true : capabilities.pageImport === true;
        if (health?.busy === true) {
          fallbackToAws('Home GPU is busy.');
        } else if (health?.ready === true) {
          state.largeUploadWorkerReady = capabilities.largeUploadMaxBytes === LARGE_UPLOAD_BYTES;
          setLocalStatus('online', 'Home PC is online.');
          if (!state.providerChoice && !state.busy && state.view === 'upload' && !approveEl?.checked) {
            state.provider = PROVIDER_LOCAL;
          }
        } else if (state.mediaPreparation) {
          fallbackToAws('Media preparation is available. Home GPU transcription is unavailable.');
        } else {
          throw new Error('Worker is not ready.');
        }
      } catch {
        fallbackToAws('Home GPU is offline. Start the worker, then check again.', 'offline');
      }
    } finally {
      if (requestId === state.localConfigRequestId) {
        state.localConfigLoading = false;
        renderTable();
        if (!isLocalProvider()) void loadUsage();
      }
    }
  };

  const formatUsageLimitUsd = (value) => {
    const amount = Math.max(0, Number(value) || 0);
    return Number.isInteger(amount) ? `$${amount.toFixed(0)}` : formatUsageUsd(amount);
  };

  const renderUsage = () => {
    if (usageEl) usageEl.hidden = isLocalProvider();
    if (isLocalProvider()) return;
    const configuredLimit = Math.max(0, Number(state.config.dailyCostLimitUsd || 100) || 100);
    const formattedConfiguredLimit = formatUsageLimitUsd(configuredLimit);
    if (!authIsReady()) {
      setText(usageValueEl, `-- / ${formattedConfiguredLimit}`);
      if (usageProgressEl) {
        usageProgressEl.max = configuredLimit;
        usageProgressEl.value = 0;
        usageProgressEl.textContent = 'Reserved budget unavailable';
      }
      setText(usageTooltipEl, 'Sign in to view today\'s reserved AWS Transcribe safety budget. This is not billed spend.');
      if (usageEl) {
        usageEl.dataset.tone = '';
        usageEl.setAttribute('aria-label', 'Today\'s reserved AWS Transcribe safety budget is available after sign-in');
      }
      return;
    }
    if (state.usageLoading && !state.usage) {
      setText(usageValueEl, `Loading / ${formattedConfiguredLimit}`);
      setText(usageTooltipEl, 'Checking today\'s reserved Amazon Transcribe safety budget...');
      if (usageEl) usageEl.setAttribute('aria-label', 'Loading today\'s reserved AWS Transcribe safety budget');
      return;
    }
    if (!state.usage) {
      setText(usageValueEl, `-- / ${formattedConfiguredLimit}`);
      setText(usageTooltipEl, 'The reserved AWS Transcribe safety budget is temporarily unavailable.');
      if (usageEl) usageEl.setAttribute('aria-label', 'Today\'s reserved AWS Transcribe safety budget is temporarily unavailable');
      return;
    }
    const usedUsd = Math.max(0, Number(state.usage.usedUsd) || 0);
    const limitUsd = Math.max(0, Number(state.usage.limitUsd) || configuredLimit);
    const remainingUsd = Math.max(0, Number(state.usage.remainingUsd ?? (limitUsd - usedUsd)) || 0);
    const fileCount = Math.max(0, Number(state.usage.fileCount) || 0);
    const formattedUsage = `${formatUsageUsd(usedUsd)} / ${formatUsageLimitUsd(limitUsd)}`;
    setText(usageValueEl, formattedUsage);
    if (usageProgressEl) {
      usageProgressEl.max = limitUsd || 100;
      usageProgressEl.value = Math.min(usedUsd, limitUsd || usedUsd);
      usageProgressEl.textContent = `${formatUsageUsd(usedUsd)} reserved of ${formatUsageUsd(limitUsd)}`;
    }
    const usageDetails = `AWS reserved safety budget: ${formatUsageUsd(remainingUsd)} remaining · ${fileCount} file${fileCount === 1 ? '' : 's'} · ${formatUtcReset(state.usage.resetsAt)} · not billed spend`;
    setText(usageTooltipEl, usageDetails);
    if (usageEl) {
      const ratio = limitUsd > 0 ? usedUsd / limitUsd : 0;
      usageEl.dataset.tone = ratio >= 1 ? 'error' : ratio >= .8 ? 'warning' : '';
      usageEl.setAttribute('aria-label', `Today\'s reserved AWS Transcribe safety budget: ${formattedUsage}; this is not billed spend`);
    }
  };

  const loadUsage = async () => {
    if (isLocalProvider()) {
      state.usageRequestId += 1;
      state.usageLoading = false;
      renderUsage();
      return;
    }
    const sub = getAuthSub();
    const requestId = ++state.usageRequestId;
    if (!sub) {
      state.usage = null;
      state.usageLoading = false;
      renderUsage();
      return;
    }
    state.usageLoading = true;
    renderUsage();
    try {
      const data = await authFetchJson(`${API_BASE}/usage`, { method: 'GET' });
      if (requestId !== state.usageRequestId || sub !== getAuthSub()) return;
      state.usage = data?.usage && typeof data.usage === 'object' ? data.usage : null;
    } catch {
      if (requestId !== state.usageRequestId || sub !== getAuthSub()) return;
      state.usage = null;
    } finally {
      if (requestId === state.usageRequestId) {
        state.usageLoading = false;
        renderUsage();
      }
    }
  };

  const historyItemId = (item) => cleanText(item?.id || item?.jobName);

  const historyItemMeta = (item) => {
    const status = String(item?.status || '').toUpperCase() === 'PARTIAL' ? 'Needs review' : 'Complete';
    const cost = Number(item?.costUsd);
    const parts = [status, formatHistoryDate(item?.completedAt)];
    if (item?.costUsd !== null && item?.costUsd !== undefined && Number.isFinite(cost)) parts.push(`Est. AWS charge ${formatUsd(cost)}`);
    if (Number(item?.durationSeconds) > 0) parts.push(formatClock(item.durationSeconds));
    return parts.join(' · ');
  };

  const renderHistoryList = () => {
    if (!historyListEl) return;
    if (!state.historyItems.length) {
      historyListEl.innerHTML = state.historyLoading
        ? '<p class="transcribe-empty">Loading transcript history...</p>'
        : '<p class="transcribe-empty">No saved transcripts yet. Completed Amazon Transcribe results collected by this browser will appear here.</p>';
    } else {
      const selectedId = historyItemId(state.historyDetail);
      historyListEl.innerHTML = state.historyItems.map((item) => `
        <button type="button" class="transcribe-history-item" data-transcribe-history-action="view"
          data-id="${escapeHtml(historyItemId(item))}" aria-controls="transcribe-history-detail" aria-pressed="${historyItemId(item) === selectedId}">
          <span class="transcribe-history-item-title">${escapeHtml(item.filename || 'media')}</span>
          <span class="transcribe-history-item-meta">${escapeHtml(historyItemMeta(item))}</span>
        </button>
      `).join('');
    }
    if (historyLoadMoreBtn) {
      historyLoadMoreBtn.hidden = !state.historyNextCursor;
      historyLoadMoreBtn.disabled = state.historyLoading;
    }
    if (historyRefreshBtn) historyRefreshBtn.disabled = state.historyLoading;
    setStatus(
      historyStatusEl,
      state.historyLoading
        ? 'Loading transcript history...'
        : state.historyItems.length
          ? `${state.historyItems.length} saved transcript${state.historyItems.length === 1 ? '' : 's'} loaded.`
          : 'No saved transcripts yet.',
      ''
    );
  };

  const showHistoryList = () => {
    state.historyDetailRequestId += 1;
    state.historyDetail = null;
    historyMenuEl?.hidePopover?.();
    if (historyDialogEl) delete historyDialogEl.dataset.historyDetail;
    if (historyDetailEl) historyDetailEl.hidden = true;
    if (historyEmptyDetailEl) historyEmptyDetailEl.hidden = false;
    if (historyTranscriptEl) historyTranscriptEl.value = '';
    renderHistoryList();
  };

  const renderHistoryDetail = () => {
    const item = state.historyDetail;
    if (!item) {
      showHistoryList();
      return;
    }
    if (historyDialogEl) historyDialogEl.dataset.historyDetail = 'true';
    if (historyDetailEl) historyDetailEl.hidden = false;
    if (historyEmptyDetailEl) historyEmptyDetailEl.hidden = true;
    setText(historyDetailNameEl, item.filename || 'Transcript');
    setText(historyDetailMetaEl, historyItemMeta(item));
    if (historyTranscriptEl) historyTranscriptEl.value = String(item.transcript || '');
    historyListEl?.querySelectorAll('[data-transcribe-history-action="view"]').forEach((button) => {
      button.setAttribute('aria-pressed', String(button.dataset.id === historyItemId(item)));
    });
  };

  const loadHistory = async ({ append = false } = {}) => {
    if (isLocalProvider()) return;
    const sub = getAuthSub();
    if (!sub || state.historyLoading) return;
    const cursor = append ? state.historyNextCursor : '';
    const requestId = ++state.historyRequestId;
    let loadError = '';
    state.historyLoading = true;
    if (!append) {
      state.historyItems = [];
      state.historyNextCursor = '';
    }
    renderHistoryList();
    const params = new URLSearchParams({ limit: String(HISTORY_PAGE_SIZE) });
    if (cursor) params.set('cursor', cursor);
    try {
      const data = await authFetchJson(`${API_BASE}/history?${params.toString()}`, { method: 'GET' });
      if (requestId !== state.historyRequestId || sub !== getAuthSub()) return;
      const items = Array.isArray(data?.items)
        ? data.items.filter((item) => !state.historyDeletedIds.has(historyItemId(item)))
        : [];
      const knownIds = new Set(state.historyItems.map(historyItemId));
      state.historyItems = append
        ? [...state.historyItems, ...items.filter((item) => !knownIds.has(historyItemId(item)))]
        : items;
      state.historyNextCursor = cleanText(data?.nextCursor);
    } catch (err) {
      if (requestId !== state.historyRequestId || sub !== getAuthSub()) return;
      loadError = err?.message || 'Unable to load transcript history.';
    } finally {
      if (requestId === state.historyRequestId) {
        state.historyLoading = false;
        renderHistoryList();
        if (loadError) setStatus(historyStatusEl, loadError, 'error');
      }
    }
  };

  const loadHistoryDetail = async (id) => {
    const safeId = cleanText(id);
    const sub = getAuthSub();
    if (!safeId || !sub) return;
    const requestId = ++state.historyDetailRequestId;
    historyMenuEl?.hidePopover?.();
    setStatus(historyStatusEl, 'Loading transcript...', '');
    try {
      const data = await authFetchJson(`${API_BASE}/history?job=${encodeURIComponent(safeId)}`, { method: 'GET' });
      if (requestId !== state.historyDetailRequestId || sub !== getAuthSub() || !historyDialogEl?.open) return;
      if (!data?.item || typeof data.item !== 'object' || state.historyDeletedIds.has(safeId)) {
        throw new Error('The saved transcript was not found.');
      }
      state.historyDetail = data.item;
      renderHistoryDetail();
      setStatus(historyStatusEl, '', '');
      if (historyBackBtn?.getClientRects().length) historyBackBtn.focus();
      else historyDetailNameEl?.focus({ preventScroll: true });
    } catch (err) {
      if (requestId !== state.historyDetailRequestId || sub !== getAuthSub() || !historyDialogEl?.open) return;
      setStatus(historyStatusEl, err?.message || 'Unable to load this transcript.', 'error');
    }
  };

  const openHistory = () => {
    if (isLocalProvider()) return;
    if (!authIsReady()) {
      setStatus(runStatusEl, 'Sign in to view your account\'s AWS transcript history.', 'warning');
      return;
    }
    showHistoryList();
    if (typeof historyDialogEl?.showModal === 'function') historyDialogEl.showModal();
    else historyDialogEl?.setAttribute('open', '');
    void loadHistory();
  };

  const closeHistory = () => {
    historyMenuEl?.hidePopover?.();
    if (typeof historyDialogEl?.close === 'function' && historyDialogEl.open) historyDialogEl.close();
    else historyDialogEl?.removeAttribute('open');
  };

  const deleteHistoryDetail = async () => {
    const item = state.historyDetail;
    const id = historyItemId(item);
    const sub = getAuthSub();
    historyMenuEl?.hidePopover?.();
    historyMenuTrigger?.focus({ preventScroll: true });
    if (!id || !window.confirm(`Delete the saved transcript for "${item.filename || 'this file'}"?`)) return;
    if (historyDeleteBtn) historyDeleteBtn.disabled = true;
    try {
      await authFetchJson(`${API_BASE}/history?job=${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (sub !== getAuthSub()) return;
      state.historyDeletedIds.add(id);
      state.historyItems = state.historyItems.filter((entry) => historyItemId(entry) !== id);
      if (historyItemId(state.historyDetail) === id) {
        showHistoryList();
        if (historyDialogEl?.open) (historyListEl?.querySelector('button') || historyRefreshBtn)?.focus();
      } else renderHistoryList();
      setStatus(historyStatusEl, 'Saved transcript deleted.', 'success');
    } catch (err) {
      if (sub === getAuthSub()) setStatus(historyStatusEl, err?.message || 'Unable to delete this transcript.', 'error');
    } finally {
      if (historyDeleteBtn) historyDeleteBtn.disabled = false;
    }
  };

  const loadConfig = async () => {
    try {
      const res = await fetch(`${API_BASE}/config`, { method: 'GET' });
      const data = await readJson(res);
      state.config = { ...DEFAULT_CONFIG, ...data };
      if (state.config.configured !== true) {
        throw new Error('Transcribe is not fully configured on the server.');
      }
      updateSummary();
      if (historyPrivacyEl) {
        const days = Math.max(1, Number(state.config.historyRetentionDays) || 90);
        setText(historyPrivacyEl, `Saved AWS transcripts, filenames, and job metadata are retained for ${days} days. Uploaded media is removed after processing; abandoned uploads use the configured S3 lifecycle.`);
      }
      renderUsage();
    } catch (err) {
      setStatus(runStatusEl, err?.message || 'Transcribe configuration is unavailable.', 'warning');
      state.config = { ...DEFAULT_CONFIG, configured: false };
      updateControls();
    }
  };

  const probeDuration = (file, extension) => new Promise((resolve) => {
    if (!file || !window.URL || typeof window.URL.createObjectURL !== 'function') {
      resolve(null);
      return;
    }

    const src = window.URL.createObjectURL(file);
    const tag = VIDEO_FORMATS.has(extension) || String(file.type || '').toLowerCase().startsWith('video/')
      ? 'video'
      : 'audio';
    const el = document.createElement(tag);
    let done = false;
    let timeoutId = null;

    const finish = (value) => {
      if (done) return;
      done = true;
      if (timeoutId) window.clearTimeout(timeoutId);
      try {
        el.removeAttribute('src');
        el.load();
      } catch {}
      try {
        window.URL.revokeObjectURL(src);
      } catch {}
      const duration = Number(value);
      resolve(Number.isFinite(duration) && duration > 0 ? duration : null);
    };

    timeoutId = window.setTimeout(() => finish(null), DURATION_TIMEOUT_MS);
    el.preload = 'metadata';
    el.muted = true;
    el.playsInline = true;
    el.onloadedmetadata = () => finish(el.duration);
    el.onerror = () => finish(null);
    el.src = src;
  });

  const prepareSelectedFile = async (item, maxBytes) => {
    const mov = item.extension === 'mov';
    if (VIDEO_FORMATS.has(item.extension) || item.contentType.toLowerCase().startsWith('video/')) {
      const audioTrack = await inspectAudioTrack(item.file, item.extension);
      if (audioTrack.checked && !audioTrack.hasAudio) return 'No audio track found.';
      if (audioTrack.malformedTimeline) {
        return mov
          ? 'Malformed MOV timing detected. Export the audio and try again.'
          : 'Malformed MP4 timing detected. Repair/remux the file or export audio-only before transcribing.';
      }
    }

    if (mov || (item.largeSource && VIDEO_FORMATS.has(item.extension))) {
      setStatus(runStatusEl, `Extracting audio from ${item.name} on this device…`, '');
      try {
        const { extractMovAudio } = await import(fileEl.dataset.movModule);
        const audio = await extractMovAudio(item.file, maxBytes);
        if (audio.skipReason) return audio.skipReason;
        item.durationSeconds = audio.durationSeconds;
        if (audio.blob) {
          item.mediaFilename = preparedFilename(item.name, audio.format);
          item.file = new File([audio.blob], item.mediaFilename, { type: audio.blob.type });
          item.extension = audio.format;
          item.contentType = item.file.type;
          item.bytes = item.file.size;
        }
      } catch {
        if (mov) return 'Could not extract MOV audio. Export the audio as M4A or WAV and try again.';
      }
    }
    if (!item.durationSeconds) {
      item.durationSeconds = await probeDuration(item.file, item.extension);
      if (!item.durationSeconds && !mov && item.extension !== 'amr') {
        try {
          const { readMediaDuration } = await import(fileEl.dataset.movModule);
          item.durationSeconds = await readMediaDuration(item.file);
        } catch {
          return 'Unable to read duration before upload.';
        }
      }
    }
    return Number.isFinite(item.durationSeconds) && item.durationSeconds > 0
      ? '' : 'Unable to read duration before upload.';
  };

  const analyzeSelectedFiles = async (selectedFiles) => {
    const files = Array.from(selectedFiles || fileEl.files || []);
    if (fileEl) fileEl.value = '';
    if (!files.length) {
      setStatus(runStatusEl, state.files.length ? 'No new files selected.' : '', '');
      updateControls();
      return;
    }

    const restorePickerFocus = [addFilesBtn, addMoreFilesBtn].includes(document.activeElement);
    const normalLimit = standardFileLimit();
    const existingFingerprints = new Set(state.files.map((item) => item.fingerprint).filter(Boolean));
    const newItems = files.map((file, index) => {
      const item = createFileItem(file, state.files.length + index);
      item.largeSource = item.bytes > normalLimit;
      if (existingFingerprints.has(item.fingerprint)) {
        item.status = 'skipped';
        item.skipReason = 'Already added.';
      } else {
        existingFingerprints.add(item.fingerprint);
      }
      return item;
    });

    const alreadyQueued = countedForRunLimit();
    state.files = [...state.files, ...newItems];
    await checkSelectedFiles(newItems, alreadyQueued, restorePickerFocus);
  };

  const checkSelectedFiles = async (newItems, alreadyQueued, restorePickerFocus = false) => {
    setView('upload');
    state.analyzing = true;
    setBusy(false);
    updateControls();
    updateLayoutState();
    if (approveEl) approveEl.checked = false;
    renderTable();
    renderResults();
    setStatus(runStatusEl, `Checking ${newItems.length} added file${newItems.length === 1 ? '' : 's'}...`, '');

    let addedAcceptedCount = 0;

    for (let i = 0; i < newItems.length; i += 1) {
      const item = newItems[i];
      if (!state.files.includes(item)) continue;
      if (item.sizeSkipped) {
        item.status = 'checking';
        item.sizeSkipped = false;
        item.skipReason = '';
      }
      if (item.status === 'skipped') {
        renderTable();
        continue;
      }
      if (alreadyQueued + addedAcceptedCount >= queueLimit()) {
        item.status = 'skipped';
        item.skipReason = `Batch limit is ${queueLimit()} items.`;
        renderTable();
        continue;
      }
      if (!FILE_INPUT_FORMATS.has(item.extension)) {
        item.status = 'skipped';
        item.skipReason = 'Unsupported file type.';
        renderTable();
        continue;
      }
      if (!item.bytes) {
        item.status = 'skipped';
        item.skipReason = 'Empty file.';
        renderTable();
        continue;
      }
      const maxBytes = largeUploadEnabled() ? LARGE_UPLOAD_BYTES : standardFileLimit();
      if (item.bytes > maxBytes) {
        item.status = 'skipped';
        item.sizeSkipped = true;
        item.skipReason = `File exceeds ${formatBytes(maxBytes)}.`;
        renderTable();
        continue;
      }

      item.skipReason = await prepareSelectedFile(item, maxBytes);
      if (item.skipReason) {
        item.status = 'skipped';
        renderTable();
        continue;
      }

      item.status = 'ready';
      addedAcceptedCount += 1;
      renderTable();
    }

    state.analyzing = false;
    setBusy(false);
    const skippedAddedCount = newItems.filter((item) => item.status === 'skipped').length;
    if (!addedAcceptedCount) {
      setStatus(runStatusEl, 'No newly selected files are eligible for transcription.', 'warning');
    } else if (skippedAddedCount) {
      setStatus(runStatusEl, `${addedAcceptedCount} added · ${skippedAddedCount} skipped`, 'warning');
    } else {
      setStatus(runStatusEl, '', '');
    }
    renderTable();
    if (restorePickerFocus && document.activeElement === document.body) {
      addMoreFilesBtn?.focus({ preventScroll: true });
    }
    markSessionDirty();
  };

  const addSourceUrl = () => {
    if (state.busy || state.analyzing || !urlImportIsReady()) return;
    let sourceUrl;
    try {
      sourceUrl = normalizeYouTubeUrl(urlEl?.value);
    } catch (err) {
      if (urlEl) urlEl.setAttribute('aria-invalid', 'true');
      setStatus(urlStatusEl, err.message, 'warning');
      return;
    }
    if (state.files.some((item) => item.sourceUrl === sourceUrl && item.status !== 'skipped')) {
      setStatus(urlStatusEl, 'This video is already in the batch.', 'warning');
      return;
    }
    if (countedForRunLimit() >= queueLimit()) {
      setStatus(urlStatusEl, `The batch limit is ${queueLimit()} items. Remove an item before adding another.`, 'warning');
      return;
    }
    const videoId = new URL(sourceUrl).searchParams.get('v');
    const item = {
      id: `${Date.now()}-url-${Math.random().toString(36).slice(2)}`,
      sourceKind: 'url',
      sourceUrl,
      file: null,
      name: `YouTube video ${videoId}`,
      extension: '',
      bytes: null,
      durationSeconds: null,
      billableSeconds: 0,
      estimatedCostUsd: 0,
      costUsd: 0,
      provider: state.provider,
      progress: 0,
      status: 'ready',
      skipReason: '',
      transcript: ''
    };
    state.files.push(item);
    if (state.mediaPreparation) void prepareImportedMedia(item);
    if (urlEl) {
      urlEl.value = '';
      urlEl.removeAttribute('aria-invalid');
    }
    if (approveEl) approveEl.checked = false;
    setStatus(urlStatusEl, 'YouTube video added to the batch.', 'success');
    setStatus(runStatusEl, '', '');
    setView('upload');
    renderTable();
    renderResults();
    markSessionDirty();
  };

  const clearPageScan = () => {
    state.pageScanController?.abort();
    state.pageScanController = null;
    state.pageScan = null;
    if (pageCandidatesEl) pageCandidatesEl.replaceChildren();
    if (pageVideosEl) pageVideosEl.hidden = true;
    if (pageUrlEl) pageUrlEl.removeAttribute('aria-invalid');
    setStatus(pageStatusEl, '', '');
  };

  const requestPageScan = async (pageUrl, signal) => {
    const ownerSub = getAuthSub();
    const ticketData = await authFetchJson(`${API_BASE}/local-page-ticket`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pageUrl }),
      signal
    });
    const id = cleanText(ticketData?.scan?.id);
    const ticket = cleanText(ticketData?.ticket);
    const expiresAt = typeof ticketData?.expiresAt === 'number'
      ? ticketData.expiresAt : Date.parse(ticketData?.expiresAt);
    if (!/^[a-f0-9]{32}$/.test(id) || !ticket || !scanIsCurrent({ expiresAt }) ||
        normalizePageUrl(ticketData?.scan?.pageUrl) !== pageUrl) {
      throw new Error('The website did not return a valid web page scan ticket.');
    }
    const workerOrigin = normalizeWorkerOrigin(ticketData.workerOrigin);
    const found = await workerFetchJson(workerOrigin, '/v1/page-scans', ticket, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, pageUrl: ticketData.scan.pageUrl }),
      signal
    });
    if (found?.id !== id || !Array.isArray(found.candidates) || getAuthSub() !== ownerSub) {
      throw new Error('The Home GPU worker did not return a valid scan result.');
    }
    return {
      id, pageUrl, workerOrigin, ticket, expiresAt,
      ownerSub,
      candidates: normalizePageCandidates(found.candidates)
    };
  };

  const renderPageCandidates = () => {
    if (!pageCandidatesEl || !pageVideosEl) return;
    const candidates = state.pageScan?.candidates || [];
    pageVideosEl.hidden = !candidates.length;
    pageCandidatesEl.innerHTML = candidates.map((candidate) => {
      const alreadyAdded = state.files.some((item) => item.pageCandidateId === candidate.id);
      const metadata = [
        candidate.provider,
        candidate.durationSeconds ? formatClock(candidate.durationSeconds) : '',
        alreadyAdded ? 'Added to batch' : ''
      ].filter(Boolean).join(' · ');
      return `
        <label class="transcribe-page-candidate">
          <input type="checkbox" data-transcribe-page-candidate="${escapeHtml(candidate.id)}"${alreadyAdded ? ' disabled' : ''}>
          <span>
            <span>${escapeHtml(candidate.title)}</span>
            ${metadata ? `<span class="transcribe-file-meta">${escapeHtml(metadata)}</span>` : ''}
          </span>
        </label>`;
    }).join('');
  };

  const findPageVideos = async () => {
    if (state.busy || state.analyzing || state.pageScanController || !pageImportIsReady()) return;
    clearPageScan();
    let pageUrl;
    try {
      pageUrl = normalizePageUrl(pageUrlEl?.value);
    } catch (error) {
      pageUrlEl?.setAttribute('aria-invalid', 'true');
      setStatus(pageStatusEl, error.message, 'warning');
      return;
    }
    const controller = new AbortController();
    state.pageScanController = controller;
    setStatus(pageStatusEl, 'Looking for videos on this page…', '');
    updateControls();
    try {
      const scan = await requestPageScan(pageUrl, controller.signal);
      if (state.pageScanController !== controller) return;
      state.pageScan = scan;
      renderPageCandidates();
      setStatus(pageStatusEl, scan.candidates.length
        ? `${scan.candidates.length} video${scan.candidates.length === 1 ? '' : 's'} found. Select what to add.`
        : 'No supported videos were found on this page.', scan.candidates.length ? 'success' : '');
    } catch (error) {
      if (state.pageScanController === controller) {
        setStatus(pageStatusEl, error?.message || 'Unable to scan this page. Try again.', 'warning');
      }
    } finally {
      if (state.pageScanController === controller) {
        state.pageScanController = null;
        updateControls();
      }
    }
  };

  const addPageVideos = () => {
    if (state.busy || state.analyzing || !pageImportIsReady()) return;
    const scan = state.pageScan;
    const selection = new Set(selectedPageCandidateIds());
    if (!scan || !selection.size) return;
    if (!scanIsCurrent(scan)) {
      clearPageScan();
      setStatus(pageStatusEl, 'This scan expired. Select Find videos to scan it again.', 'warning');
      updateControls();
      return;
    }
    const candidates = scan.candidates.filter((candidate) =>
      selection.has(candidate.id) && !state.files.some((item) => item.pageCandidateId === candidate.id));
    if (!candidates.length) return;
    const limit = queueLimit();
    if (countedForRunLimit() + candidates.length > limit) {
      setStatus(pageStatusEl, `The batch limit is ${limit} items. Select fewer videos or remove an item.`, 'warning');
      return;
    }
    for (const candidate of candidates) {
      const item = {
        id: `page-${candidate.id}`,
        sourceKind: 'page',
        pageScan: scan,
        pageCandidateId: candidate.id,
        file: null,
        name: candidate.title,
        extension: '',
        bytes: null,
        durationSeconds: candidate.durationSeconds,
        billableSeconds: 0,
        estimatedCostUsd: 0,
        costUsd: 0,
        provider: state.provider,
        progress: 0,
        status: 'ready',
        skipReason: '',
        transcript: ''
      };
      state.files.push(item);
      if (state.mediaPreparation) void prepareImportedMedia(item);
    }
    if (approveEl) approveEl.checked = false;
    setStatus(pageStatusEl, `${candidates.length} video${candidates.length === 1 ? '' : 's'} added to the batch.`, 'success');
    setStatus(runStatusEl, '', '');
    setView('upload');
    renderPageCandidates();
    renderTable();
    renderResults();
    markSessionDirty();
  };

  const preparationExpiry = (value) => typeof value === 'number' ? value : Date.parse(value);

  const discardPreparation = (item) => {
    const job = item.preparation;
    if (!job) return;
    item.preparation = null;
    job.controller.abort();
    releasePreparation(job);
  };

  const releasePreparation = (job) => {
    if (!job.localTicket || job.releaseRequested) return;
    job.releaseRequested = true;
    void cancelLocalItem(job);
  };

  const createPreparation = async (item, job) => {
    const signal = job.controller.signal;
    const headers = { 'Content-Type': 'application/json' };
    const fromPage = item.sourceKind === 'page';
    let input;
    if (fromPage) {
      let scan = item.pageScan;
      if (!scan || scan.ownerSub !== job.ownerSub) throw new Error('Find the video on its web page again.');
      if (!scanIsCurrent(scan)) {
        scan = await requestPageScan(scan.pageUrl, signal);
        item.pageScan = scan;
      }
      if (!scan.candidates.some((candidate) => candidate.id === item.pageCandidateId)) {
        throw new Error('This video changed. Find the video on its web page again.');
      }
      const id = Array.from(window.crypto.getRandomValues(new Uint8Array(16)), (byte) =>
        byte.toString(16).padStart(2, '0')).join('');
      job.localJobId = id;
      job.localWorkerOrigin = scan.workerOrigin;
      job.localTicket = scan.ticket;
      job.expiresAt = scan.expiresAt;
      input = { id, scanId: scan.id, candidateId: item.pageCandidateId };
    } else {
      const signed = await authFetchJson(`${API_BASE}/local-url-ticket`, {
        method: 'POST', headers, signal, body: JSON.stringify({ sourceUrl: item.sourceUrl })
      });
      if (signed?.job?.sourceKind !== 'url' || normalizeYouTubeUrl(signed.job.sourceUrl) !== item.sourceUrl) {
        throw new Error('The website returned a media preparation ticket for a different video.');
      }
      job.localJobId = cleanText(signed.job.id);
      job.localWorkerOrigin = normalizeWorkerOrigin(signed.workerOrigin);
      job.localTicket = cleanText(signed.ticket);
      job.expiresAt = preparationExpiry(signed.expiresAt);
      input = { id: job.localJobId, sourceUrl: item.sourceUrl };
    }
    if (!/^[a-f0-9]{32}$/.test(job.localJobId) || !job.localTicket || !(job.expiresAt > Date.now())) {
      throw new Error('The media preparation ticket is invalid or expired.');
    }
    const created = await workerFetchJson(job.localWorkerOrigin,
      fromPage ? '/v1/page-preparations' : '/v1/url-preparations', job.localTicket, {
        method: 'POST', headers, signal, body: JSON.stringify(input)
      });
    if (created?.id !== job.localJobId) throw new Error('The worker returned a different preparation ID.');
    if (fromPage) {
      const jobTicket = cleanText(created.jobTicket);
      const expiresAt = preparationExpiry(created.expiresAt);
      if (!jobTicket || !(expiresAt > Date.now())) throw new Error('The worker did not return a valid preparation ticket.');
      job.localTicket = jobTicket;
      job.expiresAt = expiresAt;
    }
  };

  const preparedMedia = (data) => {
    const media = data?.media;
    const filename = cleanText(media?.filename);
    const format = cleanText(media?.format).toLowerCase();
    const contentType = cleanText(media?.contentType).toLowerCase();
    const bytes = Number(media?.bytes);
    const durationSeconds = Number(media?.durationSeconds);
    if (!filename || /[\\/\u0000-\u001f\u007f]/.test(filename) || [...filename].length > 240 || getExtension(filename) !== format ||
        !DEFAULT_CONFIG.supportedFormats.includes(format) ||
        !/^(?:(?:audio|video)\/[a-z0-9.+-]+|application\/octet-stream)$/.test(contentType) ||
        !Number.isSafeInteger(bytes) || bytes < 1 || bytes > DEFAULT_CONFIG.maxFileBytes ||
        !Number.isFinite(durationSeconds) || durationSeconds <= 0 ||
        durationSeconds > DEFAULT_CONFIG.maxServiceDurationSeconds) {
      throw new Error('The worker returned invalid prepared-media details.');
    }
    return { filename: preparedFilename(filename, format), format, contentType, bytes, durationSeconds };
  };

  const prepareImportedMedia = async (item) => {
    if (!isAdminUser() || !state.mediaPreparation || state.busy ||
        (item.sourceKind === 'page' ? !pageImportIsReady() : !urlImportIsReady())) return;
    discardPreparation(item);
    const job = { ownerSub: getAuthSub(), controller: new AbortController() };
    const signal = job.controller.signal;
    const ownsItem = () => !signal.aborted && item.preparation === job &&
      state.files.includes(item) && job.ownerSub === getAuthSub();
    item.preparation = job;
    item.status = 'preparing';
    item.prepareError = '';
    if (approveEl) approveEl.checked = false;
    renderTable();
    try {
      await createPreparation(item, job);
      while (ownsItem() && job.expiresAt > Date.now()) {
        const data = await workerFetchJson(job.localWorkerOrigin, localJobPath(job), job.localTicket, { signal });
        if (!ownsItem()) return;
        if (data?.status === 'prepared') {
          job.media = preparedMedia(data);
          item.mediaFilename = job.media.filename;
          item.extension = job.media.format;
          item.contentType = job.media.contentType;
          item.bytes = job.media.bytes;
          item.durationSeconds = job.media.durationSeconds;
          item.status = 'ready';
          renderTable();
          return;
        }
        if (!['queued', 'processing'].includes(data?.status)) {
          throw new Error(responseErrorMessage(data, 'The worker could not prepare this media.'));
        }
        await sleep(LOCAL_POLL_INTERVAL_MS);
      }
      if (ownsItem()) throw new Error('Media preparation expired. Retry or remove this item.');
    } catch (error) {
      if (!ownsItem()) return;
      discardPreparation(item);
      item.status = 'prepare-error';
      item.prepareError = friendlyTranscribeError(error?.message || 'Media preparation failed.');
      renderTable();
    } finally {
      if (signal.aborted) releasePreparation(job);
    }
  };

  const abortActive = () => {
    try {
      if (state.activeXhr && state.activeXhr.readyState !== 4) state.activeXhr.abort();
    } catch {}
    try {
      if (state.activeController) state.activeController.abort();
    } catch {}
    state.activeXhr = null;
    state.activeController = null;
  };

  const uploadFile = (item, presign = {}) => new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    state.activeXhr = xhr;
    const method = String(presign.method || 'PUT').toUpperCase();
    xhr.open(method, presign.uploadUrl, true);
    Object.entries(presign.headers || {}).forEach(([key, value]) => {
      if (value === undefined || value === null) return;
      try {
        xhr.setRequestHeader(key, String(value));
      } catch {}
    });
    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) return;
      item.progress = event.total > 0 ? event.loaded / event.total : 0;
      renderTable();
      renderProcessingList();
      updateProgress({
        stateName: 'visible',
        ratio: item.progress,
        label: `Uploading ${item.name} (${Math.round(item.progress * 100)}%)`
      });
    };
    xhr.onload = () => {
      state.activeXhr = null;
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve();
        return;
      }
      const error = new Error(`Upload failed (${xhr.status}).`);
      error.status = xhr.status;
      reject(error);
    };
    xhr.onerror = () => {
      state.activeXhr = null;
      reject(new Error('Upload failed.'));
    };
    xhr.onabort = () => {
      state.activeXhr = null;
      reject(new Error('Upload canceled.'));
    };
    if (method === 'POST' && presign.fields && typeof presign.fields === 'object') {
      const body = new FormData();
      Object.entries(presign.fields).forEach(([key, value]) => {
        if (value === undefined || value === null) return;
        body.append(key, String(value));
      });
      body.append('file', item.file, item.mediaFilename || item.name || 'media');
      xhr.send(body);
      return;
    }
    xhr.send(item.file);
  });

  const sleep = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms));

  const isTransientRunError = (err) => {
    const status = Number(err?.status);
    if (status === 429 || status >= 500) return true;
    const message = String(err?.message || '').toLowerCase();
    return !status && /fetch|network|offline|connection|timeout|temporar/.test(message);
  };

  const pollIntervalFor = (startedAt) => {
    const elapsed = Math.max(0, Date.now() - Number(startedAt || Date.now()));
    if (elapsed < 60_000) return POLL_INTERVAL_MS;
    if (elapsed < 10 * 60_000) return POLL_MEDIUM_INTERVAL_MS;
    return POLL_MAX_INTERVAL_MS;
  };

  const pollRun = async (item, runToken) => {
    const pollStartedAt = Number(item.pollStartedAt) || Date.now();
    item.pollStartedAt = pollStartedAt;
    let transientFailures = 0;
    while (!state.canceled) {
      const controller = new AbortController();
      state.activeController = controller;
      let data;
      try {
        data = await authFetchJson(`${API_BASE}/status?run=${encodeURIComponent(runToken)}`, {
          method: 'GET',
          signal: controller.signal
        });
        transientFailures = 0;
      } catch (err) {
        if (!state.canceled && isTransientRunError(err) && transientFailures < MAX_TRANSIENT_RETRIES) {
          transientFailures += 1;
          const retryDelay = Math.min(POLL_MAX_INTERVAL_MS, 1000 * (2 ** transientFailures));
          item.status = 'transcribing';
          item.error = `Connection interrupted. Retrying (${transientFailures}/${MAX_TRANSIENT_RETRIES})...`;
          renderTable();
          renderProcessingList();
          updateProgress({ stateName: 'visible', ratio: 1, label: `Reconnecting to ${item.name}...` });
          await sleep(retryDelay);
          continue;
        }
        throw err;
      } finally {
        if (state.activeController === controller) state.activeController = null;
      }

      const status = String(data.status || '').toUpperCase();
      if (status === 'COMPLETED') {
        item.transcript = String(data.transcript || '').trim();
        item.costUsd = Number(data.costUsd || item.estimatedCostUsd || 0);
        item.billableSeconds = Number(data.billableSeconds || item.billableSeconds || 0);
        item.durationSeconds = Number(data.durationSeconds || item.durationSeconds || 0);
        item.transcriptEndSeconds = Math.max(0, Number(data.transcriptEndSeconds) || 0);
        item.transcriptGapSeconds = Math.max(0, Number(data.transcriptGapSeconds) || 0);
        if (String(data.coverageStatus || '').toUpperCase() === 'SUSPECTED_EARLY_END') {
          item.status = 'partial';
          item.runErrorType = 'service';
          item.error = friendlyTranscribeError(data.warning ||
            `Amazon Transcribe stopped near ${formatClock(item.transcriptEndSeconds)} of ${formatClock(item.durationSeconds)}. The transcript may be partial; remux the media or export audio-only, then retry.`);
        } else {
          item.status = 'complete';
          item.error = '';
          item.runErrorType = '';
        }
        renderTable();
        renderProcessingList();
        renderResults();
        markSessionDirty();
        persistActiveRunRecovery();
        void loadUsage();
        if (historyDialogEl?.open) void loadHistory();
        return;
      }
      if (status === 'FAILED') {
        item.status = 'failed';
        item.error = friendlyTranscribeError(data.error || 'Transcription failed.');
        item.runErrorType = 'service';
        item.costUsd = Number(data.costUsd ?? item.estimatedCostUsd ?? 0);
        renderTable();
        renderProcessingList();
        renderResults();
        markSessionDirty();
        persistActiveRunRecovery();
        void loadUsage();
        return;
      }

      item.status = 'transcribing';
      item.error = '';
      renderTable();
      renderProcessingList();
      updateProgress({ stateName: 'visible', ratio: 1, label: `Transcribing ${item.name}...` });
      await sleep(pollIntervalFor(pollStartedAt));
    }
    throw new Error('Canceled.');
  };

  const startReservedRun = async (item) => {
    let start;
    for (let attempt = 0; attempt <= 3; attempt += 1) {
      if (state.canceled || getAuthSub() !== state.accountSub || !authIsReady()) throw new Error('Canceled.');
      const startController = new AbortController();
      state.activeController = startController;
      try {
        start = await authFetchJson(`${API_BASE}/start`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ quoteToken: item.quoteToken }),
          signal: startController.signal
        });
        break;
      } catch (err) {
        if (state.canceled || !isTransientRunError(err) || attempt >= 3) throw err;
        await sleep(Math.min(8000, 1000 * (2 ** attempt)));
      } finally {
        if (state.activeController === startController) state.activeController = null;
      }
    }
    const runToken = String(start?.runToken || '');
    if (!runToken) throw new Error('The transcription job did not return a recovery token.');
    item.runToken = runToken;
    item.pollStartedAt = Number(item.pollStartedAt) || Date.now();
    persistActiveRunRecovery();
    void loadUsage();
    return runToken;
  };

  const runFile = async (item) => {
    const owner = getAuthSub();
    if (!owner || state.accountSub !== owner || state.canceled) throw new Error('Canceled.');
    item.status = 'presigning';
    item.error = '';
    item.runErrorType = '';
    item.progress = 0;
    renderTable();
    updateProgress({ stateName: 'visible', ratio: 0, label: `Preparing ${item.name}...` });

    const controller = new AbortController();
    state.activeController = controller;
    let presign;
    try {
      presign = await authFetchJson(`${API_BASE}/presign`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename: item.mediaFilename || item.name,
          contentType: item.contentType,
          bytes: item.bytes,
          durationSeconds: item.durationSeconds
        }),
        signal: controller.signal
      });
    } finally {
      if (state.activeController === controller) state.activeController = null;
    }

    if (state.canceled || getAuthSub() !== owner) throw new Error('Canceled.');
    if (!quoteMatchesApproval(item, presign)) {
      throw new Error('The AWS quote changed. Review a new estimate before uploading this file.');
    }
    item.quoteToken = String(presign.quoteToken || '');

    item.status = 'uploading';
    renderTable();
    await uploadFile(item, presign);
    item.uploadComplete = true;
    discardPreparation(item);
    persistActiveRunRecovery();
    if (state.canceled || getAuthSub() !== owner) throw new Error('Canceled.');

    item.status = 'starting';
    renderTable();
    updateProgress({ stateName: 'visible', ratio: 1, label: `Starting ${item.name}...` });

    item.status = 'transcribing';
    const runToken = await startReservedRun(item);
    renderTable();
    await pollRun(item, runToken);
  };

  const sha256Hex = async (buffer) => {
    if (!window.crypto?.subtle) {
      throw new Error('Secure SHA-256 hashing is unavailable in this browser.');
    }
    const digest = await window.crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
  };

  const normalizeLocalProgress = (value) => {
    const progress = Number(value);
    if (!Number.isFinite(progress) || progress <= 0) return 0;
    return Math.min(1, progress > 1 ? progress / 100 : progress);
  };

  const localJobPath = (item, suffix = '') =>
    `/v1/jobs/${encodeURIComponent(String(item.localJobId || ''))}${suffix}`;

  const acknowledgeLocalItem = async (item) => {
    if (!item?.localWorkerOrigin || !item?.localJobId || !item?.localTicket) return;
    try {
      await workerFetchJson(item.localWorkerOrigin, localJobPath(item, '/ack'), item.localTicket, {
        method: 'POST'
      });
      item.localTicket = '';
    } catch {}
  };

  const cancelLocalItem = async (item) => {
    if (!item?.localWorkerOrigin || !item?.localJobId || !item?.localTicket) return false;
    try {
      await workerFetchJson(item.localWorkerOrigin, localJobPath(item, '/cancel'), item.localTicket, {
        method: 'POST'
      });
      return true;
    } catch {
      return false;
    }
  };

  const cancelActiveLocalJobs = async () => {
    const activeItems = state.files.filter((item) =>
      item.provider === PROVIDER_LOCAL &&
      item.localJobId &&
      item.localTicket &&
      ['presigning', 'uploading', 'starting', 'transcribing'].includes(String(item.status || '')));
    if (!activeItems.length) return 0;
    const results = await Promise.all(activeItems.map(cancelLocalItem));
    return results.filter(Boolean).length;
  };

  const uploadLocalChunks = async (item, chunkBytes) => {
    const safeChunkBytes = Math.max(1, Math.floor(Number(chunkBytes) || DEFAULT_LOCAL_CHUNK_BYTES));
    const chunkCount = Math.ceil(item.bytes / safeChunkBytes);
    for (let index = 0; index < chunkCount; index += 1) {
      if (state.canceled) throw new Error('Canceled.');
      const start = index * safeChunkBytes;
      const end = Math.min(item.bytes, start + safeChunkBytes);
      const chunkBuffer = await item.file.slice(start, end).arrayBuffer();
      const chunkHash = await sha256Hex(chunkBuffer);
      let uploaded = false;
      for (let attempt = 0; attempt <= LOCAL_UPLOAD_RETRIES; attempt += 1) {
        const controller = new AbortController();
        state.activeController = controller;
        try {
          await workerFetchJson(
            item.localWorkerOrigin,
            localJobPath(item, `/chunks/${index}`),
            item.localTicket,
            {
              method: 'PUT',
              headers: {
                'Content-Type': 'application/octet-stream',
                'Content-Range': `bytes ${start}-${end - 1}/${item.bytes}`,
                'X-Chunk-SHA256': chunkHash
              },
              body: chunkBuffer,
              signal: controller.signal
            }
          );
          uploaded = true;
          break;
        } catch (err) {
          if (state.canceled || err?.name === 'AbortError' || attempt >= LOCAL_UPLOAD_RETRIES || !isTransientRunError(err)) {
            throw err;
          }
          await sleep(500 * (2 ** attempt));
        } finally {
          if (state.activeController === controller) state.activeController = null;
        }
      }
      if (!uploaded) throw new Error(`Local upload failed on chunk ${index + 1}.`);
      item.progress = end / item.bytes;
      renderTable();
      renderProcessingList();
      updateProgress({
        stateName: 'visible',
        ratio: item.progress,
        label: `Sending ${item.name} to the home PC (${Math.round(item.progress * 100)}%)`
      });
    }
    return chunkCount;
  };

  const trackAcceptedLocalRun = async (item) => {
    // All four local paths reach this point only after the worker accepted
    // the job. Ticket issuance, media staging and chunk uploads do not count.
    if (state.accountSub && state.accountSub === getAuthSub()) {
      void reportLocalAcceptance(item.localJobId, authFetchJson);
    }
    while (!state.canceled) {
      const controller = new AbortController();
      state.activeController = controller;
      let data;
      try {
        data = await workerFetchJson(item.localWorkerOrigin, localJobPath(item), item.localTicket, {
          method: 'GET',
          signal: controller.signal
        });
      } finally {
        if (state.activeController === controller) state.activeController = null;
      }

      const status = cleanText(data?.status).toUpperCase();
      updateLocalSourceMetadata(item, data);
      item.localStage = cleanText(data?.stage || (status === 'QUEUED' ? 'Queued on home PC' : 'Transcribing on home PC'));
      item.localProgress = normalizeLocalProgress(data?.progress);
      if (['COMPLETED', 'COMPLETE', 'SUCCEEDED', 'DONE'].includes(status)) {
        item.transcript = String(data?.transcript || '').trim();
        item.durationSeconds = Number(data?.durationSeconds || item.durationSeconds || 0);
        item.costUsd = 0;
        const coverageStatus = cleanText(data?.coverageStatus).toUpperCase();
        if (['SUSPECTED_EARLY_END', 'PARTIAL', 'INCOMPLETE'].includes(coverageStatus)) {
          item.status = 'partial';
          item.runErrorType = 'service';
          item.error = friendlyTranscribeError(responseErrorMessage(
            data,
            'The local transcript may have ended before the source media.'
          ));
        } else {
          item.status = 'complete';
          item.runErrorType = '';
          item.error = '';
        }
        renderTable();
        renderProcessingList();
        renderResults();
        markSessionDirty();
        await acknowledgeLocalItem(item);
        return;
      }
      if (['FAILED', 'ERROR'].includes(status)) {
        item.status = 'failed';
        item.error = friendlyTranscribeError(responseErrorMessage(
          data,
          'The home PC worker could not complete this transcription.'
        ));
        item.runErrorType = 'service';
        item.costUsd = 0;
        renderTable();
        renderProcessingList();
        renderResults();
        markSessionDirty();
        await acknowledgeLocalItem(item);
        return;
      }
      if (['CANCELED', 'CANCELLED'].includes(status)) {
        item.status = 'canceled';
        item.error = 'Canceled.';
        item.runErrorType = 'processing';
        await acknowledgeLocalItem(item);
        return;
      }

      item.status = 'transcribing';
      item.error = '';
      renderTable();
      renderProcessingList();
      updateProgress({
        stateName: 'visible',
        ratio: item.localProgress,
        label: `${item.localStage}${item.localProgress ? ` (${Math.round(item.localProgress * 100)}%)` : ''}`
      });
      await sleep(LOCAL_POLL_INTERVAL_MS);
    }
    throw new Error('Canceled.');
  };

  const runLocalFile = async (item) => {
    const urlSource = item.sourceKind === 'url';
    if (urlSource && !urlImportIsReady()) throw new Error('URL import is unavailable on the Home GPU worker.');
    item.status = 'presigning';
    item.error = '';
    item.runErrorType = '';
    item.progress = 0;
    renderTable();
    updateProgress({ stateName: 'visible', ratio: 0, label: `Requesting a secure local ticket for ${item.name}...` });

    const ticketController = new AbortController();
    state.activeController = ticketController;
    let ticketData;
    try {
      ticketData = await authFetchJson(`${API_BASE}/${urlSource ? 'local-url-ticket' : 'local-ticket'}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(urlSource ? { sourceUrl: normalizeYouTubeUrl(item.sourceUrl) } : {
          filename: item.mediaFilename || item.name,
          format: item.extension,
          contentType: item.contentType,
          bytes: item.bytes,
          ...(item.bytes > state.localConfig.maxFileBytes && largeUploadEnabled() && state.largeUploadWorkerReady
            ? { largeUpload: true } : {}),
          durationSeconds: item.durationSeconds
        }),
        signal: ticketController.signal
      });
    } finally {
      if (state.activeController === ticketController) state.activeController = null;
    }
    if (state.canceled) throw new Error('Canceled.');
    if (ticketData?.enabled !== true || ticketData?.configured !== true) {
      throw new Error('Home GPU processing is not available. The batch was not rerouted.');
    }

    const job = ticketData?.job && typeof ticketData.job === 'object' ? ticketData.job : {};
    item.localWorkerOrigin = normalizeWorkerOrigin(ticketData.workerOrigin || state.localConfig?.workerOrigin);
    if (item.localWorkerOrigin !== state.localConfig?.workerOrigin) {
      throw new Error('The home PC destination changed. Check its connection and approve again.');
    }
    item.localTicket = cleanText(ticketData.ticket);
    item.localJobId = cleanText(job.id);
    item.localTicketExpiresAt = cleanText(ticketData.expiresAt);
    const chunkBytes = Math.max(1, Math.floor(Number(ticketData.chunkBytes || state.localConfig?.chunkBytes) || DEFAULT_LOCAL_CHUNK_BYTES));
    const chunkCount = Math.ceil(item.bytes / chunkBytes);
    if (!item.localTicket || !item.localJobId) {
      throw new Error('The website did not return a complete Home GPU job ticket. The batch was not rerouted.');
    }
    if (urlSource && (job.sourceKind !== 'url' || normalizeYouTubeUrl(job.sourceUrl) !== item.sourceUrl)) {
      throw new Error('The website returned a ticket for a different video. Try adding the URL again.');
    }

    item.status = 'starting';
    renderTable();
    const createController = new AbortController();
    state.activeController = createController;
    try {
      const created = await workerFetchJson(item.localWorkerOrigin, urlSource ? '/v1/url-jobs' : '/v1/jobs', item.localTicket, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(urlSource ? {
          id: item.localJobId,
          sourceUrl: item.sourceUrl
        } : {
          id: item.localJobId,
          filename: cleanText(job.filename || item.mediaFilename || item.name),
          format: cleanText(job.format || item.extension),
          contentType: cleanText(job.contentType || item.contentType),
          bytes: Number(job.bytes || item.bytes),
          durationSeconds: Number(job.durationSeconds || item.durationSeconds),
          chunkBytes,
          chunkCount
        }),
        signal: createController.signal
      });
      updateLocalSourceMetadata(item, created);
    } finally {
      if (state.activeController === createController) state.activeController = null;
    }
    if (state.canceled) throw new Error('Canceled.');
    if (urlSource) {
      item.status = 'transcribing';
      item.localStage = 'Resolving YouTube video';
      item.localProgress = 0;
      renderTable();
      await trackAcceptedLocalRun(item);
      return;
    }

    item.status = 'uploading';
    renderTable();
    await uploadLocalChunks(item, chunkBytes);
    if (state.canceled) throw new Error('Canceled.');

    item.status = 'starting';
    renderTable();
    updateProgress({ stateName: 'visible', ratio: 1, label: `Finalizing ${item.name} on the home PC...` });
    const completeController = new AbortController();
    state.activeController = completeController;
    try {
      await workerFetchJson(item.localWorkerOrigin, localJobPath(item, '/complete'), item.localTicket, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ chunkCount }),
        signal: completeController.signal
      });
    } finally {
      if (state.activeController === completeController) state.activeController = null;
    }

    item.status = 'transcribing';
    item.localStage = 'Queued on home PC';
    item.localProgress = 0;
    renderTable();
    await trackAcceptedLocalRun(item);
  };

  const runLocalPageVideo = async (item) => {
    const scan = item.pageScan;
    if (!pageImportIsReady() || !scan || scan.ownerSub !== getAuthSub()) {
      throw new Error('Web page import is unavailable. Sign in and scan the page again.');
    }
    const controller = new AbortController();
    state.activeController = controller;
    try {
      if (!scanIsCurrent(scan)) {
        item.status = 'presigning';
        renderTable();
        const refreshed = await requestPageScan(scan.pageUrl, controller.signal);
        Object.assign(scan, refreshed);
      }
      if (state.canceled) throw new Error('Canceled.');
      if (!scan.candidates.some((candidate) => candidate.id === item.pageCandidateId)) {
        throw new Error('This video changed since the original scan. Find videos again to select it.');
      }

      item.localJobId = Array.from(window.crypto.getRandomValues(new Uint8Array(16)), (byte) =>
        byte.toString(16).padStart(2, '0')).join('');
      item.localWorkerOrigin = scan.workerOrigin;
      item.localTicket = scan.ticket;
      item.localTicketExpiresAt = new Date(scan.expiresAt).toISOString();
      item.status = 'starting';
      item.error = '';
      updateProgress({ stateName: 'visible', ratio: 0, label: `Starting ${item.name} on the home PC…` });
      renderTable();

      const request = {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: item.localJobId, scanId: scan.id, candidateId: item.pageCandidateId }),
        signal: controller.signal
      };
      let created;
      for (let attempt = 0; ; attempt += 1) {
        try {
          created = await workerFetchJson(scan.workerOrigin, '/v1/page-jobs', scan.ticket, request);
          break;
        } catch (error) {
          if (state.canceled || error?.name === 'AbortError' || !isTransientRunError(error) || attempt >= 1) {
            throw error;
          }
          await sleep(500);
        }
      }
      if (created?.id !== item.localJobId) throw new Error('The Home GPU worker returned a different job ID.');
      if (created.jobTicket) {
        item.localTicket = cleanText(created.jobTicket);
        item.localTicketExpiresAt = cleanText(created.expiresAt);
      }
      updateLocalSourceMetadata(item, created);
      item.status = 'transcribing';
      item.localStage = 'Queued on home PC';
      item.localProgress = 0;
      renderTable();
    } finally {
      if (state.activeController === controller) state.activeController = null;
    }
    await trackAcceptedLocalRun(item);
  };

  const runPreparedOnAws = async (item) => {
    if (!preparationIsCurrent(item)) throw new Error('The prepared media expired. Prepare it again before starting.');
    const job = item.preparation;
    const controller = new AbortController();
    state.activeController = controller;
    item.status = 'uploading';
    renderTable();
    try {
      const response = await workerFetch(job.localWorkerOrigin, localJobPath(job, '/media'), job.localTicket, {
        method: 'GET',
        redirect: 'error',
        signal: controller.signal
      });
      if (!response.ok) await readJson(response);
      if (Number(response.headers.get('Content-Length')) !== job.media.bytes ||
          response.headers.get('Content-Type')?.split(';')[0].trim().toLowerCase() !== job.media.contentType) {
        await response.body?.cancel();
        throw new Error('The prepared media does not match the approved estimate.');
      }
      const blob = await response.blob();
      if (blob.size !== job.media.bytes || !preparationIsCurrent(item)) {
        throw new Error('The prepared media changed or expired. Prepare it again before starting.');
      }
      item.file = new File([blob], job.media.filename, { type: job.media.contentType });
      if (state.canceled) throw new Error('Canceled.');
      await runFile(item);
    } finally {
      item.file = null;
      if (state.activeController === controller) state.activeController = null;
    }
  };

  const runPreparedLocally = async (item) => {
    if (!preparationIsCurrent(item)) throw new Error('The prepared media expired. Prepare it again before starting.');
    const job = item.preparation;
    item.localJobId = job.localJobId;
    item.localWorkerOrigin = job.localWorkerOrigin;
    item.localTicket = job.localTicket;
    item.localTicketExpiresAt = new Date(job.expiresAt).toISOString();
    item.status = 'starting';
    renderTable();
    const controller = new AbortController();
    state.activeController = controller;
    try {
      await workerFetchJson(item.localWorkerOrigin, localJobPath(item, '/transcribe'), item.localTicket, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
        signal: controller.signal
      });
      item.preparation = null;
    } finally {
      if (state.activeController === controller) state.activeController = null;
    }
    await trackAcceptedLocalRun(item);
  };

  const runSelectedFile = async (item) => {
    if (item.provider !== PROVIDER_LOCAL) return isImportedSource(item) ? runPreparedOnAws(item) : runFile(item);
    try {
      if (item.preparation) return await runPreparedLocally(item);
      return await (item.sourceKind === 'page' ? runLocalPageVideo(item) : runLocalFile(item));
    } catch (err) {
      if (!state.canceled && isTransientRunError(err)) {
        setLocalStatus('offline', 'The Home GPU connection was interrupted. Check the worker before retrying.');
      }
      if (!state.canceled) await cancelLocalItem(item);
      throw err;
    }
  };

  const resumeQueue = async (items) => {
    const queue = Array.from(items || []).filter(isRecoverableItem);
    if (!queue.length || state.busy || isLocalProvider() || state.accountSub !== getAuthSub()) return;
    if (!authIsReady()) {
      setStatus(runStatusEl, 'Sign in again before resuming these transcriptions.', 'warning');
      updateAuthUi();
      return;
    }
    if (!runConfigIsValid()) {
      setStatus(runStatusEl, 'Transcription configuration is unavailable. Refresh and try again.', 'warning');
      return;
    }

    const pending = queue.filter((item) => !item.runToken);
    if (pending.length) {
      const estimate = pending.reduce((sum, item) => sum + item.estimatedCostUsd, 0);
      if (!window.confirm(`Resume ${pending.length} uploaded file(s) with Amazon Transcribe for an estimated ${formatUsd(estimate)}? Existing jobs reuse their original reservation.`)) return;
    }
    state.canceled = false;
    setView('processing');
    setBusy(true);
    renderProcessingList();
    setStatus(runStatusEl, `Resuming ${queue.length} pending transcription${queue.length === 1 ? '' : 's'}...`, '');
    setText(processingCopyEl, `Resuming ${queue.length} existing job${queue.length === 1 ? '' : 's'} in sequence.`);
    updateProgress({ stateName: 'visible', ratio: 0, label: 'Preparing recovered jobs...' });

    for (let index = 0; index < queue.length; index += 1) {
      const item = queue[index];
      if (state.canceled) break;
      item.error = '';
      item.runErrorType = '';
      item.status = item.runToken ? 'transcribing' : 'starting';
      setStatus(runStatusEl, `Resuming ${index + 1} of ${queue.length}: ${item.name}`, '');
      setText(processingCopyEl, `Resuming ${index + 1} of ${queue.length}: ${item.name}`);
      updateProgress({ stateName: 'visible', ratio: index / queue.length, label: `Resuming ${item.name}...` });
      renderTable();
      renderProcessingList();
      try {
        const runToken = item.runToken || await startReservedRun(item);
        item.status = 'transcribing';
        renderTable();
        await pollRun(item, runToken);
      } catch (err) {
        if (state.canceled || err?.name === 'AbortError' || err?.message === 'Canceled.') {
          item.status = 'canceled';
          item.error = 'Canceled.';
          item.runErrorType = 'processing';
        } else {
          item.status = 'failed';
          item.error = friendlyTranscribeError(err?.message || 'Unable to resume transcription.');
          item.runErrorType = item.runToken && isTransientRunError(err) ? 'network' : classifyRunError(err);
        }
        renderTable();
        renderProcessingList();
        renderResults();
        markSessionDirty();
        persistActiveRunRecovery();
      }
      updateProgress({
        stateName: 'visible',
        ratio: (index + 1) / queue.length,
        label: `${index + 1} of ${queue.length} recovered jobs finished`
      });
    }

    const completed = queue.filter((item) => item.status === 'complete').length;
    const partial = queue.filter((item) => item.status === 'partial').length;
    const failed = queue.filter((item) => item.status === 'failed').length;
    const canceled = queue.filter((item) => item.status === 'canceled').length;
    setStatus(
      runStatusEl,
      state.canceled
        ? `Resume canceled. ${completed} complete, ${partial} partial, ${failed} failed, ${canceled} canceled.`
        : `Resume finished. ${completed} complete, ${partial} partial, ${failed} failed.`,
      partial || failed || canceled ? 'warning' : 'success'
    );
    setBusy(false);
    updateProgress({ stateName: 'hidden' });
    renderTable();
    renderProcessingList();
    renderResults();
    setView('results');
    updateLayoutState();
    markSessionDirty();
    persistActiveRunRecovery();
    void loadUsage();
    if (historyDialogEl?.open) void loadHistory();
  };

  const resumeItem = async (item) => resumeQueue([item]);

  const runBatch = async ({ reportOutcome = false } = {}) => {
    if (state.busy || state.analyzing || state.view !== 'upload') return;
    if (!authIsReady()) {
      setStatus(runStatusEl, 'Sign in before starting transcription jobs.', 'warning');
      updateAuthUi();
      if (reportOutcome) reportRunError('permission');
      return;
    }

    if (isLocalProvider() && !isAdminUser()) {
      setStatus(runStatusEl, 'Home GPU processing is available only to the signed-in admin.', 'warning');
      if (reportOutcome) reportRunError('permission');
      return;
    }

    // Recheck availability before sending a byte. A failed check returns to
    // review with the original queue and requires a fresh provider approval.
    if (isLocalProvider() && approveEl?.checked) {
      if (state.localConfigLoading) return;
      await refreshLocalWorkerStatus();
      if (state.busy || state.analyzing || state.view !== 'upload') return;
      if (!isLocalProvider() || state.localStatus !== 'online') {
        approveEl.checked = false;
        updateControls();
        setStatus(runStatusEl, 'Home GPU is unavailable. Retry or review the AWS upload and estimated charge.', 'warning');
        return;
      }
    }
    if (!runConfigIsValid()) {
      setStatus(
        runStatusEl,
        isLocalProvider()
          ? 'Home GPU is offline or unavailable. Check the connection and try again.'
          : 'Transcription configuration is unavailable. Refresh and try again.',
        'warning'
      );
      if (reportOutcome) reportRunError('validation');
      return;
    }

    reviewQueuedMedia();
    if (state.files.some(needsPreparation)) {
      if (approveEl) approveEl.checked = false;
      setStatus(runStatusEl, 'Prepare all imported media before approving and starting the batch.', 'warning');
      renderTable();
      return;
    }
    const queue = readyFiles();
    if (queue.some((item) => item.sourceKind === 'url' && !item.preparation) && !urlImportIsReady()) {
      setStatus(runStatusEl, 'URL import is unavailable on the Home GPU worker. Check its connection and try again.', 'warning');
      if (reportOutcome) reportRunError('validation');
      return;
    }
    if (queue.some((item) => item.sourceKind === 'page' && !item.preparation) && !pageImportIsReady()) {
      setStatus(runStatusEl, 'Web page import is unavailable on the Home GPU worker. Check its connection and try again.', 'warning');
      if (reportOutcome) reportRunError('validation');
      return;
    }
    if (!queue.length) {
      setStatus(runStatusEl, 'No eligible files to transcribe.', 'warning');
      if (reportOutcome) reportRunError('validation');
      return;
    }
    if (!approveEl?.checked || approvedBatch !== currentBatch() || !getAuthSub()) {
      if (approveEl) approveEl.checked = false;
      setStatus(
        runStatusEl,
        isLocalProvider()
          ? 'Confirm that this media can be processed on your home PC.'
          : 'Review and approve the estimated charge before starting.',
        'warning'
      );
      if (reportOutcome) reportRunError('validation');
      return;
    }

    const ownerSub = getAuthSub();
    approveEl.checked = false;
    approvedBatch = '';
    state.canceled = false;
    setView('processing');
    setBusy(true);
    renderProcessingList();
    setStatus(runStatusEl, `Starting ${queue.length} ${isLocalProvider() ? 'Home GPU ' : ''}transcription job${queue.length === 1 ? '' : 's'}...`, '');
    setText(
      processingCopyEl,
      isLocalProvider()
        ? `Processing ${queue.length} item${queue.length === 1 ? '' : 's'} on the home PC. Keep this tab open while media is prepared and transcription runs.`
        : `Processing ${queue.length} file${queue.length === 1 ? '' : 's'}. Amazon Transcribe continues independently, but keep this tab open so the site can collect the result, clean up the upload, and save history.`
    );
    updateProgress({ stateName: 'visible', ratio: 0, label: 'Starting batch...' });

    for (let i = 0; i < queue.length; i += 1) {
      const item = queue[i];
      if (getAuthSub() !== ownerSub) state.canceled = true;
      if (state.canceled) break;
      try {
        setStatus(runStatusEl, `Processing ${i + 1} of ${queue.length}: ${item.name}`, '');
        setText(processingCopyEl, `Processing ${i + 1} of ${queue.length}: ${item.name}`);
        await runSelectedFile(item);
        updateProgress({
          stateName: 'visible',
          ratio: (i + 1) / queue.length,
          label: `${i + 1} of ${queue.length} items finished`
        });
      } catch (err) {
        if (state.canceled || err?.name === 'AbortError' || err?.message === 'Canceled.') {
          item.status = 'canceled';
          item.error = 'Canceled.';
          item.runErrorType = 'processing';
        } else {
          item.status = 'failed';
          item.error = friendlyTranscribeError(err?.message || 'Transcription failed.');
          item.runErrorType = item.runToken && isTransientRunError(err) ? 'network' : classifyRunError(err);
        }
        renderTable();
        renderProcessingList();
        renderResults();
        markSessionDirty();
        persistActiveRunRecovery();
      }
    }

    state.files.forEach(discardPreparation);
    const completed = queue.filter((item) => item.status === 'complete').length;
    const partial = queue.filter((item) => item.status === 'partial').length;
    const failed = queue.filter((item) => item.status === 'failed').length;
    const canceled = queue.filter((item) => item.status === 'canceled').length;
    const message = state.canceled
      ? `Canceled. ${completed} complete, ${failed} failed, ${canceled} canceled.`
      : `Done. ${completed} complete, ${partial} partial, ${failed} failed.`;
    setStatus(runStatusEl, message, partial || failed || canceled ? 'warning' : 'success');
    setBusy(false);
    updateProgress({ stateName: 'hidden' });
    renderTable();
    renderResults();
    setView('results');
    updateLayoutState();
    persistActiveRunRecovery();
    if (!isLocalProvider()) {
      void loadUsage();
      if (historyDialogEl?.open) void loadHistory();
    }

    if (reportOutcome) {
      if (state.canceled || canceled) {
        reportRunCancel();
      } else if (completed > 0 || partial > 0) {
        reportRunComplete(partial || failed ? 'partial_success' : 'all_complete');
      } else {
        const errorTypes = queue.map((item) => item.runErrorType).filter(Boolean);
        const errorType = ['permission', 'network', 'timeout', 'service', 'processing']
          .find((candidate) => errorTypes.includes(candidate)) || 'service';
        reportRunError(errorType);
      }
    }
  };

  const reset = () => {
    state.canceled = true;
    state.analyzing = false;
    abortActive();
    clearPageScan();
    state.files.forEach(discardPreparation);
    state.files = [];
    state.largeUpload = false;
    state.providerChoice = '';
    state.provider = isAdminUser() && state.localConfig?.configured !== false ? PROVIDER_LOCAL : PROVIDER_AWS;
    clearActiveRunRecovery();
    if (fileEl) fileEl.value = '';
    if (urlEl) {
      urlEl.value = '';
      urlEl.removeAttribute('aria-invalid');
    }
    if (pageUrlEl) pageUrlEl.value = '';
    setStatus(urlStatusEl, '', '');
    if (approveEl) approveEl.checked = false;
    setView('upload');
    setBusy(false);
    setStatus(runStatusEl, '', '');
    updateProgress({ stateName: 'hidden' });
    renderTable();
    renderResults();
    markSessionDirty();
  };

  if (historyOpenBtn) historyOpenBtn.addEventListener('click', openHistory);
  if (historyCloseBtn) historyCloseBtn.addEventListener('click', closeHistory);
  historyDialogEl?.addEventListener('close', () => {
    if (historyDialogEl.open) return;
    state.historyRequestId += 1;
    state.historyLoading = false;
    showHistoryList();
  });
  if (historyRefreshBtn) historyRefreshBtn.addEventListener('click', () => {
    showHistoryList();
    void loadHistory();
  });
  if (historyLoadMoreBtn) historyLoadMoreBtn.addEventListener('click', () => {
    void loadHistory({ append: true });
  });
  if (historyBackBtn) historyBackBtn.addEventListener('click', () => {
    const selectedId = historyItemId(state.historyDetail);
    showHistoryList();
    const rows = Array.from(historyListEl?.querySelectorAll('[data-transcribe-history-action="view"]') || []);
    (rows.find((row) => row.dataset.id === selectedId) || historyCloseBtn)?.focus();
  });
  if (historyListEl) {
    historyListEl.addEventListener('click', (event) => {
      const button = event.target.closest('[data-transcribe-history-action="view"]');
      if (!button) return;
      void loadHistoryDetail(button.getAttribute('data-id'));
    });
  }
  if (historyCopyBtn) {
    historyCopyBtn.addEventListener('click', async () => {
      const transcript = String(state.historyDetail?.transcript || '');
      if (!transcript) return;
      try {
        await navigator.clipboard.writeText(transcript);
        setStatus(historyStatusEl, 'Transcript copied.', 'success');
      } catch {
        setStatus(historyStatusEl, 'Copy failed. Select the transcript text manually.', 'error');
      }
    });
  }
  if (historyDownloadBtn) {
    historyDownloadBtn.addEventListener('click', () => {
      const transcript = String(state.historyDetail?.transcript || '');
      if (!transcript) return;
      downloadTranscript(state.historyDetail?.filename, transcript);
    });
  }
  if (historyDeleteBtn) historyDeleteBtn.addEventListener('click', () => void deleteHistoryDetail());

  methodInputs.forEach((input) => {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      if (state.busy || state.analyzing || state.view !== 'upload') {
        updateMethodUi();
        return;
      }
      const nextProvider = input.value === PROVIDER_LOCAL ? PROVIDER_LOCAL : PROVIDER_AWS;
      if (nextProvider === PROVIDER_LOCAL && !isAdminUser()) {
        state.provider = PROVIDER_AWS;
        updateMethodUi();
        return;
      }
      state.provider = nextProvider;
      state.providerChoice = nextProvider;
      if (approveEl) approveEl.checked = false;
      if (processingDetailsEl) processingDetailsEl.open = false;
      if (isLocalProvider()) {
        state.usageRequestId += 1;
        state.usageLoading = false;
      }
      renderTable();
      setStatus(runStatusEl, '', '');
      if (!isLocalProvider()) void loadUsage();
      markSessionDirty();
    });
  });

  if (localRefreshBtn) {
    localRefreshBtn.addEventListener('click', () => {
      void refreshLocalWorkerStatus();
    });
  }

  retryPreparationBtn?.addEventListener('click', () => {
    if (state.busy || state.analyzing) return;
    state.files.filter((item) => item.status !== 'preparing' && needsPreparation(item))
      .forEach((item) => { void prepareImportedMedia(item); });
  });

  sourceInputs.forEach((input) => {
    input.addEventListener('change', () => {
      if (!input.checked || state.busy || state.analyzing || !isAdminUser()) return;
      state.sourceKind = ['file', 'url', 'page'].includes(input.value) ? input.value : 'file';
      setStatus(urlStatusEl, '', '');
      updateControls();
    });
  });
  if (addUrlBtn) addUrlBtn.addEventListener('click', addSourceUrl);
  if (urlEl) {
    urlEl.addEventListener('input', () => {
      urlEl.removeAttribute('aria-invalid');
      setStatus(urlStatusEl, '', '');
      updateControls();
    });
    urlEl.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter') return;
      event.preventDefault();
      addSourceUrl();
    });
  }
  if (findVideosBtn) findVideosBtn.addEventListener('click', () => void findPageVideos());
  if (addPageVideosBtn) addPageVideosBtn.addEventListener('click', addPageVideos);
  if (pageCandidatesEl) pageCandidatesEl.addEventListener('change', updateControls);
  if (pageUrlEl) {
    pageUrlEl.addEventListener('input', () => {
      clearPageScan();
      updateControls();
    });
    pageUrlEl.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter') return;
      event.preventDefault();
      if (!event.isComposing) void findPageVideos();
    });
  }

  const chooseFiles = (event) => {
    if (event.currentTarget.disabled || fileEl.disabled || state.busy || state.analyzing) return;
    fileEl.click();
  };
  if (addFilesBtn) addFilesBtn.addEventListener('click', chooseFiles);
  addMoreFilesBtn?.addEventListener('click', chooseFiles);

  largeUploadBtn?.addEventListener('click', () => {
    if (!canIncreaseLimit() || state.sourceKind !== 'file' || state.busy || state.analyzing) return;
    state.largeUpload = !state.largeUpload;
    approvedBatch = '';
    if (approveEl) approveEl.checked = false;
    const retry = state.files.filter((item) => item.sizeSkipped);
    if (retry.length) void checkSelectedFiles(retry, countedForRunLimit());
    else renderTable();
  });

  fileEl.addEventListener('change', () => {
    analyzeSelectedFiles(fileEl.files);
  });

  if (dropzoneEl) {
    ['dragenter', 'dragover'].forEach((eventName) => {
      dropzoneEl.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (fileEl.disabled || state.busy || state.analyzing) return;
        dropzoneEl.dataset.dragging = 'true';
      });
    });
    ['dragleave', 'drop'].forEach((eventName) => {
      dropzoneEl.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (eventName === 'dragleave' && dropzoneEl.contains(event.relatedTarget)) return;
        dropzoneEl.dataset.dragging = 'false';
      });
    });
    dropzoneEl.addEventListener('drop', (event) => {
      if (fileEl.disabled || state.busy || state.analyzing) return;
      const droppedFiles = event.dataTransfer?.files;
      if (!droppedFiles || !droppedFiles.length) return;
      if (fileEl) fileEl.value = '';
      analyzeSelectedFiles(droppedFiles);
    });
  }

  if (approveEl) {
    approveEl.addEventListener('change', () => {
      approvedBatch = approveEl.checked ? currentBatch() : '';
      updateControls();
    });
  }

  if (fileRowsEl) {
    fileRowsEl.addEventListener('click', (event) => {
      const resumeBtn = event.target.closest('[data-transcribe-file-resume]');
      if (resumeBtn && !resumeBtn.disabled) {
        const id = resumeBtn.getAttribute('data-id');
        const item = state.files.find((entry) => entry.id === id);
        if (item && canResumeItem(item)) void resumeItem(item);
        return;
      }
      const removeBtn = event.target.closest('[data-transcribe-file-remove]');
      if (!removeBtn || removeBtn.disabled) return;
      const id = removeBtn.getAttribute('data-id');
      const removedIndex = state.files.findIndex((entry) => entry.id === id);
      const item = removedIndex >= 0 ? state.files[removedIndex] : null;
      if (!item || !canRemoveItem(item)) return;
      discardPreparation(item);
      state.files = state.files.filter((entry) => entry.id !== id);
      if (item.sourceKind === 'page') renderPageCandidates();
      persistActiveRunRecovery();
      if (approveEl) approveEl.checked = false;
      setStatus(runStatusEl, '', '');
      renderTable();
      renderResults();
      markSessionDirty();
      window.requestAnimationFrame(() => {
        const removeButtons = Array.from(fileRowsEl.querySelectorAll('[data-transcribe-file-remove]:not(:disabled)'));
        const nextButton = removeButtons[Math.min(removedIndex, removeButtons.length - 1)] || addFilesBtn;
        nextButton?.focus();
      });
    });
  }

  formEl.addEventListener('submit', (event) => {
    event.preventDefault();
    void runBatch({ reportOutcome: true }).catch((error) => {
      reportRunError(classifyRunError(error));
    });
  });

  if (cancelBtn) {
    cancelBtn.addEventListener('click', () => {
      const localRun = isLocalProvider();
      state.canceled = true;
      abortActive();
      if (localRun) {
        setStatus(runStatusEl, 'Canceling the home PC job.', 'warning');
        void cancelActiveLocalJobs().then((canceledCount) => {
          if (canceledCount > 0) {
            setStatus(runStatusEl, `Cancellation sent to ${canceledCount} home PC job${canceledCount === 1 ? '' : 's'}.`, 'warning');
          }
        });
      } else {
        setStatus(runStatusEl, 'Canceling. Already submitted AWS jobs may still incur cost.', 'warning');
      }
      // Keep the provider and queue locked until the interrupted task settles.
      cancelBtn.disabled = true;
      updateProgress({ stateName: 'hidden' });
      persistActiveRunRecovery();
    });
  }

  if (resetBtn) resetBtn.addEventListener('click', reset);
  if (newBtn) newBtn.addEventListener('click', reset);
  if (resumeAllBtn) {
    resumeAllBtn.addEventListener('click', () => {
      const queue = resumableFiles();
      void resumeQueue(queue);
    });
  }

  resultPickerEl?.addEventListener('click', (event) => {
    const button = event.target.closest('[data-transcribe-result-id]');
    if (!button) return;
    state.selectedResultId = button.dataset.transcribeResultId;
    renderResults();
    if (resultPickerEl.getBoundingClientRect().top >= resultsEl.getBoundingClientRect().bottom) {
      resultsEl.querySelector('h3')?.focus();
    } else {
      resultPickerEl.querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
    }
  });

  if (resultsEl) {
    resultsEl.addEventListener('click', async (event) => {
      const actionBtn = event.target.closest('[data-transcribe-action]');
      if (!actionBtn) return;
      const action = actionBtn.getAttribute('data-transcribe-action');
      const id = actionBtn.getAttribute('data-id');
      const item = state.files.find((entry) => entry.id === id);
      if (!item) return;
      if (action === 'resume') {
        await resumeItem(item);
        return;
      }
      const transcript = String(item?.transcript || '').trim();
      if (!transcript) return;
      if (action === 'copy') {
        try {
          await navigator.clipboard.writeText(transcript);
          setStatus(runStatusEl, `Copied transcript for ${item.name}.`, 'success');
        } catch {
          setStatus(runStatusEl, 'Copy failed. Select the text manually.', 'error');
        }
      }
      if (action === 'download') {
        downloadTranscript(item.downloadName || item.name, transcript);
      }
    });
  }

  document.addEventListener('tools:auth-changed', () => {
    const restoredCount = restoreActiveRunRecovery();
    updateAuthUi();
    void loadUsage();
    if (!restoredCount) return;
    setView('results');
    renderTable();
    renderResults();
    setStatus(runStatusEl, `Recovered ${restoredCount} unfinished transcription job${restoredCount === 1 ? '' : 's'}. Resume one or continue all pending jobs without uploading again.`, 'warning');
  });
  window.addEventListener('pagehide', persistActiveRunRecovery);

  document.addEventListener('tools:session-capture', (event) => {
    const detail = event?.detail;
    if (detail?.toolId !== TOOL_ID) return;
    const payload = detail?.payload;
    if (!payload || typeof payload !== 'object') return;

    const capturedItems = state.files.filter((item) => item.sourceKind !== 'page');
    const accepted = capturedItems.filter((item) => item.status !== 'skipped');
    const skipped = capturedItems.length - accepted.length;
    const completed = capturedItems.filter((item) => item.status === 'complete');
    const partial = capturedItems.filter((item) => item.status === 'partial');
    const failed = capturedItems.filter((item) => item.status === 'failed');
    payload.inputs = {
      Method: isLocalProvider() ? 'Home GPU' : 'Amazon Transcribe',
      Files: `${capturedItems.filter((item) => !isImportedSource(item)).length} selected`,
      Accepted: String(accepted.length),
      Skipped: String(skipped)
    };
    const urlSources = captureUrlSources(state.files);
    if (urlSources.length) payload.inputs['YouTube URLs'] = urlSources.map((item) => item.sourceUrl).join('\n');
    if (!isLocalProvider()) payload.inputs['Estimated total'] = formatUsd(estimatedTotal());
    payload.outputSummary = completed.length || partial.length || failed.length
      ? isLocalProvider()
        ? `${completed.length} complete · ${partial.length} partial · ${failed.length} failed`
        : `${completed.length} complete · ${partial.length} partial · ${failed.length} failed · ${formatUsd(finalTotal())} estimated AWS charge`
      : isLocalProvider()
        ? 'No Home GPU transcripts were produced in this browser session.'
        : 'No Amazon Transcribe results were collected in this browser session.';
    payload.output = { summary: payload.outputSummary, sources: urlSources };
    if (detail.snapshot && typeof detail.snapshot === 'object') {
      if (detail.snapshot.fields) {
        delete detail.snapshot.fields['transcribe-url'];
        delete detail.snapshot.fields['transcribe-page-url'];
        if (detail.snapshot.fields['transcribe-source']?.value === 'page') delete detail.snapshot.fields['transcribe-source'];
      }
      detail.snapshot.inputs = payload.inputs;
      detail.snapshot.output = payload.output;
    }
  });

  loadConfig().finally(() => {
    const restoredCount = restoreActiveRunRecovery();
    setView(restoredCount ? 'results' : 'upload');
    updateAuthUi();
    void loadUsage();
    renderTable();
    renderResults();
    if (restoredCount) {
      setStatus(runStatusEl, `Recovered ${restoredCount} unfinished transcription job${restoredCount === 1 ? '' : 's'}. Resume one or continue all pending jobs without uploading again.`, 'warning');
    }
  });
  window.setTimeout(updateAuthUi, 250);
  window.setTimeout(updateAuthUi, 1000);
})();
