(() => {
  'use strict';

  const $ = (sel) => document.querySelector(sel);
  const form = $('#textcompare-form');
  const originalEl = $('#textcompare-original');
  const revisedEl = $('#textcompare-revised');
  const outputEl = $('#textcompare-output');
  const comparisonEl = $('#textcompare-view-comparison');
  const summaryEl = $('#textcompare-summary');
  const clearBtn = $('#textcompare-clear');
  const returnBtn = $('#textcompare-return');
  const swapBtn = $('#textcompare-swap');
  const copyBtn = $('#textcompare-copy');
  const copyStatus = $('#textcompare-copy-status');
  const copyHelp = $('#textcompare-copy-help');
  const positionEl = $('#textcompare-position');
  let changeIndex = -1;
  const warningEl = $('#textcompare-warning');
  const insBgEl = $('#textcompare-ins-bg');
  const insTextEl = $('#textcompare-ins-text');
  const delBgEl = $('#textcompare-del-bg');
  const delTextEl = $('#textcompare-del-text');
  const delStrikeEl = $('#textcompare-del-strike');
  const modeInputs = Array.from(document.querySelectorAll('input[name="textcompare-mode"]'));

  if (!form || !originalEl || !revisedEl || !outputEl || !summaryEl) return;

  const compareCore = window.TextCompareCore;
  if (!compareCore || typeof compareCore.compareText !== 'function') return;

  const TOOL_ID = 'text-compare';
  const MAX_CHARS = 600_000;
  const MAX_TOKENS = 200_000;
  const COMPARE_WORKER_PATH = '/js/tools/text-compare-worker.js';
  const ORIGINAL_EXAMPLE = 'Product analytics should be easy to act on. The next report arrives on Monday.';
  const REVISED_EXAMPLE = 'Product analytics should be easy to use. The next report arrives on Friday.';
  const compareRequests = new Map();
  let lastRuns = null;
  let lastRevisedText = '';
  let compareWorker = null;
  let workerUnavailable = false;
  let latestCompareRequestId = 0;
  let refreshTimer = 0;
  let comparisonStarted = false;
  const legendEl = $('.textcompare-legend');
  const editors = [originalEl, revisedEl];
  const editorMeasure = document.createElement('textarea');
  editorMeasure.setAttribute('aria-hidden', 'true');
  editorMeasure.tabIndex = -1;
  editorMeasure.style.cssText = 'position:fixed;left:-10000px;top:0;visibility:hidden;pointer-events:none;box-sizing:border-box;height:0;min-height:0;max-height:none;overflow:hidden;resize:none;';
  document.body.appendChild(editorMeasure);
  let editorSizingFrame = 0;
  let editorSizingDisposed = false;
  const resizeEditors = ({ allowShrink = false } = {}) => {
    if (editorSizingDisposed) return;
    editors.forEach((field) => {
      const style = getComputedStyle(field);
      if (style.getPropertyValue('--textcompare-auto-size').trim() !== '1') {
        if (field.dataset.autoSized) {
          field.style.removeProperty('height');
          delete field.dataset.autoSized;
        }
        return;
      }
      const bounds = field.getBoundingClientRect();
      if (!bounds.width) return;
      // Measure off-screen so deleting text never briefly collapses the active editor.
      ['font', 'lineHeight', 'letterSpacing', 'padding', 'border', 'wordBreak', 'overflowWrap', 'tabSize'].forEach((property) => {
        editorMeasure.style[property] = style[property];
      });
      editorMeasure.style.width = `${bounds.width}px`;
      editorMeasure.value = field.value || field.placeholder;
      const borderHeight = parseFloat(style.borderTopWidth) + parseFloat(style.borderBottomWidth);
      const contentHeight = Math.max(parseFloat(style.minHeight), editorMeasure.scrollHeight + borderHeight);
      const keepActiveHeight = !allowShrink && document.activeElement === field;
      field.style.height = `${Math.ceil(keepActiveHeight ? Math.max(bounds.height, contentHeight) : contentHeight)}px`;
      field.dataset.autoSized = 'true';
    });
  };
  const queueEditorSizing = () => {
    cancelAnimationFrame(editorSizingFrame);
    editorSizingFrame = requestAnimationFrame(() => resizeEditors());
  };
  const editorGrid = originalEl.closest('.textcompare-grid');
  let editorGridWidth = 0;
  const editorResizeObserver = typeof ResizeObserver === 'function' ? new ResizeObserver(([entry]) => {
    // Editor height changes must not feed back into their own sizing observer.
    if (entry.contentRect.width === editorGridWidth) return;
    editorGridWidth = entry.contentRect.width;
    queueEditorSizing();
  }) : null;
  if (editorGrid) editorResizeObserver?.observe(editorGrid);
  editors.forEach((field) => field.addEventListener('blur', () => resizeEditors()));
  document.fonts?.ready.then(queueEditorSizing);
  window.SiteRoutes?.addCleanup?.(() => {
    editorSizingDisposed = true;
    cancelAnimationFrame(editorSizingFrame);
    editorResizeObserver?.disconnect();
    editorMeasure.remove();
  });
  const hasUserText = () => originalEl.value.length > 0 || revisedEl.value.length > 0;
  const updateExamplePreview = (sizingOptions) => {
    const showingExample = !hasUserText();
    originalEl.placeholder = showingExample ? ORIGINAL_EXAMPLE : 'Paste the text before changes';
    revisedEl.placeholder = showingExample ? REVISED_EXAMPLE : 'Paste the text after changes';
    // A single multiline paste may emit one input event per line. Measure once
    // on the next frame instead of laying out the full draft for every event.
    if (sizingOptions?.deferSizing) queueEditorSizing();
    else resizeEditors(sizingOptions);
  };
  updateExamplePreview();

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

  const escapeHtml = (s) => String(s || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

  const setCopyStatus = (msg, tone) => {
    if (!copyStatus) return;
    copyStatus.textContent = msg;
    copyStatus.dataset.tone = tone || '';
  };

  const setWarningStatus = (msg, tone) => {
    if (!warningEl) return;
    warningEl.textContent = String(msg || '');
    warningEl.dataset.tone = tone || '';
  };

  const sharedEdgeScore = (a, b) => {
    const left = String(a || '');
    const right = String(b || '');
    const maxCheck = Math.min(left.length, right.length);
    let prefix = 0;
    while (prefix < maxCheck && left[prefix] === right[prefix]) prefix += 1;
    let suffix = 0;
    while (
      suffix < maxCheck - prefix &&
      left[left.length - 1 - suffix] === right[right.length - 1 - suffix]
    ) {
      suffix += 1;
    }
    return prefix + suffix;
  };

  const splitReplacement = (removed, added) => {
    // Only identical whitespace belongs outside the two highlights.
    const limit = Math.min(removed.length, added.length);
    let start = 0;
    while (start < limit && removed[start] === added[start] && /\s/.test(removed[start])) start += 1;
    let end = 0;
    while (start + end < limit) {
      const char = removed[removed.length - end - 1];
      if (char !== added[added.length - end - 1] || !/\s/.test(char)) break;
      end += 1;
    }
    return {
      leading: removed.slice(0, start),
      trailing: removed.slice(removed.length - end),
      delCoreText: removed.slice(start, removed.length - end),
      insCoreText: added.slice(start, added.length - end)
    };
  };

  const renderCharDiff = (delCore, insCore, kind) => {
    const segments = compareCore.diffChars(delCore, insCore);
    return segments.map((seg) => {
      if (seg.type === 'equal') return escapeHtml(seg.text);
      if (kind === 'del' && seg.type === 'delete') return `<span class="diff-char-del">${escapeHtml(seg.text)}</span>`;
      if (kind === 'ins' && seg.type === 'insert') return `<span class="diff-char-ins">${escapeHtml(seg.text)}</span>`;
      return '';
    }).join('');
  };

  const renderReplace = (delText, insText) => {
    const { leading, trailing, delCoreText, insCoreText } = splitReplacement(delText, insText);
    const delTrim = delCoreText.trim();
    const insTrim = insCoreText.trim();
    const singleToken = delTrim && insTrim && !/\s/.test(delTrim) && !/\s/.test(insTrim);
    const smallEnough = delTrim.length <= 42 && insTrim.length <= 42;
    const similarEnough = sharedEdgeScore(delTrim, insTrim) >= 2;

    if (!singleToken || !smallEnough || !similarEnough) {
      return `${escapeHtml(leading)}<del class="diff-del">${escapeHtml(delCoreText)}</del><ins class="diff-ins">${escapeHtml(insCoreText)}</ins>${escapeHtml(trailing)}`;
    }

    const delInner = renderCharDiff(delCoreText, insCoreText, 'del');
    const insInner = renderCharDiff(delCoreText, insCoreText, 'ins');
    return `${escapeHtml(leading)}<del class="diff-del">${delInner}</del><ins class="diff-ins">${insInner}</ins>${escapeHtml(trailing)}`;
  };

  const buildMoveAttrs = (run) => {
    if (!run?.moveId) return { className: '', attrs: '' };
    const role = run.moveRole === 'from' ? 'from' : 'to';
    return {
      className: ' diff-move',
      attrs: ` data-move-role="${role}" data-move-id="${run.moveId}"`
    };
  };

  const renderRun = (run) => {
    if (run.type === 'equal') return escapeHtml(run.tokens.join(''));
    if (run.type === 'insert') {
      const move = buildMoveAttrs(run);
      return `<ins class="diff-ins${move.className}"${move.attrs}>${escapeHtml(run.tokens.join(''))}</ins>`;
    }
    if (run.type === 'delete') {
      const move = buildMoveAttrs(run);
      return `<del class="diff-del${move.className}"${move.attrs}>${escapeHtml(run.tokens.join(''))}</del>`;
    }
    if (run.type === 'replace') {
      const delText = run.delTokens.join('');
      const insText = run.insTokens.join('');
      return renderReplace(delText, insText);
    }
    return '';
  };

  const renderOutput = (runs) => {
    // Group adjacent highlights for review only. Moved blocks keep their own stops.
    const canGroup = (run) => run && run.type !== 'equal' && !run.moveId;
    const parts = [];
    for (let i = 0; i < runs.length; i += 1) {
      const run = runs[i];
      let html = renderRun(run);
      if (canGroup(run) && (run.type === 'replace' || canGroup(runs[i + 1]))) {
        while (canGroup(runs[i + 1])) {
          i += 1;
          html += renderRun(runs[i]);
        }
        html = `<span class="diff-replacement">${html}</span>`;
      }
      parts.push(html);
    }
    return parts.join('');
  };

  const setEmpty = (msg) => {
    if (copyHelp) copyHelp.hidden = true;
    if (positionEl) positionEl.textContent = '';
    changeIndex = -1;
    outputEl.innerHTML = `<p class="textcompare-empty">${escapeHtml(msg)}</p>`;
  };

  const navigateChange = (step) => {
    // Equal text is rendered as plain text nodes. Each element is one change.
    const changes = outputEl.children;
    if (!lastRuns || !changes.length) return;
    changes[changeIndex]?.removeAttribute('aria-current');
    const start = changeIndex === -1 && step < 0 ? 0 : changeIndex;
    changeIndex = (start + step + changes.length) % changes.length;
    const current = changes[changeIndex];
    current.setAttribute('aria-current', 'true');
    positionEl.textContent = `${changeIndex + 1} of ${changes.length}`;
    // Scroll inside the diff so the controls and keyboard focus stay in place.
    const box = outputEl.getBoundingClientRect();
    const target = current.getBoundingClientRect();
    outputEl.scrollTop += target.top - box.top - Math.max(10, (outputEl.clientHeight - target.height) / 2);
    current.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  };

  $('#textcompare-previous')?.addEventListener('click', () => navigateChange(-1));
  $('#textcompare-next')?.addEventListener('click', () => navigateChange(1));

  const escapeHtmlWithBreaks = (text) => escapeHtml(text).replace(/\r\n|\r|\n/g, '<br>');

  const getCopyStyle = () => ({
    insBg: insBgEl?.value || '#DDF2EC',
    insColor: insTextEl?.value || '#091F3B',
    delBg: delBgEl?.value || '#FBE4E8',
    delColor: delTextEl?.value || '#091F3B',
    delStrike: delStrikeEl?.value || '#091F3B'
  });

  const normalizeHexColor = (value, fallback) => {
    const s = String(value || '').trim();
    if (/^#[0-9a-f]{6}$/i.test(s)) return s.toUpperCase();
    return fallback;
  };

  const applyPreviewStyle = () => {
    const style = getCopyStyle();
    document.body.style.setProperty('--textcompare-ins-bg', normalizeHexColor(style.insBg, '#DDF2EC'));
    document.body.style.setProperty('--textcompare-ins-text', normalizeHexColor(style.insColor, '#091F3B'));
    document.body.style.setProperty('--textcompare-del-bg', normalizeHexColor(style.delBg, '#FBE4E8'));
    document.body.style.setProperty('--textcompare-del-text', normalizeHexColor(style.delColor, '#091F3B'));
    document.body.style.setProperty('--textcompare-del-strike', normalizeHexColor(style.delStrike, '#091F3B'));
  };

  const hexToRgb = (hex) => {
    const h = String(hex || '').replace('#', '');
    const r = parseInt(h.slice(0, 2), 16) || 0;
    const g = parseInt(h.slice(2, 4), 16) || 0;
    const b = parseInt(h.slice(4, 6), 16) || 0;
    return { r, g, b };
  };

  const escapeRtf = (text) => {
    const s = String(text || '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
    let out = '';
    for (let i = 0; i < s.length; i += 1) {
      const code = s.codePointAt(i);
      const ch = String.fromCodePoint(code);
      if (code > 0xFFFF) i += 1;
      if (ch === '\\') out += '\\\\';
      else if (ch === '{') out += '\\{';
      else if (ch === '}') out += '\\}';
      else if (ch === '\n') out += '\\line\n';
      else if (code <= 0x7F) out += ch;
      else if (code <= 0xFFFF) {
        const signed = code > 0x7FFF ? code - 0x10000 : code;
        out += `\\u${signed}?`;
      } else {
        const cp = code - 0x10000;
        const hi = 0xD800 + (cp >> 10);
        const lo = 0xDC00 + (cp & 0x3FF);
        const hiSigned = hi > 0x7FFF ? hi - 0x10000 : hi;
        const loSigned = lo > 0x7FFF ? lo - 0x10000 : lo;
        out += `\\u${hiSigned}?\\u${loSigned}?`;
      }
    }
    return out;
  };

  const buildClipboardFragment = (runs, style) => {
    const insBg = normalizeHexColor(style.insBg, '#DDF2EC');
    const insColor = normalizeHexColor(style.insColor, '#091F3B');
    const delBg = normalizeHexColor(style.delBg, '#FBE4E8');
    const delColor = normalizeHexColor(style.delColor, '#091F3B');
    const delStrike = normalizeHexColor(style.delStrike, '#091F3B');

    const insStyle = `background:${insBg};background-color:${insBg};color:${insColor};mso-highlight:${insBg};`;
    const delWrapStyle = `background:${delBg};background-color:${delBg};mso-highlight:${delBg};`;
    const delInnerStyle = `color:${delColor};text-decoration:line-through;text-decoration-color:${delStrike};mso-text-decoration:line-through;`;
    return runs.map((run) => {
      if (run.type === 'equal') return escapeHtmlWithBreaks(run.tokens.join(''));
      if (run.type === 'insert') return `<span style="${insStyle}">${escapeHtmlWithBreaks(run.tokens.join(''))}</span>`;
      if (run.type === 'delete') return `<span style="${delWrapStyle}"><s style="${delInnerStyle}">${escapeHtmlWithBreaks(run.tokens.join(''))}</s></span>`;
      if (run.type === 'replace') {
        const { leading, trailing, delCoreText, insCoreText } = splitReplacement(run.delTokens.join(''), run.insTokens.join(''));
        return `${escapeHtmlWithBreaks(leading)}<span style="${delWrapStyle}"><s style="${delInnerStyle}">${escapeHtmlWithBreaks(delCoreText)}</s></span><span style="${insStyle}">${escapeHtmlWithBreaks(insCoreText)}</span>${escapeHtmlWithBreaks(trailing)}`;
      }
      return '';
    }).join('');
  };

  const buildClipboardHtml = (runs, style) => {
    const fragment = buildClipboardFragment(runs, style);
    const bodyStyle = [
      'font-family:Calibri, Arial, sans-serif',
      'font-size:11pt',
      'line-height:1.5',
      'color:#000',
      'background:#fff'
    ].join(';');
    return `<div style="${bodyStyle}"><!--StartFragment-->${fragment}<!--EndFragment--></div>`;
  };

  const buildClipboardRtf = (runs, style) => {
    const insBg = normalizeHexColor(style.insBg, '#DDF2EC');
    const insColor = normalizeHexColor(style.insColor, '#091F3B');
    const delBg = normalizeHexColor(style.delBg, '#FBE4E8');
    const delColor = normalizeHexColor(style.delColor, '#091F3B');

    const insBgRgb = hexToRgb(insBg);
    const insColorRgb = hexToRgb(insColor);
    const delBgRgb = hexToRgb(delBg);
    const delColorRgb = hexToRgb(delColor);

    const colors = [
      { r: 0, g: 0, b: 0 }, // index 1: black (fallback)
      insBgRgb,            // index 2: inserted highlight
      insColorRgb,         // index 3: inserted text color
      delBgRgb,            // index 4: deleted highlight
      delColorRgb          // index 5: deleted text color
    ];
    const colorTable = `{\n\\colortbl ;${colors.map(c => `\\red${c.r}\\green${c.g}\\blue${c.b};`).join('')}\n}\n`;

    const normalPrefix = '\\highlight0\\cf1\\strike0 ';
    const insertPrefix = '\\highlight2\\cf3\\strike0 ';
    const deletePrefix = '\\highlight4\\cf5\\strike ';

    const body = runs.map((run) => {
      if (run.type === 'equal') return escapeRtf(run.tokens.join(''));
      if (run.type === 'insert') return `${insertPrefix}${escapeRtf(run.tokens.join(''))}${normalPrefix}`;
      if (run.type === 'delete') return `${deletePrefix}${escapeRtf(run.tokens.join(''))}${normalPrefix}`;
      if (run.type === 'replace') {
        const { leading, trailing, delCoreText, insCoreText } = splitReplacement(run.delTokens.join(''), run.insTokens.join(''));
        return `${escapeRtf(leading)}${deletePrefix}${escapeRtf(delCoreText)}${normalPrefix}${insertPrefix}${escapeRtf(insCoreText)}${normalPrefix}${escapeRtf(trailing)}`;
      }
      return '';
    }).join('');

    return `{\\rtf1\\ansi\\deff0\n{\\fonttbl{\\f0 Calibri;}}\n${colorTable}\\viewkind4\\uc1\\pard\\f0\\fs22 ${normalPrefix}${body}\\par\n}`;
  };

  const copyFormatted = async () => {
    if (!lastRuns || !lastRuns.length) {
      setCopyStatus('Nothing to copy yet.', 'error');
      return;
    }

    setCopyStatus('Copying…');
    const style = getCopyStyle();
    const html = buildClipboardHtml(lastRuns, style);
    const rtf = buildClipboardRtf(lastRuns, style);
    const plainText = lastRevisedText || '';

    try {
      if (navigator.clipboard && window.ClipboardItem) {
        const item = new ClipboardItem({
          'text/html': new Blob([html], { type: 'text/html' }),
          'text/plain': new Blob([plainText], { type: 'text/plain' }),
          'text/rtf': new Blob([rtf], { type: 'text/rtf' })
        });
        await navigator.clipboard.write([item]);
        setCopyStatus('Copied with formatting (Outlook-friendly).', 'success');
        return;
      }
    } catch {
      // fall through to selection-based copy
    }

    try {
      const temp = document.createElement('div');
      temp.style.position = 'fixed';
      temp.style.left = '-9999px';
      temp.style.top = '0';
      temp.style.whiteSpace = 'normal';
      temp.contentEditable = 'true';
      temp.innerHTML = html;
      document.body.appendChild(temp);

      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(temp);
      selection?.removeAllRanges();
      selection?.addRange(range);
      const handleCopy = (event) => {
        if (!event.clipboardData) return;
        event.clipboardData.setData('text/plain', plainText);
        event.clipboardData.setData('text/html', html);
        try {
          event.clipboardData.setData('text/rtf', rtf);
        } catch {
          // ignore if the browser blocks RTF
        }
        event.preventDefault();
      };
      document.addEventListener('copy', handleCopy);
      let ok = false;
      try {
        ok = document.execCommand('copy');
      } finally {
        document.removeEventListener('copy', handleCopy);
        selection?.removeAllRanges();
        temp.remove();
      }

      setCopyStatus(ok ? 'Copied with formatting.' : 'Copy failed.', ok ? 'success' : 'error');
    } catch {
      setCopyStatus('Copy failed. Try selecting the output and copying manually.', 'error');
    }
  };

  const cancelPendingComparison = ({ stopWorker = false } = {}) => {
    latestCompareRequestId += 1;
    window.clearTimeout(refreshTimer);
    if (stopWorker || compareRequests.size) {
      const worker = compareWorker;
      compareWorker = null;
      try { worker?.terminate(); } catch {}
    }
    compareRequests.forEach((pending) => pending.reject(new Error('Comparison cancelled.')));
    compareRequests.clear();
    comparisonEl?.setAttribute('aria-busy', 'false');
  };
  window.SiteRoutes?.addCleanup?.(() => cancelPendingComparison({ stopWorker: true }));

  const getSelectedMode = () => {
    const selected = modeInputs.find((input) => input.checked);
    return String(selected?.value || compareCore.MODES.AUTO);
  };

  const formatSummaryCount = (count, singular, plural = `${singular}s`) =>
    `${count.toLocaleString('en-US')} ${count === 1 ? singular : plural}`;

  const formatCompareSummary = (counts) => {
    if (!counts?.hasChanges) return 'No differences found.';
    if (!counts.insertedWords && !counts.deletedWords) return 'Punctuation, symbols or spacing changed.';
    const parts = [];
    if (counts.insertedWords) parts.push(formatSummaryCount(counts.insertedWords, 'inserted word'));
    if (counts.deletedWords) parts.push(formatSummaryCount(counts.deletedWords, 'deleted word'));
    if (counts.replacements) parts.push(formatSummaryCount(counts.replacements, 'replacement'));
    if (counts.movedBlocks) parts.push(formatSummaryCount(counts.movedBlocks, 'moved block'));
    return `Changes: ${parts.join(' · ')}.`;
  };

  const ensureCompareWorker = () => {
    if (workerUnavailable || typeof Worker !== 'function') return null;
    if (compareWorker) return compareWorker;
    try {
      const worker = new Worker(COMPARE_WORKER_PATH);
      compareWorker = worker;
      worker.addEventListener('message', (event) => {
        if (compareWorker !== worker) return;
        const data = event?.data || {};
        const pending = compareRequests.get(data.requestId);
        if (!pending) return;
        compareRequests.delete(data.requestId);
        if (!data.ok) {
          pending.reject(new Error(data.error || 'Background compare failed.'));
          return;
        }
        pending.resolve(data);
      });
      worker.addEventListener('error', (event) => {
        if (compareWorker !== worker) return;
        workerUnavailable = true;
        const error = new Error(event?.message || 'Background compare failed.');
        compareRequests.forEach((pending) => pending.reject(error));
        compareRequests.clear();
        try {
          compareWorker?.terminate();
        } catch {}
        compareWorker = null;
      });
      return compareWorker;
    } catch {
      workerUnavailable = true;
      compareWorker = null;
      return null;
    }
  };

  const requestWorkerCompare = (payload) => {
    const worker = ensureCompareWorker();
    if (!worker) {
      return Promise.reject(new Error('Background compare worker is unavailable.'));
    }
    return new Promise((resolve, reject) => {
      compareRequests.set(payload.requestId, { resolve, reject });
      try {
        worker.postMessage(payload);
      } catch (error) {
        compareRequests.delete(payload.requestId);
        reject(error);
      }
    });
  };

  const runCompareOnMainThread = (payload) => compareCore.compareText({
    leftText: payload.leftText,
    rightText: payload.rightText,
    modeOverride: payload.modeOverride,
    sourceHints: payload.sourceHints
  });

  const renderCompareResult = (result, revisedText, modeOverride, fallbackWarning) => {
    const warnings = [];
    if (Array.isArray(result?.warnings)) warnings.push(...result.warnings);
    if (fallbackWarning) warnings.push(fallbackWarning);

    lastRuns = result?.runs || [];
    lastRevisedText = revisedText;
    if (copyBtn) copyBtn.disabled = !lastRuns.length;
    if (legendEl) legendEl.hidden = !result?.counts?.hasChanges;
    outputEl.innerHTML = renderOutput(lastRuns) || '<p class="textcompare-empty">No output.</p>';
    if (copyHelp) copyHelp.hidden = !lastRuns.length;
    if (positionEl && result?.counts?.hasChanges) {
      const count = outputEl.children.length;
      positionEl.textContent = count === 1 ? '1 change' : `${count} changes`;
    }
    summaryEl.textContent = formatCompareSummary(result?.counts);
    comparisonEl?.setAttribute('aria-busy', 'false');
    setWarningStatus(warnings.join(' '), warnings.length ? 'info' : '');
    markSessionDirty();
  };

  const scrollToWorkspacePart = (element) => {
    const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    element?.scrollIntoView?.({ block: 'start', behavior: reduceMotion ? 'instant' : 'smooth' });
  };

  const revealExplicitComparison = () => {
    if (typeof comparisonEl?.getBoundingClientRect !== 'function' || typeof outputEl.getBoundingClientRect !== 'function') return;
    const viewport = comparisonEl.closest('[data-site-frame-viewport]');
    const masthead = document.querySelector('[data-mobile-site-masthead]');
    const visibleTop = Math.max(viewport?.getBoundingClientRect().top || 0, masthead?.getBoundingClientRect().bottom || 0);
    const visibleBottom = Math.min(viewport?.getBoundingClientRect().bottom || window.innerHeight, window.innerHeight);
    const dock = document.querySelector('.mobile-section-nav:not([hidden]), .mobile-site-dock:not([hidden])');
    const dockTop = dock?.getClientRects().length ? dock.getBoundingClientRect().top : null;
    const limit = Number.isFinite(dockTop) && dockTop > 0 ? Math.min(visibleBottom, dockTop) : visibleBottom;
    if (comparisonEl.getBoundingClientRect().top >= visibleTop && outputEl.getBoundingClientRect().top < limit - 120) return;
    // Start at the result heading, even when a long diff is taller than the viewport.
    scrollToWorkspacePart(comparisonEl);
  };

  const runCompare = ({ reportOutcome = false } = {}) => {
    if (editorSizingDisposed) return;
    cancelPendingComparison();
    comparisonStarted = true;
    lastRuns = null;
    if (copyBtn) copyBtn.disabled = true;
    if (legendEl) legendEl.hidden = true;
    setCopyStatus('');
    setWarningStatus('', '');
    markSessionDirty();
    // The example stays out of saved editor values and never fills a blank side of a user's comparison.
    const showingExample = !hasUserText();
    const original = showingExample ? ORIGINAL_EXAMPLE : originalEl.value;
    const revised = showingExample ? REVISED_EXAMPLE : revisedEl.value;

    if (original.length + revised.length > MAX_CHARS) {
      summaryEl.textContent = 'Text is too large to compare in-browser. Please compare smaller sections.';
      setEmpty('Input too large.');
      lastRuns = null;
      lastRevisedText = '';
      latestCompareRequestId += 1;
      setWarningStatus('', '');
      comparisonEl?.setAttribute('aria-busy', 'false');
      markSessionDirty();
      if (reportOutcome) {
        revealExplicitComparison();
        reportRunError('validation');
      }
      return;
    }

    summaryEl.textContent = 'Comparing…';
    comparisonEl?.setAttribute('aria-busy', 'true');
    setEmpty('Comparing…');
    const requestId = latestCompareRequestId + 1;
    latestCompareRequestId = requestId;
    const payload = {
      requestId,
      leftText: original,
      rightText: revised,
      modeOverride: getSelectedMode(),
      sourceHints: {
        leftKind: 'text',
        rightKind: 'text'
      }
    };

    requestAnimationFrame(() => {
      void (async () => {
        if (requestId !== latestCompareRequestId) return;
        let result = null;
        let fallbackWarning = '';

        try {
          if (typeof compareCore.tokenize === 'function') {
            const tokenCount = compareCore.tokenize(payload.leftText).length + compareCore.tokenize(payload.rightText).length;
            if (tokenCount > MAX_TOKENS) {
              summaryEl.textContent = 'Text is too large to compare in-browser. Please compare smaller sections.';
              setEmpty('Input too large.');
              lastRuns = null;
              lastRevisedText = '';
              setWarningStatus('', '');
              comparisonEl?.setAttribute('aria-busy', 'false');
              markSessionDirty();
              if (reportOutcome) {
                revealExplicitComparison();
                reportRunError('validation');
              }
              return;
            }
          }

          try {
            result = await requestWorkerCompare(payload);
          } catch {
            if (requestId !== latestCompareRequestId) return;
            workerUnavailable = true;
            try {
              compareWorker?.terminate();
            } catch {}
            compareWorker = null;
            result = runCompareOnMainThread(payload);
            fallbackWarning = 'Compared on the main thread because the background worker was unavailable.';
          }

          if (requestId !== latestCompareRequestId) return;
          renderCompareResult(result, revised, payload.modeOverride, fallbackWarning);
          if (reportOutcome) {
            revealExplicitComparison();
            reportRunComplete(result?.counts?.hasChanges ? 'with_changes' : 'no_changes');
          }
        } catch {
          if (requestId === latestCompareRequestId) {
            summaryEl.textContent = 'Unable to compare these drafts.';
            setEmpty('Comparison failed. Please try smaller sections.');
            setWarningStatus('The comparison could not be completed.', 'error');
            comparisonEl?.setAttribute('aria-busy', 'false');
            markSessionDirty();
            if (reportOutcome) revealExplicitComparison();
          }
          if (reportOutcome) reportRunError('processing');
        }
      })();
    });
  };

  [insBgEl, insTextEl, delBgEl, delTextEl, delStrikeEl].forEach((el) => {
    el?.addEventListener('input', applyPreviewStyle);
  });
  applyPreviewStyle();

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    try {
      runCompare({ reportOutcome: true });
    } catch (error) {
      reportRunError('processing');
      throw error;
    }
  });

  clearBtn?.addEventListener('click', () => {
    cancelPendingComparison({ stopWorker: true });
    comparisonStarted = false;
    if (copyBtn) copyBtn.disabled = true;
    if (legendEl) legendEl.hidden = true;
    originalEl.value = '';
    revisedEl.value = '';
    updateExamplePreview({ allowShrink: true });
    summaryEl.textContent = '';
    setEmpty('Compare the example, or enter your own text.');
    lastRuns = null;
    lastRevisedText = '';
    setCopyStatus('');
    setWarningStatus('', '');
    markSessionDirty();
    originalEl.focus();
  });

  returnBtn?.addEventListener('click', () => {
    originalEl.focus({ preventScroll: true });
    scrollToWorkspacePart(originalEl.closest('.textcompare-field') || originalEl);
  });

  swapBtn?.addEventListener('click', () => {
    const a = originalEl.value;
    originalEl.value = revisedEl.value;
    revisedEl.value = a;
    updateExamplePreview();
    runCompare();
  });

  copyBtn?.addEventListener('click', copyFormatted);
  const queueComparison = () => {
    cancelPendingComparison();
    lastRuns = null;
    lastRevisedText = '';
    if (copyBtn) copyBtn.disabled = true;
    if (legendEl) legendEl.hidden = true;
    setCopyStatus('');
    setWarningStatus('', '');
    comparisonEl?.setAttribute('aria-busy', 'false');
    if (!comparisonStarted) {
      setEmpty(hasUserText() ? 'Click Compare to see the changes.' : 'Compare the example, or enter your own text.');
      return;
    }
    summaryEl.textContent = 'Updating comparison…';
    setEmpty('Updating…');
    refreshTimer = window.setTimeout(() => runCompare(), 450);
  };
  [originalEl, revisedEl].forEach(field => field.addEventListener('input', () => {
    updateExamplePreview({ deferSizing: true });
    queueComparison();
  }));
  modeInputs.forEach((input) => input.addEventListener('change', queueComparison));
  const MAX_SAVED_OUTPUT_HTML_CHARS = 120_000;
  const MAX_SAVED_OUTPUT_TEXT_CHARS = 120_000;

  const clampText = (value, maxChars) => {
    const text = String(value || '');
    if (text.length <= maxChars) return { text, truncated: false };
    return { text: text.slice(0, maxChars), truncated: true };
  };

  const hasSavedComparison = (output) => {
    if (output?.kind === 'html') {
      const html = String(output.html || '').trim();
      return Boolean(html) && !/class\s*=\s*["'][^"']*\btextcompare-empty\b/.test(html);
    }
    if (output?.kind !== 'text') return false;
    const text = String(output.text || '').trim();
    return Boolean(text) && ![
      'Waiting for input.', 'Ready to compare.', 'No output.', 'Add both drafts, then compare.', 'Updating…',
      'Click Compare to see the changes.', 'Compare the example, or enter your own text.',
      'Paste text in both boxes, then click Compare.', 'Comparing…',
      'Input too large.', 'Comparison failed. Please try smaller sections.'
    ].includes(text);
  };

  const captureSession = (event) => {
    const detail = event?.detail;
    if (detail?.toolId !== TOOL_ID) return;
    const payload = detail?.payload;
    if (!payload || typeof payload !== 'object') return;

    const summary = String(summaryEl?.textContent || '').trim();
    payload.outputSummary = summary;
    const html = String(outputEl?.innerHTML || '').trim();
    if (html && html.length <= MAX_SAVED_OUTPUT_HTML_CHARS) {
      payload.output = { kind: 'html', html, summary };
      return;
    }

    const content = String(outputEl?.textContent || '').trim();
    const { text, truncated } = clampText(content, MAX_SAVED_OUTPUT_TEXT_CHARS);
    payload.output = { kind: 'text', text, summary, truncated };
  };

  const applySession = (event) => {
    const detail = event?.detail;
    if (detail?.toolId !== TOOL_ID) return;
    const snapshot = detail?.snapshot;
    const output = snapshot?.output;
    // Legacy view preferences no longer hide drafts or results.
    updateExamplePreview();
    cancelPendingComparison();
    setCopyStatus('');
    setWarningStatus('', '');
    lastRuns = null;
    lastRevisedText = '';
    if (copyBtn) copyBtn.disabled = true;
    if (legendEl) legendEl.hidden = true;
    comparisonStarted = hasSavedComparison(output);
    if (comparisonStarted) {
      runCompare();
      return;
    }
    summaryEl.textContent = '';
    setEmpty(hasUserText() ? 'Click Compare to see the changes.' : 'Compare the example, or enter your own text.');
    if (!output || typeof output !== 'object') return;

    const summary = String(output.summary || '').trim();
    if (summary) summaryEl.textContent = summary;
    setWarningStatus('', '');

    const kind = String(output.kind || '').trim();
    if (kind === 'html') {
      outputEl.innerHTML = String(output.html || '').trim() || '<p class="textcompare-empty">No output.</p>';
      return;
    }

    if (kind === 'text') {
      const raw = String(output.text || '').trim();
      outputEl.innerHTML = raw
        ? `<pre>${escapeHtml(raw)}</pre>`
        : '<p class="textcompare-empty">No output.</p>';
    }
  };
  document.addEventListener('tools:session-capture', captureSession);
  document.addEventListener('tools:session-applied', applySession);
  window.SiteRoutes?.addCleanup?.(() => {
    document.removeEventListener('tools:session-capture', captureSession);
    document.removeEventListener('tools:session-applied', applySession);
  });
})();
