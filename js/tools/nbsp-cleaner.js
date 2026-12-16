(() => {
  'use strict';
  const $ = (sel) => document.querySelector(sel);
  const form = $('#nbsp-form');
  const input = $('#nbsp-input');
  const output = $('#nbsp-output');
  const summary = $('#nbsp-summary');
  const countsList = $('#nbsp-counts');
  const copyBtn = $('#nbsp-copy');
  const copyStatus = $('#nbsp-copy-status');
  const clearBtn = $('#nbsp-clear');
  const preview = $('#nbsp-preview');
  const details = $('.nbsp-character-details');
  const fixHardToggle = $('#nbsp-fix-hard');
  const stripNonAsciiToggle = $('#nbsp-strip-nonascii');
  const importBtn = $('#nbsp-import');
  const fileInput = $('#nbsp-file');
  const inputStatus = $('#nbsp-input-status');

  if (!form || !input || !output || !summary || !countsList || !preview) return;

  const syncCopyAvailability = () => { if (copyBtn) copyBtn.disabled = !output.value; };
  output.addEventListener('input', syncCopyAvailability);
  output.addEventListener('change', syncCopyAvailability);
  syncCopyAvailability();

  const TOOL_ID = 'nbsp-cleaner';
  const MAX_IMPORT_BYTES = 24 * 1024 * 1024;
  const PREVIEW_CHARACTER_BUDGET = 4000;
  const PDF_WORKER_PATH = '/js/vendor/pdfjs/pdf.worker.min.js';
  const PDFJS_SRC = '/js/vendor/pdfjs/pdf.min.js';
  const FFLATE_SRC = '/js/vendor/fflate/fflate.min.js';
  const vendorScriptPromises = new Map();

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

  const HARD_SPACES = [
    { char: '\u00A0', label: 'Non-breaking space', code: 'U+00A0' },
    { char: '\u202F', label: 'Narrow no-break space', code: 'U+202F' },
    { char: '\u2007', label: 'Figure space', code: 'U+2007' },
    { char: '\u2009', label: 'Thin space', code: 'U+2009' },
  ];
  const HARD_SET = new Set(HARD_SPACES.map((h) => h.char));

  const escapeForSet = (str) => str.replace(/[-/\\^$*+?.()|[\]{}]/g, '\\$&');
  const hardChars = HARD_SPACES.map((h) => h.char).join('');
  const hardRegex = new RegExp(`[${escapeForSet(hardChars)}]`, 'g');
  const hasImportContent = (text) => text.trim() || HARD_SPACES.some(({ char }) => text.includes(char));
  const NON_ASCII_REGEX = /[^\x00-\x7F]/gu;

  const formatNumber = (n) => n.toLocaleString('en-US');
  const escapeHtml = (s) => s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  const normalizeInputText = (text) => String(text || '')
    .replace(/\u0000/g, '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n');

  const setInputStatus = (msg, tone) => {
    if (!inputStatus) return;
    inputStatus.textContent = String(msg || '');
    inputStatus.dataset.tone = tone || '';
  };

  const setInputBusy = (busy) => {
    const state = Boolean(busy);
    if (importBtn) importBtn.disabled = state;
    if (fileInput) fileInput.disabled = state;
  };

  const codePointLabel = (ch) => {
    const cp = ch.codePointAt(0).toString(16).toUpperCase().padStart(4, '0');
    return `U+${cp}`;
  };

  const analyze = (text) => {
    const perType = HARD_SPACES.map((h) => ({ ...h, count: 0 }));
    let total = 0;
    let characterCount = 0;
    for (const ch of text) {
      characterCount += 1;
      const idx = HARD_SPACES.findIndex((h) => h.char === ch);
      if (idx !== -1) {
        perType[idx].count += 1;
        total += 1;
      }
    }
    return { perType, total, characterCount };
  };

  const countNonAscii = (text) => {
    const counts = new Map();
    let total = 0;
    for (const ch of text) {
      if (HARD_SET.has(ch)) continue;
      if (ch.charCodeAt(0) > 127) {
        counts.set(ch, (counts.get(ch) || 0) + 1);
        total += 1;
      }
    }
    return { counts, total };
  };

  const renderCounts = (perType, nonAsciiCounts) => {
    countsList.innerHTML = '';
    const active = perType.filter((p) => p.count > 0);
    active.forEach((entry) => {
      const li = document.createElement('li');
      li.innerHTML = `<strong>${formatNumber(entry.count)}×</strong>
        <div>
          <div>${entry.label}</div>
          <small>${entry.code}</small>
        </div>`;
      countsList.appendChild(li);
    });
    let nonAsciiTotal = 0;
    nonAsciiCounts.forEach((count) => {
      nonAsciiTotal += count;
    });
    if (nonAsciiTotal > 0) {
      const li = document.createElement('li');
      const samples = [];
      for (const [ch, count] of nonAsciiCounts) {
        samples.push(`${codePointLabel(ch)} (${formatNumber(count)}×)`);
        if (samples.length >= 3) break;
      }
      li.innerHTML = `<strong>${formatNumber(nonAsciiTotal)}×</strong>
        <div>
          <div>Other non-ASCII characters</div>
          <small>${samples.join(', ')}</small>
        </div>`;
      countsList.appendChild(li);
    }
  };

  const renderPreview = (text, characterCount) => {
    const parts = [];
    let plainText = '';
    let renderedCharacters = 0;
    const flushPlainText = () => {
      if (!plainText) return;
      parts.push(escapeHtml(plainText));
      plainText = '';
    };
    for (const ch of text) {
      if (renderedCharacters >= PREVIEW_CHARACTER_BUDGET) break;
      renderedCharacters += 1;
      if (HARD_SET.has(ch)) {
        flushPlainText();
        parts.push(`<span class="nbsp-chip nbsp-hard" title="${codePointLabel(ch)} hard space">␠</span>`);
      } else if (ch.charCodeAt(0) > 127) {
        flushPlainText();
        parts.push(`<span class="nbsp-chip nbsp-nonascii" title="Non-ASCII ${codePointLabel(ch)}">${escapeHtml(ch)}</span>`);
      } else {
        plainText += ch;
      }
    }
    flushPlainText();

    const totalCharacters = Math.max(renderedCharacters, Number(characterCount) || 0);
    if (totalCharacters > renderedCharacters) {
      const omittedCharacters = totalCharacters - renderedCharacters;
      parts.unshift(
        `<span class="nbsp-status">Previewing the first ${formatNumber(renderedCharacters)} of ${formatNumber(totalCharacters)} characters. `
        + `${formatNumber(omittedCharacters)} ${omittedCharacters === 1 ? 'character is' : 'characters are'} omitted from this preview; the full input was analyzed and used for the output.</span><br>`
      );
    }
    preview.innerHTML = parts.join('') || '<span class="nbsp-status">Run the cleaner to inspect characters.</span>';
  };

  const buildCleaned = (text) => {
    let cleaned = text;
    const replaceHard = !fixHardToggle || fixHardToggle.checked;
    const stripNonAscii = Boolean(stripNonAsciiToggle?.checked);
    if (replaceHard) {
      cleaned = cleaned.replace(hardRegex, ' ');
    }
    if (stripNonAscii) {
      cleaned = cleaned.replace(NON_ASCII_REGEX, (ch) => HARD_SET.has(ch) ? ch : '');
    }
    return { cleaned, replacedHard: replaceHard, strippedNonAscii: stripNonAscii };
  };

  const setCopyStatus = (msg, tone) => {
    if (!copyStatus) return;
    copyStatus.textContent = msg;
    copyStatus.dataset.tone = tone || '';
  };

  const decodeXmlEntities = (text) => String(text || '')
    .replace(/&#x([0-9a-f]+);/gi, (_match, hex) => {
      const code = Number.parseInt(hex, 16);
      if (Number.isNaN(code)) return '';
      try {
        return String.fromCodePoint(code);
      } catch {
        return '';
      }
    })
    .replace(/&#([0-9]+);/g, (_match, dec) => {
      const code = Number.parseInt(dec, 10);
      if (Number.isNaN(code)) return '';
      try {
        return String.fromCodePoint(code);
      } catch {
        return '';
      }
    })
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>');

  const extractHtmlText = (html) => {
    const raw = String(html || '');
    const withBreakHints = raw
      .replace(/<\s*br\s*\/?>/gi, '\n')
      .replace(/<\/(p|div|li|tr|h[1-6])>/gi, '\n')
      .replace(/<li\b[^>]*>/gi, '- ');
    const doc = new DOMParser().parseFromString(withBreakHints, 'text/html');
    doc.querySelectorAll('script, style, noscript').forEach((node) => node.remove());
    return doc.body?.textContent || '';
  };

  const extractRtfText = (rtf) => String(rtf || '')
    .replace(/\\par[d]?/gi, '\n')
    .replace(/\\line\b/gi, '\n')
    .replace(/\\tab\b/gi, '\t')
    .replace(/\\'([0-9a-f]{2})/gi, (_match, hex) => String.fromCharCode(Number.parseInt(hex, 16) || 32))
    .replace(/\\u(-?\d+)\??/g, (_match, num) => {
      let code = Number.parseInt(num, 10);
      if (Number.isNaN(code)) return '';
      if (code < 0) code += 65536;
      try {
        return String.fromCharCode(code);
      } catch {
        return '';
      }
    })
    .replace(/\\[a-z]+-?\d* ?/gi, '')
    .replace(/[{}]/g, '');

  const extractDocxXmlText = (xmlText) => {
    const text = String(xmlText || '')
      .replace(/<w:tab[^>]*\/>/gi, '\t')
      .replace(/<w:(br|cr)[^>]*\/>/gi, '\n')
      .replace(/<\/w:tc>/gi, '\t')
      .replace(/<\/w:(p|tr)>/gi, '\n')
      .replace(/<[^>]+>/g, '');
    return decodeXmlEntities(text);
  };

  const extractLegacyDocText = (bytes) => {
    const clean = (text) => String(text || '')
      .replace(/[^ -~\n\r\t]/g, ' ')
      .replace(/[ \t]{2,}/g, ' ')
      .replace(/\n{4,}/g, '\n\n\n');

    const latin = clean(new TextDecoder('latin1').decode(bytes));
    const utf16 = clean(new TextDecoder('utf-16le').decode(bytes));
    return utf16.length > latin.length ? utf16 : latin;
  };

  const loadVendorScript = (src) => {
    const safeSrc = String(src || '').trim();
    if (!safeSrc) return Promise.reject(new Error('Vendor script source is missing.'));
    if (vendorScriptPromises.has(safeSrc)) return vendorScriptPromises.get(safeSrc);

    const existing = document.querySelector(`script[src="${safeSrc}"]`);
    if (existing && existing.dataset.vendorLoaded === 'true') {
      return Promise.resolve();
    }

    const pending = new Promise((resolve, reject) => {
      const script = existing || document.createElement('script');

      const finish = (error) => {
        script.removeEventListener('load', onLoad);
        script.removeEventListener('error', onError);
        if (error) {
          vendorScriptPromises.delete(safeSrc);
          reject(error);
          return;
        }
        script.dataset.vendorLoaded = 'true';
        resolve();
      };
      const onLoad = () => finish();
      const onError = () => finish(new Error(`Unable to load ${safeSrc}.`));

      script.addEventListener('load', onLoad);
      script.addEventListener('error', onError);

      if (!existing) {
        script.src = safeSrc;
        script.async = true;
        document.head.appendChild(script);
      }
    });

    vendorScriptPromises.set(safeSrc, pending);
    return pending;
  };

  const ensureFflate = async () => {
    const api = window.fflate;
    if (api && typeof api.unzipSync === 'function') return api;
    await loadVendorScript(FFLATE_SRC);
    const loaded = window.fflate;
    if (!loaded || typeof loaded.unzipSync !== 'function') {
      throw new Error('DOCX import is unavailable: zip parser failed to load.');
    }
    return loaded;
  };

  const ensurePdfjs = async () => {
    const api = window.pdfjsLib;
    if (api && typeof api.getDocument === 'function') return api;
    await loadVendorScript(PDFJS_SRC);
    const loaded = window.pdfjsLib;
    if (!loaded || typeof loaded.getDocument !== 'function') {
      throw new Error('PDF import is unavailable: parser failed to load.');
    }
    return loaded;
  };

  const parseDocxFile = async (file) => {
    const api = await ensureFflate();
    const bytes = new Uint8Array(await file.arrayBuffer());
    const files = api.unzipSync(bytes);
    const decoder = new TextDecoder('utf-8');
    const xmlPaths = Object.keys(files)
      .filter((name) => /^word\/(document|header\d+|footer\d+|footnotes|endnotes)\.xml$/i.test(name))
      .sort((a, b) => a.localeCompare(b));

    if (!xmlPaths.length) {
      throw new Error('Unable to find readable text in this DOCX file.');
    }

    const chunks = [];
    xmlPaths.forEach((path) => {
      try {
        const xml = decoder.decode(files[path]);
        const text = normalizeInputText(extractDocxXmlText(xml));
        if (hasImportContent(text)) chunks.push(text);
      } catch {}
    });
    return chunks.join('\n\n');
  };

  const parsePdfFile = async (file) => {
    const pdfjs = await ensurePdfjs();
    if (pdfjs.GlobalWorkerOptions && !pdfjs.GlobalWorkerOptions.workerSrc) {
      pdfjs.GlobalWorkerOptions.workerSrc = PDF_WORKER_PATH;
    }

    const loadingTask = pdfjs.getDocument({ data: await file.arrayBuffer() });
    let pdf = null;
    try {
      pdf = await loadingTask.promise;
      const pages = [];
      for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
        const page = await pdf.getPage(pageNumber);
        const textContent = await page.getTextContent();
        let pageText = '';
        textContent.items.forEach((item) => {
          const value = String(item?.str || '');
          if (!value) return;
          pageText += value;
          pageText += item?.hasEOL ? '\n' : ' ';
        });
        const normalized = normalizeInputText(pageText);
        if (hasImportContent(normalized)) pages.push(normalized);
      }
      return pages.join('\n\n');
    } finally {
      try {
        await loadingTask.destroy();
      } catch {}
      try {
        pdf?.cleanup?.();
      } catch {}
    }
  };

  const detectImportType = (file) => {
    const name = String(file?.name || '').toLowerCase();
    const type = String(file?.type || '').toLowerCase();

    if (name.endsWith('.pdf') || type.includes('pdf')) return 'pdf';
    if (name.endsWith('.docx') || type.includes('officedocument.wordprocessingml.document')) return 'docx';
    if (name.endsWith('.doc') || type === 'application/msword') return 'doc';
    if (name.endsWith('.rtf') || type.includes('rtf')) return 'rtf';
    if (name.endsWith('.html') || name.endsWith('.htm') || type.includes('html') || type.includes('xml')) return 'html';
    return 'text';
  };

  const parseImportedFile = async (file) => {
    const importType = detectImportType(file);
    if (importType === 'pdf') return { text: await parsePdfFile(file), warning: '' };
    if (importType === 'docx') return { text: await parseDocxFile(file), warning: '' };
    if (importType === 'doc') {
      const bytes = new Uint8Array(await file.arrayBuffer());
      return {
        text: extractLegacyDocText(bytes),
        warning: 'Legacy .doc extraction is best-effort. Convert to .docx for highest fidelity.'
      };
    }
    if (importType === 'rtf') return { text: extractRtfText(await file.text()), warning: '' };
    if (importType === 'html') return { text: extractHtmlText(await file.text()), warning: '' };
    return { text: await file.text(), warning: '' };
  };

  const runCleaner = () => {
    if (inputStatus?.dataset.tone === 'success') setInputStatus('');
    const text = normalizeInputText(input.value || '');
    input.value = text;
    if (!text) {
      summary.textContent = 'Add text to begin.';
      countsList.innerHTML = '';
      details.hidden = true;
      output.value = '';
      if (copyBtn) copyBtn.disabled = true;
      setCopyStatus('');
      preview.innerHTML = '<span class="nbsp-status">Run the cleaner to inspect characters.</span>';
      return null;
    }
    const { perType, total, characterCount } = analyze(text);
    const { counts: nonAsciiCounts, total: nonAsciiTotal } = countNonAscii(text);
    details.hidden = false;
    renderCounts(perType, nonAsciiCounts);
    const { cleaned, replacedHard, strippedNonAscii } = buildCleaned(text);
    output.value = cleaned;
    if (copyBtn) copyBtn.disabled = !cleaned;
    const findings = [];
    if (total > 0) findings.push(`${formatNumber(total)} hard ${total === 1 ? 'space' : 'spaces'}${replacedHard ? ' replaced' : ' detected (kept)'}`);
    if (nonAsciiTotal > 0) findings.push(`${formatNumber(nonAsciiTotal)} other non-ASCII ${nonAsciiTotal === 1 ? 'character' : 'characters'} ${strippedNonAscii ? 'removed' : 'detected (kept)'}`);
    const after = characterCount - (strippedNonAscii ? nonAsciiTotal : 0);
    const changes = findings.length ? `${findings.join(' and ')}.` : 'No special characters found.';
    const unit = characterCount === 1 ? 'character' : 'characters';
    summary.innerHTML = `${changes} <strong>${formatNumber(characterCount)} ${unit} before · ${formatNumber(after)} after</strong>`;
    renderPreview(text, characterCount);
    setCopyStatus('');
    markSessionDirty();
    return findings.length ? 'with_findings' : 'no_findings';
  };

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    try {
      const resultBucket = runCleaner();
      if (resultBucket) {
        reportRunComplete(resultBucket);
        window.ToolWorkspace?.revealResults?.($('.nbsp-results-card'));
      } else reportRunError('validation');
    } catch (error) {
      reportRunError('processing');
      throw error;
    }
  });

  clearBtn?.addEventListener('click', () => {
    cancelPendingImport();
    input.value = '';
    output.value = '';
    if (copyBtn) copyBtn.disabled = true;
    countsList.innerHTML = '';
    details.hidden = true;
    details.open = false;
    summary.textContent = '';
    setCopyStatus('');
    setInputStatus('');
    preview.innerHTML = '<span class="nbsp-status">Run the cleaner to inspect characters.</span>';
    markSessionDirty();
    input.focus();
  });

  copyBtn?.addEventListener('click', async () => {
    if (!output.value) {
      setCopyStatus('Nothing to copy yet.', 'error');
      return;
    }
    try {
      await navigator.clipboard.writeText(output.value);
      setCopyStatus('Cleaned text copied.', 'success');
    } catch {
      setCopyStatus('Copy failed. Please copy manually.', 'error');
    }
  });

  let importVersion = 0;
  const cancelPendingImport = () => {
    importVersion += 1;
    setInputBusy(false);
    if (fileInput) fileInput.value = '';
    setInputStatus('');
  };
  input.addEventListener('input', cancelPendingImport);

  const handleImportInput = async () => {
    const file = fileInput?.files?.[0];
    if (!file) return;
    const version = ++importVersion;

    setInputBusy(true);
    setInputStatus(`Importing ${file.name}…`, 'info');

    try {
      if (file.size > MAX_IMPORT_BYTES) {
        const maxMb = Math.round(MAX_IMPORT_BYTES / (1024 * 1024));
        throw new Error(`File is too large. Max supported size is ${maxMb} MB.`);
      }

      const parsed = await parseImportedFile(file);
      if (version !== importVersion) return;
      const text = normalizeInputText(parsed.text);
      if (!text) {
        throw new Error('No readable text was found in this file.');
      }

      input.value = text;
      const status = parsed.warning
        ? `${file.name} imported. ${parsed.warning}`
        : `${file.name} imported (${text.length.toLocaleString('en-US')} characters).`;
      setInputStatus(status, parsed.warning ? 'info' : 'success');
      runCleaner();
      input.focus({ preventScroll: true });
      input.setSelectionRange?.(0, 0);
      input.scrollTop = 0;
    } catch (error) {
      if (version !== importVersion) return;
      setInputStatus(error instanceof Error ? error.message : 'Unable to import this file.', 'error');
    } finally {
      if (version === importVersion) {
        if (fileInput) fileInput.value = '';
        setInputBusy(false);
      }
    }
  };


  $('#nbsp-example')?.addEventListener('click', () => {
    cancelPendingImport();
    input.value = 'Meet at the café at 9\u00a0AM.\nBring 1\u202f500 copies of the draft.';
    input.setSelectionRange?.(0, 0);
    input.scrollTop = 0;
    runCleaner();
  });

  importBtn?.addEventListener('click', () => {
    fileInput?.click();
  });

  fileInput?.addEventListener('change', () => {
    void handleImportInput();
  });

  input.addEventListener('input', () => {
    if (details.hidden) return;
    details.hidden = true;
    output.value = '';
    summary.textContent = 'Text changed. Select Detect & fix to update.';
    if (copyBtn) copyBtn.disabled = true;
    countsList.innerHTML = '';
    preview.textContent = 'Run the cleaner to inspect characters.';
    setCopyStatus('');
    markSessionDirty();
  });

  [fixHardToggle, stripNonAsciiToggle].forEach((control) => {
    control?.addEventListener('change', () => {
      if (input.value) runCleaner();
    });
  });

  document.addEventListener('tools:session-capture', (event) => {
    const detail = event?.detail;
    if (detail?.toolId !== TOOL_ID) return;
    const payload = detail?.payload;
    if (!payload || typeof payload !== 'object') return;

    payload.outputSummary = String(summary?.textContent || '').replace(/\s+/g, ' ').trim();
    payload.inputs = { Input: input.value || '' };
  });

  document.addEventListener('tools:session-applied', (event) => {
    if (event.detail?.toolId === TOOL_ID) { cancelPendingImport(); runCleaner(); }
  });
})();
