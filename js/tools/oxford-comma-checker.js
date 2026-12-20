(() => {
  'use strict';
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  const form = $('[data-oxford-form]');
  const input = $('[data-oxford-input]');
  const summary = $('[data-oxford-summary]');
  const counts = $('[data-oxford-counts]');
  const copyBtn = $('#oxford-copy');
  const copyStatus = $('#oxford-copy-status');
  const reviewPanel = $('#oxford-review');
  const suggestion = $('#oxford-suggestion');
  const acceptBtn = $('#oxford-accept');
  const dismissBtn = $('#oxford-dismiss');
  const undoBtn = $('#oxford-undo');
  const output = $('[data-oxford-output]');
  const clearBtn = $('[data-oxford-clear]');
  const conjInputs = $$('[data-oxford-conjunction]');
  const presentColorInput = $('[data-oxford-color="present"]');
  const absentColorInput = $('[data-oxford-color="absent"]');
  const resetColorsBtn = $('[data-oxford-reset-colors]');
  const exampleBtn = $('#oxford-example');
  const importBtn = $('#oxford-import');
  const fileInput = $('#oxford-file');
  const inputStatus = $('#oxford-input-status');
  let review = null;
  let importGeneration = 0;

  if (!form || !input || !summary || !counts || !output) return;

  const TOOL_ID = 'oxford-comma-checker';
  const MAX_SAVED_OUTPUT_HTML_CHARS = 120_000;
  const MAX_IMPORT_BYTES = 24 * 1024 * 1024;
  const PDF_WORKER_PATH = '/js/vendor/pdfjs/pdf.worker.min.js';
  const PDFJS_SRC = '/js/vendor/pdfjs/pdf.min.js';
  const FFLATE_SRC = '/js/vendor/fflate/fflate.min.js';
  const OXFORD_COMMA_EXAMPLE = [
    'We packed apples, bananas and cherries for the picnic.',
    'The review covers pricing, positioning, and messaging.',
    'She thanked her friends, her mentors and her family.'
  ].join('\n\n');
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

  const escapeRegExp = (value) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const escapeHtml = (value) => value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  const normalizeInputText = (value) => String(value || '')
    .replace(/\u0000/g, '')
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n');
  const formatNumber = (value) => value.toLocaleString('en-US');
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

  const cancelImport = () => {
    importGeneration += 1;
    if (fileInput) fileInput.value = '';
    setInputBusy(false);
    setInputStatus('');
  };

  const invalidateResults = (message = '') => {
    review = null;
    reviewPanel.hidden = true;
    suggestion.textContent = '';
    counts.innerHTML = '';
    copyBtn.disabled = true;
    copyStatus.textContent = '';
    summary.textContent = '';
    output.innerHTML = '';
    const placeholder = document.createElement('p');
    placeholder.className = 'oxford-empty';
    placeholder.textContent = message || 'Enter text and choose Check text.';
    output.appendChild(placeholder);
  };

  const defaultColors = {
    present: presentColorInput?.value || '',
    absent: absentColorInput?.value || '',
  };

  const applyColorVars = () => {
    if (presentColorInput?.value) {
      document.body.style.setProperty('--oxford-present-color', presentColorInput.value);
    }
    if (absentColorInput?.value) {
      document.body.style.setProperty('--oxford-absent-color', absentColorInput.value);
    }
  };

  applyColorVars();

  const getConjunctions = () => conjInputs
    .filter((item) => item.checked)
    .map((item) => (item.dataset.oxfordConjunction || '').toLowerCase())
    .filter(Boolean);

  // A comma in a short introductory clause isn't evidence of a three-item list.
  const introductoryPhrase = /^(?:after|before|during|despite|although|while|when|since|unless|if|once|until|because|as soon as|however|meanwhile|today|yesterday|tomorrow|later|for example|in the|at (?:noon|night)|on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b/i;
  const findMatches = (text, conjunctions) => {
    const conjunction = new RegExp(`\\s+(?:${conjunctions.map(escapeRegExp).join('|')})\\s+(?=\\S)`, 'gi');
    const matches = [];
    for (const clause of text.matchAll(/[^.!?\n;:]+/g)) {
      const raw = clause[0];
      if (!raw.includes(',')) continue;
      const firstComma = raw.indexOf(',');
      let start = introductoryPhrase.test(raw.trimStart()) ? firstComma + 1 : 0;
      for (const match of raw.matchAll(conjunction)) {
        if (match.index <= start) continue;
        const before = raw.slice(start, match.index).trimEnd();
        const present = before.endsWith(',');
        const items = present ? before.slice(0, -1) : before;
        const delimiter = items.lastIndexOf(',');
        if (delimiter <= 0 || !items.slice(delimiter + 1).trim() || !items.slice(0, delimiter).trim()) continue;
        const offset = clause.index + start + items.length;
        matches.push({ offset, present });
        start = match.index + match[0].length;
      }
    }
    return matches;
  };

  const renderReview = () => {
    const { text, matches, missing, decisions } = review;
    const remaining = missing.length - decisions.length;
    const accepted = decisions.filter(Boolean).length;
    const current = missing[decisions.length];
    if (!matches.length) summary.textContent = 'No list candidates detected.';
    else if (!missing.length) summary.textContent = 'Every detected list already has an Oxford comma.';
    else if (current) summary.textContent = 'Review each suggestion. Only accepted commas are added to the copy.';
    else summary.textContent = `Review complete. ${formatNumber(accepted)} ${accepted === 1 ? 'comma' : 'commas'} added.`;
    counts.innerHTML = matches.length ? `
      <li><strong>${formatNumber(matches.length - missing.length)}</strong><span>Present</span></li>
      <li><strong>${formatNumber(remaining)}</strong><span>To review</span></li>
      <li><strong>${formatNumber(accepted)}</strong><span>Accepted</span></li>
    ` : '';
    copyBtn.disabled = false;
    copyStatus.textContent = '';
    reviewPanel.hidden = !missing.length;
    acceptBtn.hidden = dismissBtn.hidden = !current;
    undoBtn.disabled = !decisions.length;
    suggestion.hidden = !current;
    if (current) {
      const { offset } = current;
      // Look one character past each edge so only incomplete words are removed.
      const radius = 40;
      let before = text.slice(Math.max(0, offset - radius - 1), offset).split('\n').pop();
      let after = text.slice(offset, offset + radius + 1).split('\n')[0];
      if (before.length > radius) before = ('… ' + before.replace(/^\S*/, '').trimStart()).trimEnd();
      if (after.length > radius) after = after.replace(/\S*$/, '').trimEnd() + ' …';
      suggestion.innerHTML = `<strong>Suggestion ${decisions.length + 1} of ${missing.length}</strong>${escapeHtml(before)}<mark class="oxford-mark oxford-mark-missing" aria-label="Suggested comma">,</mark>${escapeHtml(after)}`;
    }

    // Keep the preview and copied text identical. Pending markers add no text.
    let cursor = 0;
    let html = '';
    let decisionIndex = 0;
    for (const match of matches) {
      const included = match.present || decisions[decisionIndex++];
      if (!included && match !== current) continue;
      html += escapeHtml(text.slice(cursor, match.offset));
      html += included ? '<mark class="oxford-mark oxford-mark-present">,</mark>'
        : '<mark class="oxford-mark oxford-mark-insertion" aria-label="Suggested comma"></mark>';
      cursor = match.offset + (match.present ? 1 : 0);
    }
    output.innerHTML = html + escapeHtml(text.slice(cursor));
    markSessionDirty();
  };

  const decide = (accept) => {
    if (!review || review.decisions.length >= review.missing.length) return;
    review.decisions.push(accept);
    renderReview();
    if (acceptBtn.hidden) undoBtn.focus({ preventScroll: true });
  };

  acceptBtn.addEventListener('click', () => decide(true));
  dismissBtn.addEventListener('click', () => decide(false));
  undoBtn.addEventListener('click', () => {
    if (!review?.decisions.length) return;
    review.decisions.pop();
    renderReview();
    if (undoBtn.disabled) acceptBtn.focus({ preventScroll: true });
  });
  copyBtn.addEventListener('click', async () => {
    if (!review) return;
    const active = review;
    try {
      await navigator.clipboard.writeText(output.textContent);
      if (review === active) copyStatus.textContent = 'Corrected text copied.';
    } catch {
      if (review === active) copyStatus.textContent = 'Copy failed. Select the corrected text and copy it manually.';
    }
  });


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
        if (text.trim()) chunks.push(text);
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
        if (normalized.trim()) pages.push(normalized);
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

  const runAnalysis = (savedDecisions) => {
    if (inputStatus?.dataset.tone === 'success') setInputStatus('');
    const text = normalizeInputText(input.value);
    input.value = text;
    if (!text.trim()) {
      invalidateResults();
      return null;
    }
    const conjunctions = getConjunctions();
    if (!conjunctions.length) {
      invalidateResults('Select at least one conjunction in Options.');
      return null;
    }
    const matches = findMatches(text, conjunctions);
    const missing = matches.filter((item) => !item.present);
    const decisions = Array.isArray(savedDecisions) && savedDecisions.every((value) => typeof value === 'boolean')
      ? savedDecisions.slice(0, missing.length) : [];
    review = { text, matches, missing, decisions };
    renderReview();
    return matches.length ? 'with_findings' : 'no_findings';
  };


  form.addEventListener('submit', (event) => {
    event.preventDefault();
    cancelImport();
    try {
      const resultBucket = runAnalysis();
      if (resultBucket) {
        reportRunComplete(resultBucket);
        window.ToolWorkspace?.revealResults?.($('.oxford-results-card'));
      } else reportRunError('validation');
    } catch (error) {
      reportRunError('processing');
      throw error;
    }
  });

  const maybeRerun = () => {
    if (!input.value.trim()) return;
    runAnalysis();
  };

  conjInputs.forEach((item) => {
    item.addEventListener('change', maybeRerun);
  });
  presentColorInput?.addEventListener('input', applyColorVars);
  absentColorInput?.addEventListener('input', applyColorVars);
  resetColorsBtn?.addEventListener('click', () => {
    if (presentColorInput && defaultColors.present) {
      presentColorInput.value = defaultColors.present;
    }
    if (absentColorInput && defaultColors.absent) {
      absentColorInput.value = defaultColors.absent;
    }
    applyColorVars();
    markSessionDirty();
  });
  input.addEventListener('input', () => {
    cancelImport();
    invalidateResults(input.value.trim() ? 'Text changed. Check text to update highlights.' : '');
  });

  clearBtn?.addEventListener('click', () => {
    cancelImport();
    input.value = '';
    invalidateResults();
    markSessionDirty();
    input.focus();
  });

  const handleImportInput = async () => {
    const file = fileInput?.files?.[0];
    if (!file) return;
    const generation = ++importGeneration;

    setInputBusy(true);
    setInputStatus(`Importing ${file.name}…`, 'info');

    try {
      if (file.size > MAX_IMPORT_BYTES) {
        const maxMb = Math.round(MAX_IMPORT_BYTES / (1024 * 1024));
        throw new Error(`File is too large. Max supported size is ${maxMb} MB.`);
      }

      const parsed = await parseImportedFile(file);
      if (generation !== importGeneration || !input.isConnected) return;
      const text = normalizeInputText(parsed.text);
      if (!text.trim()) {
        throw new Error('No readable text was found in this file.');
      }

      input.value = text;
      input.setSelectionRange(0, 0);
      input.scrollTop = 0;
      const status = parsed.warning
        ? `${file.name} imported. ${parsed.warning}`
        : `${file.name} imported (${text.length.toLocaleString('en-US')} characters).`;
      setInputStatus(status, parsed.warning ? 'info' : 'success');
      runAnalysis();
      input.focus({ preventScroll: true });
    } catch (error) {
      if (generation !== importGeneration || !input.isConnected) return;
      setInputStatus(error instanceof Error ? error.message : 'Unable to import this file.', 'error');
    } finally {
      if (generation === importGeneration) {
        if (fileInput) fileInput.value = '';
        setInputBusy(false);
      }
    }
  };

  exampleBtn?.addEventListener('click', () => {
    cancelImport();
    input.value = OXFORD_COMMA_EXAMPLE;
    input.setSelectionRange(0, 0);
    input.scrollTop = 0;
    runAnalysis();
  });

  importBtn?.addEventListener('click', () => {
    fileInput?.click();
  });

  fileInput?.addEventListener('change', () => {
    void handleImportInput();
  });

  const clampText = (value, maxChars) => {
    const text = String(value || '');
    if (text.length <= maxChars) return { text, truncated: false };
    return { text: text.slice(0, maxChars), truncated: true };
  };

  const captureSummary = () => String(summary?.textContent || '').replace(/\s+/g, ' ').trim();

  document.addEventListener('tools:session-capture', (event) => {
    const detail = event?.detail;
    if (detail?.toolId !== TOOL_ID) return;
    const payload = detail?.payload;
    if (!payload || typeof payload !== 'object') return;

    const outSummary = captureSummary();
    payload.outputSummary = outSummary;
    payload.inputs = { Text: input.value || '' };
    if (!review) {
      payload.outputSummary = 'Not checked';
      payload.output = null;
      return;
    }

    const oxfordDecisions = review.decisions.slice();
    const html = String(output?.innerHTML || '').trim();
    if (html && html.length <= MAX_SAVED_OUTPUT_HTML_CHARS) {
      payload.output = { kind: 'html', html, summary: outSummary, oxfordDecisions };
      return;
    }

    const rawText = String(output?.textContent || '').trim();
    const { text, truncated } = clampText(rawText, 120_000);
    if (text) payload.output = { kind: 'text', text, summary: outSummary, truncated, oxfordDecisions };
  });

  document.addEventListener('tools:session-applied', (event) => {
    const detail = event?.detail;
    if (detail?.toolId !== TOOL_ID) return;
    cancelImport();
    invalidateResults();
    const restoredText = input.value;
    requestAnimationFrame(() => {
      if (input.value !== restoredText) return;
      try {
        runAnalysis(detail.snapshot?.output?.oxfordDecisions);
      } catch {}
    });
  });
})();
