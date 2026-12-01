/* Prepare a new Word copy while preserving the uploaded document and other hyperlinks. */
(() => {
  'use strict';
  const MIME = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
  const tidy = value => String(value || '').replace(/[\\/:*?"<>|]/g, ' ').trim();
  const isSite = url => ['danielshort.me', 'www.danielshort.me'].includes(url.hostname);
  const editions = /^\/(?:tourism|analytics|data-science)(?=\/|$)/;
  function normalized(value) {
    try {
      const url = new URL(value);
      if (!['https:', 'http:'].includes(url.protocol)) return null;
      const path = url.pathname.replace(/\.html$|\/$/g, '') || '/';
      const address = (isSite(url) ? 'danielshort.me' : url.host) + path + url.search + url.hash;
      return { address, site: isSite(url), page: (path.replace(editions, '') || '/') + url.search + url.hash };
    } catch { return null; }
  }
  function candidates(target, pages) {
    const from = normalized(target);
    if (!from) return [];
    const matches = pages.map(page => ({ page, url: normalized(page.destination) })).filter(x => x.url);
    const exact = matches.filter(x => x.url.address === from.address);
    if (exact.length) return exact.map(x => ({ page: x.page, exact: true }));
    return from.site ? matches.filter(x => x.url.site && x.url.page === from.page).map(x => ({ page: x.page, exact: false })) : [];
  }
  function unpack(bytes, zip) {
    const files = zip.unzipSync(bytes);
    if (!files['word/document.xml'] || !files['[Content_Types].xml']) throw new Error('Choose a Word .docx document.');
    const docs = [];
    const targets = new Set();
    for (const name of Object.keys(files)) {
      if (!/^word\/(?:.*\/)?_rels\/[^/]+\.rels$/.test(name)) continue;
      const xml = new DOMParser().parseFromString(new TextDecoder().decode(files[name]), 'application/xml');
      if (xml.querySelector('parsererror')) throw new Error('Word hyperlink information could not be read.');
      const links = [...xml.getElementsByTagNameNS('*', 'Relationship')].filter(link =>
        link.getAttribute('Type')?.endsWith('/hyperlink') && link.getAttribute('TargetMode') === 'External');
      for (const link of links) targets.add(link.getAttribute('Target'));
      if (links.length) docs.push({ name, xml, links });
    }
    return { files, docs, targets: [...targets] };
  }
  function exportCopy(source, replacements, zip) {
    const files = { ...source.files };
    for (const { name, xml } of source.docs) {
      const copy = xml.cloneNode(true);
      let changed = false;
      for (const link of copy.getElementsByTagNameNS('*', 'Relationship')) {
        if (!link.getAttribute('Type')?.endsWith('/hyperlink') || link.getAttribute('TargetMode') !== 'External') continue;
        const next = replacements.get(link.getAttribute('Target'));
        if (!next) continue;
        link.setAttribute('Target', next);
        changed = true;
      }
      if (changed) files[name] = new TextEncoder().encode(new XMLSerializer().serializeToString(copy));
    }
    return zip.zipSync(files, { level: 6 });
  }
  function element(tag, text) {
    const e = document.createElement(tag);
    if (text) e.textContent = text;
    return e;
  }
  function mount(host, { entry, resume, loadZip, attachmentUrl, templateUrl, download }) {
    const panel = element('details');
    panel.className = 'suite-word';
    panel.append(element('summary', 'Download a linked Word copy'));
    const source = element('select');
    const attachments = (entry.attachments || []).filter(a => /\.docx$/i.test(a.filename || a.name || ''));
    attachments.forEach((a, i) => source.add(new Option(a.filename || a.name, String(i))));
    source.add(new Option('Website resume template', 'template'));
    source.add(new Option('Choose a Word file…', 'file'));
    const label = element('label', 'Source document');
    label.append(source);
    const file = element('input'); file.type = 'file'; file.accept = '.docx'; file.setAttribute('aria-label', 'Word document'); file.hidden = true;
    const prepare = element('button', 'Review hyperlinks'); prepare.type = 'button'; prepare.className = 'btn-ghost';
    const status = element('p'); status.className = 'suite-status'; status.setAttribute('role', 'status');
    const review = element('div'); review.className = 'suite-word-review';
    let revision = 0;
    function clear() {
      revision++; file.hidden = source.value !== 'file';
      review.replaceChildren(); status.textContent = ''; prepare.disabled = false;
    }
    source.addEventListener('change', clear); file.addEventListener('change', clear);
    prepare.addEventListener('click', async () => {
      const task = ++revision;
      prepare.disabled = true; review.replaceChildren(); status.textContent = 'Reading hyperlinks…';
      try {
        const zip = await loadZip();
        let bytes;
        if (source.value === 'file') {
          if (!file.files?.[0]) throw new Error('Choose a Word file first.');
          bytes = new Uint8Array(await file.files[0].arrayBuffer());
        } else {
          const url = source.value === 'template' ? templateUrl : await attachmentUrl(attachments[Number(source.value)]);
          if (!url) throw new Error('Could not get a download link for this attachment.');
          const response = await fetch(url, { credentials: 'omit', cache: 'no-store', referrerPolicy: 'no-referrer' });
          if (!response.ok) throw new Error('Could not read that document. Choose its local .docx file to continue.');
          bytes = new Uint8Array(await response.arrayBuffer());
        }
        const documentParts = unpack(bytes, zip);
        if (revision !== task || !host.isConnected) return;
        const pages = (resume.pages || []).filter(p => p.selected !== false && window.ShortLinksClient.usablePage(p));
        const choices = [];
        for (const target of documentParts.targets) {
          const options = candidates(target, pages);
          const field = element('label');
          field.append(element('span', target));
          if (!options.length) { field.append(element('small','Keep original link')); review.append(field); continue; }
          const pick = element('select');
          pick.add(new Option('Keep original link', ''));
          for (const { page } of options) pick.add(new Option([page.label, page.target?.edition, page.slug].filter(Boolean).join(' · '), page.slug));
          if (options.length === 1 && options[0].exact) pick.value = options[0].page.slug;
          choices.push({ target, pick }); field.append(pick); review.append(field);
        }
        const save = element('button', 'Download linked DOCX'); save.className = 'btn-primary'; save.type = 'button';
        function count() {
          const n = choices.filter(c => c.pick.value).length;
          save.disabled = !n;
          status.textContent = documentParts.targets.length ? n + ' of ' + documentParts.targets.length + ' hyperlink destinations selected.' : 'This document contains no external hyperlinks.';
        }
        choices.forEach(c => c.pick.addEventListener('change', count)); count();
        save.addEventListener('click', () => {
          const available = new Set(pages.filter(window.ShortLinksClient.usablePage).map(p => p.slug));
          const selected = choices.filter(c => c.pick.value);
          if (selected.some(c => !available.has(c.pick.value))) {
            review.replaceChildren();
            status.textContent = 'A selected link expired. Review the hyperlinks again.';
            return;
          }
          const mappings = new Map(selected.map(c => [c.target, window.ShortLinksClient.publicUrl(c.pick.value)]));
          if (!mappings.size) return;
          try {
            const out = exportCopy(documentParts, mappings, zip);
            download(out, [tidy(entry.company), tidy(entry.title), 'resume'].filter(Boolean).join(' - ') + '.docx', MIME);
            status.textContent = 'Linked Word copy downloaded.';
          } catch (error) { status.textContent = error.message || 'Could not create the Word copy.'; }
        });
        if (choices.length) review.append(save);
      } catch (error) {
        if (task === revision) status.textContent = error.message || 'Could not review the document.';
      } finally { if (task === revision) prepare.disabled = false; }
    });
    panel.append(label, file, prepare, status, review); host.append(panel);
  }
  window.JobResumeWord = Object.freeze({ mount });
})();
