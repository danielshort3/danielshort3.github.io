(() => {
  'use strict';

  const tabs = ['files', 'changes', 'activity'];
  const fileName = path => String(path || '').replace(/[/\\]+$/, '').split(/[/\\]/).pop();
  const fileTypes = { js: 'JS', ts: 'TS', md: 'M↓', json: '{ }', css: '#', html: '<>', py: 'Py' };

  function activityLabel(tool) {
    const name = String(tool?.name || tool?.tool || '');
    const input = tool?.state?.input || tool?.input || {};
    const file = fileName(input.filePath || input.file_path || input.path);
    switch (name.toLowerCase()) {
      case 'read': return file ? 'Reading ' + file : 'Reading a file';
      case 'edit':
      case 'multiedit': return file ? 'Editing ' + file : 'Editing files';
      case 'write': return file ? 'Writing ' + file : 'Writing a file';
      case 'apply_patch':
      case 'patch': return 'Applying changes';
      case 'list': return file ? 'Browsing ' + file : 'Browsing project files';
      case 'glob': return 'Finding files';
      case 'grep': return 'Searching the workspace';
      case 'shell':
      case 'bash':
        return /\b(test|pytest|jest|vitest|unittest)\b/i.test(input.command || '') ? 'Running tests' : 'Running a command';
      case 'task': return 'Running a task';
      case 'websearch': return 'Searching the web';
      case 'webfetch': return 'Reading a web page';
      case 'todowrite': return 'Updating the task list';
      default: return name ? 'Using ' + name.replaceAll('_', ' ') : 'Using a tool';
    }
  }

  function icon(id) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('class', 'icon');
    svg.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS(ns, 'use');
    use.setAttribute('href', '#icon-' + id);
    svg.append(use);
    return svg;
  }

  window.createWorkspace = ({ state, api, $, element, openDialog, notify, sessionPath, projectName }) => {
    const dialog = $('workspace-dialog');
    const desktop = window.matchMedia('(min-width: 900px)');
    const search = $('file-search');
    const files = $('files-list');
    const changes = $('changes-list');
    const activity = $('activity-list');
    let tab = 'files';
    let fileRequest = 0;
    let diffRequest = 0;
    let diffVersion;
    let activityVersion;
    let preview;

    function button(label, className, action) {
      const node = element('button', label, className);
      node.type = 'button';
      node.addEventListener('click', action);
      return node;
    }

    function message(container, text, retry) {
      const note = element('div', text, 'workspace-note');
      note.setAttribute('role', 'status');
      if (retry) note.append(button('Try again', 'text-button', retry));
      container.replaceChildren(note);
    }

    function locationQuery(path) {
      const query = new URLSearchParams({ 'location[directory]': state.directory });
      if (path) query.set('path', path);
      return query;
    }

    function breadcrumbs(path, reading = false) {
      $('folder-path').hidden = !path && !reading;
      $('file-back-button').setAttribute('aria-label', reading ? 'Back to files' : 'Go up one folder');
      const crumbs = $('folder-crumbs');
      crumbs.replaceChildren();
      const parts = path ? path.split('/') : [];
      [projectName(state.directory), ...parts].forEach((name, index) => {
        if (index) crumbs.append(element('span', '/', 'crumb-divider'));
        const current = index === parts.length && !reading;
        const crumb = current ? element('span', name) : button(name, '', () => browseFiles(parts.slice(0, index).join('/')));
        if (current) crumb.setAttribute('aria-current', 'location');
        crumb.title = name;
        crumbs.append(crumb);
      });
      crumbs.scrollLeft = crumbs.scrollWidth;
    }

    // Search only the visible folder and explicitly opened subtrees. Never
    // crawl the PC or request any directory outside the active workspace.
    function filterFiles() {
      const query = search.value.trim().toLowerCase();
      for (const entry of [...files.querySelectorAll('.file-entry')].reverse()) {
        entry.hidden = !!query && !entry.dataset.name.includes(query) &&
          !entry.querySelector(':scope > .file-children:not([hidden]) > .file-entry:not([hidden])');
      }
      $('file-no-results').hidden = !query || !!files.querySelector(':scope > :not([hidden])');
    }

    function fileEntry(item, folder, generation) {
      const directory = item.type === 'directory';
      const name = fileName(item.path);
      const path = folder ? folder + '/' + name : name;
      const entry = element('div', undefined, 'file-entry');
      entry.dataset.name = name.toLowerCase();
      const control = button(undefined, 'file-row', () => {
        if (!directory) return readFile(path);
        if (!desktop.matches) return browseFiles(path);
        const expanded = control.getAttribute('aria-expanded') === 'true';
        control.setAttribute('aria-expanded', String(!expanded));
        children.hidden = expanded;
        if (!expanded && !children.childElementCount) void loadFolder(path, children, generation);
        filterFiles();
      });
      control.setAttribute('aria-label', name + (directory ? ' Folder' : ' File'));
      control.title = name;
      const extension = name.split('.').pop().toLowerCase();
      const type = !directory && Object.hasOwn(fileTypes, extension) && fileTypes[extension];
      const glyph = type ? element('span', type, 'file-type') : icon(directory ? 'folder' : 'workspace-file');
      control.append(glyph, element('span', name, 'file-row__name'));
      entry.append(control);
      let children;
      if (directory) {
        control.classList.add('is-folder');
        control.append(icon('workspace-chevron'));
        if (desktop.matches) {
          control.setAttribute('aria-expanded', 'false');
          children = element('div', undefined, 'file-children');
          children.hidden = true;
          entry.append(children);
        }
      }
      return entry;
    }

    async function loadFolder(path, list, generation) {
      message(list, 'Loading files…');
      try {
        const result = await api('/api/fs/list?' + locationQuery(path));
        if (generation !== fileRequest) return;
        const entries = result.data.filter(item => {
          const name = fileName(item.path);
          return name && name !== '.' && name !== '..';
        }).sort((a, b) => Number(b.type === 'directory') - Number(a.type === 'directory') ||
          a.path.localeCompare(b.path, undefined, { numeric: true }));
        list.replaceChildren(...entries.map(item => fileEntry(item, path, generation)));
        if (!entries.length) message(list, 'This folder is empty.');
        filterFiles();
      } catch {
        if (generation === fileRequest) message(list, 'Could not load this folder.', () => loadFolder(path, list, generation));
      }
    }

    function showList() {
      $('file-view').hidden = true;
      $('file-content').hidden = true;
      $('file-content').replaceChildren();
      $('file-search-label').hidden = false;
      files.hidden = false;
      breadcrumbs(state.filePath);
      filterFiles();
    }

    function browseFiles(path = '') {
      preview?.abort();
      preview = null;
      state.filePath = path;
      search.value = '';
      showList();
      $('workspace-panel-files').scrollTop = 0;
      if (!state.directory) return message(files, 'Connecting to workspace…');
      return loadFolder(path, files, ++fileRequest);
    }

    async function readFile(path) {
      preview?.abort();
      const request = new AbortController();
      preview = request;
      const timer = setTimeout(() => request.abort(), 25000);
      const content = $('file-content');
      files.hidden = true;
      $('file-no-results').hidden = true;
      $('file-search-label').hidden = true;
      $('file-view').hidden = false;
      $('file-name').textContent = fileName(path);
      breadcrumbs(path.split('/').slice(0, -1).join('/'), true);
      content.hidden = false;
      message(content, 'Loading file…');
      $('workspace-panel-files').scrollTop = 0;
      try {
        const response = await fetch('/api/fs/read/' + path.split('/').map(encodeURIComponent).join('/') + '?' + locationQuery(),
          { cache: 'no-store', credentials: 'same-origin', redirect: 'error', signal: request.signal });
        if (response.status === 401) notify('opencode:error');
        if (!response.ok) throw new Error('File unavailable');
        const reader = response.body.getReader();
        const bytes = new Uint8Array(200001);
        let size = 0;
        while (size < bytes.length) {
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = value.subarray(0, bytes.length - size);
          bytes.set(chunk, size);
          size += chunk.length;
        }
        await reader.cancel();
        if (preview !== request) return;
        const text = new TextDecoder().decode(bytes.subarray(0, Math.min(size, 200000)));
        if (text.includes('\u0000')) message(content, 'Preview is available for text files.');
        else if (!text) message(content, 'This file is empty.');
        else {
          content.replaceChildren(MobileRender.codeBlock(text, fileName(path)));
          if (size > 200000) content.append(element('p', 'Preview limited to 200 KB.', 'workspace-note'));
        }
      } catch {
        if (preview === request) message(content, 'Could not open this file.', () => readFile(path));
      } finally { clearTimeout(timer); }
    }

    function back() {
      if ($('file-view').hidden) return browseFiles(state.filePath.split('/').slice(0, -1).join('/'));
      preview?.abort();
      preview = null;
      showList();
    }

    async function showChanges(force = false) {
      const id = state.session?.id;
      const version = [id, state.session?.time?.idle, state.busy].join('/');
      if (!force && diffVersion === version) return;
      diffVersion = version;
      const generation = ++diffRequest;
      const count = $('change-count');
      count.hidden = true;
      message(changes, id ? 'Loading changes…' : 'Changes appear after you start a chat.');
      if (!id) return;
      try {
        const result = await api(sessionPath(id, '/diff?context=3'));
        if (generation !== diffRequest || state.session?.id !== id) return;
        const diffs = result.data;
        if (!diffs.length) return message(changes, 'No file changes in the latest turn.');
        count.textContent = diffs.length > 99 ? '99+' : String(diffs.length);
        count.hidden = false;
        changes.replaceChildren(...diffs.map(diff => {
          const details = element('details', undefined, 'change-item');
          const summary = element('summary');
          summary.append(icon('workspace-chevron'), element('span', diff.file + '  ', 'change-name'),
            element('span', '+' + diff.additions, 'change-added'), ' ', element('span', '−' + diff.deletions, 'change-removed'));
          details.append(summary);
          details.addEventListener('toggle', () => {
            if (!details.open || details.childElementCount > 1) return;
            if (diff.patch) details.append(MobileRender.codeBlock(diff.patch, 'diff'));
            else details.append(element('p', 'No text preview available.'));
            if (diff.more) details.append(element('p', 'More changes are available in the full workspace.'));
          });
          return details;
        }));
      } catch {
        if (generation === diffRequest) message(changes, 'Could not load changes.', () => showChanges(true));
      }
    }

    function renderActivity() {
      const tools = state.messages.flatMap(message => message.type === 'assistant'
        ? (message.content || []).filter(part => part.type === 'tool') : []);
      const version = JSON.stringify([state.busy, tools.map(tool => [tool.id, tool.name, tool.state?.status])]);
      if (activityVersion === version) return;
      activityVersion = version;
      if (!tools.length) return message(activity, state.busy ? 'Strata is working.' : 'No tool activity in this conversation.');
      const expanded = new Set([...activity.querySelectorAll('details[open]')].map(item => item.dataset.key));
      activity.replaceChildren(...tools.map((tool, index) => {
        const details = element('details', undefined, 'activity-item');
        const status = tool.state?.status || '';
        const summary = element('summary');
        summary.append(icon('workspace-chevron'), element('span', activityLabel(tool)), element('span', status, 'activity-status'));
        details.dataset.key = String(tool.id || index);
        details.dataset.status = status;
        details.append(summary, element('pre', JSON.stringify(tool.state?.input || {}, null, 2)));
        if (tool.state?.error) details.append(element('p', tool.state.error.message || String(tool.state.error)));
        details.open = expanded.has(details.dataset.key);
        return details;
      }).reverse());
    }

    function update() {
      if (!dialog.open) return;
      $('workspace-path').textContent = projectName(state.directory);
      void showChanges();
      if (tab === 'activity') renderActivity();
    }

    function reset() {
      ++fileRequest;
      ++diffRequest;
      preview?.abort();
      preview = null;
      diffVersion = activityVersion = undefined;
      state.filePath = '';
      search.value = '';
      $('change-count').hidden = true;
      $('file-no-results').hidden = true;
      for (const id of ['files-list', 'file-name', 'file-content', 'changes-list', 'activity-list']) $(id).replaceChildren();
      if (dialog.open) open('files');
    }

    function open(next = 'files') {
      if (!dialog.open) {
        if (desktop.matches) {
          const focused = document.activeElement;
          dialog.show();
          if (focused === document.body) document.activeElement?.blur();
          else focused?.focus({ preventScroll: true });
        } else openDialog('workspace-dialog');
        document.body.classList.add('workspace-open');
        $('workspace-button').setAttribute('aria-expanded', 'true');
        diffVersion = undefined;
      }
      tab = next;
      for (const name of tabs) {
        $('workspace-tab-' + name).setAttribute('aria-selected', String(name === tab));
        $('workspace-tab-' + name).tabIndex = name === tab ? 0 : -1;
        $('workspace-panel-' + name).hidden = name !== tab;
      }
      if (tab === 'files' && !files.childElementCount) void browseFiles(state.filePath);
      update();
    }

    $('file-back-button').addEventListener('click', back);
    search.addEventListener('input', filterFiles);
    for (const name of tabs) {
      const control = $('workspace-tab-' + name);
      control.addEventListener('click', () => open(name));
      control.addEventListener('keydown', event => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
        event.preventDefault();
        const next = event.key === 'Home' ? 'files' : event.key === 'End' ? 'activity' :
          tabs[(tabs.indexOf(name) + (event.key === 'ArrowRight' ? 1 : 2)) % tabs.length];
        open(next);
        $('workspace-tab-' + next).focus();
      });
    }
    desktop.addEventListener('change', () => {
      if (dialog.open) dialog.close();
      reset();
    });
    dialog.addEventListener('close', () => {
      if (dialog.open) return;
      document.body.classList.remove('workspace-open');
      $('workspace-button').setAttribute('aria-expanded', 'false');
      reset();
    });
    dialog.addEventListener('keydown', event => {
      if (desktop.matches && event.key === 'Escape' && !event.defaultPrevented && !document.querySelector('dialog:modal') &&
        !(event.target === search && search.value)) dialog.close();
    });
    const toggle = () => dialog.open ? dialog.close() : open();
    return { open, toggle, update, reset, activityLabel };
  };
})();
