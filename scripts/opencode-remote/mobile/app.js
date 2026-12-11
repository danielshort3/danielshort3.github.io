(() => {
  'use strict';

  const site = 'https://www.danielshort.me';
  const $ = id => document.getElementById(id);
  const state = {
    session: null, models: [], projects: [], model: null, defaultModel: null,
    directory: '', messages: [], cursor: null, attachments: [], pending: null,
    busy: false, sending: false, connected: false, generation: 0, filePath: '',
    permissionSignature: '', refreshing: false, refreshAgain: false, launchID: ''
  };
  let stream;
  let refreshTimer;
  let drawerGeneration = 0;
  let lastFocused;
  let modelStatus;
  let modelStatusTimer;
  let modelStatusRequest;
  let modelStatusActive = false;
  let modelStatusExpired = false;

  function notify(type) { parent.postMessage({ type }, site); }
  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function stored(key, value) {
    try {
      if (arguments.length === 1) return sessionStorage.getItem('opencode-mobile-' + key);
      if (value) sessionStorage.setItem('opencode-mobile-' + key, value);
      else sessionStorage.removeItem('opencode-mobile-' + key);
    } catch { /* The current page also works without browser storage. */ }
    return null;
  }
  function showError(error) {
    $('error-message').textContent = error.message || 'Could not reach your PC. Try again.';
    $('error-banner').hidden = false;
  }
  function clearError() { $('error-banner').hidden = true; }
  function connected(value) {
    state.connected = value;
    $('connection-status').textContent = value ? 'Home PC · Connected' : 'Reconnecting to Home PC…';
    $('connection-status').classList.toggle('is-offline', !value);
    updateControls();
  }
  async function api(path, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 25000);
    try {
      const response = await fetch(path, {
        ...options, signal: controller.signal, cache: 'no-store', credentials: 'same-origin',
        headers: options.body ? { 'Content-Type': 'application/json', ...options.headers } : options.headers
      });
      if (response.status === 401) {
        notify('opencode:error');
        throw new Error('Your session has expired. Reopen chat on the website.');
      }
      if (!response.ok) {
        let message = 'The PC could not complete that request. Please try again.';
        try { message = (await response.json()).message || message; } catch { /* Keep the safe status message. */ }
        throw new Error(message);
      }
      if (response.status === 204) return null;
      return await response.json();
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('The PC is taking too long to respond. Try again.');
      throw error;
    } finally { clearTimeout(timeout); }
  }
  const post = (path, body) => api(path, { method: 'POST', body: JSON.stringify(body || {}) });
  const sessionPath = (id, tail = '') => '/api/session/' + encodeURIComponent(id) + tail;
  const ref = model => ({ id: model.id, providerID: model.providerID });
  const modelKey = model => model ? model.providerID + '/' + model.id : '';
  function localModel(model) {
    const selected = state.models.find(item => modelKey(item) === modelKey(model));
    return selected ? ref(selected) : state.defaultModel ? ref(state.defaultModel) : null;
  }
  function launchID(value) {
    if (typeof value?.launchID !== 'string' || !/^[A-Za-z0-9_-]{16,128}$/.test(value.launchID) ||
      typeof value.sessionID !== 'string' || !/^ses[A-Za-z0-9_-]{1,200}$/.test(value.sessionID)) {
      throw new Error('The website session could not be verified. Reopen chat on the website.');
    }
    return value.launchID;
  }
  function modelName(model) {
    if (!model) return 'Strata';
    return state.models.find(item => modelKey(item) === modelKey(model))?.name || model.id;
  }
  function projectName(directory) {
    return state.projects.find(project => project.canonical === directory)?.name ||
      directory.replace(/[/\\]+$/, '').split(/[/\\]/).pop() || 'Choose project';
  }
  function renderModelStatus() {
    const local = state.model?.providerID === 'strata';
    const loading = local && modelStatus?.state === 'loading';
    $('model-loading').hidden = !loading;
    if (loading) {
      const step = Math.max(1, Math.min(4, Math.floor(Number(modelStatus.step) || 1)));
      const labels = { starting: 'Starting Strata', weights: 'Reading model weights', experts: 'Loading model experts', cache: 'Preparing GPU cache' };
      const label = (labels[modelStatus.stage] || 'Loading Strata') + ' · Step ' + step + ' of 4';
      if ($('model-loading-label').textContent !== label) $('model-loading-label').textContent = label;
      $('model-loading-bar').setAttribute('aria-valuetext', label);
      for (const [index, segment] of [...$('model-loading-bar').children].entries()) {
        segment.classList.toggle('is-complete', index < step - 1);
        segment.classList.toggle('is-current', index === step - 1);
      }
      const seconds = modelStatus.elapsedSeconds;
      $('model-loading-time').textContent = Number.isFinite(seconds) && seconds >= 0
        ? Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0') : '';
    }
    if (local) {
      $('model-usage').textContent = modelStatus?.state === 'unloaded' ? 'Loads on your next message · Runs on your PC' :
        modelStatus?.state === 'ready' ? 'Strata ready · Runs on your PC' :
          modelStatus?.state === 'unavailable' ? 'Loading status unavailable · Runs on your PC' : 'Runs on your PC';
    }
  }
  function pauseModelStatus() {
    clearTimeout(modelStatusTimer);
    modelStatusTimer = null;
    modelStatusRequest?.abort();
  }
  function scheduleModelStatus(delay = 0) {
    if (!modelStatusActive || modelStatusExpired || document.hidden || state.model?.providerID !== 'strata' || modelStatusRequest) return;
    clearTimeout(modelStatusTimer);
    modelStatusTimer = setTimeout(pollModelStatus, delay);
  }
  async function pollModelStatus() {
    modelStatusTimer = null;
    if (!modelStatusActive || modelStatusExpired || document.hidden || state.model?.providerID !== 'strata') return;
    const controller = new AbortController();
    modelStatusRequest = controller;
    const timeout = setTimeout(() => controller.abort(), 4000);
    try {
      const response = await fetch('/website-model-status', { credentials: 'same-origin', cache: 'no-store', signal: controller.signal });
      if (response.status === 401) {
        modelStatusExpired = true;
        notify('opencode:error');
        return;
      }
      if (!response.ok) throw new Error('Loading status unavailable.');
      const value = await response.json();
      if (!['unloaded', 'loading', 'ready', 'unavailable'].includes(value?.state)) throw new Error('Invalid loading status.');
      modelStatus = value;
    } catch {
      if (modelStatusActive && !document.hidden) modelStatus = { state: 'unavailable' };
    } finally {
      clearTimeout(timeout);
      if (modelStatusRequest === controller) modelStatusRequest = null;
      renderModelStatus();
      scheduleModelStatus(modelStatus?.state === 'loading' || state.busy || state.sending ? 1000 : 3000);
    }
  }
  function updateControls() {
    const local = state.model?.providerID === 'strata';
    $('chat-title').textContent = local ? 'Strata' : 'OpenCode';
    $('model-name').textContent = local ? 'Strata' : modelName(state.model);
    $('prompt-input').placeholder = 'Message ' + (local ? 'Strata' : modelName(state.model)) + '…';
    $('model-usage').textContent = local ? 'Runs on your PC' : 'Strata is unavailable on your PC';
    $('project-name').textContent = projectName(state.directory);
    $('send-button').disabled = !state.connected || state.sending || state.busy ||
      !local || (!$('prompt-input').value.trim() && !state.attachments.length);
    $('send-button').hidden = state.busy;
    $('stop-button').hidden = !state.busy;
    $('model-button').disabled = state.sending || state.busy || !state.models.length;
    $('new-chat-button').disabled = state.sending;
    $('native-workspace-button').disabled = state.sending || !state.connected || !local;
    $('project-button').disabled = state.sending;
    $('workspace-change-project').disabled = state.sending;
    $('prompt-input').disabled = state.sending;
    $('attach-button').disabled = state.sending;
    $('chat-status').textContent = state.busy ? 'Working…' : '';
    $('empty-state').hidden = state.messages.length > 0 || state.busy || state.sending;
    renderModelStatus();
    if (!local) pauseModelStatus();
    else if (!modelStatusRequest && !modelStatusTimer) scheduleModelStatus();
  }
  function openDialog(id) {
    lastFocused = document.activeElement;
    $(id).showModal();
  }
  function closeDialog(id) {
    $(id).close();
    lastFocused?.focus();
  }
  function row(title, subtitle, action, selected = false) {
    const button = element('button', undefined, 'choice-row');
    button.type = 'button';
    button.append(element('span', title, 'choice-row__title'));
    if (subtitle) button.append(element('span', subtitle, 'choice-row__detail'));
    if (selected) button.setAttribute('aria-current', 'true');
    button.addEventListener('click', () => Promise.resolve(action()).catch(showError));
    return button;
  }
  function newChat(directory = state.directory) {
    if (state.sending) return;
    state.generation++;
    state.session = null;
    state.messages = [];
    state.cursor = null;
    state.pending = null;
    state.busy = false;
    state.directory = directory;
    state.model = localModel();
    state.filePath = '';
    state.permissionSignature = '';
    state.attachments = [];
    stored('session', 'new');
    $('messages').replaceChildren();
    $('permissions').replaceChildren();
    $('permissions').hidden = true;
    $('prompt-input').value = '';
    renderAttachments();
    clearError();
    updateControls();
    resizePrompt();
  }
  async function openSession(id) {
    if (state.sending) return;
    const generation = ++state.generation;
    const result = await api(sessionPath(id));
    if (generation !== state.generation) return;
    state.session = result.data;
    state.directory = result.data.location.directory;
    state.model = localModel(result.data.model);
    state.messages = [];
    state.pending = null;
    state.cursor = null;
    state.permissionSignature = '';
    state.attachments = [];
    $('prompt-input').value = '';
    $('messages').replaceChildren();
    $('permissions').replaceChildren();
    $('permissions').hidden = true;
    renderAttachments();
    stored('session', id);
    clearError();
    await refreshSession();
  }
  function selectModel() {
    $('model-list').replaceChildren(...state.models.map(model => row(
      model.name, 'Home PC · Local',
      async () => {
        if (state.busy || state.sending) return;
        const generation = state.generation;
        if (state.session) await post(sessionPath(state.session.id, '/model'), { model: ref(model) });
        if (generation !== state.generation) return;
        state.model = ref(model);
        closeDialog('model-dialog');
        updateControls();
      }, modelKey(model) === modelKey(state.model)
    )));
    $('model-empty').hidden = state.models.length > 0;
    openDialog('model-dialog');
  }
  function selectProject() {
    $('project-list').replaceChildren(...state.projects.map(project => row(
      projectName(project.canonical), project.canonical,
      () => { closeDialog('project-dialog'); newChat(project.canonical); },
      project.canonical === state.directory
    )));
    $('project-empty').hidden = state.projects.length > 0;
    openDialog('project-dialog');
  }
  function renderMessages() {
    const container = $('messages');
    const scroll = $('conversation');
    const atBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100;
    const existing = new Map([...container.querySelectorAll('[data-message-id]')].map(node => [node.dataset.messageId, node]));
    for (const message of state.messages) {
      if (!['user', 'assistant'].includes(message.type)) continue;
      const text = message.type === 'user' ? message.text :
        (message.content || []).filter(part => part.type === 'text').map(part => part.text).join('\n\n');
      const attachments = message.type === 'user' ? (message.files || []).map(file => file.name || 'Attachment') : [];
      if (!text && !attachments.length) continue;
      const value = JSON.stringify([text, attachments]);
      let article = existing.get(message.id);
      if (!article) {
        article = element('article', undefined, 'message is-' + message.type);
        article.dataset.messageId = message.id;
        container.append(article);
      }
      if (article.dataset.value === value) continue;
      article.dataset.value = value;
      const content = element('div', undefined, 'message__content');
      if (message.type === 'assistant') MobileRender.markdown(content, text);
      else content.append(element('p', text));
      for (const name of attachments) content.append(element('small', name, 'attachment-label'));
      article.replaceChildren();
      if (message.type === 'assistant') {
        article.append(element('div', message.model?.providerID === 'strata' ? 'Strata' : modelName(message.model), 'message__meta'));
      }
      article.append(content);
      if (message.type === 'assistant' && text) {
        const copy = element('button', 'Copy', 'text-button');
        copy.type = 'button';
        copy.addEventListener('click', async () => {
          try { await navigator.clipboard.writeText(text); copy.textContent = 'Copied'; }
          catch {
            const selection = document.createElement('textarea');
            selection.value = text;
            selection.style.position = 'fixed';
            selection.style.opacity = '0';
            document.body.append(selection);
            selection.select();
            const copied = document.execCommand('copy');
            selection.remove();
            copy.focus();
            if (copied) copy.textContent = 'Copied';
            else showError(new Error('Select the reply text to copy it.'));
          }
        });
        article.append(copy);
      }
    }
    let previous = $('older-messages');
    if (state.cursor && !previous) {
      previous = element('button', 'Earlier messages', 'text-button');
      previous.id = 'older-messages';
      previous.addEventListener('click', loadOlder);
      container.prepend(previous);
    }
    if (!state.cursor) previous?.remove();
    if (atBottom) scroll.scrollTop = scroll.scrollHeight;
  }
  async function loadOlder() {
    const id = state.session?.id;
    const generation = state.generation;
    const button = $('older-messages');
    button.disabled = true;
    try {
      const page = await api(sessionPath(id, '/message?limit=50&cursor=' + encodeURIComponent(state.cursor)));
      if (generation !== state.generation) return;
      const oldHeight = $('conversation').scrollHeight;
      const oldTop = $('conversation').scrollTop;
      state.messages = [...page.data.reverse(), ...state.messages];
      state.cursor = page.cursor.next;
      $('messages').replaceChildren();
      renderMessages();
      $('conversation').scrollTop = oldTop + $('conversation').scrollHeight - oldHeight;
    } catch (error) { showError(error); }
    finally { if (button.isConnected) button.disabled = false; }
  }
  async function refreshSession() {
    if (!state.session) return;
    if (state.refreshing) { state.refreshAgain = true; return; }
    state.refreshing = true;
    const generation = state.generation;
    const id = state.session.id;
    try {
      const [info, page, permission, forms] = await Promise.all([
        api(sessionPath(id)), api(sessionPath(id, '/message?limit=50&order=desc')),
        api(sessionPath(id, '/permission')), api(sessionPath(id, '/form'))
      ]);
      if (generation !== state.generation) return;
      state.session = info.data;
      state.model = localModel(info.data.model);
      state.busy = Boolean(info.data.time.busy && (!info.data.time.idle || info.data.time.busy > info.data.time.idle));
      const latest = page.data.reverse();
      const latestIDs = new Set(latest.map(message => message.id));
      const older = state.messages.filter(message => !latestIDs.has(message.id) && message.time.created < (latest[0]?.time.created || Infinity));
      state.messages = [...older, ...latest];
      if (!older.length) state.cursor = page.cursor.next;
      renderMessages();
      const signature = JSON.stringify([permission.data, forms.data]);
      $('permissions').hidden = !permission.data.length && !forms.data.length;
      if (signature !== state.permissionSignature) {
        state.permissionSignature = signature;
        MobileRender.approvals($('permissions'), { permissions: permission.data, forms: forms.data }, {
          permission: async (item, decision) => {
            await post(sessionPath(id, '/permission/' + encodeURIComponent(item.id) + '/reply'), { decision });
            scheduleRefresh();
          },
          form: async (item, answer) => {
            await post(sessionPath(id, '/form/' + encodeURIComponent(item.id) + '/reply'), { answer });
            scheduleRefresh();
          },
          cancelForm: async item => {
            await api(sessionPath(id, '/form/' + encodeURIComponent(item.id)), { method: 'DELETE' });
            scheduleRefresh();
          }
        });
      }
      const lastError = [...latest].reverse().find(message => message.type === 'idle' && message.outcome === 'failed');
      if (!state.busy && state.session.outcome === 'failed' && lastError) {
        showError(new Error(lastError.error?.message || 'The model could not finish this response.'));
      }
      connected(true);
      renderActivity();
    } catch (error) {
      if (generation === state.generation) { connected(false); showError(error); }
    } finally {
      state.refreshing = false;
      if (state.refreshAgain) { state.refreshAgain = false; scheduleRefresh(); }
    }
  }
  function scheduleRefresh() {
    if (refreshTimer) return;
    refreshTimer = setTimeout(() => { refreshTimer = null; refreshSession(); }, 300);
  }
  function connectEvents() {
    stream?.close();
    stream = new EventSource('/api/event');
    stream.onopen = () => { connected(true); scheduleRefresh(); };
    stream.onmessage = event => {
      let data;
      try { data = JSON.parse(event.data); } catch { return; }
      if (data.data?.sessionID === state.session?.id) scheduleRefresh();
    };
    stream.onerror = () => { connected(false); };
  }
  async function send(event) {
    event?.preventDefault();
    const text = $('prompt-input').value.trim();
    if (state.sending || state.busy || !state.connected || state.model?.providerID !== 'strata' || (!text && !state.attachments.length)) return;
    state.sending = true;
    clearError();
    updateControls();
    scheduleModelStatus();
    if (!state.pending || state.pending.text !== text) {
      state.pending = {
        id: 'msg_' + crypto.randomUUID().replaceAll('-', ''),
        sessionID: state.session?.id || 'ses_' + crypto.randomUUID().replaceAll('-', ''),
        text, files: state.attachments.map(file => ({ uri: file.uri, name: file.name }))
      };
    }
    const pending = state.pending;
    try {
      if (!state.session) {
        const result = await post('/api/session', {
          id: pending.sessionID, model: ref(state.model),
          location: { directory: state.directory }
        });
        state.session = result.data;
        stored('session', result.data.id);
      }
      // Keep this website chat on Strata if its backing model changed elsewhere.
      await post(sessionPath(state.session.id, '/model'), { model: ref(state.model) });
      state.session.model = ref(state.model);
      await post(sessionPath(state.session.id, '/prompt'), {
        id: pending.id, text: pending.text, files: pending.files
      });
      state.pending = null;
      state.attachments = [];
      renderAttachments();
      $('prompt-input').value = '';
      resizePrompt();
      state.busy = true;
      await refreshSession();
    } catch (error) { showError(error); }
    finally { state.sending = false; updateControls(); }
  }
  async function stop() {
    if (!state.session) return;
    $('stop-button').disabled = true;
    try { await post(sessionPath(state.session.id, '/interrupt')); await refreshSession(); }
    catch (error) { showError(error); }
    finally { $('stop-button').disabled = false; }
  }
  function resizePrompt() {
    $('prompt-input').style.height = 'auto';
    $('prompt-input').style.height = Math.min($('prompt-input').scrollHeight, 120) + 'px';
    updateControls();
  }
  function renderAttachments() {
    $('attachments').replaceChildren(...state.attachments.map(file => row(file.name, 'Remove attachment', () => {
      state.attachments = state.attachments.filter(item => item !== file);
      state.pending = null;
      renderAttachments();
      updateControls();
    })));
    $('attachments').hidden = !state.attachments.length;
  }
  async function attachFiles() {
    const files = [...$('attachment-input').files];
    $('attachment-input').value = '';
    try {
      const totalSize = state.attachments.reduce((total, file) => total + file.size, 0) + files.reduce((total, file) => total + file.size, 0);
      if (state.attachments.length + files.length > 5 || totalSize > 10 * 1024 * 1024) {
        throw new Error('Choose up to five files, totaling under 10 MB.');
      }
      const added = await Promise.all(files.map(file => new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve({ name: file.name, size: file.size, uri: reader.result });
        reader.onerror = () => reject(new Error('Could not read ' + file.name));
        reader.readAsDataURL(file);
      })));
      state.attachments.push(...added);
      state.pending = null;
      renderAttachments();
      updateControls();
    } catch (error) { showError(error); }
  }
  function locationQuery(path = '') {
    const query = new URLSearchParams({ 'location[directory]': state.directory });
    if (path) query.set('path', path);
    return query;
  }
  async function browseFiles(path = '') {
    path = path.replace(/[/\\]+$/, '');
    const generation = ++drawerGeneration;
    state.filePath = path;
    $('file-name').textContent = '';
    $('file-content').hidden = true;
    $('files-list').hidden = false;
    $('file-back-button').hidden = !path;
    $('workspace-path').textContent = path || projectName(state.directory);
    $('files-list').textContent = 'Loading files…';
    const result = await api('/api/fs/list?' + locationQuery(path));
    if (generation !== drawerGeneration) return;
    const entries = result.data.sort((a, b) => (a.type === 'directory' ? 0 : 1) - (b.type === 'directory' ? 0 : 1) || a.path.localeCompare(b.path));
    $('files-list').replaceChildren(...entries.map(item => row(
      item.path.replace(/[/\\]+$/, '').split(/[/\\]/).pop(), item.type === 'directory' ? 'Folder' : 'File',
      () => item.type === 'directory' ? browseFiles(item.path) : readFile(item.path)
    )));
    if (!entries.length) $('files-list').textContent = 'This folder is empty.';
  }
  async function readFile(path) {
    const generation = ++drawerGeneration;
    $('workspace-path').textContent = path;
    $('file-name').textContent = path.split(/[/\\]/).pop();
    $('file-back-button').hidden = false;
    $('files-list').hidden = true;
    $('file-content').hidden = false;
    $('file-content').textContent = 'Loading file…';
    const response = await fetch('/api/fs/read/' + path.split(/[/\\]/).map(encodeURIComponent).join('/') + '?' + locationQuery(), { cache: 'no-store' });
    if (response.status === 401) notify('opencode:error');
    if (!response.ok) throw new Error('Could not open this file.');
    const reader = response.body.getReader();
    const chunks = [];
    let size = 0;
    while (size <= 200000) {
      const part = await reader.read();
      if (part.done) break;
      chunks.push(part.value);
      size += part.value.length;
    }
    await reader.cancel();
    if (generation !== drawerGeneration) return;
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
    const text = new TextDecoder().decode(bytes.slice(0, 200000));
    $('file-content').textContent = text.includes('\u0000') ? 'Preview is available for text files.' :
      text + (size > 200000 ? '\n\nPreview limited to 200 KB.' : '');
  }
  async function showChanges() {
    const generation = ++drawerGeneration;
    $('changes-list').textContent = state.session ? 'Loading changes…' : 'Changes appear after you start a chat.';
    if (!state.session) return;
    const result = await api(sessionPath(state.session.id, '/diff?context=3'));
    if (generation !== drawerGeneration) return;
    $('changes-list').replaceChildren(...result.data.map(diff => {
      const details = element('details', undefined, 'change-item');
      details.append(element('summary', diff.file + '  +' + diff.additions + ' −' + diff.deletions));
      details.append(element('pre', diff.patch));
      if (diff.more) details.append(element('p', 'More changes are available in the full workspace.'));
      return details;
    }));
    if (!result.data.length) $('changes-list').textContent = 'No file changes in the latest turn.';
  }
  function renderActivity() {
    const tools = state.messages.flatMap(message => message.type === 'assistant' ?
      message.content.filter(part => part.type === 'tool') : []);
    $('activity-list').replaceChildren(...tools.map(tool => {
      const details = element('details', undefined, 'activity-item');
      details.append(element('summary', tool.name + ' · ' + tool.state.status));
      details.append(element('pre', JSON.stringify(tool.state.input || {}, null, 2)));
      if (tool.state.error) details.append(element('p', tool.state.error.message));
      return details;
    }));
    if (!tools.length) $('activity-list').textContent = state.busy ? 'The model is working.' : 'No tool activity in this conversation.';
  }
  async function workspace(tab = 'files') {
    $('workspace-title').textContent = 'Project tools';
    if (!$('workspace-dialog').open) openDialog('workspace-dialog');
    for (const name of ['files', 'changes', 'activity']) {
      $('workspace-tab-' + name).setAttribute('aria-selected', String(name === tab));
      $('workspace-tab-' + name).tabIndex = name === tab ? 0 : -1;
      $('workspace-panel-' + name).hidden = name !== tab;
    }
    if (tab === 'files') await browseFiles(state.filePath);
    if (tab === 'changes') await showChanges();
    if (tab === 'activity') renderActivity();
  }
  async function boot() {
    clearError();
    try {
      const [models, projects, websiteSession] = await Promise.all([api('/api/model'), api('/api/project'), api('/website-session')]);
      state.launchID = launchID(websiteSession);
      const previous = stored('launch') === state.launchID ? stored('session') : null;
      stored('launch', state.launchID);
      if (!previous) stored('session', '');
      state.models = models.data.filter(model => model.providerID === 'strata' && model.enabled && model.status !== 'deprecated');
      state.models.sort((a, b) => a.name.localeCompare(b.name));
      state.defaultModel = state.models[0];
      if (!state.defaultModel) {
        state.model = null;
        throw new Error('Strata is unavailable. Check the local model on your PC.');
      }
      state.model = ref(state.defaultModel);
      state.directory = models.location.directory;
      state.projects = projects;
      if (!projects.some(project => project.canonical === state.directory)) {
        state.projects.unshift({ canonical: state.directory, name: projectName(state.directory) });
      }
      connected(true);
      notify('opencode:ready');
      modelStatusActive = true;
      scheduleModelStatus();
      connectEvents();
      if (previous === 'new') newChat();
      else {
        try { await openSession(previous || websiteSession.sessionID); }
        catch { stored('session', ''); newChat(); }
      }
      updateControls();
    } catch (error) { connected(false); showError(error); }
  }

  $('composer-form').addEventListener('submit', send);
  $('prompt-input').addEventListener('input', resizePrompt);
  $('prompt-input').addEventListener('keydown', event => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) send(event);
  });
  $('stop-button').addEventListener('click', stop);
  $('new-chat-button').addEventListener('click', () => newChat());
  $('model-button').addEventListener('click', selectModel);
  $('project-button').addEventListener('click', selectProject);
  $('workspace-button').addEventListener('click', () => workspace().catch(showError));
  $('workspace-change-project').addEventListener('click', () => { closeDialog('workspace-dialog'); selectProject(); });
  $('attach-button').addEventListener('click', () => $('attachment-input').click());
  $('attachment-input').addEventListener('change', attachFiles);
  $('retry-button').addEventListener('click', async () => {
    clearError();
    if (!state.models.length) { boot(); return; }
    try {
      if (!state.connected) { await api('/api/model'); connected(true); connectEvents(); }
      if (state.pending) await send();
      else await refreshSession();
    } catch (error) { showError(error); }
  });
  $('header-end-session-button').addEventListener('click', () => notify('opencode:end'));
  $('native-workspace-button').addEventListener('click', async () => {
    if (state.sending || !state.connected || state.model?.providerID !== 'strata') return;
    const generation = state.generation;
    $('native-workspace-button').disabled = true;
    try {
      if (!state.session) {
        const result = await post('/api/session', {
          id: 'ses_' + crypto.randomUUID().replaceAll('-', ''), model: ref(state.model),
          location: { directory: state.directory }
        });
        if (generation !== state.generation) return;
        state.session = result.data;
        stored('session', result.data.id);
      }
      location.assign('/website-start?sessionID=' + encodeURIComponent(state.session.id));
    } catch (error) { showError(error); }
    finally { updateControls(); }
  });
  $('file-back-button').addEventListener('click', () => {
    const parentPath = $('file-content').hidden ? state.filePath.split(/[/\\]/).slice(0, -1).join('/') : state.filePath;
    browseFiles(parentPath).catch(showError);
  });
  for (const tab of ['files', 'changes', 'activity']) {
    $('workspace-tab-' + tab).addEventListener('click', () => workspace(tab).catch(showError));
    $('workspace-tab-' + tab).addEventListener('keydown', event => {
      const tabs = ['files', 'changes', 'activity'];
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === 'Home' ? 'files' : event.key === 'End' ? 'activity' :
        tabs[(tabs.indexOf(tab) + (event.key === 'ArrowRight' ? 1 : 2)) % 3];
      workspace(next).catch(showError);
      $('workspace-tab-' + next).focus();
    });
  }
  for (const button of document.querySelectorAll('[data-dialog-close]')) {
    button.addEventListener('click', () => closeDialog(button.dataset.dialogClose));
  }
  window.addEventListener('message', event => {
    if (event.origin !== site || event.source !== parent) return;
    if (event.data?.type === 'opencode:viewport' && Number.isFinite(event.data.height)) {
      document.documentElement.style.setProperty('--app-height', Math.max(160, event.data.height) + 'px');
    }
  });
  window.addEventListener('pagehide', () => { modelStatusActive = false; pauseModelStatus(); stream?.close(); clearTimeout(refreshTimer); });
  window.addEventListener('pageshow', async event => {
    if (!event.persisted) return;
    connected(false);
    try {
      const websiteSession = await api('/website-session');
      const current = launchID(websiteSession);
      if (current !== state.launchID) {
        state.launchID = current;
        stored('launch', current);
        newChat();
        await openSession(websiteSession.sessionID);
      }
      refreshTimer = null;
      modelStatusExpired = false;
      modelStatusActive = true;
      connected(true);
      scheduleModelStatus();
      connectEvents();
    } catch (error) { showError(error); }
  });
  const composer = document.querySelector('.composer-dock');
  new ResizeObserver(() => {
    document.documentElement.style.setProperty('--composer-height', composer.getBoundingClientRect().height + 'px');
  }).observe(composer);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pauseModelStatus();
    else { refreshSession(); scheduleModelStatus(); }
  });
  setInterval(() => { if (!document.hidden && state.session) scheduleRefresh(); }, 5000);
  boot();
})();
