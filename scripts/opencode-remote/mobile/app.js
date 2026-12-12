(() => {
  'use strict';

  const site = 'https://www.danielshort.me';
  const $ = id => document.getElementById(id);
  const state = {
    session: null, models: [], model: null, defaultModel: null,
    directory: '', messages: [], cursor: null, attachments: [], pending: null,
    busy: false, sending: false, switching: false, connected: false, generation: 0, filePath: '',
    permissionSignature: '', refreshing: null, refreshAgain: false, launchID: ''
  };
  let stream;
  let refreshTimer;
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
    return directory.replace(/[/\\]+$/, '').split(/[/\\]/).pop() || 'Current workspace';
  }
  function renderModelStatus() {
    panel.update(modelStatus);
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
      const endpoint = $('hardware-dialog').open ? '/website-hardware' : '/website-model-status';
      const response = await fetch(endpoint, { credentials: 'same-origin', cache: 'no-store', signal: controller.signal });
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
    const locked = state.sending || state.switching;
    $('send-button').disabled = !state.connected || locked || state.busy ||
      !local || (!$('prompt-input').value.trim() && !state.attachments.length);
    $('send-button').hidden = state.busy;
    $('stop-button').hidden = !state.busy;
    $('new-chat-button').disabled = locked;
    $('chats-button').disabled = locked || !state.launchID || !local;
    $('native-workspace-button').disabled = locked || !state.connected || !local;
    $('full-workspace-button').disabled = $('native-workspace-button').disabled;
    $('cancel-edit').disabled = locked;
    $('prompt-input').disabled = locked;
    $('attach-button').disabled = locked;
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
  function row(title, subtitle, action) {
    const button = element('button', undefined, 'choice-row');
    button.type = 'button';
    button.append(element('span', title, 'choice-row__title'));
    if (subtitle) button.append(element('span', subtitle, 'choice-row__detail'));
    button.addEventListener('click', () => Promise.resolve(action()).catch(showError));
    return button;
  }
  const workspace = window.createWorkspace({ state, api, $, element, openDialog, notify, sessionPath, projectName });
  const panel = window.createChatPanel({ $, state, workspace, notify, openDialog, resizePrompt, renderAttachments, scheduleModelStatus });

  const chats = window.createSessionChats({ $, state, api, sessionPath, launchID, element, panel, openDialog, selectChat });

  function changeChat(info, draftID) {
    chats.leave();
    state.generation++;
    state.session = info;
    if (info) state.directory = info.location.directory;
    state.model = localModel(info?.model);
    state.messages = [];
    state.cursor = null;
    state.busy = false;
    state.permissionSignature = '';
    stored('session', info?.id || 'new');
    workspace.reset();
    $('messages').replaceChildren();
    $('permissions').replaceChildren();
    $('permissions').hidden = true;
    clearError();
    chats.enter(draftID);
  }
  function newChat() {
    if (state.sending || state.switching) return;
    changeChat(null);
  }
  async function openSession(id) {
    if (state.sending || state.switching) return;
    const generation = state.generation;
    state.switching = true;
    updateControls();
    try {
      const result = await api(sessionPath(id));
      if (generation !== state.generation) return;
      if (result.data?.id !== id || result.data.parentID || result.data.time?.archived) throw new Error('Chat unavailable.');
      changeChat(result.data);
      await refreshSession();
    } finally {
      state.switching = false;
      updateControls();
    }
  }
  async function selectChat(id) {
    if (state.sending || state.switching) return;
    if (!id || id.startsWith('draft-')) return changeChat(null, id);
    try { await openSession(id); }
    catch (error) { showError(error); }
  }
  function copyButton(text) {
    const button = $('copy-reply').content.firstElementChild.cloneNode(true);
    let reset;
    function feedback(copied) {
      button.classList.toggle('is-copied', copied);
      button.title = copied ? 'Copied' : 'Copy reply';
      button.setAttribute('aria-label', button.title);
      button.querySelector('use').setAttribute('href', copied ? '#icon-check' : '#icon-copy');
    }
    button.addEventListener('click', async () => {
      const copied = await MobileRender.copyText(text, button);
      if (!button.isConnected) return;
      clearTimeout(reset);
      feedback(copied);
      if (copied) reset = setTimeout(() => feedback(false), 1600);
      else showError(new Error('Select the reply text to copy it.'));
    });
    return button;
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
        const sender = message.model?.providerID === 'strata' ? 'Strata' : modelName(message.model);
        const meta = element('div', sender, 'message__meta');
        if (text) meta.append(copyButton(text));
        article.append(meta);
      }
      article.append(content);
      if (message.type === 'user' && text) {
        const edit = $('edit-message').content.firstElementChild.cloneNode(true);
        edit.addEventListener('click', () => panel.edit(text, attachments.length > 0));
        article.append(edit);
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
  // OpenCode returns a cursor even on the final non-empty page. A short
  // page is complete. Check a full page's boundary once before offering it.
  const messagePageSize = 50;
  let checkedBoundary;
  async function messagePage(id, cursor) {
    const query = cursor ? 'cursor=' + encodeURIComponent(cursor) : 'order=desc';
    const page = await api(sessionPath(id, '/message?limit=' + messagePageSize + '&' + query));
    const next = page.cursor.next;
    if (!next || page.data.length < messagePageSize) return { data: page.data, next: null };
    if (checkedBoundary?.id !== id || checkedBoundary.cursor !== next) {
      const earlier = await api(sessionPath(id, '/message?limit=1&cursor=' + encodeURIComponent(next)));
      checkedBoundary = { id, cursor: next, hasMore: earlier.data.length > 0 };
    }
    return { data: page.data, next: checkedBoundary.hasMore ? next : null };
  }
  async function loadOlder() {
    const id = state.session?.id;
    const generation = state.generation;
    const button = $('older-messages');
    button.disabled = true;
    try {
      const page = await messagePage(id, state.cursor);
      if (generation !== state.generation) return;
      const oldHeight = $('conversation').scrollHeight;
      const oldTop = $('conversation').scrollTop;
      state.messages = [...page.data.reverse(), ...state.messages];
      state.cursor = page.next;
      $('messages').replaceChildren();
      renderMessages();
      $('conversation').scrollTop = oldTop + $('conversation').scrollHeight - oldHeight;
    } catch (error) { if (generation === state.generation) showError(error); }
    finally { if (button.isConnected) button.disabled = false; }
  }
  async function refreshSession() {
    if (!state.session) return;
    const generation = state.generation;
    if (state.refreshing === generation) { state.refreshAgain = true; return; }
    state.refreshing = generation;
    state.refreshAgain = false;
    const id = state.session.id;
    try {
      const [info, page, permission, forms] = await Promise.all([
        api(sessionPath(id)), messagePage(id),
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
      chats.remember();
      if (!older.length) state.cursor = page.next;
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
      workspace.update();
    } catch (error) {
      if (generation === state.generation) { connected(false); showError(error); }
    } finally {
      if (state.refreshing === generation) {
        state.refreshing = null;
        if (state.refreshAgain) { state.refreshAgain = false; scheduleRefresh(); }
      }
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
    if (state.sending || state.switching || state.busy || !state.connected || state.model?.providerID !== 'strata' || (!text && !state.attachments.length)) return;
    state.sending = true;
    panel.bottom();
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
    const generation = state.generation;
    try {
      if (!state.session) {
        const result = await post('/api/session', {
          id: pending.sessionID, model: ref(state.model),
          location: { directory: state.directory }
        });
        if (generation !== state.generation) return;
        state.session = result.data;
        stored('session', result.data.id);
      }
      // Keep this website chat on Strata if its backing model changed elsewhere.
      await post(sessionPath(state.session.id, '/model'), { model: ref(state.model) });
      if (generation !== state.generation) return;
      state.session.model = ref(state.model);
      await post(sessionPath(state.session.id, '/prompt'), {
        id: pending.id, text: pending.text, files: pending.files
      });
      if (generation !== state.generation) return;
      state.pending = null;
      state.attachments = [];
      renderAttachments();
      $('prompt-input').value = '';
      panel.finishEdit(true);
      resizePrompt();
      state.busy = true;
      await refreshSession();
    } catch (error) { if (generation === state.generation) showError(error); }
    finally {
      if (generation === state.generation) { state.sending = false; updateControls(); }
    }
  }
  async function stop() {
    if (!state.session) return;
    $('stop-button').disabled = true;
    try { await post(sessionPath(state.session.id, '/interrupt')); await refreshSession(); }
    catch (error) { showError(error); }
    finally { $('stop-button').disabled = false; }
  }
  function resizePrompt() {
    const input = $('prompt-input');
    input.style.height = 'auto';
    input.style.height = input.scrollHeight + 'px';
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
    const generation = state.generation;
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
      if (generation !== state.generation) return;
      state.attachments.push(...added);
      state.pending = null;
      renderAttachments();
      updateControls();
    } catch (error) { showError(error); }
  }
  async function boot() {
    clearError();
    try {
      const [models, websiteSession] = await Promise.all([api('/api/model'), api('/website-session')]);
      state.launchID = launchID(websiteSession);
      const saved = stored('launch') === state.launchID ? stored('session') : null;
      const previous = saved === 'new' || websiteSession.chatIDs?.includes(saved) ? saved : null;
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
      if (matchMedia('(min-width: 900px) and (min-height: 460px)').matches) workspace.open();
    } catch (error) {
      modelStatus = { state: 'unavailable' };
      connected(false);
      showError(error);
    }
  }

  $('composer-form').addEventListener('submit', send);
  $('prompt-input').addEventListener('input', resizePrompt);
  window.addEventListener('resize', resizePrompt);
  $('prompt-input').addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.isComposing && !event.shiftKey &&
      (event.ctrlKey || event.metaKey || $('enter-sends').checked)) send(event);
  });
  $('stop-button').addEventListener('click', stop);
  $('new-chat-button').addEventListener('click', newChat);
  $('workspace-button').addEventListener('click', () => workspace.toggle());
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
  async function fullWorkspace() {
    if (state.sending || state.switching || !state.connected || state.model?.providerID !== 'strata') return;
    const generation = state.generation;
    $('native-workspace-button').disabled = true;
    $('full-workspace-button').disabled = true;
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
      if ($('workspace-dialog').matches(':modal')) $('workspace-dialog').close();
      // Leave chat and its unsent draft mounted while the full OpenCode UI is open.
      const native = document.createElement('iframe');
      native.title = 'OpenCode workspace';
      native.src = '/website-start?sessionID=' + encodeURIComponent(state.session.id);
      $('native-container').replaceChildren(native);
      $('full-dialog').showModal();
      panel.workspaceMode(true);
    } catch (error) { showError(error); }
    finally { updateControls(); }
  }
  $('native-workspace-button').addEventListener('click', fullWorkspace);
  $('full-workspace-button').addEventListener('click', fullWorkspace);
  $('return-chat').addEventListener('click', () => $('full-dialog').close());
  $('full-dialog').addEventListener('close', () => {
    panel.workspaceMode(false);
    $('native-container').replaceChildren();
    $('full-workspace-button').focus({ preventScroll: true });
    scheduleRefresh();
  });
  for (const button of document.querySelectorAll('[data-dialog-close]')) {
    button.addEventListener('click', () => closeDialog(button.dataset.dialogClose));
  }
  window.addEventListener('message', event => {
    if (event.origin !== site || event.source !== parent) return;
    if (event.data?.type === 'opencode:panel') panel.panelState(event.data);
    if (event.data?.type === 'opencode:viewport' && Number.isFinite(event.data.height)) {
      document.documentElement.style.setProperty('--app-height', Math.max(160, event.data.height) + 'px');
    }
  });
  window.addEventListener('offline', () => connected(false));
  window.addEventListener('online', () => { scheduleModelStatus(); scheduleRefresh(); });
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
        chats.reset();
        state.session = null;
        state.switching = false;
        state.sending = false;
        changeChat(null);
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
