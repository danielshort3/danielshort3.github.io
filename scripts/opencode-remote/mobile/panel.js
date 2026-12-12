(() => {
  'use strict';

  const stateLabels = {
    ready: 'Model ready',
    unloaded: 'Model sleeping',
    loading: 'Loading model',
    reconnecting: 'Reconnecting…',
    unavailable: 'Unavailable'
  };

  window.createChatPanel = function ({ $, state, workspace, notify, openDialog, resizePrompt, renderAttachments, scheduleModelStatus }) {
    const status = $('connection-status');
    const input = $('prompt-input');
    const more = $('more-button');
    const options = $('more-options');
    const scroll = $('conversation');
    const latest = $('jump-latest');
    const hardware = $('hardware-dialog');
    const editing = $('editing-prompt');
    let draft;
    let expanded = false;
    let restoreAfterWorkspace = false;

    function updateScroll() {
      latest.hidden = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100 || !state.messages.length;
    }
    function bottom() {
      scroll.scrollTop = scroll.scrollHeight;
      updateScroll();
    }
    latest.addEventListener('click', bottom);
    scroll.addEventListener('scroll', updateScroll, { passive: true });
    const observer = new ResizeObserver(updateScroll);
    observer.observe(scroll);
    observer.observe($('messages'));

    function closeOptions(focus = false) {
      options.hidden = true;
      more.setAttribute('aria-expanded', 'false');
      if (focus) more.focus({ preventScroll: true });
    }
    more.addEventListener('click', () => {
      if (!options.hidden) return closeOptions();
      options.hidden = false;
      more.setAttribute('aria-expanded', 'true');
      options.querySelector('button:not([hidden])').focus({ preventScroll: true });
    });
    function outside(event) {
      if (!options.hidden && !more.contains(event.target) && !options.contains(event.target)) closeOptions();
    }
    document.addEventListener('pointerdown', outside);
    document.addEventListener('focusin', outside);
    document.addEventListener('keydown', event => {
      if (event.key !== 'Escape' || event.defaultPrevented || document.querySelector('dialog:modal')) return;
      if (!options.hidden) closeOptions(true);
      else if (event.target.closest('#workspace-dialog')) return;
      else if (draft) finishEdit(true);
      else if (expanded) notify('opencode:expand');
    });
    $('panel-expand').addEventListener('click', () => {
      closeOptions(true);
      notify('opencode:expand');
    });
    function panelState(message) {
      expanded = message.expanded === true;
      $('panel-expand').hidden = message.mobile !== false;
      $('panel-expand').querySelector('span').textContent = expanded ? 'Restore chat' : 'Expand chat';
    }
    function workspaceMode(open) {
      if (open) {
        restoreAfterWorkspace = !expanded && !$('panel-expand').hidden;
        if (restoreAfterWorkspace) notify('opencode:expand');
      } else {
        if (restoreAfterWorkspace && expanded) notify('opencode:expand');
        restoreAfterWorkspace = false;
      }
    }
    $('header-end-session-button').addEventListener('click', () => {
      closeOptions();
      notify('opencode:end');
    });

    function showHardware() {
      if (!options.hidden) closeOptions(true);
      renderHardware();
      openDialog('hardware-dialog');
      scheduleModelStatus();
    }
    function renderHardware(metrics) {
      for (const kind of ['ram', 'vram']) {
        const used = metrics?.[kind + 'UsedMiB'];
        const total = metrics?.[kind + 'TotalMiB'];
        const valid = Number.isFinite(used) && Number.isFinite(total) && total > 0;
        const bar = $(kind + '-bar');
        bar.hidden = !valid;
        if (valid) bar.value = used / total;
        $(kind + '-value').textContent = valid
          ? (used / 1024).toFixed(1) + ' / ' + (total / 1024).toFixed(1) + ' GiB' : '—';
      }
      const speed = metrics?.tokensPerSecond;
      $('speed-value').textContent = Number.isFinite(speed) ? speed.toFixed(1) + ' tokens/s' : '—';
    }
    status.addEventListener('click', showHardware);
    $('hardware-button').addEventListener('click', showHardware);
    $('settings-button').addEventListener('click', () => {
      closeOptions(true);
      openDialog('settings-dialog');
    });
    // Only booleans are retained, never prompts, file contents or session data.
    for (const id of ['show-suggestions', 'enter-sends']) {
      const checkbox = $(id);
      const key = 'strata.chat.' + id;
      try {
        const saved = localStorage.getItem(key);
        if (saved !== null) checkbox.checked = saved === 'true';
      } catch { /* Preferences apply for the current page. */ }
      checkbox.addEventListener('change', () => {
        try { localStorage.setItem(key, String(checkbox.checked)); } catch { /* Storage disabled. */ }
        $('suggestions').hidden = !$('show-suggestions').checked;
      });
    }
    $('suggestions').hidden = !$('show-suggestions').checked;
    for (const suggestion of document.querySelectorAll('[data-prompt]')) {
      suggestion.addEventListener('click', () => {
        if (state.sending || state.switching) return;
        const text = suggestion.dataset.prompt;
        if (input.value && ![...$('suggestions').children].some(button => button.dataset.prompt === input.value)) {
          input.value = text.trimEnd() + '\n' + input.value;
        } else input.value = text;
        input.focus();
        input.setSelectionRange(input.value.length, input.value.length);
        resizePrompt();
      });
    }
    function edit(text, hasFiles) {
      if (state.sending || state.switching) return;
      if (!draft) draft = { text: input.value, files: state.attachments, pending: state.pending };
      input.value = text;
      state.pending = null;
      state.attachments = [];
      renderAttachments();
      editing.hidden = false;
      editing.querySelector('span').textContent = hasFiles ? 'Editing text only · Reattach files to include them' : 'Edit and send as a new message';
      input.focus();
      resizePrompt();
    }
    function finishEdit(restore) {
      if (!draft) return;
      if (restore) {
        input.value = draft.text;
        state.attachments = draft.files;
        state.pending = draft.pending;
        renderAttachments();
        resizePrompt();
      }
      draft = null;
      editing.hidden = true;
    }
    function captureDraft() {
      return { text: input.value, files: state.attachments, pending: state.pending, edit: draft,
        editingLabel: draft && editing.querySelector('span').textContent };
    }
    function restoreDraft(saved) {
      input.value = saved?.text || '';
      state.attachments = saved?.files || [];
      state.pending = saved?.pending || null;
      draft = saved?.edit;
      editing.hidden = !draft;
      if (draft) editing.querySelector('span').textContent = saved.editingLabel;
      renderAttachments();
      resizePrompt();
    }
    $('cancel-edit').addEventListener('click', () => {
      finishEdit(true);
      input.focus();
    });
    $('turn-activity').addEventListener('click', () => workspace.open('activity'));

    function activity() {
      if (!$('permissions').hidden && $('permissions').children.length) return 'Waiting for your input';
      if (state.sending && !state.busy) return 'Sending message…';
      for (let index = state.messages.length - 1; index >= 0; index--) {
        const message = state.messages[index];
        if (message.type === 'user') break;
        const tool = message.content?.findLast?.(part => part.type === 'tool' &&
          ['running', 'pending', 'in_progress'].includes(part.state?.status));
        if (tool) return workspace.activityLabel(tool);
      }
      return 'Generating response…';
    }
    function update(model) {
      const next = !navigator.onLine || model?.state === 'unavailable' ? 'unavailable'
        : !state.connected || !model ? 'reconnecting' : model.state;
      const label = stateLabels[next];
      status.classList.toggle('is-offline', !state.connected);
      status.dataset.state = next;
      status.title = 'Home PC · ' + label;
      status.firstElementChild.textContent = status.title;
      $('hardware-state').textContent = label;
      if (hardware.open) renderHardware(model?.hardware);
      const loading = next === 'loading';
      const active = state.busy || state.sending;
      $('turn-status').hidden = loading || !active;
      $('empty-state').hidden = Boolean(state.messages.length) || active || loading;
      const text = active && !loading ? activity() : '';
      if ($('chat-status').textContent !== text) $('chat-status').textContent = text;
      updateScroll();
    }
    return { update, panelState, workspaceMode, bottom, edit, finishEdit, captureDraft, restoreDraft };
  };
})();
