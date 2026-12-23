(() => {
  'use strict';

  const stateLabels = {
    ready: 'Model ready',
    unloaded: 'Model sleeping',
    loading: 'Loading model',
    reconnecting: 'Reconnecting…',
    unavailable: 'Unavailable'
  };

  window.createChatPanel = function ({ $, state, workspace, notify, openDialog, resizePrompt, renderAttachments, scheduleModelStatus, clearError, post, sessionPath }) {
    const status = $('connection-status');
    const input = $('prompt-input');
    const more = $('more-button');
    const options = $('more-options');
    const scroll = $('conversation');
    const latest = $('jump-latest');
    const hardware = $('hardware-dialog');
    const editing = $('editing-prompt');
    const starters = $('suggestions').querySelectorAll('[data-prompt]');
    const dismissFollowUp = $('dismiss-follow-up');
    const defaultPlaceholder = input.placeholder;
    const dismissed = new Map();
    const suggestions = $('show-suggestions');
    const suggestionsByChat = new Map();
    let replyID;
    let expanded = false;

    function updateScroll() {
      latest.hidden = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100 || !state.messages.length;
    }
    function bottom() {
      scroll.scrollTop = scroll.scrollHeight;
      updateScroll();
    }
    latest.addEventListener('click', () => {
      if (matchMedia('(prefers-reduced-motion: reduce)').matches) return bottom();
      scroll.scrollTo({ top: scroll.scrollHeight, behavior: 'smooth' });
    });
    scroll.addEventListener('scroll', updateScroll, { passive: true });
    const observer = new ResizeObserver(updateScroll);
    observer.observe(scroll);
    observer.observe($('messages'));

    function closeOptions(focus = false) {
      options.hidden = true;
      more.setAttribute('aria-expanded', 'false');
      if (focus) more.focus({ preventScroll: true });
    }
    function dismiss() {
      const dialog = document.querySelector('dialog:modal');
      if (dialog) dialog.close();
      else if (!options.hidden) closeOptions();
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
    // A native backdrop targets the dialog itself. Require both ends of a tap
    // outside the sheet so scrolling or dragging out of it won't dismiss it.
    for (const sheet of document.querySelectorAll('dialog.sheet')) {
      let startedOutside = false;
      function onBackdrop(event) {
        if (event.target !== sheet || !sheet.matches(':modal')) return false;
        const rect = sheet.getBoundingClientRect();
        return event.clientX < rect.left || event.clientX >= rect.right ||
          event.clientY < rect.top || event.clientY >= rect.bottom;
      }
      sheet.addEventListener('pointerdown', event => {
        startedOutside = event.isPrimary && event.button === 0 && onBackdrop(event);
      });
      sheet.addEventListener('click', event => {
        if (startedOutside && onBackdrop(event)) sheet.close();
        startedOutside = false;
      });
    }
    document.addEventListener('keydown', event => {
      if (event.key !== 'Escape' || event.defaultPrevented || event.isComposing || document.querySelector('dialog:modal')) return;
      if (!options.hidden) closeOptions(true);
      else if (event.target.closest('#workspace-dialog')) return;
      else if (event.target === input && !dismissFollowUp.hidden) dismissSuggestion();
      else if (state.edit) cancelEdit();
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
    // Only the preference is persisted. Dismissals belong to a single reply.
    const preference = 'strata.chat.show-suggestions';
    try {
      const saved = localStorage.getItem(preference);
      if (saved !== null) suggestions.checked = saved === 'true';
    } catch { /* Preferences apply for the current page. */ }
    suggestions.addEventListener('change', () => {
      try { localStorage.setItem(preference, String(suggestions.checked)); } catch { /* Storage disabled. */ }
      updateSuggestions();
    });
    function dismissSuggestion() {
      if (dismissFollowUp.hidden || !state.session) return;
      dismissed.set(state.session.id, replyID);
      updateSuggestions();
      input.focus({ preventScroll: true });
    }
    dismissFollowUp.addEventListener('click', dismissSuggestion);
    function recommendationFor(chat, id) {
      const cached = suggestionsByChat.get(chat);
      if (cached?.id === id) return cached.text;
      // Request only a reply identifier. The PC reads that branch's saved
      // text, so a draft, an edit or a streamed partial can never become context.
      const entry = { id, text: '' };
      suggestionsByChat.set(chat, entry);
      post(sessionPath(chat, '/follow-up'), { replyID: id }).then(result => {
        if (suggestionsByChat.get(chat) !== entry || typeof result?.suggestion !== 'string') return;
        entry.text = result.suggestion;
        if (state.session?.id === chat) updateSuggestions();
      }).catch(() => { /* Optional suggestions never block composing a message. */ });
      return '';
    }
    function updateSuggestions() {
      const enabled = suggestions.checked;
      $('suggestions').hidden = !enabled;
      const ready = enabled && state.connected && state.model?.providerID === 'strata' &&
        !state.switching && !state.sending && !state.busy && $('permissions').hidden;
      for (const starter of starters) starter.disabled = !ready;
      const latest = state.messages.findLast(message => message.type === 'user' || message.type === 'assistant');
      replyID = latest?.type === 'assistant' && latest.content?.some(part => part.type === 'text' && part.text?.trim())
        ? latest.id : null;
      const eligible = ready && state.session && replyID && !input.value && !state.edit &&
        dismissed.get(state.session.id) !== replyID &&
        !state.attachments.length && !state.pending && $('error-banner').hidden && $('model-loading').hidden &&
        !['failed', 'cancelled', 'interrupted'].includes(state.session.outcome);
      const recommendation = eligible ? recommendationFor(state.session.id, replyID) : '';
      const show = Boolean(recommendation);
      dismissFollowUp.hidden = !show;
      $('send-button').hidden = state.busy || Boolean(show);
      const placeholder = show ? recommendation : defaultPlaceholder;
      if (input.placeholder === placeholder) return;
      const atBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100;
      input.placeholder = placeholder;
      if (show) {
        input.title = 'Press Space to use this suggestion';
        input.setAttribute('aria-keyshortcuts', 'Space Escape');
        input.setAttribute('aria-description', 'Suggested follow-up. ' + recommendation + ' Press Space to accept or Escape to dismiss.');
      } else {
        input.removeAttribute('title');
        input.removeAttribute('aria-keyshortcuts');
        input.removeAttribute('aria-description');
      }
      resizePrompt(false);
      if (atBottom) bottom();
    }
    updateSuggestions();
    function edit(messageID) {
      if (!state.session || state.sending || state.switching || state.edit) return;
      const message = state.messages.find(item => item.id === messageID && item.type === 'user');
      if (!message) return;
      clearError();
      restoreDraft({
        text: message.text,
        edit: {
          sessionID: state.session.id, before: message.id, hasFiles: Boolean(message.files?.length),
          requestID: 'ses_' + crypto.randomUUID().replaceAll('-', ''), original: captureDraft()
        }
      });
      input.focus({ preventScroll: true });
      input.setSelectionRange(input.value.length, input.value.length);
    }
    function cancelEdit() {
      if (!state.edit || state.sending || state.switching) return;
      clearError();
      restoreDraft(state.edit.original);
      input.focus({ preventScroll: true });
    }
    function captureDraft() {
      return { text: input.value, files: state.attachments, pending: state.pending, edit: state.edit };
    }
    function restoreDraft(saved) {
      input.value = saved?.text || '';
      state.attachments = saved?.files || [];
      state.pending = saved?.pending || null;
      state.edit = saved?.edit || null;
      editing.hidden = !state.edit;
      editing.querySelector('span').textContent = state.edit?.hasFiles
        ? 'Send to start a new branch. Reattach files to include them.' : 'Send to start a new branch.';
      syncEdits();
      renderAttachments();
      resizePrompt();
    }
    function syncEdits() {
      for (const button of $('messages').querySelectorAll('.edit-button')) {
        const selected = state.edit?.before === button.closest('[data-message-id]').dataset.messageId;
        button.setAttribute('aria-pressed', String(selected));
        button.disabled = Boolean(state.edit);
      }
    }
    $('cancel-edit').addEventListener('click', cancelEdit);
    $('turn-activity').addEventListener('click', () => workspace.open('activity'));

    function activity() {
      if (!$('permissions').hidden && $('permissions').children.length) return 'Waiting for your input';
      if (state.edit && state.sending) return 'Creating branch…';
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
      updateSuggestions();
      updateScroll();
    }
    return { update, panelState, dismiss, bottom, edit, syncEdits, captureDraft, restoreDraft };
  };
})();
