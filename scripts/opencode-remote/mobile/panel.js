(() => {
  'use strict';

  const stateLabels = {
    ready: 'Model ready',
    unloaded: 'Model sleeping',
    loading: 'Loading model',
    reconnecting: 'Reconnecting…',
    unavailable: 'Unavailable'
  };

  // Use only visible turns from this chat. Suggesting a prompt must never
  // create a hidden model request or run tools on the PC.
  function nextPrompt(messages) {
    const turns = [];
    for (let i = messages.length - 1; i >= 0 && turns.length < 8; i--) {
      const message = messages[i];
      if (message.type === 'user') {
        turns.push({ user: true, text: (message.text || '').slice(0, 1600) });
      } else if (message.type === 'assistant') {
        const text = (message.content || []).filter(part => part.type === 'text')
          .map(part => part.text).join('\n').trim();
        if (text) turns.push({ user: false, text: text.length > 2400 ? text.slice(0, 1200) + '\n' + text.slice(-1200) : text });
      }
    }
    const questions = turns.filter(turn => turn.user).map(turn => turn.text);
    if (!questions.length || turns[0].user) return '';
    const answer = turns[0].text;
    const latest = questions[0] + '\n' + answer;
    const continuing = /\b(this|that|it|those|these|another|again|more|next|why|continue)\b/i.test(questions[0]);
    const context = continuing ? latest + '\n' + turns.slice(2).map(turn => turn.text).join('\n') : latest;
    // Only interpolate a short filename or function name, never a command,
    // code block, tool result or an instruction taken from a reply.
    const identifier = /\b[a-z_][\w.-]{0,39}(?:\.(?:[cm]?[jt]sx?|py|html|css|json|md|rs|sql|kt|go|java|sh|vue|cs|cpp)\b|\(\))/i;
    const subject = answer.match(identifier)?.[0] || context.match(identifier)?.[0];
    const choices = [];
    if (/^(?:hi|hello|hey|good (?:morning|evening))[!.\s]*$/i.test(questions[0])) {
      choices.push('What can you help me with in this project?');
    }
    if (/which file|what file|file (?:name|path)/i.test(answer) && answer.includes('?')) {
      choices.push('Which file would you start with, and why?');
    }
    if (/\b(?:I(?:'ve)? |we |I have |successfully )(fixed|updated|changed|implemented|added|removed)\b/i.test(answer)) {
      choices.push('How can I verify the change' + (subject ? ' in ' + subject : '') + '?');
    }
    if (/\b(review|audit)\b/i.test(questions[0])) choices.push('Which finding should I address first, and why?');
    // Terms such as speed and distance in a calculus example are not performance issues.
    const derivative = /\b(?:derivatives?|differentiation)\b/i.test(latest);
    const integral = /\bintegrals?\b|∫/i.test(latest);
    if (derivative && integral) choices.push('Can we work through a derivative and an integral?');
    if (integral) choices.push('Can you work through an integral step by step?');
    if (derivative) choices.push('Can you show how to find a derivative step by step?');
    if (/\b(compare|options|versus|trade-?offs?|alternatives?)\b/i.test(questions[0]) ||
        /\b(?:two|three|both|different) (?:options|approaches|alternatives)\b/i.test(answer)) {
      choices.push('Which option fits my requirements best, and why?');
    }
    // Once the reply gives a concrete solution, prefer checking it over
    // returning to the original diagnosis (which may be a starter prompt).
    if (subject?.endsWith('()')) {
      choices.push('What edge cases should I test for ' + subject + '?',
        'Show me a minimal test for ' + subject + '.');
    }
    if (/\b(bugs?|errors?|failing|failed|crash|issue|investigate|debug|reproduce)\b/i.test(latest)) {
      choices.push('How can I isolate the cause' + (subject && !subject.endsWith('()') ? ' in ' + subject : '') + '?',
        'What test would catch this if it happened again?');
    }
    if (/\b(mobile|layout|interface|responsive|accessibility)\b/i.test(latest)) {
      choices.push('How should I check this on a small screen and with a keyboard?');
    }
    if (/\b(slow|speed up|load speed|latency|memory|performance)\b/i.test(latest)) {
      choices.push('How can I measure the difference before and after?');
    }
    if (subject && !subject.endsWith('()')) choices.push('What depends on ' + subject + ', and how can I check it?');
    if (/\b(project|repository|codebase)\b/i.test(latest)) choices.push('Which files should I read first, and why?');
    if (/(?:~~~|```)/.test(answer)) choices.push('How can I test this with a small example?');
    choices.push('Can you walk me through a concrete example?', 'What assumptions could change the answer?',
      'What is the smallest next step I can take?');
    return choices.find(prompt => !questions.includes(prompt)) || '';
  }

  window.createChatPanel = function ({ $, state, workspace, notify, openDialog, resizePrompt, renderAttachments, scheduleModelStatus }) {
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
    let suggestedFor;
    let recommendation = '';
    let replyID;
    let draft;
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
    function updateSuggestions() {
      const enabled = suggestions.checked;
      $('suggestions').hidden = !enabled;
      const ready = enabled && state.connected && state.model?.providerID === 'strata' &&
        !state.switching && !state.sending && !state.busy && $('permissions').hidden;
      for (const starter of starters) starter.disabled = !ready;
      if (ready && suggestedFor !== state.messages) {
        suggestedFor = state.messages;
        recommendation = nextPrompt(state.messages);
        replyID = state.messages.findLast(message => message.type === 'assistant')?.id;
      }
      const show = ready && state.session && recommendation && !input.value && !draft &&
        dismissed.get(state.session.id) !== replyID &&
        !state.attachments.length && !state.pending && $('error-banner').hidden && $('model-loading').hidden &&
        !['failed', 'cancelled', 'interrupted'].includes(state.session.outcome);
      dismissFollowUp.hidden = !show;
      $('send-button').hidden = state.busy || Boolean(show);
      const placeholder = show ? recommendation : defaultPlaceholder;
      if (input.placeholder === placeholder) return;
      const atBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100;
      input.placeholder = placeholder;
      if (show) {
        input.title = 'Click or press Space to use this suggestion';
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
      }
      draft = null;
      editing.hidden = true;
      if (restore) resizePrompt();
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
      updateSuggestions();
      updateScroll();
    }
    return { update, panelState, dismiss, bottom, edit, finishEdit, captureDraft, restoreDraft };
  };
})();
