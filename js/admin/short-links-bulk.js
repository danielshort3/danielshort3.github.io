/* Versioned changes to the links explicitly selected in the admin library. */
(() => {
  'use strict';

  let editorOpen = false;
  const operations = [
    ['enable', 'Enable links'], ['disable', 'Disable links'], ['add-tags', 'Add tags'],
    ['remove-tags', 'Remove tags'], ['set-expiry', 'Set expiration'], ['clear-expiry', 'Clear expiration'],
    ['delete', 'Delete links']
  ];

  function node(tag, text = '', className = '') {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  function button(text, click, primary = false) {
    const control = node('button', text, primary ? 'btn-primary' : 'btn-secondary');
    control.type = 'button';
    control.addEventListener('click', click);
    return control;
  }

  function quantity(number) {
    return number.toLocaleString() + (number === 1 ? ' link' : ' links');
  }

  function submitText(action, count) {
    const verb = { enable: 'Enable ', disable: 'Disable ', 'add-tags': 'Add tags to ', 'remove-tags': 'Remove tags from ',
      'set-expiry': 'Set expiration on ', 'clear-expiry': 'Clear expiration on ', delete: 'Delete ' }[action];
    return verb ? verb + quantity(count) : 'Apply changes';
  }

  function changeFor(link, action) {
    if (action.type === 'enable' || action.type === 'disable') return { disabled: action.type === 'disable' };
    if (action.type === 'clear-expiry') return { expiresAt: 0 };
    if (action.type === 'set-expiry') {
      if (link.permanent) throw new Error('This link uses a permanent redirect. Change its redirect type individually to set an expiration.');
      if (action.expiresAt <= Date.now() / 1000) throw new Error('The selected expiration has passed.');
      return { expiresAt: action.expiresAt };
    }
    if (action.type === 'delete') return null;
    const existing = link.tags || [];
    const tags = action.type === 'add-tags'
      ? Array.from(new Set([...existing, ...action.tags]))
      : existing.filter(tag => !action.tags.includes(tag));
    if (tags.length > 20) throw new Error('This change would exceed the limit of 20 tags per link.');
    return { tags };
  }

  function recordsList(links, state) {
    const list = node('ul', '', 'shortlinks-bulk-records');
    for (const link of links) {
      const item = node('li');
      const title = node('strong', link.label || link.slug);
      const url = node('code', window.ShortLinksClient.publicUrl(link.slug).replace(/^https?:\/\//, ''));
      item.append(title, url);
      if (state) {
        const expires = link.expiresAt ? new Date(link.expiresAt * 1000).toLocaleString() : 'No expiration';
        item.append(node('small', [link.destination, link.disabled ? 'Disabled' : 'Enabled', expires, (link.tags || []).join(', ')].filter(Boolean).join(' · ')));
      }
      list.append(item);
    }
    return list;
  }

  function open({ links, visible, request, openWindow, current, commit, onClose }) {
    if (editorOpen || !links.length || !current()) return;
    editorOpen = true;
    // The chosen records and versions stay fixed even if the library refreshes while reviewing.
    const selected = links.map(link => ({ ...link, tags: [...(link.tags || [])] }));
    const finished = new Set();
    const matched = new Set();
    let busy = false;
    let closed = false;
    const { body, close } = openWindow('Edit ' + quantity(selected.length), () => { closed = true; editorOpen = false; onClose?.(); }, () => !busy || !current());
    const active = () => !closed && current();
    const status = node('p', '', 'contact-form-status');
    status.setAttribute('role', 'status');
    const content = node('div', '', 'shortlinks-bulk-content');
    body.append(status, content);

    function message(text, error = false) {
      status.textContent = text;
      status.dataset.tone = error ? 'error' : '';
    }

    function showErrors(errors, reviewOne) {
      if (!errors.length) return;
      const list = node('ul', '', 'shortlinks-bulk-errors');
      for (const { link, reason, retryable } of errors) {
        const item = node('li');
        item.append(node('strong', link.label || link.slug), node('span', ' (' + link.slug + ') · ' + reason));
        if (reviewOne && errors.length > 1 && retryable !== false) {
          const inspect = button('Review', () => reviewOne(link));
          inspect.setAttribute('aria-label', 'Review failed link ' + link.slug);
          item.append(inspect);
        }
        list.append(item);
      }
      content.append(list);
    }

    function results(action, errors) {
      content.replaceChildren();
      const report = node('div', '', 'shortlinks-bulk-results');
      const messages = [(action.type === 'delete' ? 'Removed ' : 'Updated ') + quantity(finished.size - matched.size) + '.'];
      if (matched.size) {
        messages.push(quantity(matched.size) + (matched.size === 1 ? ' was ' : ' were ') + (action.type === 'delete' ? 'already absent.' : 'already in the requested state.'));
      }
      if (errors.length) messages.push(quantity(errors.length) + (errors.length === 1 ? ' needs' : ' need') + ' review.');
      message(messages.join(' '), !!errors.length);
      if (errors.length) showErrors(errors, selectedLink => {
        const target = errors.find(error => error.link === selectedLink);
        void review(action, [target], errors.filter(error => error !== target));
      });
      if (errors.some(error => error.retryable !== false)) {
        report.append(button('Review failed links', () => review(action, errors)));
      }
      report.append(button('Done', close));
      content.append(report);
      report.querySelector('button').focus({ preventScroll: true });
    }

    function markBusy(text) {
      busy = true;
      content.querySelectorAll('button,input,select').forEach(control => { control.disabled = true; });
      message(text);
    }

    async function apply(action, records, pending = []) {
      if (busy || !active()) return;
      markBusy('Applying changes…');
      const errors = [...pending];
      const changes = new Map();
      for (const [index, link] of records.entries()) {
        if (!active()) break;
        message('Applying change ' + (index + 1) + ' of ' + records.length + '…');
        try {
          const patch = changeFor(link, action);
          const response = await request('/api/short-links/' + encodeURIComponent(link.slug), {
            method: action.type === 'delete' ? 'DELETE' : 'PATCH',
            body: JSON.stringify({ ...patch, expectedUpdatedAt: link.updatedAt || '' })
          });
          if (!current()) return;
          if (action.type !== 'delete' && response.link?.slug !== link.slug) throw new Error('The server could not confirm the saved version.');
          changes.set(link.slug, action.type === 'delete' ? null : response.link);
          finished.add(link.slug);
        } catch (error) {
          errors.push({ link, reason: error.status === 409 ? 'Changed since selection. Review the current version before retrying.' : error.message || 'Could not complete this change.' });
        }
      }
      if (!current()) return;
      commit(changes, finished);
      busy = false;
      if (active()) results(action, errors);
    }

    async function review(action, errors, retained = []) {
      if (busy || !active()) return;
      markBusy('Checking the current versions…');
      const ready = [];
      const pending = [...retained];
      const changes = new Map();
      const reassigned = [];
      for (const failure of errors) {
        if (!active()) return;
        if (failure.retryable === false) { pending.push(failure); continue; }
        const old = failure.link;
        try {
          const { link } = await request('/api/short-links/' + encodeURIComponent(old.slug), { method: 'GET' });
          if (!active()) return;
          if (link?.slug !== old.slug) throw new Error('Could not identify the current version.');
          changes.set(old.slug, link);
          if ((old.batchId || '') !== (link.batchId || '') || (old.createdAt && link.createdAt && old.createdAt !== link.createdAt)) {
            reassigned.push(old.slug);
            pending.push({ link: old, reason: 'This code has been reassigned. Select its new owner in the library to edit it.', retryable: false });
            continue;
          }
          const patch = changeFor(link, action);
          if (patch && Object.entries(patch).every(([key, value]) => Array.isArray(value)
            ? value.length === (link[key] || []).length && value.every(tag => link[key].includes(tag))
            : value === link[key])) {
            matched.add(old.slug);
            finished.add(old.slug);
          } else ready.push(link);
        } catch (error) {
          if (error.status === 404) {
            changes.set(old.slug, null);
            if (action.type === 'delete') { finished.add(old.slug); matched.add(old.slug); }
            else pending.push({ link: old, reason: 'This link has been removed.', retryable: false });
          } else pending.push({ link: old, reason: error.message || 'Could not read the current version.' });
        }
      }
      if (!active()) return;
      commit(changes, new Set([...finished, ...reassigned]));
      busy = false;
      if (!ready.length) { results(action, pending); return; }
      const detail = action.tags ? 'Tags to ' + (action.type === 'add-tags' ? 'add' : 'remove') + ' · ' + action.tags.join(', ')
        : action.type === 'set-expiry' ? 'Expiration · ' + new Date(action.expiresAt * 1000).toLocaleString() : '';
      message('Review the current details for ' + quantity(ready.length) + ' before retrying.' + (detail ? ' ' + detail : ''));
      content.replaceChildren(recordsList(ready, true));
      showErrors(pending);
      if (action.type === 'delete') content.append(node('p', 'Deleting these links permanently stops their printed URLs and QR codes.'));
      const actions = node('div', '', 'shortlinks-panel-actions');
      const confirm = button(submitText(action.type, ready.length), () => apply(action, ready, pending), true);
      actions.append(confirm, button('Cancel', close));
      content.append(actions);
      confirm.focus({ preventScroll: true });
    }

    const disclosure = node('details', '', 'shortlinks-bulk-scope');
    disclosure.append(node('summary', 'Selected links (' + selected.length.toLocaleString() + ')'), recordsList(selected, false));
    const outside = selected.filter(link => !visible.has(link.slug)).length;
    if (outside) disclosure.append(node('p', quantity(outside) + (outside === 1 ? ' is' : ' are') + ' outside the current filters.'));
    const form = node('form', '', 'shortlinks-bulk-form');
    const label = node('label', 'Action', 'form-field');
    const select = document.createElement('select');
    select.add(new Option('Choose an action', ''));
    for (const [value, caption] of operations) select.add(new Option(caption, value));
    label.append(select);
    const tagField = node('label', 'Tags (comma-separated)', 'form-field');
    const tags = document.createElement('input');
    tags.type = 'text';
    tagField.append(tags);
    const expiryField = node('label', 'Expiration (local time)', 'form-field');
    const expiry = document.createElement('input');
    expiry.type = 'datetime-local';
    expiryField.append(expiry);
    const consequence = node('p', '', 'shortlinks-bulk-warning');
    const actions = node('div', '', 'shortlinks-panel-actions');
    const submit = node('button', '', 'btn-primary');
    submit.type = 'submit';
    actions.append(submit, button('Cancel', close));
    function sync() {
      const type = select.value;
      tagField.hidden = !type.endsWith('-tags');
      expiryField.hidden = type !== 'set-expiry';
      consequence.hidden = type !== 'delete';
      consequence.textContent = type === 'delete' ? 'Permanently deleting ' + quantity(selected.length) + ' will stop their printed URLs and QR codes.' : '';
      submit.textContent = submitText(type, selected.length);
      submit.disabled = !type;
      message('');
    }
    select.addEventListener('change', sync);
    form.append(label, tagField, expiryField, consequence, disclosure, actions);
    form.addEventListener('submit', event => {
      event.preventDefault();
      if (!select.value || busy || !active()) return;
      const action = { type: select.value };
      if (action.type.endsWith('-tags')) {
        action.tags = [...new Set(tags.value.split(',').map(tag => tag.trim().replace(/\s+/g, ' ')).filter(Boolean))];
        if (!action.tags.length || action.tags.length > 20 || action.tags.some(tag => tag.length > 48)) {
          message('Enter 1 to 20 tags, each up to 48 characters.', true);
          tags.focus();
          return;
        }
      }
      if (action.type === 'set-expiry') {
        action.expiresAt = Math.floor(new Date(expiry.value).getTime() / 1000);
        if (!Number.isFinite(action.expiresAt) || action.expiresAt <= Date.now() / 1000) {
          message('Choose a future date and time.', true);
          expiry.focus();
          return;
        }
      }
      void apply(action, selected);
    });
    content.append(form);
    sync();
    select.focus({ preventScroll: true });
  }

  window.ShortLinksBulk = Object.freeze({ open });
})();
