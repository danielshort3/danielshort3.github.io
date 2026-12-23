(() => {
  'use strict';

  window.createSessionChats = function ({ $, state, api, sessionPath, launchID, element, panel, openDialog, selectChat }) {
    const dialog = $('chats-dialog');
    const list = $('chat-list');
    const drafts = new Map();
    const prompts = new Map();
    let localID;
    let revision = 0;

    // A blank chat has no ID on the PC until its first send. Keep unsent text
    // and attachments in this document only, including drafts in blank chats.
    const current = () => state.session?.id || localID;
    function leave(branchID) {
      const id = current();
      if (!id) return;
      let draft = panel.captureDraft();
      if (branchID) {
        // Move only the revision to the fork, including its pending message ID.
        // The source keeps whatever was in the composer before Edit.
        const { edit, ...revision } = draft;
        if (drafts.has(branchID)) throw new Error('This branch already has a draft. Open it from Chats to continue.');
        drafts.set(branchID, revision);
        prompts.set(branchID, snippet(revision.text || revision.files[0]?.name));
        draft = edit.original;
      }
      if (draft.text || draft.files.length || draft.edit) drafts.set(id, draft);
      else drafts.delete(id);
      localID = null;
    }
    function enter(id) {
      localID = state.session ? null : id || 'draft-' + crypto.randomUUID();
      panel.restoreDraft(drafts.get(current()));
      drafts.delete(current());
    }
    function remember() {
      const id = state.session?.id;
      if (!id || prompts.has(id)) return;
      const first = state.messages.find(message => message.type === 'user');
      if (first) prompts.set(id, snippet(first.text || first.files?.[0]?.name));
    }
    function reset() {
      ++revision;
      dialog.close();
      list.replaceChildren();
      drafts.clear();
      prompts.clear();
      localID = null;
    }
    function snippet(text) {
      return typeof text === 'string' ? text.replace(/\s+/g, ' ').trim().slice(0, 160) : '';
    }
    function chatTitle(info) {
      const name = snippet(info?.title);
      return /^(?:new (?:session|chat)|session|untitled)(?:\s*-.*)?$/i.test(name) ? '' : name;
    }

    const clock = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' });
    function row(id, info, index) {
      const active = current() === id;
      const draft = active ? panel.captureDraft() : drafts.get(id);
      const hasDraft = Boolean(draft?.text || draft?.files.length || draft?.edit);
      const prompt = prompts.get(id);
      const time = info?.time || {};
      const running = time.busy && (!time.idle || time.busy > time.idle);
      const label = (info?.fork && prompt) || chatTitle(info) || prompt || snippet(draft?.text) || draft?.files[0]?.name ||
        (active && !state.messages.length ? 'New chat' : 'Chat ' + (index + 1));
      const button = element('button', undefined, 'choice-row');
      button.type = 'button';
      button.title = label;
      const line = element('span', undefined, 'chat-list__line');
      const original = state.session?.fork?.sessionID === id;
      if (original || info?.fork) line.append(element('span', original ? 'Original' : 'Branch', 'chat-list__relation'));
      line.append(element('span', label, 'choice-row__title'));
      if (active) {
        button.setAttribute('aria-current', 'true');
        line.append(element('span', 'Current', 'chat-list__current'));
      }
      button.append(line);
      const details = [];
      if (hasDraft) details.push(draft.edit ? 'Editing' : 'Draft');
      if (running) details.push('Running');
      if (Number.isFinite(time.created)) details.push(clock.format(time.created));
      if (prompt && !prompt.startsWith(label)) details.push(prompt);
      if (details.length) button.append(element('span', details.join(' · '), 'choice-row__detail'));
      button.addEventListener('click', () => {
        dialog.close();
        if (!active) selectChat(id);
      });
      return button;
    }

    async function load() {
      const request = ++revision;
      const live = () => dialog.open && request === revision;
      const status = element('p', 'Loading chats…');
      status.setAttribute('role', 'status');
      list.replaceChildren(status);
      try {
        const website = await api('/website-session');
        if (!live()) return;
        if (launchID(website) !== state.launchID || !Array.isArray(website.chatIDs) ||
            !website.chatIDs.includes(website.sessionID) ||
            !website.chatIDs.every(id => typeof id === 'string' && /^ses[A-Za-z0-9_-]{1,200}$/.test(id))) {
          throw new Error('Website session changed.');
        }
        // Only look up chats the gateway minted for this launch. An untitled
        // chat can use its first message as its label after a page reload.
        const ids = [...new Set(website.chatIDs)];
        const locals = [...drafts.keys()].filter(id => id.startsWith('draft-'));
        if (!state.session && localID) locals.push(localID);
        const entries = [...ids, ...locals].reverse();
        const slots = entries.map(() => element('div'));
        list.replaceChildren(...slots);
        let offset = 0;
        let failed = false;
        async function fill() {
          while (live() && offset < entries.length) {
            const index = offset++;
            const id = entries[index];
            try {
              const info = id.startsWith('draft-') ? null :
                id === state.session?.id ? state.session : (await api(sessionPath(id))).data;
              if (!live()) return;
              if (info && (info.id !== id || info.parentID || info.time?.archived)) continue;
              if (info && !prompts.has(id) && !drafts.has(id) && id !== current() && !chatTitle(info)) {
                const page = await api(sessionPath(id, '/message?limit=1&order=asc'));
                if (!live()) return;
                if (!page.data.length) continue;
                const first = page.data[0];
                if (first.type === 'user') prompts.set(id, snippet(first.text || first.files?.[0]?.name));
              }
              slots[index].replaceWith(row(id, info, entries.length - index - 1));
            } catch {
              failed = true;
            }
          }
        }
        await Promise.all(Array.from({ length: Math.min(4, entries.length) }, fill));
        if (live() && failed) throw new Error('Some chats are unavailable.');
      } catch {
        if (!live()) return;
        const retry = element('button', 'Could not load all chats. Try again', 'text-button');
        retry.type = 'button';
        retry.addEventListener('click', load);
        status.remove();
        list.append(retry);
      }
    }

    $('chats-button').addEventListener('click', () => {
      openDialog('chats-dialog');
      load();
    });
    $('start-chat').addEventListener('click', () => {
      dialog.close();
      selectChat();
    });
    dialog.addEventListener('close', () => {
      if (dialog.open) return;
      const closed = ++revision;
      // Preserve the sheet's height during its exit, even if it is reopened.
      const exit = dialog.getAnimations().map(animation => animation.finished);
      Promise.allSettled(exit).then(() => {
        if (!dialog.open && closed === revision) list.replaceChildren();
      });
    });
    return { leave, enter, remember, reset };
  };
})();
