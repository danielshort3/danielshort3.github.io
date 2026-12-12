(() => {
  'use strict';

  // This is a temporary view of the current assistant text. Saved messages,
  // approvals and tool activity always come from the session API.
  window.createReplyStream = function ({ paint }) {
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    let active;
    let frame;
    function reset() {
      cancelAnimationFrame(frame);
      frame = null;
      active = null;
    }
    function tick(now) {
      frame = null;
      const part = active;
      if (!part) return;
      const remaining = part.target.length - part.shown.length;
      // Spread a burst across a few frames, then catch up as the buffer grows.
      // No fixed typing delay for individual tokens or for restored messages.
      const elapsed = Math.max(1, Math.min(100, now - part.last));
      const step = Math.ceil(Math.max(elapsed / 7, remaining * elapsed / 70));
      let end = part.shown.length + step;
      if (reduced.matches || !part.target.startsWith(part.shown)) end = part.target.length;
      if (/[\uD800-\uDBFF]/.test(part.target[end - 1] || '')) end++;
      part.shown = part.target.slice(0, end);
      part.last = now;
      paint(part.id, part.shown);
      if (part.shown !== part.target) frame = requestAnimationFrame(tick);
    }
    function queue() {
      if (frame != null || active.shown === active.target) return;
      active.last = performance.now();
      frame = requestAnimationFrame(tick);
    }
    function event(type, data, messages) {
      const { assistantMessageID: id, ordinal } = data;
      if (!/^msg_[\w-]{1,200}$/.test(id) || !Number.isSafeInteger(ordinal) || ordinal < 0) return false;
      if (type === 'session.text.started') {
        const saved = messages.findLast(message => message.id === id);
        if (saved && (saved.type !== 'assistant' || saved.time?.completed)) return false;
        if (active?.id === id && active.ordinal >= ordinal) return true;
        const previous = active?.id === id ? active.target : (saved?.content || []).slice(0, ordinal)
          .filter(part => part.type === 'text').map(part => part.text).join('\n\n');
        if (active && active.target !== active.shown) paint(active.id, active.target);
        reset();
        const prefix = previous ? previous + '\n\n' : '';
        active = { id, ordinal, prefix, shown: previous, target: prefix, closed: false };
        return true;
      }
      // After a reconnect we may be mid-part. Let the snapshot recover the
      // missing prefix instead of guessing which deltas are already persisted.
      if (!active || active.id !== id || active.ordinal !== ordinal || active.closed) return false;
      if (type === 'session.text.delta' && typeof data.delta === 'string') {
        active.target += data.delta;
      } else if (type === 'session.text.ended' && typeof data.text === 'string') {
        active.target = active.prefix + data.text;
        active.closed = true;
      } else return false;
      queue();
      return true;
    }
    function preview(id) {
      return active && active.id === id ? active.shown : null;
    }
    return { event, preview, reset, current: () => active };
  };
})();
