  const contactView = {
    emailLimit: 254,
    sendLabel: 'Send message',
    retryLabel: 'Retry sending',
    required: ({ label }) => `Enter your ${label}.`,
    tooLong: ({ label, limit }) => `Keep your ${label} to ${limit} characters or fewer.`,
    invalidEmail: 'Enter a valid email address, like name@example.com.',
    opener: (trigger, modal, previous) => modal.contains(document.activeElement) ? previous : document.activeElement,
    restoreFocus(previous, openButton) {
      const target = previous && previous !== document.body && document.contains(previous) ? previous : openButton;
      target?.focus({ preventScroll: true });
    }
  };
