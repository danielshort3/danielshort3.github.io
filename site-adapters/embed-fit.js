  const projectEmbedFit = (ifr) => {
    const embed = projectEmbedForFrame(ifr);
    const fit = String(embed?.dataset?.embedFit || '').trim().toLowerCase();
    if (['content', 'viewport', 'dashboard', 'fixed'].includes(fit)) return fit;
    if (embed?.classList?.contains('project-embed-tableau')) return 'dashboard';
    if (embed?.classList?.contains('project-embed-ask-daniel')) return 'viewport';
    return 'content';
  };
