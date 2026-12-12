  const syncDrawingDemoDensity = (ifr) => {
    try {
      const doc = ifr.contentDocument;
      if (!doc?.querySelector('.drawing-demo')) return;
      const compactDesktop = window.innerWidth > 768 && window.innerHeight <= 800;
      doc.documentElement.style.setProperty('--drawing-canvas-size', compactDesktop ? '260px' : '300px');
      doc.documentElement.dataset.drawingDensity = compactDesktop ? 'compact' : 'comfortable';
    } catch {}
  };
