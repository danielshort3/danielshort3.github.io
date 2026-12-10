(function (root) {
  'use strict';

  // These panels need a fresh document for authentication or their tool runtime.
  const documentRoutes = Object.freeze([
    '/tools/system-status',
    '/tools/background-remover',
    '/tools/job-application-tracker',
    '/tools/resume-suite',
    '/tools/transcribe',
    '/tools/opencode',
    '/tools/watermark-remover',
    '/tools/conversation-archive'
  ]);
  const policy = Object.freeze({
    documentRoutes,
    isDocumentPath(path) {
      const toolPath = path.replace(/^\/pages\//, '/tools/');
      return documentRoutes.includes(toolPath) || toolPath === '/tools/aws-status' || path === '/tools/whisper-transcribe-monitor';
    },
    // Compact layouts choose their natural document flow in CSS; immersive games opt out.
    resolveFit: (requested) => requested === 'immersive' ? 'immersive' : 'viewport',
    // This game supplies its own exit, navigation and bounded play surface.
    resolvePresentation: (itemId) => itemId === 'wayfarers-guild' ? 'game' : 'site'
  });
  if (typeof module === 'object' && module.exports) module.exports = policy;
  if (root) root.SiteFramePolicy = policy;
})(typeof window === 'undefined' ? null : window);
