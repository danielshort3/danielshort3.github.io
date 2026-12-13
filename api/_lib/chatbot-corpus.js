'use strict';

const { createHash } = require('node:crypto');

// Both indexes must describe the same ordered set of public passages. The
// version deliberately excludes timestamps, local paths and embedding vectors.
function embeddingText(chunk) {
  return [
    chunk.title,
    chunk.url,
    chunk.category,
    chunk.audience,
    ...(Array.isArray(chunk.keywords) ? chunk.keywords : []),
    chunk.text
  ].filter(Boolean).join('\n').slice(0, 50_000);
}

function corpusVersion(documents) {
  return createHash('sha256').update(JSON.stringify(documents)).digest('hex');
}

module.exports = {
  embeddingText,
  corpusVersion,
  HOME_EMBED_MODEL: 'nomic-embed-text:latest',
  HOME_EMBED_DIMENSIONS: 768
};
