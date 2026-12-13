'use strict';

const fs = require('fs');
const path = require('path');
const { embeddingText, corpusVersion, HOME_EMBED_MODEL, HOME_EMBED_DIMENSIONS } = require('./chatbot-corpus');

const STOPWORDS = new Set([
  'a', 'about', 'after', 'all', 'also', 'am', 'an', 'and', 'any', 'are', 'as', 'at',
  'be', 'been', 'but', 'by', 'can', 'could', 'did', 'do', 'does', 'for', 'from',
  'had', 'has', 'have', 'he', 'her', 'him', 'his', 'how', 'i', 'if', 'in', 'into',
  'is', 'it', 'me', 'my', 'of', 'on', 'or', 'our', 'she', 'should', 'so', 'that',
  'the', 'their', 'them', 'there', 'they', 'this', 'to', 'was', 'we', 'were',
  'what', 'when', 'where', 'which', 'who', 'why', 'with', 'would', 'you', 'your',
  'daniel', 'short', 'website', 'site', 'page', 'pages', 'please', 'show', 'tell',
  'find', 'looking', 'look', 'learn', 'use', 'using', 'want', 'wants', 'need',
  'needs', 'help', 'helps', 'thing', 'things', 'info', 'information'
]);
const HOME_STOPWORDS = new Set(['us', 'used', 'its', 'much', 'up', 'most', 'more', 'many', 'something', 'some', 'other']);
const AUDIENCE_TERMS = {
  analytics: ['analytics', 'bi', 'sql', 'tableau', 'dashboard', 'reporting', 'forecast', 'forecasting', 'kpi'],
  'data-science': ['data science', 'machine learning', 'ml', 'model', 'models', 'python', 'nlp', 'rag', 'lora', 'pytorch'],
  tourism: ['tourism', 'destination', 'visitor', 'visitors', 'travel', 'lodging', 'grand junction', 'dmo']
};
const AUDIENCE_PATHS = {
};

let cachedKnowledge = null;
let cachedMtime = 0;

function normalizeText(value) {
  return String(value || '')
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9+#./-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeAudience(value) {
  const normalized = String(value || '').trim().toLowerCase().replace(/_/g, '-');
  if (normalized === 'data science' || normalized === 'datascience') return 'data-science';
  return Object.prototype.hasOwnProperty.call(AUDIENCE_TERMS, normalized) ? normalized : '';
}

function inferAudienceFromUrl(value) {
  try {
    const url = new URL(String(value || ''), 'https://www.danielshort.me');
    const path = (url.pathname || '').replace(/\/+$/, '') || '/';
    const queryAudience = normalizeAudience(url.searchParams.get('audience'));
    if (queryAudience) return queryAudience;
    return '';
  } catch {
    return '';
  }
}

function escapeRegExp(value) {
  return String(value || '').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function termCount(text, term) {
  if (!text || !term) return 0;
  const pattern = new RegExp(`(?:^|[^a-z0-9+#.-])${escapeRegExp(term)}`, 'g');
  const matches = String(text).match(pattern);
  return matches ? matches.length : 0;
}

function vectorFromValue(value) {
  const vector = Array.isArray(value) ? value.map((item) => Number(item)) : [];
  if (!vector.length || vector.some((item) => !Number.isFinite(item))) return null;
  return vector;
}

function dotProduct(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return 0;
  let score = 0;
  for (let index = 0; index < a.length; index += 1) score += a[index] * b[index];
  return score;
}

function detectQueryIntent(message) {
  const text = normalizeText(message);
  const has = (pattern) => pattern.test(text);
  const grandJunction = text.includes('grand junction') || text.includes('visit grand junction') || has(/\bvgj\b/);
  return {
    contact: has(/\b(contact|email|hire|reach|github|message)\b/),
    resume: false,
    portfolio: has(/\b(portfolio|project|projects|case study|case studies|dashboard|example|sample|work sample)\b/),
    tools: has(/\b(tool|tools|utility|utilities|editor|cleanup|qr|utm|recorder|optimizer|generator)\b/),
    games: has(/\b(game|games|roulette|dogfight|probability engine|ocean wave|simulation|simulator)\b/),
    analytics: has(/\b(analytics|bi|tableau|sql|reporting|dashboard|kpi|forecast|forecasting)\b/),
    dataScience: has(/\b(data science|machine learning|ml|model|models|python|nlp|rag|lora)\b/),
    tourism: grandJunction || has(/\b(tourism|destination|travel|visitor|visitors|lodging|hotel|attraction)\b/),
    personalInterests: has(/\b(hobbies|hobby|interest|interests|instrument|musician|biography)\b/) && has(/\b(he|his|daniel)\b/),
    chatbotProject: has(/\b(ask daniel|site assistant|website assistant)\b/) ||
      (has(/\b(chatbot|assistant|retrieval)\b/) && has(/\b(project|demo|portfolio|website|site)\b/))
  };
}

function candidatePaths() {
  const cwd = process.cwd();
  return [
    path.join(cwd, 'dist', 'chatbot-knowledge.json'),
    path.join(cwd, 'public', 'dist', 'chatbot-knowledge.json'),
    path.join(__dirname, '..', '..', 'dist', 'chatbot-knowledge.json'),
    path.join(__dirname, '..', '..', 'public', 'dist', 'chatbot-knowledge.json')
  ];
}

function loadKnowledge() {
  const knowledgePath = candidatePaths().find((filePath) => fs.existsSync(filePath));
  if (!knowledgePath) {
    const err = new Error('Chatbot knowledge database is missing. Run npm run build.');
    err.code = 'CHATBOT_KNOWLEDGE_MISSING';
    throw err;
  }

  const stat = fs.statSync(knowledgePath);
  if (cachedKnowledge && cachedMtime === stat.mtimeMs) return cachedKnowledge;

  const parsed = JSON.parse(fs.readFileSync(knowledgePath, 'utf8'));
  const chunks = Array.isArray(parsed.chunks) ? parsed.chunks : [];
  const documents = chunks.map(embeddingText);
  cachedKnowledge = {
    ...parsed,
    documents,
    corpusVersion: corpusVersion(documents),
    chunks: chunks.map((chunk) => ({
      ...chunk,
      _titleText: normalizeText(chunk.title),
      _urlText: normalizeText(chunk.url),
      _keywordText: normalizeText(Array.isArray(chunk.keywords) ? chunk.keywords.join(' ') : ''),
      _metaText: normalizeText([chunk.category, chunk.audience].filter(Boolean).join(' ')),
      _bodyText: normalizeText(chunk.text),
      _embedding: vectorFromValue(chunk.embedding),
      _searchText: [
        chunk.title,
        chunk.url,
        chunk.category,
        chunk.audience,
        ...(Array.isArray(chunk.keywords) ? chunk.keywords : []),
        chunk.text
      ].filter(Boolean).join(' ').toLowerCase()
    }))
  };
  cachedMtime = stat.mtimeMs;
  return cachedKnowledge;
}

function tokenize(value) {
  const terms = normalizeText(value).match(/[a-z0-9][a-z0-9+#.-]{1,}/g);
  if (!terms) return [];
  return [...new Set(terms.filter((term) => !STOPWORDS.has(term) && term.length > 1))].slice(0, 40);
}

function normalizePath(value) {
  const raw = String(value || '').trim();
  if (!raw) return '';
  try {
    const url = new URL(raw, 'https://www.danielshort.me');
    return (url.pathname || '').replace(/\/+$/, '') || '/';
  } catch {
    return raw.replace(/[?#].*$/, '').replace(/\/+$/, '') || '/';
  }
}

function scoreAudienceBoost(chunk, audience, intent) {
  void chunk;
  void audience;
  void intent;
  return 0;
}

function scoreIntentBoost(chunk, intent, audience = '') {
  const url = normalizePath(chunk.url);
  let score = scoreAudienceBoost(chunk, audience, intent);

  if (intent.contact && url === '/contact') score += 60;

  if (intent.personalInterests && chunk.url === '/#about') score += 55;
  if (intent.chatbotProject && url === '/portfolio/ask-daniel') score += 80;
  if (intent.portfolio && (url === '/portfolio' || url.startsWith('/portfolio/'))) score += url === '/portfolio' ? 12 : 18;
  if (intent.tools && (url === '/tools' || url.startsWith('/tools/'))) score += url === '/tools' ? 18 : 14;
  if (intent.games && (url === '/games' || url.startsWith('/games/'))) score += url === '/games' ? 18 : 14;

  return score;
}

function scoreChunk(chunk, terms, pageContext, message = '', options = {}) {
  if (!terms.length) return 0;
  const title = chunk._titleText || normalizeText(chunk.title);
  const url = chunk._urlText || normalizeText(chunk.url);
  const keywords = chunk._keywordText || normalizeText(Array.isArray(chunk.keywords) ? chunk.keywords.join(' ') : '');
  const meta = chunk._metaText || normalizeText([chunk.category, chunk.audience].filter(Boolean).join(' '));
  const body = chunk._bodyText || normalizeText(chunk.text);
  const intent = detectQueryIntent(message);
  const audience = normalizeAudience(options.audience || pageContext && pageContext.audience) || inferAudienceFromUrl(pageContext && pageContext.url);
  let score = 0;

  terms.forEach((term) => {
    if (!term) return;
    const occurrences = termCount(body, term);
    if (occurrences) score += Math.min(5, occurrences) + (options.rarity?.get(term) || 0);
    if (termCount(title, term)) score += 8;
    if (termCount(keywords, term)) score += 7;
    if (termCount(url, term)) score += 5;
    if (termCount(meta, term)) score += 3;
  });

  score += scoreIntentBoost(chunk, intent, audience);

  const contextPath = normalizePath(pageContext && pageContext.url);
  if (contextPath && normalizePath(chunk.url) === contextPath) score += 1;
  if (contextPath && normalizePath(chunk.url).startsWith(contextPath + '/')) score += 0.5;

  return score;
}

// Reserve space for alternative pages while retaining a second passage
// from the leading portfolio project when a local match spans both.
function selectHomePassages(candidates, maxChunks) {
  const pages = new Map();
  const ranked = [];
  for (const candidate of candidates) {
    const url = candidate.chunk.url;
    const count = pages.get(url) || 0;
    if (count >= (url === candidates[0].chunk.url && url.startsWith('/portfolio/') ? 2 : 1)) continue;
    ranked.push(candidate);
    pages.set(url, count + 1);
    if (ranked.length >= maxChunks) break;
  }
  return ranked;
}

function retrieveKnowledge(message, pageContext = {}, options = {}) {
  const knowledge = loadKnowledge();
  const maxChunks = Math.max(1, Math.min(8, Number(options.maxChunks) || 5));
  const minScore = Math.max(1, Number(options.minScore) || 4);
  const audience = normalizeAudience(options.audience || pageContext && pageContext.audience) || inferAudienceFromUrl(pageContext && pageContext.url);
  const queryEmbedding = vectorFromValue(options.queryEmbedding);
  // Local scores are over the exact ordered public corpus sent by this build.
  // Never multiply a Nomic query vector by a Titan document vector.
  const local = options.homeScores;
  const useLocal = Boolean(local && local.modelId === HOME_EMBED_MODEL && local.dimensions === HOME_EMBED_DIMENSIONS &&
    local.version === knowledge.corpusVersion && Array.isArray(local.scores) && local.scores.length === knowledge.chunks.length &&
    local.scores.every(score => Number.isFinite(score) && Math.abs(score) <= 1.000001));
  const canUseEmbedding = useLocal || Boolean(queryEmbedding && knowledge.embeddings &&
    options.embeddingModel === knowledge.embeddings.modelId && queryEmbedding.length === Number(knowledge.embeddings.dimensions) &&
    knowledge.chunks.some(chunk => chunk._embedding?.length === queryEmbedding.length));

  // The PC uses rare words and page diversity alongside Nomic similarity.
  // Its offline evaluator can exercise that ranking without model scores.
  // Keep the website's lexical fallback and Titan ranking independent.
  const homeRanking = useLocal || options.homeRanking === true;
  const tokens = tokenize(message);
  const terms = homeRanking ? tokens.filter(term => !HOME_STOPWORDS.has(term)) : tokens;
  const rarity = homeRanking ? new Map(terms.map(term => {
    const count = knowledge.chunks.filter(chunk => termCount(chunk._bodyText, term)).length;
    return [term, Math.log((1 + knowledge.chunks.length) / (1 + count))];
  })) : null;

  const candidates = knowledge.chunks
    .map((chunk, index) => {
      const lexicalScore = scoreChunk(chunk, terms, pageContext, message, { audience, rarity });
      const embeddingScore = useLocal
        ? local.scores[index]
        : canUseEmbedding && chunk._embedding ? Math.max(0, dotProduct(queryEmbedding, chunk._embedding)) : 0;
      const score = lexicalScore + 85 * Math.max(0, embeddingScore - (useLocal ? 0.45 : 0));
      return { chunk, score, lexicalScore, embeddingScore };
    })
    .filter((entry) => entry.score > 0 && (!canUseEmbedding || entry.lexicalScore > 0 || entry.embeddingScore >= 0.12))
    .sort((a, b) => b.score - a.score || String(a.chunk.url).localeCompare(String(b.chunk.url)));

  const ranked = homeRanking ? selectHomePassages(candidates, maxChunks) : candidates.slice(0, maxChunks);
  const bestScore = ranked.length ? ranked[0].score : 0;
  const relevant = ranked.filter(entry => entry.score >= Math.min(minScore, bestScore));
  return {
    knowledge,
    audience,
    queryTerms: terms,
    bestScore,
    bestEmbeddingScore: ranked.length ? ranked[0].embeddingScore : 0,
    confident: bestScore >= minScore,
    retrievalMode: canUseEmbedding ? 'embedding' : 'lexical',
    embeddingModel: canUseEmbedding ? (useLocal ? local.modelId : options.embeddingModel) : '',
    embeddingDimensions: canUseEmbedding ? (useLocal ? local.dimensions : queryEmbedding.length) : 0,
    chunks: relevant.map(({ chunk, score, lexicalScore, embeddingScore }) => ({
      ...chunk,
      score,
      lexicalScore,
      embeddingScore
    }))
  };
}

function publicSources(chunks, maxSources = 5) {
  const byUrl = new Map();
  chunks.forEach((chunk) => {
    const url = String(chunk.url || '').trim();
    if (!url || byUrl.has(url)) return;
    byUrl.set(url, {
      id: chunk.id,
      title: chunk.title || url,
      url,
      category: chunk.category || '',
      sourcePath: chunk.sourcePath || ''
    });
  });
  return [...byUrl.values()].slice(0, maxSources);
}

module.exports = {
  detectQueryIntent,
  loadKnowledge,
  publicSources,
  retrieveKnowledge,
  scoreAudienceBoost,
  scoreChunk,
  tokenize
};
