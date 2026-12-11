/* Spam Shield classifier: the same tokenizer and Naive Bayes scoring as spamshield.py,
   in plain JavaScript. Browser: window.NB. Node: require('./nb.js'). */
(function (root) {
  'use strict';

  const URL_RE = /(?:https?:\/\/|www\.)[!-~]+/g;
  const TOKEN_RE = /__url__|[a-z0-9]+|[£$€!]/g;
  const DIGITS_RE = /^[0-9]+$/;

  function tokenize(text) {
    const t = String(text).replace(/[A-Z]/g, (c) => c.toLowerCase()).replace(URL_RE, ' __url__ ');
    return (t.match(TOKEN_RE) || []).map((tok) =>
      DIGITS_RE.test(tok) ? (tok.length >= 5 ? '__longnum__' : '__num__') : tok);
  }

  function prepare(model) {
    model.index = new Map(model.vocab.map((w, i) => [w, i]));
    return model;
  }

  function classify(model, text, top = 8) {
    const { index } = model, S = model.log_prob.spam, H = model.log_prob.ham;
    const counts = new Map();
    for (const tok of tokenize(text)) if (index.has(tok)) counts.set(tok, (counts.get(tok) || 0) + 1);
    let s = model.log_prior.spam, h = model.log_prior.ham;
    const words = [];
    for (const [tok, n] of counts) {
      const i = index.get(tok);
      s += n * S[i];
      h += n * H[i];
      words.push({ word: tok, count: n, weight: n * (S[i] - H[i]) });
    }
    const d = h - s;
    const p = d < 0 ? 1 / (1 + Math.exp(d)) : Math.exp(-d) / (1 + Math.exp(-d));
    words.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
    return {
      label: p >= model.threshold ? 'spam' : 'ham',
      spam_probability: p,
      known_words: counts.size,
      top_words: words.slice(0, top),
      weights: new Map(words.map((w) => [w.word, w.weight / w.count])), // per occurrence, for highlighting
    };
  }

  /* Split text into pieces for highlighting: [{ text, token|null }], covering the whole string. */
  function segments(text) {
    const out = [];
    const re = /(?:https?:\/\/|www\.)[!-~]+|[A-Za-z0-9]+|[£$€!]/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      if (m.index > last) out.push({ text: text.slice(last, m.index), token: null });
      const toks = tokenize(m[0]);
      out.push({ text: m[0], token: toks.length === 1 ? toks[0] : null });
      last = m.index + m[0].length;
    }
    if (last < text.length) out.push({ text: text.slice(last), token: null });
    return out;
  }

  async function loadModel(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`model.json: HTTP ${r.status}`);
    return prepare(await r.json());
  }

  const api = { tokenize, prepare, classify, segments, loadModel };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NB = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
