// Run with: node --test tests/nb.test.js
// Checks the browser classifier (web/nb.js) against scikit-learn on held-out messages.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const NB = require('../web/nb.js');

const MODEL = path.join(__dirname, '..', 'web', 'model', 'model.json');
const FIXTURES = path.join(__dirname, 'fixtures.json');
const trained = fs.existsSync(MODEL) && fs.existsSync(FIXTURES);
const skip = trained ? false : 'run python train.py first';
const load = () => [NB.prepare(JSON.parse(fs.readFileSync(MODEL, 'utf8'))), JSON.parse(fs.readFileSync(FIXTURES, 'utf8'))];

test('tokenizer rules', () => {
  assert.deepEqual(NB.tokenize('WIN a £1000 prize!! Call 09061701461 now'),
    ['win', 'a', '£', '__num__', 'prize', '!', '!', 'call', '__longnum__', 'now']);
  assert.deepEqual(NB.tokenize('see https://Example.com/x?a=1 or www.foo.co.uk.'), ['see', '__url__', 'or', '__url__']);
  assert.deepEqual(NB.tokenize("I'm OK, café"), ['i', 'm', 'ok', 'caf']);
  assert.deepEqual(NB.tokenize(''), []);
});

test('segments cover the whole text exactly', () => {
  const text = 'FREE entry! Txt WIN to 87121, see www.x.com ok?';
  const segs = NB.segments(text);
  assert.equal(segs.map((s) => s.text).join(''), text);
  assert.deepEqual(segs.filter((s) => s.token).map((s) => s.token),
    ['free', 'entry', '!', 'txt', 'win', 'to', '__longnum__', 'see', '__url__', 'ok']);
});

test('JS tokens match Python tokens', { skip }, () => {
  const [, fx] = load();
  fx.tokens.forEach((expected, i) => assert.deepEqual(NB.tokenize(fx.texts[i]), expected, fx.texts[i]));
});

test('JS spam probabilities match scikit-learn on every held-out message', { skip }, () => {
  const [model, fx] = load();
  let worst = 0;
  fx.texts.forEach((t, i) => { worst = Math.max(worst, Math.abs(NB.classify(model, t).spam_probability - fx.sklearn_spam_prob[i])); });
  assert.ok(worst < 1e-4, `max difference ${worst}`);
});

test('JS verdicts reproduce the reported test metrics', { skip }, () => {
  const [model, fx] = load();
  let tp = 0, fp = 0, fn = 0, tn = 0;
  fx.texts.forEach((t, i) => {
    const spam = NB.classify(model, t).label === 'spam', truth = fx.labels[i] === 1;
    if (spam && truth) tp++; else if (spam) fp++; else if (truth) fn++; else tn++;
  });
  assert.deepEqual({ tp, fp, fn, tn }, model.metrics.naive_bayes.confusion);
});

test('explanation: spam words push up, everyday words push down', { skip }, () => {
  const [model] = load();
  const r = NB.classify(model, 'URGENT! You have WON a £900 prize. Call 09061701461 to claim now');
  assert.equal(r.label, 'spam');
  assert.ok(r.top_words[0].weight > 0);
  const ham = NB.classify(model, 'ok see you at home later, i will bring dinner');
  assert.equal(ham.label, 'ham');
  assert.ok(ham.top_words.some((w) => w.weight < 0));
});

test('text with no known words falls back to the prior', { skip }, () => {
  const [model] = load();
  const r = NB.classify(model, 'zzqx vvbn');
  assert.equal(r.known_words, 0);
  const prior = 1 / (1 + Math.exp(model.log_prior.ham - model.log_prior.spam));
  assert.ok(Math.abs(r.spam_probability - prior) < 1e-9);
});
