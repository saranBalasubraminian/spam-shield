/* Spam Shield UI: live scanning, verdict, threat meter, word highlighting, model stats. */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, children = []) => {
    const n = Object.assign(document.createElement(tag), props);
    for (const c of [].concat(children)) n.append(c);
    return n;
  };

  const EXAMPLES = [
    ['PRIZE', 'WINNER!! You have been selected for a £1000 cash prize. Call 09061701461 now to claim. T&Cs apply'],
    ['STUDY', "Hey, are we still meeting at the library at 5? I'll bring your notes"],
    ['PHISHING', 'URGENT: your account will be suspended. Verify your details at www.secure-login-check.com within 24 hrs'],
    ['FAMILY', 'Mom says dinner is at 8, can you pick up bread on the way home?'],
    ['TRICKY', 'Congrats on the new job!! Lets celebrate this weekend, my treat'],
  ];
  const FRIENDLY = { __longnum__: 'phone/code no.', __num__: 'number', __url__: 'web link', '!': '!' };

  let model = null;
  let sound = localStorage.getItem('spamshield-sound') !== 'off';

  /* ---------- chiptune ---------- */
  let audio = null;
  const SFX = {
    scan: [[440, 0.05, 0], [660, 0.05, 0.06], [880, 0.05, 0.12]],
    spam: [[311, 0.12, 0.2], [233, 0.12, 0.34], [311, 0.12, 0.48], [233, 0.25, 0.62]],
    ham: [[784, 0.08, 0.2], [1047, 0.08, 0.3], [1319, 0.22, 0.4]],
  };
  function play(name) {
    if (!sound) return;
    try {
      audio = audio || new (window.AudioContext || window.webkitAudioContext)();
      const t0 = audio.currentTime;
      for (const [f, d, s] of SFX[name]) {
        const o = audio.createOscillator(), g = audio.createGain();
        o.type = 'square'; o.frequency.value = f;
        g.gain.setValueAtTime(0.05, t0 + s);
        g.gain.exponentialRampToValueAtTime(0.0001, t0 + s + d);
        o.connect(g).connect(audio.destination);
        o.start(t0 + s); o.stop(t0 + s + d);
      }
    } catch (e) { /* no audio */ }
  }
  function syncSound() {
    $('sound-btn').setAttribute('aria-pressed', sound);
    $('sound-btn').setAttribute('aria-label', sound ? 'Sound on' : 'Sound off');
  }

  /* ---------- meter ---------- */
  const cells = [];
  for (let i = 0; i < 20; i++) { const c = el('i'); cells.push(c); $('meter').append(c); }

  /* ---------- rendering ---------- */
  function reset() {
    $('verdict').className = 'verdict idle';
    $('v-title').textContent = 'READY';
    $('v-sub').textContent = 'Waiting for a message';
    $('pct').textContent = '--';
    $('meter').setAttribute('aria-valuenow', 0);
    cells.forEach((c) => (c.className = ''));
    $('highlight').replaceChildren(el('span', { className: 'placeholder', textContent: 'Scan a message to see its words light up.' }));
    $('words').replaceChildren();
  }

  function render(flash) {
    const text = $('msg').value;
    $('count').textContent = `${text.length} / 5000`;
    if (!model || !text.trim()) return reset();
    const r = NB.classify(model, text, 12);
    const pct = r.spam_probability * 100;
    const spam = r.label === 'spam';

    $('verdict').className = `verdict ${spam ? 'spam' : 'ham'}`;
    $('v-title').textContent = spam ? 'SPAM BLOCKED' : 'SAFE';
    $('v-sub').textContent = r.known_words === 0
      ? 'No words the model knows: this is just the base rate'
      : spam ? 'This looks like spam. Do not reply or tap links.' : 'Looks like a normal message.';
    if (flash) {
      $('verdict').classList.remove('flash'); void $('verdict').offsetWidth; $('verdict').classList.add('flash');
    }
    $('pct').textContent = pct < 0.1 ? '<0.1%' : pct > 99.9 ? '>99.9%' : `${pct.toFixed(1)}%`;
    $('meter').setAttribute('aria-valuenow', Math.round(pct));
    const lit = Math.max(pct > 0.5 ? 1 : 0, Math.round(pct / 5));
    cells.forEach((c, i) => { c.className = i < lit ? `on${i >= 15 ? ' high' : i >= 8 ? ' mid' : ''}` : ''; });

    // Inline highlighting: colour each word by how much it pushed toward spam or safe.
    const parts = NB.segments(text).map((s) => {
      if (!s.token) return document.createTextNode(s.text);
      if (!r.weights.has(s.token)) return el('span', { className: 'unk', textContent: s.text });
      const w = r.weights.get(s.token), a = Math.min(1, Math.abs(w) / 4) * 0.75 + 0.08;
      return el('mark', {
        textContent: s.text,
        title: `${FRIENDLY[s.token] || s.token}: ${w > 0 ? '+' : ''}${w.toFixed(2)} toward ${w > 0 ? 'spam' : 'safe'}`,
        style: `background: ${w > 0 ? `rgba(255,63,164,${a.toFixed(2)})` : `rgba(45,226,255,${(a * 0.8).toFixed(2)})`}`,
      });
    });
    $('highlight').replaceChildren(...parts);

    const max = Math.max(...r.top_words.map((w) => Math.abs(w.weight)), 1);
    $('words').replaceChildren(...r.top_words.map((w) => {
      const width = (Math.abs(w.weight) / max) * 50;
      return el('li', {}, [
        el('span', { className: 'w', textContent: (FRIENDLY[w.word] || w.word) + (w.count > 1 ? ` ×${w.count}` : ''), title: w.word }),
        el('span', { className: 'bar' }, el('i', { className: w.weight > 0 ? 'spam' : 'ham', style: `width:${width}%` })),
        el('span', { className: 'n', textContent: `${w.weight > 0 ? '+' : ''}${w.weight.toFixed(1)}` }),
      ]);
    }));
    return r;
  }

  function scan() {
    play('scan');
    const r = render(true);
    if (r) play(r.label === 'spam' ? 'spam' : 'ham');
  }

  function renderStats(m) {
    const nb = m.naive_bayes, lr = m.logistic_regression;
    const rows = [
      ['Accuracy', 'accuracy', true], ['Precision', 'precision', true], ['Recall', 'recall', true], ['F1', 'f1', true],
    ];
    const pc = (v) => `${(v * 100).toFixed(1)}%`;
    const best = (a, b, hi) => (a === b ? ['', ''] : (a > b) === hi ? ['best', ''] : ['', 'best']);
    const table = el('table');
    table.append(el('tr', {}, ['', 'NAIVE BAYES ★ IN USE', 'LOGISTIC REG.'].map((h) => el('th', { textContent: h }))));
    for (const [label, key, hi] of rows) {
      const [a, b] = best(nb[key], lr[key], hi);
      table.append(el('tr', {}, [el('td', { textContent: label }), el('td', { className: a, textContent: pc(nb[key]) }), el('td', { className: b, textContent: pc(lr[key]) })]));
    }
    for (const [label, key] of [['False alarms (safe flagged as spam)', 'fp'], ['Missed spam', 'fn']]) {
      const [a, b] = best(nb.confusion[key], lr.confusion[key], false);
      table.append(el('tr', {}, [el('td', { textContent: label }), el('td', { className: a, textContent: nb.confusion[key] }), el('td', { className: b, textContent: lr.confusion[key] })]));
    }
    $('stats').replaceChildren(
      el('div', { className: 'table-wrap' }, table),
      el('p', { textContent: `Tested on ${m.test.toLocaleString()} messages (${m.test_spam} spam) held out from training, from the ${m.dataset} (${m.unique.toLocaleString()} unique of ${m.messages.toLocaleString()} messages after removing exact duplicates). The shield in this page runs Naive Bayes: it is small enough to run in your browser and every word's effect can be shown. Logistic regression is slightly more accurate here, mainly with fewer false alarms.` }),
    );
  }

  /* ---------- events ---------- */
  for (const [label, text] of EXAMPLES) {
    $('examples').append(el('button', {
      className: 'px-btn chip', textContent: label, title: text,
      onclick: () => { $('msg').value = text; scan(); },
    }));
  }
  let timer = null;
  $('msg').addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(() => render(false), 120); });
  $('msg').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); scan(); } });
  $('scan').addEventListener('click', scan);
  $('clear').addEventListener('click', () => { $('msg').value = ''; render(false); $('msg').focus(); });
  $('sound-btn').addEventListener('click', () => {
    sound = !sound;
    localStorage.setItem('spamshield-sound', sound ? 'on' : 'off');
    syncSound();
  });

  syncSound();
  reset();
  NB.loadModel('model/model.json').then((m) => {
    model = m;
    renderStats(m.metrics);
    render(false);
  }).catch((err) => {
    $('status').textContent = `Could not load the model (${err.message}). Serve the web folder over HTTP, e.g. "python -m http.server" inside web/.`;
    $('status').className = 'error';
    $('stats').textContent = 'Model not loaded.';
  });
})();
