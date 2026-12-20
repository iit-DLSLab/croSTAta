// Interactive explorer of STA's state-transition scores along a rollout.
// Assets are produced by tools/build_attention_assets.py into static/attention/.
(function () {
  const BASE = 'static/attention/';
  const BASE_FPS = 4;          // playback speed at 1x, in policy steps per second
  const PRELOAD_CONCURRENCY = 6;

  const el = (id) => document.getElementById(id);
  const pad = (i) => String(i).padStart(3, '0');

  const state = { manifest: null, task: null, frame: 0, layer: 3, playing: false, speed: 1, timer: null, loadToken: 0 };
  const cache = new Map();     // url -> HTMLImageElement (kept so the browser keeps them decoded)

  const simUrl = (task, i) => `${BASE}${task.slug}/frame_${pad(i)}.webp`;
  const layerUrl = (task, k, i) => `${BASE}${task.slug}/l${k}_${pad(i)}.webp`;

  function load(url) {
    if (cache.has(url)) return cache.get(url).ready;
    const img = new Image();
    img.ready = new Promise((res) => { img.onload = res; img.onerror = res; });
    img.src = url;
    cache.set(url, img);
    return img.ready;
  }

  // Preload the active task: sim frames and the selected layer first, the other layers after.
  async function preloadTask() {
    const token = ++state.loadToken;
    const task = state.task;
    const order = [];
    const near = (d) => (state.frame + d) % task.frames;
    for (let d = 0; d < task.frames; d++) order.push(simUrl(task, near(d)), layerUrl(task, state.layer, near(d)));
    for (let k = 0; k < state.manifest.layers; k++) {
      if (k === state.layer) continue;
      for (let d = 0; d < task.frames; d++) order.push(layerUrl(task, k, near(d)));
    }
    const bar = el('load-progress');
    bar.classList.remove('done');
    bar.max = order.length;
    let done = 0;
    let next = 0;
    const worker = async () => {
      while (next < order.length && token === state.loadToken) {
        await load(order[next++]);
        done++;
        if (token === state.loadToken) bar.value = done;
      }
    };
    await Promise.all(Array.from({ length: PRELOAD_CONCURRENCY }, worker));
    if (token === state.loadToken) bar.classList.add('done');
  }

  function render() {
    const task = state.task;
    el('sim-img').src = simUrl(task, state.frame);
    el('layer-img').src = layerUrl(task, state.layer, state.frame);
    el('slider').value = state.frame;
    el('frame-counter').textContent = `step ${state.frame} / ${task.frames - 1}`;
    el('sim-badge').textContent = `${task.name} · step ${state.frame}`;
    el('layer-head').innerHTML = `<span class="tag-layer">Layer ${state.layer + 1}</span> ST Attention scores at step ${state.frame}`;
  }

  function setFrame(i) {
    const n = state.task.frames;
    state.frame = ((i % n) + n) % n;
    render();
  }

  function setPlaying(on) {
    state.playing = on;
    el('icon-play').className = on ? 'fas fa-pause' : 'fas fa-play';
    el('arch').classList.toggle('playing', on);
    clearInterval(state.timer);
    if (on) state.timer = setInterval(() => setFrame(state.frame + 1), 1000 / (BASE_FPS * state.speed));
  }

  function selectTask(slug) {
    state.task = state.manifest.tasks.find((t) => t.slug === slug);
    state.frame = 0;
    el('slider').max = state.task.frames - 1;
    el('task-tabs').querySelectorAll('li').forEach((li) => li.classList.toggle('is-active', li.dataset.slug === slug));
    render();
    preloadTask();
  }

  function selectLayer(k) {
    state.layer = k;
    el('arch').querySelectorAll('.layer').forEach((g) => g.classList.toggle('sel', Number(g.dataset.layer) === k));
    if (state.task) render();
  }

  function buildControls() {
    const ul = document.createElement('ul');
    for (const t of state.manifest.tasks) {
      const li = document.createElement('li');
      li.dataset.slug = t.slug;
      li.innerHTML = `<a>${t.name}</a>`;
      li.addEventListener('click', () => { setPlaying(false); selectTask(t.slug); });
      ul.appendChild(li);
    }
    el('task-tabs').appendChild(ul);

    el('arch').querySelectorAll('.layer').forEach((g) => {
      const k = Number(g.dataset.layer);
      g.addEventListener('click', () => selectLayer(k));
      g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { selectLayer(k); e.preventDefault(); e.stopPropagation(); } });
    });

    el('slider').addEventListener('input', (e) => { setPlaying(false); setFrame(Number(e.target.value)); });
    el('btn-play').addEventListener('click', () => setPlaying(!state.playing));
    el('btn-prev').addEventListener('click', () => { setPlaying(false); setFrame(state.frame - 1); });
    el('btn-next').addEventListener('click', () => { setPlaying(false); setFrame(state.frame + 1); });
    el('speed').addEventListener('change', (e) => { state.speed = Number(e.target.value); if (state.playing) setPlaying(true); });

    // Keyboard shortcuts only while the explorer is on screen, and not while typing in a control.
    let visible = false;
    new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.25 }).observe(el('viewer-root'));
    document.addEventListener('keydown', (e) => {
      if (!visible || e.target.matches('input, select, textarea')) return;
      if (e.key === 'ArrowRight') { setPlaying(false); setFrame(state.frame + 1); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { setPlaying(false); setFrame(state.frame - 1); e.preventDefault(); }
      else if (e.key === ' ') { setPlaying(!state.playing); e.preventDefault(); }
      else if (/^[1-9]$/.test(e.key) && Number(e.key) <= state.manifest.layers) { selectLayer(Number(e.key) - 1); }
    });
  }

  function initBibtexCopy() {
    const btn = el('copy-bib');
    if (!btn) return;
    btn.addEventListener('click', async () => {
      await navigator.clipboard.writeText(el('bibtex').textContent);
      const label = btn.querySelector('span:last-child');
      label.textContent = 'Copied';
      setTimeout(() => { label.textContent = 'Copy'; }, 1500);
    });
  }

  async function init() {
    initBibtexCopy();
    state.manifest = await (await fetch(BASE + 'manifest.json')).json();
    buildControls();
    selectLayer(state.manifest.layers - 1);   // last layer, as analysed in the paper
    selectTask(state.manifest.tasks[0].slug);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
