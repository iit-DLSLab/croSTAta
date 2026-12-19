// Interactive viewer of STA's state-transition scores along a rollout.
// Assets are produced by tools/build_attention_assets.py into static/attention/.
(function () {
  const BASE = 'static/attention/';
  const BASE_FPS = 4;          // playback speed at 1x, in policy steps per second
  const PRELOAD_CONCURRENCY = 6;

  const el = (id) => document.getElementById(id);
  const pad = (i) => String(i).padStart(3, '0');

  const state = { manifest: null, task: null, frame: 0, layer: 'all', playing: false, speed: 1, timer: null, loadToken: 0 };
  const cache = new Map();     // url -> HTMLImageElement (kept so the browser keeps them decoded)

  const urls = (task, i) => ({
    sim: `${BASE}${task.slug}/frame_${pad(i)}.webp`,
    layers: Array.from({ length: state.manifest.layers }, (_, k) => `${BASE}${task.slug}/l${k}_${pad(i)}.webp`),
  });

  function load(url) {
    if (cache.has(url)) return cache.get(url).ready;
    const img = new Image();
    img.ready = new Promise((res) => { img.onload = res; img.onerror = res; });
    img.src = url;
    cache.set(url, img);
    return img.ready;
  }

  // Preload every frame of the active task, nearest frames first, and report progress.
  async function preloadTask(task) {
    const token = ++state.loadToken;
    const order = [];
    for (let d = 0; d < task.frames; d++) {
      const i = (state.frame + d) % task.frames;
      const u = urls(task, i);
      order.push(u.sim, ...u.layers);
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

  function buildLayerColumn() {
    const col = el('layer-col');
    col.innerHTML = '';
    const ks = state.layer === 'all' ? [...Array(state.manifest.layers).keys()] : [state.layer];
    for (const k of ks) {
      const panel = document.createElement('div');
      panel.className = 'layer-panel';
      panel.innerHTML = `<div class="layer-label">Layer ${k + 1}</div><img alt="Layer ${k + 1} state-transition scores" data-layer="${k}">`;
      col.appendChild(panel);
    }
    el('viewer-body').className = `columns viewer-body ${state.layer === 'all' ? 'all' : 'single'}`;
  }

  function render() {
    const task = state.task;
    const u = urls(task, state.frame);
    el('sim-img').src = u.sim;
    el('layer-col').querySelectorAll('img[data-layer]').forEach((img) => {
      img.src = u.layers[Number(img.dataset.layer)];
    });
    el('slider').value = state.frame;
    el('frame-counter').textContent = `step ${state.frame} / ${task.frames - 1}`;
    el('sim-badge').textContent = `${task.name} · step ${state.frame}`;
  }

  function setFrame(i) {
    const n = state.task.frames;
    state.frame = ((i % n) + n) % n;
    render();
  }

  function setPlaying(on) {
    state.playing = on;
    el('icon-play').className = on ? 'fas fa-pause' : 'fas fa-play';
    clearInterval(state.timer);
    if (on) state.timer = setInterval(() => setFrame(state.frame + 1), 1000 / (BASE_FPS * state.speed));
  }

  function selectTask(slug) {
    state.task = state.manifest.tasks.find((t) => t.slug === slug);
    state.frame = 0;
    el('slider').max = state.task.frames - 1;
    el('task-tabs').querySelectorAll('li').forEach((li) => li.classList.toggle('is-active', li.dataset.slug === slug));
    render();
    preloadTask(state.task);
  }

  function selectLayer(layer) {
    state.layer = layer;
    el('layer-buttons').querySelectorAll('.button').forEach((b) => b.classList.toggle('is-selected', b.dataset.layer === String(layer)));
    buildLayerColumn();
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

    const lb = el('layer-buttons');
    const options = [...Array(state.manifest.layers).keys()].map((k) => [k, `L${k + 1}`]).concat([['all', 'All layers']]);
    for (const [val, label] of options) {
      const b = document.createElement('button');
      b.className = 'button is-small';
      b.dataset.layer = String(val);
      b.textContent = label;
      b.addEventListener('click', () => selectLayer(val));
      lb.appendChild(b);
    }

    el('slider').addEventListener('input', (e) => { setPlaying(false); setFrame(Number(e.target.value)); });
    el('btn-play').addEventListener('click', () => setPlaying(!state.playing));
    el('btn-prev').addEventListener('click', () => { setPlaying(false); setFrame(state.frame - 1); });
    el('btn-next').addEventListener('click', () => { setPlaying(false); setFrame(state.frame + 1); });
    el('speed').addEventListener('change', (e) => { state.speed = Number(e.target.value); if (state.playing) setPlaying(true); });

    // Keyboard shortcuts only while the viewer is on screen, and not while typing in a control.
    let visible = false;
    new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; }, { threshold: 0.25 }).observe(el('viewer-root'));
    document.addEventListener('keydown', (e) => {
      if (!visible || e.target.matches('input, select, textarea')) return;
      if (e.key === 'ArrowRight') { setPlaying(false); setFrame(state.frame + 1); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { setPlaying(false); setFrame(state.frame - 1); e.preventDefault(); }
      else if (e.key === ' ') { setPlaying(!state.playing); e.preventDefault(); }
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
    selectLayer('all');
    selectTask(state.manifest.tasks[0].slug);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
