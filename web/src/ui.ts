import type { Vc4dClient } from './client';
import type { SliceViewer } from './viewer';
import type { VolumeInfo, SegmentInfo, Tool } from './types';

function el<T extends HTMLElement>(id: string) {
  return document.getElementById(id) as T;
}

function make(tag: string, attrs: Record<string, string> = {}, text?: string): HTMLElement {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Build the sidebar + status bar DOM and wire all controls. */
export function setupUI(
  client: Vc4dClient,
  viewer: SliceViewer,
  volumes: VolumeInfo[],
  onVolumeSelect: (vol: VolumeInfo) => Promise<void>,
  onRenderRequest: () => void,
) {
  buildDOM();
  populateVolumes(volumes);
  wireControls(client, viewer, onVolumeSelect, onRenderRequest);
}

// ── DOM construction ──────────────────────────────────────────────────────

function buildDOM() {
  const app = document.getElementById('app')!;
  app.innerHTML = '';

  // Sidebar
  const sidebar = make('div', { id: 'sidebar' });
  sidebar.innerHTML = `
    <div class="sidebar-section">
      <h3>Connection</h3>
      <label for="server-url">Server URL</label>
      <input type="text" id="server-url" value="http://localhost:3333" />
      <button id="btn-connect" class="primary" style="width:100%">Connect</button>
    </div>

    <div class="sidebar-section">
      <h3>Volume</h3>
      <label for="volume-select">Volume</label>
      <select id="volume-select"><option value="">— select —</option></select>
      <div class="row">
        <label for="level-select">Level</label>
        <select id="level-select" style="flex:1;margin-bottom:0"></select>
      </div>
    </div>

    <div class="sidebar-section">
      <h3>Slice</h3>
      <div class="row">
        <label>Z</label>
        <input type="range" id="slice-slider" min="0" max="0" value="0" />
        <input type="number" id="slice-num" min="0" max="0" value="0" style="width:60px;margin-bottom:0" />
      </div>
    </div>

    <div class="sidebar-section">
      <h3>Window / Level</h3>
      <div class="row">
        <label>Center</label>
        <input type="range" id="wc-slider" min="0" max="65535" value="32767" />
        <span class="val" id="wc-val">32768</span>
      </div>
      <div class="row">
        <label>Width</label>
        <input type="range" id="ww-slider" min="1" max="65535" value="65535" />
        <span class="val" id="ww-val">65535</span>
      </div>
    </div>

    <div class="sidebar-section">
      <h3>Tools <span style="color:#444;font-size:10px;margin-left:4px">[1] [2] [3]</span></h3>
      <div class="btn-group">
        <button id="btn-pan" class="active" title="Pan [1]">Pan</button>
        <button id="btn-wl"  title="Window/Level [2]">W/L</button>
        <button id="btn-zoom" title="Zoom [3]">Zoom</button>
      </div>
      <button id="btn-reset" style="width:100%" title="Reset view [r]">Reset View</button>
    </div>

    <div class="sidebar-section" style="flex:1;overflow:hidden;display:flex;flex-direction:column">
      <h3>Segments</h3>
      <ul id="segment-list"></ul>
    </div>
  `;

  // Viewer area
  const viewer = make('div', { id: 'viewer' });
  const canvas = make('canvas', { id: 'canvas', class: 'tool-pan' });
  const statusBar = make('div', { id: 'status-bar' });
  statusBar.innerHTML = `
    <div class="status-item"><span class="label">Z:</span><span class="value" id="st-z">—</span></div>
    <div class="status-item"><span class="label">Level:</span><span class="value" id="st-level">—</span></div>
    <div class="status-item"><span class="label">WC:</span><span class="value" id="st-wc">—</span></div>
    <div class="status-item"><span class="label">WW:</span><span class="value" id="st-ww">—</span></div>
    <span id="status-msg"></span>
  `;
  viewer.appendChild(canvas);
  viewer.appendChild(statusBar);

  app.appendChild(sidebar);
  app.appendChild(viewer);
}

// ── Volume selector ───────────────────────────────────────────────────────

function populateVolumes(volumes: VolumeInfo[]) {
  const sel = el<HTMLSelectElement>('volume-select');
  for (const v of volumes) {
    const opt = document.createElement('option');
    opt.value = v.id;
    opt.textContent = v.name || v.id;
    sel.appendChild(opt);
  }
}

// ── Control wiring ────────────────────────────────────────────────────────

function wireControls(
  client: Vc4dClient,
  viewer: SliceViewer,
  onVolumeSelect: (vol: VolumeInfo) => Promise<void>,
  onRenderRequest: () => void,
) {
  // Connect button — update client baseUrl and reload volumes
  el('btn-connect').addEventListener('click', async () => {
    const url = (el<HTMLInputElement>('server-url').value).replace(/\/$/, '');
    client.baseUrl = `${url}/api/v1`;
    setStatus('Connecting…');
    try {
      const volumes = await client.listVolumes();
      const sel = el<HTMLSelectElement>('volume-select');
      // Clear and repopulate
      sel.innerHTML = '<option value="">— select —</option>';
      for (const v of volumes) {
        const opt = document.createElement('option');
        opt.value = v.id;
        opt.textContent = v.name || v.id;
        sel.appendChild(opt);
      }
      setStatus(`Connected — ${volumes.length} volumes`);
    } catch (e) {
      setStatus(`Connection failed: ${e}`);
    }
  });

  // Volume selection
  el<HTMLSelectElement>('volume-select').addEventListener('change', async (e) => {
    const id = (e.target as HTMLSelectElement).value;
    if (!id) return;
    setStatus('Loading volume…');
    try {
      const info = await client.getVolumeInfo(id);
      await onVolumeSelect(info);
    } catch (err) {
      setStatus(`Error: ${err}`);
    }
  });

  // Level selector
  el<HTMLSelectElement>('level-select').addEventListener('change', () => onRenderRequest());

  // Slice slider ↔ number input (both call onRenderRequest)
  const sliceSlider = el<HTMLInputElement>('slice-slider');
  const sliceNum    = el<HTMLInputElement>('slice-num');

  sliceSlider.addEventListener('input', () => {
    sliceNum.value = sliceSlider.value;
    syncStatusZ(Number(sliceSlider.value));
    onRenderRequest();
  });
  sliceNum.addEventListener('change', () => {
    sliceSlider.value = sliceNum.value;
    syncStatusZ(Number(sliceNum.value));
    onRenderRequest();
  });

  // W/L sliders
  const wcSlider = el<HTMLInputElement>('wc-slider');
  const wwSlider = el<HTMLInputElement>('ww-slider');

  wcSlider.addEventListener('input', () => {
    el('wc-val').textContent = wcSlider.value;
    el('st-wc').textContent = wcSlider.value;
    viewer.setWindowLevel(Number(wcSlider.value), Number(wwSlider.value));
    onRenderRequest();
  });
  wwSlider.addEventListener('input', () => {
    el('ww-val').textContent = wwSlider.value;
    el('st-ww').textContent = wwSlider.value;
    viewer.setWindowLevel(Number(wcSlider.value), Number(wwSlider.value));
    onRenderRequest();
  });

  // Viewer W/L drag callback updates sliders
  viewer.onWLChange = (center, width) => {
    const wc = Math.round(center);
    const ww = Math.max(1, Math.round(width));
    wcSlider.value = String(wc);
    wwSlider.value = String(Math.min(ww, Number(wwSlider.max)));
    el('wc-val').textContent = String(wc);
    el('ww-val').textContent = String(ww);
    el('st-wc').textContent = String(wc);
    el('st-ww').textContent = String(ww);
    onRenderRequest();
  };

  // Viewer slice change (keyboard/wheel) updates sliders
  viewer.onSliceChange = (z) => {
    sliceSlider.value = String(z);
    sliceNum.value = String(z);
    syncStatusZ(z);
    onRenderRequest();
  };

  // Tool buttons
  function activateTool(t: Tool) {
    viewer.setTool(t);
    el('btn-pan').classList.toggle('active', t === 'pan');
    el('btn-wl').classList.toggle('active', t === 'wl');
    el('btn-zoom').classList.toggle('active', t === 'zoom');
  }
  el('btn-pan').addEventListener('click', () => activateTool('pan'));
  el('btn-wl').addEventListener('click', () => activateTool('wl'));
  el('btn-zoom').addEventListener('click', () => activateTool('zoom'));
  el('btn-reset').addEventListener('click', () => viewer.resetView());
}

// ── Public helpers called from main ──────────────────────────────────────

/** Configure slice range after a volume is selected. */
export function setSliceRange(maxZ: number, currentZ: number) {
  const slider = el<HTMLInputElement>('slice-slider');
  const num    = el<HTMLInputElement>('slice-num');
  slider.max = String(maxZ);
  slider.value = String(currentZ);
  num.max = String(maxZ);
  num.value = String(currentZ);
  syncStatusZ(currentZ);
}

/** Configure W/L range and defaults based on volume dtype. */
export function setWLRange(center: number, width: number) {
  const wcSlider = el<HTMLInputElement>('wc-slider');
  const wwSlider = el<HTMLInputElement>('ww-slider');
  const max = center * 2 + width;
  wcSlider.max = String(Math.round(max));
  wwSlider.max = String(Math.round(max));
  wcSlider.value = String(Math.round(center));
  wwSlider.value = String(Math.round(width));
  el('wc-val').textContent = String(Math.round(center));
  el('ww-val').textContent = String(Math.round(width));
  el('st-wc').textContent = String(Math.round(center));
  el('st-ww').textContent = String(Math.round(width));
}

/** Populate the level selector for the current volume. */
export function setLevels(numLevels: number, currentLevel: number) {
  const sel = el<HTMLSelectElement>('level-select');
  sel.innerHTML = '';
  for (let i = 0; i < numLevels; i++) {
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = `${i} (${numLevels - 1 - i === 0 ? 'full' : `1/${1 << (numLevels - 1 - i)}x`})`;
    if (i === currentLevel) opt.selected = true;
    sel.appendChild(opt);
  }
  el('st-level').textContent = String(currentLevel);
}

export function getLevel(): number {
  return Number(el<HTMLSelectElement>('level-select').value);
}

export function getSliceZ(): number {
  return Number(el<HTMLInputElement>('slice-slider').value);
}

/** Update the segment list panel. */
export function setSegments(segments: SegmentInfo[]) {
  const list = el('segment-list');
  list.innerHTML = '';
  if (segments.length === 0) {
    list.appendChild(make('li', {}, 'No segments'));
    return;
  }
  for (const seg of segments) {
    const li = document.createElement('li');
    li.dataset['id'] = seg.id;
    li.innerHTML = `<span class="seg-name">${seg.name || seg.id}</span><span class="seg-status">${seg.status}</span>`;
    list.appendChild(li);
  }
}

export function setStatus(msg: string) {
  const el2 = document.getElementById('status-msg');
  if (el2) el2.textContent = msg;
}

function syncStatusZ(z: number) {
  const st = document.getElementById('st-z');
  if (st) st.textContent = String(z);
}
