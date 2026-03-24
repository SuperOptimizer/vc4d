import './style.css';
import { Vc4dClient } from './client';
import { SliceViewer } from './viewer';
import { setupUI, setSliceRange, setWLRange, setLevels, setSegments, setStatus, getLevel, getSliceZ } from './ui';
import type { VolumeInfo } from './types';

// W/L defaults by dtype
function defaultWL(dtype: string): [number, number] {
  switch (dtype) {
    case 'uint8':   return [127.5,     255.0];
    case 'uint16':  return [32767.5,   65535.0];
    case 'uint32':  return [2147483647.5, 4294967295.0];
    case 'int8':    return [0.0,       255.0];
    case 'int16':   return [0.0,       65535.0];
    default:        return [32767.5,   65535.0];
  }
}

let client = new Vc4dClient('/api/v1');
let viewer: SliceViewer;
let currentVol: VolumeInfo | null = null;
let renderPending = false;
let renderTimer = 0;

/** Debounced render — coalesces rapid changes into one request. */
function scheduleRender() {
  if (renderPending) return;
  renderPending = true;
  renderTimer = window.setTimeout(doRender, 50);
}

async function doRender() {
  renderPending = false;
  clearTimeout(renderTimer);
  if (!currentVol) return;

  const z     = getSliceZ();
  const level = getLevel();
  const wc    = viewer.windowCenter;
  const ww    = viewer.windowWidth;

  setStatus('Loading…');
  try {
    const blob = await client.renderSlice(currentVol.id, z, level, wc, ww);
    await viewer.loadImage(blob);
    setStatus('');
  } catch (e) {
    setStatus(`Render error: ${e}`);
  }
}

async function onVolumeSelect(vol: VolumeInfo) {
  currentVol = vol;

  // Configure W/L defaults
  const [wc, ww] = defaultWL(vol.dtype);
  viewer.setWindowLevel(wc, ww);
  setWLRange(wc, ww);

  // Configure slice range — use level 0 depth
  const maxZ = Math.max(0, vol.shape[0] - 1);
  const startZ = Math.floor(maxZ / 2);
  viewer.setSliceRange(startZ, maxZ);
  setSliceRange(maxZ, startZ);

  // Configure level selector
  const defaultLevel = Math.max(0, vol.num_levels - 2); // second-coarsest
  setLevels(vol.num_levels, defaultLevel);

  // Load segments
  try {
    const segs = await client.listSegments(vol.id);
    setSegments(segs);
  } catch {
    setSegments([]);
  }

  setStatus(`Volume: ${vol.name || vol.id}`);
  scheduleRender();
}

async function main() {
  // Build the full DOM first (setupUI replaces app innerHTML)
  const tempCanvas = document.createElement('canvas');
  const tempViewer = new SliceViewer(tempCanvas);

  let volumes: VolumeInfo[] = [];
  try {
    volumes = await client.listVolumes();
  } catch {
    // Server might not be running yet — show empty UI
  }

  setupUI(client, tempViewer, volumes, onVolumeSelect, scheduleRender);

  // After DOM is built, grab the real canvas
  const canvas = document.getElementById('canvas') as HTMLCanvasElement;
  viewer = new SliceViewer(canvas);
  viewer.onSliceChange = (z) => {
    // sync already done in ui.ts; just re-render
    scheduleRender();
  };
  viewer.onWLChange = (_wc, _ww) => scheduleRender();

  if (volumes.length > 0) {
    // Auto-select first volume
    const sel = document.getElementById('volume-select') as HTMLSelectElement;
    sel.value = volumes[0].id;
    await onVolumeSelect(volumes[0]);
  } else {
    setStatus(volumes.length === 0 ? 'No volumes — check server connection' : '');
  }
}

main().catch(console.error);
