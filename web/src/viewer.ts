import type { Tool } from './types';

export type SliceChangeCallback = (z: number) => void;
export type WLChangeCallback = (center: number, width: number) => void;

export class SliceViewer {
  private ctx: CanvasRenderingContext2D;
  private currentImage: ImageBitmap | null = null;
  private zoom = 1;
  private panX = 0;
  private panY = 0;

  // W/L state
  windowCenter = 32767.5;
  windowWidth = 65535.0;

  // Active tool
  private tool: Tool = 'pan';

  // Callbacks wired by main
  onSliceChange: SliceChangeCallback | null = null;
  onWLChange: WLChangeCallback | null = null;

  // Current slice for keyboard nav
  private _z = 0;
  private _maxZ = 0;

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext('2d')!;
    this.setupEvents();
    this.resize();
    window.addEventListener('resize', () => this.resize());
  }

  setTool(t: Tool) {
    this.tool = t;
    this.canvas.className = `tool-${t}`;
  }

  setSliceRange(z: number, maxZ: number) {
    this._z = z;
    this._maxZ = maxZ;
  }

  setWindowLevel(center: number, width: number) {
    this.windowCenter = center;
    this.windowWidth = width;
  }

  async loadImage(blob: Blob) {
    this.currentImage = await createImageBitmap(blob);
    this.render();
  }

  render() {
    const { ctx, canvas, currentImage, zoom, panX, panY } = this;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!currentImage) return;

    const w = currentImage.width * zoom;
    const h = currentImage.height * zoom;
    const x = (canvas.width - w) / 2 + panX;
    const y = (canvas.height - h) / 2 + panY;
    ctx.drawImage(currentImage, x, y, w, h);
  }

  resetView() {
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this.render();
  }

  private setupEvents() {
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener('mousedown', (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });

    this.canvas.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      if (this.tool === 'pan') {
        this.panX += dx;
        this.panY += dy;
        this.render();
      } else if (this.tool === 'wl') {
        // Horizontal drag → window width, vertical → window center
        this.windowWidth = Math.max(1, this.windowWidth + dx * 256);
        this.windowCenter = this.windowCenter - dy * 128;
        this.onWLChange?.(this.windowCenter, this.windowWidth);
      } else if (this.tool === 'zoom') {
        const factor = dy < 0 ? 1.02 : 0.98;
        this.zoom = Math.max(0.05, Math.min(40, this.zoom * factor));
        this.render();
      }
    });

    this.canvas.addEventListener('mouseup', () => { dragging = false; });
    this.canvas.addEventListener('mouseleave', () => { dragging = false; });

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.ctrlKey || this.tool === 'zoom') {
        // Zoom around cursor
        const rect = this.canvas.getBoundingClientRect();
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        const factor = e.deltaY > 0 ? 0.9 : 1.1;
        const prevZoom = this.zoom;
        this.zoom = Math.max(0.05, Math.min(40, this.zoom * factor));
        // Adjust pan so cursor stays fixed
        const scale = this.zoom / prevZoom;
        this.panX = cx - scale * (cx - this.panX);
        this.panY = cy - scale * (cy - this.panY);
        this.render();
      } else {
        // Slice navigation
        const step = e.deltaY > 0 ? 1 : -1;
        const newZ = Math.max(0, Math.min(this._maxZ, this._z + step));
        if (newZ !== this._z) {
          this._z = newZ;
          this.onSliceChange?.(newZ);
        }
      }
    }, { passive: false });

    window.addEventListener('keydown', (e) => {
      // Don't steal keys when focus is in an input
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;

      if (e.key === 'j' || e.key === 'ArrowDown') {
        e.preventDefault();
        const newZ = Math.min(this._maxZ, this._z + 1);
        if (newZ !== this._z) { this._z = newZ; this.onSliceChange?.(newZ); }
      } else if (e.key === 'k' || e.key === 'ArrowUp') {
        e.preventDefault();
        const newZ = Math.max(0, this._z - 1);
        if (newZ !== this._z) { this._z = newZ; this.onSliceChange?.(newZ); }
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this.panX -= 20; this.render();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this.panX += 20; this.render();
      } else if (e.key === 'r' || e.key === '0') {
        this.resetView();
      } else if (e.key === '1') {
        this.setTool('pan');
      } else if (e.key === '2') {
        this.setTool('wl');
      } else if (e.key === '3') {
        this.setTool('zoom');
      }
    });
  }

  private resize() {
    const parent = this.canvas.parentElement!;
    this.canvas.width = parent.clientWidth;
    this.canvas.height = parent.clientHeight;
    this.render();
  }
}
