import type { VolumeInfo, SegmentInfo } from './types';
export type { VolumeInfo, SegmentInfo };

export class Vc4dClient {
  constructor(public baseUrl: string) {}

  async listVolumes(): Promise<VolumeInfo[]> {
    const resp = await fetch(`${this.baseUrl}/volumes`);
    if (!resp.ok) throw new Error(`listVolumes: ${resp.status} ${resp.statusText}`);
    return resp.json();
  }

  async getVolumeInfo(id: string): Promise<VolumeInfo> {
    const resp = await fetch(`${this.baseUrl}/volumes/${id}/info`);
    if (!resp.ok) throw new Error(`getVolumeInfo: ${resp.status}`);
    return resp.json();
  }

  async renderSlice(
    volumeId: string,
    z: number,
    level: number,
    windowCenter: number,
    windowWidth: number,
    colormap = 'gray',
  ): Promise<Blob> {
    const resp = await fetch(`${this.baseUrl}/render/slice`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        volume_id: volumeId,
        z,
        level,
        window_center: windowCenter,
        window_width: windowWidth,
        colormap,
      }),
    });
    if (!resp.ok) throw new Error(`renderSlice: ${resp.status}`);
    return resp.blob();
  }

  async listSegments(volumeId: string): Promise<SegmentInfo[]> {
    const resp = await fetch(`${this.baseUrl}/volumes/${volumeId}/segments`);
    if (!resp.ok) throw new Error(`listSegments: ${resp.status}`);
    return resp.json();
  }

  async getThumbnail(volumeId: string): Promise<Blob> {
    const resp = await fetch(`${this.baseUrl}/volumes/${volumeId}/thumbnail`);
    if (!resp.ok) throw new Error(`getThumbnail: ${resp.status}`);
    return resp.blob();
  }
}
