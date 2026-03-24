export interface VolumeInfo {
  id: string;
  name: string;
  dtype: string;
  shape: [number, number, number];
  chunk_shape: [number, number, number];
  num_levels: number;
  voxel_size: number;
}

export interface SegmentInfo {
  id: string;
  volume_id: string;
  name: string;
  status: string;
  author: string | null;
  rows: number | null;
  cols: number | null;
}

export type Tool = 'pan' | 'wl' | 'zoom';
