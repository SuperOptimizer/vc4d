# vc4d API Reference

Base URL: `/api/v1`
Auth: `Authorization: Bearer <token>` (all endpoints except health)
Content types: JSON for metadata, `application/octet-stream` for binary data

---

## Discovery & Catalog

### Scrolls (top-level organizational unit)
```
GET  /scrolls                              → list all scrolls
GET  /scrolls/{scroll_id}                  → scroll metadata + summary stats
POST /scrolls                              → register a new scroll
```

### Volumes (3D datasets within a scroll)
```
GET  /scrolls/{scroll_id}/volumes          → list volumes for a scroll
GET  /volumes/{id}/info                    → full volume metadata (shape, dtype, levels, voxel_size)
GET  /volumes                              → list all volumes across all scrolls
```

### Volume Data (chunk serving)
```
GET  /volumes/{id}/chunks/{level}/{z}.{y}.{x}
     → raw compressed chunk bytes
     Headers: Cache-Control: public, max-age=31536000, immutable
     Accept: application/octet-stream (raw zarr)
     Accept: application/x-c3d (C3D compressed, server transcodes on-the-fly)
     Query: ?dtype=u8|u16|f32 (optional, server converts)

GET  /volumes/{id}/slice/{axis}/{index}
     → pre-rendered 2D slice as PNG/raw
     Query: ?level=0&window_center=128&window_width=256&colormap=gray
     Accept: image/png | application/octet-stream

GET  /volumes/{id}/thumbnail
     → low-res preview image for UI catalog
```

---

## Segments (surface meshes traced through volumes)

### CRUD
```
GET    /volumes/{id}/segments              → list all segments for a volume
POST   /volumes/{id}/segments              → create new segment { name, created_by }
GET    /segments/{sid}                      → segment metadata (status, author, timestamps, bbox)
DELETE /segments/{sid}                      → delete segment (admin only)
PATCH  /segments/{sid}                      → update metadata (name, status)
```

### Surface Grid Data
```
GET  /segments/{sid}/grid                  → binary surface grid (Vec3 array)
     Accept: application/octet-stream (raw f32×3 per vertex)
     Accept: application/x-msgpack (MessagePack with metadata)
PUT  /segments/{sid}/grid                  → replace entire grid (full save)
PATCH /segments/{sid}/grid                 → apply incremental edits
     Body: MessagePack Vec<SurfaceEdit>
GET  /segments/{sid}/mask                  → approval mask (binary u8 array)
PUT  /segments/{sid}/mask                  → save approval mask
```

### Status Workflow
```
PUT  /segments/{sid}/status
     Body: { "status": "draft" | "in_review" | "approved" | "canonical" }
     Transitions: draft → in_review → approved → canonical
     Only admins can set "canonical"
```

### Collaboration
```
POST   /segments/{sid}/lock                → acquire edit lock { user_id }
DELETE /segments/{sid}/lock                → release edit lock
GET    /segments/{sid}/lock                → check lock status

POST   /segments/{sid}/fork                → fork segment { name, user_id }
     → creates new segment with forked_from reference

GET    /segments/{sid}/history             → edit history (paginated)
     Query: ?offset=0&limit=50
     → [{ id, author, timestamp, edit_summary }]

GET    /segments/{sid}/diff/{other_sid}    → diff two segments (for merge)
     → { added_vertices, removed_vertices, modified_vertices, conflicts }
POST   /segments/{sid}/merge/{other_sid}   → merge other into this (auto-resolve)
     Body: { conflict_resolution: "mine" | "theirs" | "average" }
```

### Coverage
```
GET  /volumes/{id}/coverage                → coverage map
     → which regions are segmented, by whom, segment status
     Query: ?z_range=0-1000&resolution=low|high
```

---

## Ink Detection & Overlays

### Ink Detection Jobs
```
POST /volumes/{id}/ink/detect              → submit ink detection job
     Body: { segment_id, model, params }
GET  /jobs/{job_id}                        → job status + progress
GET  /jobs/{job_id}/result                 → ink probability map (binary f32 array)
GET  /volumes/{id}/ink/models              → list available ink detection models
```

### Overlays (generic layer system)
```
GET    /volumes/{id}/overlays              → list overlays (ink, labels, custom)
POST   /volumes/{id}/overlays              → create overlay { name, type, dtype }
GET    /overlays/{oid}/chunks/{level}/{z}.{y}.{x}
       → overlay chunk data (same tiling as volume)
PUT    /overlays/{oid}/chunks/{level}/{z}.{y}.{x}
       → write overlay chunk (labels, ink probabilities)
DELETE /overlays/{oid}                     → delete overlay
```

---

## Rendering

### Server-Side Rendering (for slow clients or thumbnails)
```
POST /render/composite
     Body: { volume_id, segment_id, slice_index, params: { method, layers_front, layers_behind, lighting } }
     → rendered image (PNG or raw)

POST /render/3d
     Body: { volume_id, camera, transfer_function, segments_visible: [...] }
     → rendered 3D view (PNG)
```

### Real-Time (WebSocket)
```
WS /ws
   → bidirectional messages:

   Client → Server:
   { type: "subscribe_volume", volume_id }
   { type: "subscribe_segment", segment_id }
   { type: "viewport_update", volume_id, viewport: { level, z, y, x, width, height } }
   { type: "edit", segment_id, edits: Vec<SurfaceEdit> }
   { type: "cursor_move", position: [x, y, z] }

   Server → Client:
   { type: "prefetch_hint", chunk_keys: [...] }
   { type: "segment_updated", segment_id, by: "alice" }
   { type: "lock_changed", segment_id, locked_by: "bob" | null }
   { type: "presence", users: [{ id, name, position, viewing }] }
   { type: "edit_broadcast", segment_id, by: "alice", edits: [...] }
   { type: "job_progress", job_id, step, total }
   { type: "job_complete", job_id }
```

---

## Jobs (async compute)

### Generic Job System
```
GET    /jobs                               → list active/recent jobs
POST   /jobs                               → submit job
       Body: { type: "grow" | "flatten" | "ink_detect" | "render" | "export", params }
GET    /jobs/{id}                          → status, progress, result_url
DELETE /jobs/{id}                          → cancel job
```

### Job Types
- `grow` — segmentation growth (neural tracer, extrapolation)
- `flatten` — ABF surface flattening
- `ink_detect` — run ink detection model
- `render` — batch render slices/video
- `export` — export segment as TIFF/OBJ/PLY
- `recompress` — recompress volume with C3D at target quality

---

## Multi-Spectral / Multi-Volume

### Volume Groups
```
GET  /scrolls/{scroll_id}/volume-groups    → groups of co-registered volumes
POST /scrolls/{scroll_id}/volume-groups    → create group { name, volume_ids, registration }
GET  /volume-groups/{gid}                  → group info + registration transforms
```

Volumes in a group share a coordinate system. The client can composite
multiple volumes (multi-spectral, different energy levels) in the shader.

---

## Users & Auth

```
POST /auth/login                           → { token } (JWT)
GET  /users/me                             → current user info
GET  /users                                → list users (admin)
GET  /users/{uid}/activity                 → recent edits, segments, jobs
```

---

## Admin

```
POST /admin/discover                       → re-scan data directory for new volumes
GET  /admin/stats                          → server stats (cache, connections, db size)
POST /admin/reindex                        → rebuild DB from filesystem
```
