---
name: browse-scroll
description: Browse a scroll volume — view slices, navigate, adjust window/level, explore the 3D structure.
user_invocable: true
---

# /browse-scroll — Browse a scroll volume interactively

When the user invokes `/browse-scroll`:

## Step 1: Connect and list volumes
```bash
curl -s http://localhost:3333/api/v1/volumes | python3 -c "
import json,sys
for v in json.load(sys.stdin):
    print(f\"{v['id']}: {v['shape'][0]}z x {v['shape'][1]}y x {v['shape'][2]}x, {v['num_levels']} levels, {v['dtype']}\")
"
```

## Step 2: Render overview slices
For the selected volume, render 5 evenly-spaced slices to give an overview:
```bash
VOL=scroll5_dot.zarr
for z in 50 150 250 350 450; do
  curl -s -X POST http://localhost:3333/api/v1/render/slice \
    -H 'Content-Type: application/json' \
    -d "{\"volume_id\":\"$VOL\",\"z\":$z,\"level\":0}" \
    -o /tmp/browse_z${z}.png
done
```

Display each slice using the Read tool so the user can see the scroll structure.

## Step 3: Interactive navigation
Ask the user what z-range or region they want to explore. Render slices on demand:
```bash
curl -s -X POST http://localhost:3333/api/v1/render/slice \
  -H 'Content-Type: application/json' \
  -d '{"volume_id":"...","z":...,"level":0,"window_center":128,"window_width":255}' \
  -o /tmp/slice.png
```

## Step 4: Point out interesting features
When showing slices, describe:
- Where papyrus layers are visible (concentric rings in cross-section)
- Any visible damage or deformation
- Regions where layers are well-separated (good segmentation candidates)
- Areas where layers are compressed together (difficult regions)

## Tips
- Use level 0 for the smallest volumes (scroll5_dot.zarr is only 285x210)
- Use higher levels (3-5) for large volumes to get fast previews
- Adjust window_center and window_width to see different density ranges
- The web viewer at http://localhost:8080 offers real-time interaction
