---
name: analyze-coverage
description: Analyze segmentation coverage of a scroll — identify unsegmented regions and prioritize work.
user_invocable: true
---

# /analyze-coverage — Analyze scroll segmentation coverage

## Step 1: Get coverage data
```bash
curl -s http://localhost:3333/api/v1/volumes/{vol}/coverage | python3 -m json.tool
```

## Step 2: List all segments with status
```bash
curl -s http://localhost:3333/api/v1/volumes/{vol}/segments | python3 -c "
import json,sys
segs = json.load(sys.stdin)
for s in segs:
    print(f\"{s['id']}: {s['name']} [{s['status']}] by {s.get('author','?')}\")
print(f'Total: {len(segs)} segments')
"
```

## Step 3: Identify gaps
Compare total z-range with segmented z-ranges. Report:
- Total slices in volume
- Number of segmented slices
- Coverage percentage
- Largest unsegmented gap (z-range)
- Recommended next regions to segment

## Step 4: Quality assessment
For each segment, check:
- Status (draft segments need review)
- Whether it has an approval mask
- Surface metrics (area, completeness)
```bash
curl -s -X POST http://localhost:3333/mcp/tools/call \
  -H 'Content-Type: application/json' \
  -d '{"name":"vc4d_compute_metrics","arguments":{"segment_id":"{sid}"}}'
```

## Step 5: Generate report
Produce a summary like:
```
Scroll Coverage Report
======================
Volume: scroll5.zarr (21000 slices)
Segmented: 3500 slices (16.7%)
Segments: 12 (8 draft, 3 approved, 1 canonical)

Top gaps:
  z=0-2000: unsegmented (2000 slices)
  z=5000-8000: unsegmented (3000 slices)
  z=15000-21000: unsegmented (6000 slices)

Recommendation: Start with z=5000-8000 (mid-scroll, likely good layer separation)
```
