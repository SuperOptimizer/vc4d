---
name: quality-review
description: AI-powered quality review of segmentation work. Checks surface geometry, coverage, approval status, and generates a report.
user_invocable: true
---

# /quality-review — Review segmentation quality

Perform a comprehensive quality review of all segments in a volume:

## Step 1: Gather data
```bash
VOL_ID="${1:-scroll5_dot.zarr}"
SERVER="http://localhost:3333"

# Get all segments
SEGMENTS=$(curl -s "$SERVER/api/v1/volumes/$VOL_ID/segments")
echo "$SEGMENTS" | python3 -m json.tool

# Get coverage
curl -s "$SERVER/api/v1/volumes/$VOL_ID/coverage" | python3 -m json.tool
```

## Step 2: For each segment, compute metrics
```bash
for SID in $(echo "$SEGMENTS" | python3 -c "import json,sys; [print(s['id']) for s in json.load(sys.stdin)]"); do
  echo "=== Segment: $SID ==="
  curl -s -X POST "$SERVER/mcp/tools/call" \
    -H 'Content-Type: application/json' \
    -d "{\"name\":\"vc4d_compute_metrics\",\"arguments\":{\"segment_id\":\"$SID\"}}"
  echo
done
```

## Step 3: Render and visually inspect
For segments with concerning metrics, render the surface and inspect:
```bash
curl -s -X POST "$SERVER/api/v1/render/surface" \
  -H 'Content-Type: application/json' \
  -d "{\"volume_id\":\"$VOL_ID\",\"segment_id\":\"$SID\"}" \
  -o /tmp/review_${SID}.png
```

## Step 4: Generate report
Produce a quality report covering:
- Total segments, by status (draft/in_review/approved/canonical)
- Coverage percentage and gap analysis
- Per-segment quality scores (smoothness, regularity, completeness)
- Segments flagged for attention (low quality, incomplete, stale drafts)
- Recommended actions (approve, rework, delete)

Format as markdown with tables and render any images inline.
