---
name: batch-process
description: Run batch operations across multiple segments or volumes — ink detection, growth, export, metrics computation.
user_invocable: true
---

# /batch-process — Batch operations across segments

Run operations across many segments at once. Usage: `/batch-process <operation> [options]`

## Operations

### `ink-detect-all` — Run ink detection on all segments
```bash
SERVER="http://localhost:3333"
VOL_ID="${VOL_ID:-scroll5_dot.zarr}"

SEGMENTS=$(curl -s "$SERVER/api/v1/volumes/$VOL_ID/segments")
MODELS=$(curl -s "$SERVER/api/v1/models")
MODEL_ID=$(echo "$MODELS" | python3 -c "import json,sys; m=json.load(sys.stdin); print(m[0]['id'] if m else '')")

if [ -z "$MODEL_ID" ]; then
  echo "No ML models registered. Register one first."
  exit 1
fi

echo "$SEGMENTS" | python3 -c "
import json, sys, subprocess
segs = json.load(sys.stdin)
for s in segs:
    print(f\"Submitting ink detection for {s['id']}...\")
    subprocess.run(['curl', '-s', '-X', 'POST', '$SERVER/api/v1/inference/ink',
        '-H', 'Content-Type: application/json',
        '-d', json.dumps({'model_id': '$MODEL_ID', 'volume_id': '$VOL_ID', 'segment_id': s['id']})])
    print()
"
```

### `export-all` — Export all segments as tifxyz + OBJ
```bash
SEGMENTS=$(curl -s "$SERVER/api/v1/volumes/$VOL_ID/segments")
echo "$SEGMENTS" | python3 -c "
import json, sys, subprocess
for s in json.load(sys.stdin):
    sid = s['id']
    print(f'Exporting {sid}...')
    subprocess.run(['curl', '-s', f'$SERVER/api/v1/segments/{sid}/export/tifxyz', '-o', f'/tmp/export_{sid}_tifxyz.tar'])
    subprocess.run(['curl', '-s', f'$SERVER/api/v1/segments/{sid}/export/obj', '-o', f'/tmp/export_{sid}.obj'])
print('Done')
"
```

### `metrics-all` — Compute metrics for all segments
```bash
curl -s "$SERVER/api/v1/volumes/$VOL_ID/segments" | python3 -c "
import json, sys, subprocess
for s in json.load(sys.stdin):
    r = subprocess.run(['curl', '-s', '-X', 'POST', '$SERVER/mcp/tools/call',
        '-H', 'Content-Type: application/json',
        '-d', json.dumps({'name': 'vc4d_compute_metrics', 'arguments': {'segment_id': s['id']}})],
        capture_output=True, text=True)
    print(f\"{s['id']}: {r.stdout.strip()}\")
"
```

### `approve-reviewed` — Approve all segments in "in_review" status
```bash
curl -s "$SERVER/api/v1/volumes/$VOL_ID/segments" | python3 -c "
import json, sys, subprocess
for s in json.load(sys.stdin):
    if s['status'] == 'in_review':
        subprocess.run(['curl', '-s', '-X', 'PUT', f'$SERVER/api/v1/segments/{s[\"id\"]}/status',
            '-H', 'Content-Type: application/json',
            '-d', json.dumps({'status': 'approved'})])
        print(f\"Approved {s['id']}\")
"
```
