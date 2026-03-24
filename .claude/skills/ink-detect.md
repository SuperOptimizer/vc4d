---
name: ink-detect
description: Run ink detection on a segment to find ancient text. Submits ML inference job and visualizes results.
user_invocable: true
---

# /ink-detect — Detect ink on a scroll segment

When the user invokes `/ink-detect`, do the following:

1. **Check server and models**:
```bash
curl -s http://localhost:3333/api/v1/health
curl -s http://localhost:3333/api/v1/models
```

2. **List segments** to find candidates:
```bash
curl -s http://localhost:3333/api/v1/volumes/{vol_id}/segments | python3 -m json.tool
```

3. **Submit ink detection job**:
```bash
curl -s -X POST http://localhost:3333/api/v1/inference/ink \
  -H 'Content-Type: application/json' \
  -d '{"model_id":"{model}","volume_id":"{vol}","segment_id":"{seg}","params":{}}'
```

4. **Poll job status** until complete:
```bash
curl -s http://localhost:3333/api/v1/jobs/{job_id}
```

5. **Render the result** — the ink probability overlay on top of the surface texture:
```bash
curl -s -X POST http://localhost:3333/api/v1/render/surface \
  -H 'Content-Type: application/json' \
  -d '{"volume_id":"{vol}","segment_id":"{seg}","composite_method":"mean"}' \
  -o /tmp/ink_result.png
```

6. **Display** the result and report confidence scores

If no ML model is registered, inform the user they need to:
- Start the vesuvius ink detection service: `python vesuvius/src/vesuvius/ink_detection_service.py`
- Register it: `curl -X POST http://localhost:3333/api/v1/models -d '{"name":"ink-v1","model_type":"ink_detection","endpoint":"http://localhost:8765"}'`
