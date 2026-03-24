---
name: read-scroll
description: Read and transcribe text from a scroll segment. Renders the surface, identifies ink regions, and attempts character identification.
user_invocable: true
---

# /read-scroll — Read text from a scroll segment

When the user invokes `/read-scroll`, perform the full reading pipeline:

## Step 1: Render the surface texture
```bash
cd /home/forrest/CLionProjects/villa/vc4d
curl -s -X POST http://localhost:3333/api/v1/render/surface \
  -H 'Content-Type: application/json' \
  -d '{"volume_id":"{vol}","segment_id":"{seg}","composite_method":"mean","layers_front":5,"layers_behind":5}' \
  -o /tmp/surface_render.png
```

Display the rendered surface image using the Read tool.

## Step 2: Analyze the image
Look at the rendered surface for:
- Dark ink marks on lighter papyrus background
- Character shapes (Greek or Latin letters)
- Line structure (horizontal text lines)
- Damage patterns (tears, holes, discoloration)

## Step 3: Attempt transcription
Based on visible ink patterns:
- Identify individual characters or character groups
- Note confidence level for each reading (certain/probable/possible/illegible)
- Look for known word patterns in ancient Greek/Latin
- Compare with published readings if available

## Step 4: Create annotations
For each identified text region:
```bash
curl -s -X POST http://localhost:3333/api/v1/segments/{sid}/annotations \
  -H 'Content-Type: application/json' \
  -d '{
    "author": "claude",
    "transcription": "{greek_text}",
    "translation": "{english}",
    "commentary": "{notes on reading confidence and alternatives}",
    "confidence": "probable",
    "row_start": {r0}, "col_start": {c0},
    "row_end": {r1}, "col_end": {c1},
    "tags": ["auto-read"],
    "references": []
  }'
```

## Step 5: Export
```bash
curl -s http://localhost:3333/api/v1/segments/{sid}/annotations/export/tei
```

## Guidelines
- Be honest about confidence — most readings will be "possible" or "illegible"
- Note alternative readings when characters are ambiguous
- Flag regions that need human expert review
- Cross-reference with known Herculaneum papyri texts when possible
- The ink is carbon-based and appears as darker regions in CT scans
