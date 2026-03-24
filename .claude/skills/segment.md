---
name: segment
description: Auto-segment a scroll region. Grows a surface through volume data following papyrus layers.
user_invocable: true
---

# /segment — Auto-segment a scroll region

When the user invokes `/segment`, do the following:

1. **Check server**: `curl -s http://localhost:3333/api/v1/health`
2. **List volumes**: `curl -s http://localhost:3333/api/v1/volumes`
3. **Ask user** which volume and z-range to segment (or use defaults)
4. **Create a segment**:
```bash
curl -s -X POST http://localhost:3333/api/v1/volumes/{vol_id}/segments \
  -H 'Content-Type: application/json' \
  -d '{"name":"auto-seg-{timestamp}","author":"claude"}'
```
5. **Run growth** via CLI:
```bash
cd /home/forrest/CLionProjects/villa/vc4d
target/debug/vc4d-cli grow --volume {vol_path} --surface {surface_path} --steps 20 -o {output_path}
```
6. **Render result** and show to user:
```bash
target/debug/vc4d-cli render --volume {vol_path} --surface {output_path} -o /tmp/segment_result.png
```
7. **Display** the rendered image using the Read tool
8. **Report** metrics: vertex count, surface area, coverage

If growth parameters need tuning, iterate: adjust step_size, smoothness_weight, gradient_weight and re-run.
