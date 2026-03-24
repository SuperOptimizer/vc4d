---
name: render
description: Render a scroll slice and display it. Quick way to visualize volume data.
user_invocable: true
---

# /render — Render a scroll slice

Usage: `/render [volume] [z] [level]`

```bash
cd /home/forrest/CLionProjects/villa/vc4d

# Parse args (defaults: first available volume, middle slice, auto level)
VOL="${1:-scroll5_dot.zarr}"
ZARR_PATH="/home/forrest/.cache/vc4d/$VOL"

# Get volume info
INFO=$(target/debug/vc4d-cli info "$ZARR_PATH" 2>&1)
echo "$INFO"

# Extract shape
TOTAL_Z=$(echo "$INFO" | grep shape | sed 's/.*: \([0-9]*\)z.*/\1/')
Z="${2:-$((TOTAL_Z / 2))}"
LEVEL="${3:-0}"

# Render
OUTPUT="/tmp/vc4d_render_z${Z}_l${LEVEL}.png"
target/debug/vc4d-cli slice "$ZARR_PATH" --z "$Z" --level "$LEVEL" -o "$OUTPUT" 2>&1
echo "Rendered to $OUTPUT"
```

Then use the Read tool to display the PNG image.
