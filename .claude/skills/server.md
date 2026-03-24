---
name: server
description: Start, stop, or check the vc4d server. Manages the server process and verifies connectivity.
user_invocable: true
---

# /server — Manage vc4d-server

## Start
```bash
cd /home/forrest/CLionProjects/villa/vc4d
# Kill any existing server
kill $(ps aux | grep "vc4d-server" | grep -v grep | awk '{print $2}') 2>/dev/null
sleep 1

# Build if needed
cargo build -p vc4d-server 2>&1 | tail -2

# Start server
RUST_LOG=info target/debug/vc4d-server --data /home/forrest/.cache/vc4d --port 3333 &
sleep 2

# Verify
curl -s http://localhost:3333/api/v1/health
curl -s http://localhost:3333/api/v1/volumes | python3 -c "import json,sys; vols=json.load(sys.stdin); print(f'{len(vols)} volumes registered')"
```

## Stop
```bash
kill $(ps aux | grep "vc4d-server" | grep -v grep | awk '{print $2}') 2>/dev/null
echo "Server stopped"
```

## Status
```bash
curl -s http://localhost:3333/api/v1/health 2>&1 || echo "Server not running"
ps aux | grep vc4d-server | grep -v grep | head -1
```

## Also start web client
```bash
cd /home/forrest/CLionProjects/villa/vc4d/web
python3 -m http.server 8080 --bind 0.0.0.0 &
echo "Web client at http://localhost:8080"
```
