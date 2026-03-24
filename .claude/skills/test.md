---
name: test
description: Run tests across the vc4d workspace. Shows pass/fail counts per crate and total.
user_invocable: true
---

# /test — Run vc4d tests

```bash
cd /home/forrest/CLionProjects/villa/vc4d
echo "Running all tests..."
for crate in vc4d-core vc4d-c3d vc4d-render vc4d-server vc4d-cli vc4d-client; do
  printf "%-12s " "$crate:"
  result=$(cargo test -p $crate 2>&1 | grep "test result" | head -1)
  echo "$result"
done
echo "==="
echo "Total LOC: $(find . -name '*.rs' -not -path './target/*' | xargs wc -l | tail -1 | awk '{print $1}')"
echo "Modules: $(grep -r 'pub mod\|^mod ' vc4d-core/src/lib.rs vc4d-c3d/src/lib.rs vc4d-render/src/lib.rs vc4d-server/src/main.rs vc4d-client/src/lib.rs 2>/dev/null | wc -l)"
```
