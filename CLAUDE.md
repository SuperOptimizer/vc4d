# CLAUDE.md

## Project

vc4d — complete Rust rewrite of volume-cartographer. Shared core crate compiled
to both native (server + desktop) and WASM (browser client). Server streams
volume data; client renders and handles interactive segmentation. Same codebase,
two targets, one language.

## Rust Style

Write idiomatic Rust 2024 edition. Target stable toolchain.

### Principles

- **Minimal.** Fewer lines > more abstractions. If it can be a function, don't make
  it a trait. If it can be a match arm, don't make it a visitor. Three similar lines
  beat a premature generic. Every line must earn its place.

- **Flat.** Prefer flat module trees. One level of nesting max. No `mod.rs` files —
  use `foo.rs` not `foo/mod.rs`.

- **Concrete.** Use concrete types until you have 3+ call sites that need polymorphism.
  `impl Trait` in argument position is fine. Trait objects (`dyn Trait`) only when
  dynamic dispatch is actually needed. No tower of abstraction for one implementation.

- **Data-oriented.** Prefer structs of arrays over arrays of structs for hot paths.
  Store indices, not references. Use `SlotMap` / generational indices for entity storage.

- **No magic.** Avoid proc macros except for serde derives and wgpu vertex layouts.
  No custom derive macros. No build.rs code generation. If you need code gen, write
  a separate tool.

- **Errors as enums.** Use `thiserror` for library errors. Each crate gets one error
  enum. No `anyhow` in library code — only in binaries and tests. No `.unwrap()` in
  library code outside tests.

- **No allocations on hot paths.** Cache tile rendering must not allocate per-frame.
  Use pre-allocated buffers, `SmallVec`, or arena allocation where it matters. Profile
  before optimizing — don't cargo-cult.

### Numeric Precision & Performance

These apply across ALL crates, not just C3D.

- **Adaptive precision.** No more precision than necessary, but never lose precision
  carelessly. Choose the cheapest type that preserves correctness for each operation:
  - f64 only when chaining many multiplications (DCT, long accumulation chains)
  - f32 for GPU buffers, shader uniforms, single-step math, most coordinate math
  - f16 for network transfer and GPU storage where 10-bit mantissa suffices
  - Integer types preserved exactly through round-trips (no silent truncation)
  - When converting between types, always round correctly: integers use
    round-half-away-from-zero, floats use round-half-to-even
  - Never upcast "just to be safe" — analyze the error propagation and pick the
    minimum precision that keeps error below 0.5 ULP at the output type

- **Datatype-generic.** Core algorithms work across u8, u16, u32, i8, i16, i32, f32.
  Use traits to abstract over element types. Store the original dtype in headers/metadata
  so data round-trips without precision loss.

- **Fast by default.** Every data path should be:
  - GPU-accelerated where parallel (DCT, compositing, rendering, interpolation)
  - Multithreaded via rayon where CPU-bound (batch compression, chunk prefetch)
  - Async/streaming where I/O-bound (chunk fetching, network, disk)
  - Zero-copy where possible (`&[T]` inputs, staging buffers, mmap)
  - Feature-gated: `gpu`, `parallel`, `async` features — core stays sync + portable

- **Progressive rendering.** Never block the user. Every visual operation must:
  - Show something immediately (coarsest pyramid level, blurred placeholder)
  - Refine progressively as higher-resolution data arrives
  - Interpolate smoothly between LOD transitions (no popping)
  - Cancel in-flight work when the viewport moves (don't waste bandwidth)

- **Adaptive resource management.** The system should automatically tune itself:
  - RAM budget: configurable cache size, evict when approaching limit
  - GPU budget: track VRAM usage, reduce texture resolution when low
  - CPU budget: reduce rayon thread count on battery/low-power mode
  - Network budget: adaptive prefetch based on measured bandwidth/RTT
  - Low-power mode: reduce framerate to 30fps, disable prefetch, use coarser LOD
  - All budgets are runtime-configurable, not compile-time

- **Processing pipeline.** Volume data flows through composable stages:
  - **Preprocessing** (server-side or cached): denoise, normalize, edge enhance,
    histogram equalization — applied once, stored as overlay volumes
  - **Sampling**: nearest/trilinear/tricubic interpolation per user preference
  - **Compositing**: multi-layer along normals (mean/max/min/alpha/Beer-Lambert)
  - **Post-processing** (GPU shader): brightness/contrast, sharpen, colormap,
    edge overlay, curvature visualization — applied per-frame, configurable
  - Each stage is optional and independently configurable

- **Workspace reuse.** Hot-path functions accept a `&mut Workspace` to amortize
  allocations. Use `thread_local!` workspaces for parallel batch operations.
  Allocate once, reuse forever.

- **`#[inline(always)]`** on leaf math functions (dot products, interpolation kernels,
  Gaussian falloff) so the compiler can auto-vectorize. Keep these functions small
  and branchless.

- **SIMD strategy.** Write scalar code that auto-vectorizes first. Then optimize:
  1. Scalar loop with `#[inline(always)]` — compiler handles AVX2/NEON via `-C target-cpu=native`
  2. `std::simd` (portable SIMD) when stable — one impl covers all architectures
  3. `std::arch` intrinsics only for proven hot spots where auto-vec fails
  4. wgpu compute shaders for batch-parallel work (DCT, compositing, interpolation)
  - Structure data for SIMD: contiguous arrays, SoA layout, aligned to 32/64 bytes
  - Avoid branches in inner loops — use `select`/conditional moves instead
  - Benchmark before and after — don't add SIMD that doesn't measurably help

### User Experience — First Class

vc4d is for annotators — people who spend hours tracing surfaces through scroll
volumes. Every millisecond of latency and every UI friction point costs them.
The annotator experience is THE product. Everything else is infrastructure.

- **Instant response.** Pan, zoom, window/level changes must be <16ms. No frame
  drops during interaction. If data isn't ready, show what you have (coarse LOD)
  and refine — never show a spinner where a blurry preview could go.

- **Smooth transitions.** LOD changes crossfade, not pop. Zoom interpolates
  between pyramid levels. Surface edits preview in real-time before commit.

- **Undo is instant.** Edits are data (SurfaceEdit values). Undo = pop the stack
  and re-render. No recomputation, no server round-trip for undo.

- **Works offline.** Once chunks are cached locally (IndexedDB in browser, disk
  cache on native), the viewer works without a network connection. Cache
  aggressively, invalidate lazily.

- **Keyboard-driven.** Power users live on the keyboard. Every tool, every action
  has a shortcut. Tool switching is a single key, not a menu dive.

- **User-configurable everything.** Keybindings, colormaps, default window/level,
  brush radius, UI layout, panel visibility — all persisted in a JSON settings file
  (localStorage in browser, `~/.config/vc4d/settings.json` on native). Sensible
  defaults that work out of the box, but power users can customize every detail.

- **Human-first design.** Every interaction should reduce frustration:
  - Undo should ALWAYS work — never leave the user in a state they can't reverse
  - Errors show actionable messages ("chunk not loaded yet, try again" not "Error 500")
  - Loading states show progress (bytes fetched, % complete), not spinners
  - Destructive actions (delete segment, overwrite) require explicit confirmation
  - Autosave every 30 seconds — never lose more than 30 seconds of work
  - Session recovery: if the browser tab crashes, reopen and resume from autosave
  - Tooltips on every button explaining what it does and its keyboard shortcut
  - Visual feedback for every action (brush stroke preview, selection highlight)

- **Zero install for web.** Open URL, start annotating. No plugins, no WASM
  loading screens longer than 2 seconds, no "please wait while we initialize."

- **Offline mode.** The client works without a network connection once data is
  cached. IndexedDB stores chunks and surface grids locally. Edits are queued
  and synced when connectivity returns. The DB on the server is the single
  source of truth — offline edits merge on reconnect with conflict detection.

- **Adaptive bandwidth.** The client measures RTT and throughput continuously.
  On slow/high-ping/mobile connections:
  - Request coarser pyramid levels (less data per tile)
  - Reduce prefetch radius
  - Lower progressive bitstream truncation point (partial C4D decode)
  - Batch multiple small requests into fewer larger ones
  - On fast connections: aggressive prefetch, full resolution, no truncation

- **Adaptive framerate.** If render time exceeds 16ms, automatically:
  - Reduce tile resolution
  - Skip overlay rendering
  - Defer prefetch to idle frames
  - Resume full quality when interaction stops (debounce 200ms)

- **Client-side first.** All interactive operations (pan, zoom, draw, undo)
  execute immediately on the client with no server round-trip. The server is
  contacted only for: fetching new data, saving edits, and collaboration sync.
  If the server is down, the client keeps working on cached data.

- **AWS-only deployment.** The server targets AWS infrastructure exclusively:
  S3 for volume storage, EC2/ECS for compute, CloudFront for CDN. No GCS,
  Azure, or other cloud providers. This simplifies the S3 backend, IAM auth,
  and deployment configuration.

### Scholarly Annotation

vc4d serves two audiences: **engineers** (who segment surfaces) and **scholars**
(papyrologists, classicists, historians who read and interpret the text). The
scholarly workflow is first-class, not an afterthought.

- **Text annotations.** Scholars can mark regions on flattened surfaces and attach:
  transcription (Greek/Latin text), translation, commentary, uncertainty level
  (certain / probable / possible / illegible), bibliographic references.

- **Character-level markup.** Individual characters or character groups can be
  annotated with glyph identification, paleographic notes, and alternative
  readings. Multiple scholars can provide competing readings of the same region.

- **Layer annotations.** Notes can be attached to specific scroll layers/wraps
  to track which physical layer a text fragment comes from.

- **Non-engineer UI.** The scholarly interface hides segmentation complexity.
  Scholars see: flattened surface images, zoom/pan, annotation tools (highlight,
  note, transcribe), and a reading panel. No brush tools, no volume slicing —
  just the text and tools to study it.

- **Export formats.** Annotations export to TEI XML (scholarly standard), JSON,
  CSV, and PDF with images + transcriptions. Integrates with existing
  papyrological databases (Trismegistos, APIS, Duke Databank).

- **Provenance tracking.** Every annotation records: who, when, confidence level,
  revision history. Scholars can see the full chain of readings and interpretations.

### Collaboration & Multi-User

vc4d is a distributed annotation platform, not a single-user tool. Multiple
annotators work on the same scrolls simultaneously.

- **Central server indexes everything.** One vc4d-server instance knows all scrolls,
  all volumes, all segmentations across the entire project. Annotators connect and
  browse the full catalog.

- **Segment-level locking.** When an annotator opens a segment for editing, the
  server grants a write lock. Others see it as read-only with a "being edited by X"
  indicator. Lock auto-releases on disconnect or timeout.

- **Fork, edit, merge.** Annotators can fork a segment (creates a copy), edit their
  fork independently, then submit a merge request. The server detects conflicts
  (overlapping vertex edits) and presents a diff view for resolution — like git
  for surfaces.

- **Real-time presence.** WebSocket broadcasts who is viewing what. Annotators see
  other cursors and active edit regions to avoid duplicating work.

- **Edit history is shared.** Every SurfaceEdit is persisted server-side with author
  and timestamp. The server maintains the canonical history. Clients can
  undo their own edits; admins can revert any edit.

- **No duplicate work.** The server tracks which regions of a scroll have been
  segmented, by whom, and when. A coverage map shows annotators where work is
  needed vs already done.

- **Canonical database.** One SQLite database (via `rusqlite`) is the single source
  of truth for all segment metadata, edit history, locks, users, and coverage.
  The filesystem stores bulk data (zarr chunks, surface grids); the DB indexes it.
  All queries go through the DB, never by scanning directories. The DB schema is
  the canonical definition of what segments exist, who owns them, and their status
  (draft / in-review / approved / canonical). Surface grid files on disk are
  referenced by DB rows, not discovered by crawling.

### AI-Native Annotation Platform

vc4d is built for deep AI integration. Claude and other AI agents are not just
tools that get called — they are active participants in the annotation workflow,
able to see scroll data, make segmentation decisions, review human work, and
guide annotators.

**MCP Integration:**
- vc4d-server exposes all capabilities as MCP tools (Model Context Protocol)
- Claude can: browse volumes, read slices, inspect segments, add annotations,
  run ink detection, check coverage, review edit history, compute metrics
- AI agents work alongside humans in the same collaborative environment

**AI-Guided Segmentation:**
- Claude reviews a surface region and suggests where to grow next
- Claude identifies areas of low confidence and flags them for human review
- Claude compares ink detection results with known text patterns and suggests
  character identifications
- Claude runs A/B tests between different growth parameters and recommends
  the best settings for each region

**Scripting & Automation:**
- Python scripts using vc4d-py bindings automate repetitive annotation tasks
- Claude can write and execute vc4d scripts: "segment the next 100 slices of
  this surface using parameters that worked well on the previous 100"
- Batch operations: "run ink detection on all segments in scroll 1"

**AI Review Pipeline:**
- After human annotation, Claude reviews for: missed ink regions, inconsistent
  transcriptions, suspicious surface geometry, coverage gaps
- Claude generates reports: "segment 42 has 15% unapproved area, mostly in
  the top-left quadrant where the surface curves sharply"
- Quality scoring: Claude rates segments by geometric quality, ink confidence,
  and annotation completeness

**Interaction Modes:**
- **Copilot:** Claude watches as annotator works, offers real-time suggestions
  ("the surface is diverging from the papyrus layer here — try reducing step size")
- **Autopilot:** Claude performs segmentation autonomously on easy regions,
  human handles difficult areas
- **Reviewer:** Claude reviews completed work and creates issues for problems
- **Teacher:** Claude explains scroll features to new annotators, highlighting
  what to look for in the volume data

### Active Learning Loop

vc4d supports iterative human-in-the-loop ML workflows where humans and models
collaborate to accelerate annotation:

```
Annotator paints labels → Export to training set → Model trains (PyTorch) →
Model infers on new regions → Annotator reviews/corrects → Repeat
```

- **Label painting.** Annotators paint ink/no-ink labels directly on volume slices
  or flattened surfaces. Labels are stored as overlay volumes (LabelMask type).

- **Training data export.** The server exports labeled regions + volume data in
  formats compatible with nnU-Net, PyTorch datasets, and the vesuvius training
  pipeline. The PyO3 bindings enable direct access from Python training scripts.

- **Real-time inference.** After training, models register with the server. The
  server runs inference on user-selected regions and streams results back as
  InkProbability overlays. Annotators see predictions update in real-time.

- **Correction feedback.** When annotators correct model predictions (painting
  over false positives/negatives), those corrections feed back into the next
  training round. The server tracks which predictions were corrected and by whom.

- **Multi-model support.** Different models for different tasks: ink detection,
  surface tracing, fiber direction, unwrapping. Each runs as a registered service.
  Annotators can compare outputs from different models side-by-side.

- **Batch inference.** Run models across entire scrolls asynchronously. Results
  accumulate as overlays. Annotators review at their own pace.

### ML Inference

vc4d integrates ML models for ink detection, surface tracing, and other tasks.
The architecture keeps ML inference decoupled from the core:

- **Server-side inference.** ML models run as separate services (Python/PyTorch)
  accessed via HTTP. The vc4d-server proxies requests and manages model lifecycles.
  This keeps the Rust codebase free of ML framework dependencies.

- **Inline inference.** For lightweight models (small CNNs, classifiers), use
  `ort` (ONNX Runtime) crate directly in Rust for sub-millisecond inference
  without a Python service. Feature-gated behind `#[cfg(feature = "onnx")]`.

- **GPU inference.** wgpu compute shaders for simple operations (thresholding,
  connected components, morphological ops) that don't need a full ML framework.

- **Model registry.** The server tracks available models, their input/output specs,
  and hardware requirements. Clients query the registry to populate UI options.

### Crate Structure

```
vc4d-core/          # Volume, surface, cache, tools, filters, morphology — WASM-safe
vc4d-c3d/           # Compress4D codec — GPU/CPU, datatype-generic, progressive
vc4d-render/        # wgpu rendering (2D slices, 3D raycast, overlays) — native + WASM
vc4d-server/        # Axum API, WebSocket, SQLite, multi-user, ML inference proxy
vc4d-client/        # Browser client (WASM), UI state, tool logic, offline/autosave
vc4d-cli/           # Native CLI tools (11 subcommands)
vc4d-py/            # PyO3 Python bindings — zero-copy numpy ↔ Rust for ML training
```

`vc4d-core` must compile to WASM. No filesystem, no threads, no networking in core.
Platform abstractions go through traits defined in core, implemented per-target.

### Dependencies — Approved

```toml
# Core (must compile to WASM — no tokio, no std::fs, no std::thread)
serde = "1"              # Serialization
zarrs = "0.23"           # Zarr v2/v3, sharding, OME-zarr, blosc/zstd/lz4 codecs
ndarray = "0.16"         # N-dimensional arrays (NumPy equivalent, 75M+ downloads)
image = "0.25"           # Image I/O (tiff, png) — tiff crate handles BigTIFF
nalgebra = "0.33"        # Linear algebra (replaces Eigen)
lz4_flex = "0.11"        # LZ4 decompression (pure Rust, WASM-safe)
thiserror = "2"          # Error enums
bytemuck = "1"           # Safe transmute for GPU buffers and binary protocols
rmp-serde = "1"          # MessagePack binary serialization (client<->server)

# Core — native only (feature-gated behind #[cfg(not(target_arch = "wasm32"))])
rayon = "1"              # Parallel iterators
zstd = "0.13"            # Zstd (C binding, faster than pure-Rust on native)

# Render (compiles to both native + WASM)
wgpu = "29"              # WebGPU — Vulkan/Metal/DX12 native, browser WebGPU on WASM

# Server (native only)
axum = "0.8"             # HTTP/WebSocket server (25k stars, Tokio team)
tokio = { version = "1", features = ["full"] }
tower = "0.5"            # Middleware
tower-http = "0.6"       # CORS, compression, tracing

# Client WASM
wasm-bindgen = "0.2"
web-sys = "0.3"
wasm-bindgen-futures = "0.4"  # Async bridge (replaces tokio on WASM)

# CLI
clap = { version = "4", features = ["derive"] }

# Optimization (for segmentation growth — replaces Ceres)
levenberg-marquardt = "0.14"  # LM optimizer, nalgebra-based
```

### Dependencies — Banned

- `opencv` — use `ndarray` + `image` crate
- `cgal` / computational geometry C++ bindings — use pure Rust alternatives
- `boost` — not applicable
- `anyhow` in library crates
- `tokio` in `vc4d-core` (must stay platform-agnostic)
- UI frameworks (egui, iced, leptos) — client UI is plain HTML/CSS/TS with WASM compute

### Code Patterns

**Tile/chunk keys:**
```rust
#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub struct ChunkKey {
    pub level: u8,
    pub z: u32,
    pub y: u32,
    pub x: u32,
}
```

**Cache interface — one trait, simple:**
```rust
pub trait ChunkStore: Send + Sync {
    fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>>;
    fn put(&self, key: ChunkKey, data: Arc<ChunkData>);
    fn prefetch(&self, keys: &[ChunkKey]);
}
```

**Surface edits — operations as data:**
```rust
pub enum SurfaceEdit {
    Displace { vertices: Vec<(u32, u32)>, offsets: Vec<Vec3>, falloff: Vec<f32> },
    SetMask { vertices: Vec<(u32, u32)>, value: bool },
}
```

Edits are values. Undo is a stack of edits. Apply is a fold.

**Composable tools — tools produce edits, they don't mutate surfaces:**
```rust
pub trait SegmentationTool {
    fn on_pointer_down(&mut self, pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit>;
    fn on_pointer_move(&mut self, pos: WorldPos, surface: &Surface) -> Vec<SurfaceEdit>;
    fn on_pointer_up(&mut self) -> Vec<SurfaceEdit>;
}
```

Brush, line, push-pull are all just different `SegmentationTool` implementations.
No inheritance. No shared mutable state. The viewer applies edits.

### Testing — Comprehensive

Every module must be tested. Untested code is broken code you haven't found yet.

- **Unit tests in every module.** `#[cfg(test)] mod tests {}` at the bottom of every
  `.rs` file. No exceptions. If a module has no tests, it's not done.

- **Coverage target: 80%+ line coverage.** Use `cargo llvm-cov` to measure. Focus on
  testing edge cases, error paths, and boundary conditions — not just the happy path.

- **Property tests** with `proptest` for anything involving math, coordinate transforms,
  serialization round-trips, or codec correctness. If a function takes numeric input and
  produces numeric output, it should have a property test.

- **Round-trip tests for all I/O.** Serialize then deserialize and assert equality.
  Covers: surface binary format, tifxyz, C3D codec, MessagePack messages, DB rows.

- **Snapshot tests** with `insta` for rendered output (tile images, shader output).

- **No mocks for data stores.** Use in-memory `HashMap<ChunkKey, Arc<ChunkData>>` or
  SQLite `:memory:` databases. Real implementations, just in-memory.

- **Integration tests** in `tests/` at crate root for cross-module workflows
  (e.g., open volume → cache → render → save).

- **Benchmark tests** with `criterion` for hot paths. Every performance-critical function
  gets a benchmark so regressions are caught:
  - C3D compress/decompress throughput (MB/s)
  - Cache get() latency (ns)
  - Trilinear interpolation throughput
  - Surface edit apply throughput
  - Chunk fetch + decompress end-to-end

### Profiling

- **`cargo bench`** with criterion for microbenchmarks. Run before and after changes.
- **`cargo flamegraph`** for CPU profiling. Identify hot spots before optimizing.
- **`tracy`** integration (behind feature flag) for frame-level profiling of the
  render loop. Every render pass and GPU upload should be a tracy zone.
- **Compile-time profiling**: `cargo build --timings` to track build time regressions.
  No single crate should take >10s to compile.
- **Memory profiling**: track peak RSS for large volume operations. The cache budget
  should be the dominant memory consumer, not leaks or unbounded buffers.

### Performance Rules

- Tile rendering budget: <16ms per visible tile at target resolution
- Cache lookup must be O(1) — use `DashMap` or sharded `RwLock<HashMap>`
- Chunk decompression in worker threads (native) or Web Workers (WASM)
- Prefetch 1 ring of chunks beyond visible viewport
- GPU uploads must not block the render loop — use staging buffers

### Build & Run

```bash
# Native server
cargo run -p vc4d-server -- --data /path/to/volpkg

# Native CLI
cargo run -p vc4d-cli -- render --volume vol1 --slice 500

# WASM client
cd vc4d-client && wasm-pack build --target web
# Serve with any static file server

# Tests
cargo test --workspace

# Check WASM compiles
cargo check -p vc4d-core --target wasm32-unknown-unknown
```

## Agentic Development

vc4d is built agent-first. Multiple humans and AI agents collaborate on the same
codebase simultaneously. This section defines how they work together.

### Philosophy

- **Agents are first-class contributors.** They read code, write code, run tests,
  and communicate — just like human developers. Treat their output with the same
  review standards.
- **Humans set direction, agents execute.** Humans decide what to build. Agents
  decide how to build it (within the guidelines). The CLAUDE.md is the contract.
- **The codebase IS the documentation.** Agents can read any file, grep any pattern,
  run any test. They don't need external docs. Keep the code self-documenting.
- **Small, composable tasks.** Break work into pieces that one agent can complete in
  one session. If a task takes more than ~20 tool calls, it's too big — split it.

### Model Tiers

| Tier | Model | Cost | Use for |
|------|-------|------|---------|
| **Lead** | Opus | $$$ | Orchestration, architecture, complex integration, code review |
| **Worker** | Sonnet | $$ | Module implementation, debugging, refactoring, complex tests |
| **Runner** | Haiku | $ | Simple edits, formatting, search, grep, test execution |

**Default to the cheapest tier that can do the job.**

### Team Structure

```
Human (sets direction, reviews PRs)
  └── Main Agent (Opus) — orchestrator
        ├── Crate Lead: vc4d-core (Opus or Sonnet)
        │     ├── Worker: implement module X (Sonnet)
        │     ├── Worker: implement module Y (Sonnet)
        │     └── Runner: run tests (Haiku)
        ├── Crate Lead: vc4d-render (Sonnet)
        │     └── ...
        ├── Crate Lead: vc4d-server (Sonnet)
        │     └── ...
        └── Cross-cutting: tests, benchmarks, CI (Sonnet/Haiku)
```

### How to Start a Session

1. **Read CLAUDE.md** — this file is the source of truth for all guidelines.
2. **Read the plan** — check `/home/forrest/.claude/plans/` for the current plan.
3. **Check task list** — `TaskList` shows what's pending, in progress, and blocked.
4. **Check git status** — understand what's changed since last session.
5. **Run `cargo check --workspace`** — know the current compile state.
6. **Run `cargo test --workspace`** — know the current test state.
7. **Then start working.** Pick a task, assign agents, ship code.

### How to Query the Codebase

Agents and humans can find anything by:
- **`Grep "pattern"`** — find where something is used or defined
- **`Glob "**/*.rs"`** — find files by name
- **`Read file.rs:50-100`** — read specific lines
- **`cargo doc --open`** — browse generated API docs
- **`cargo test -p crate -- test_name`** — run a specific test
- **Public API surface** — every crate's `lib.rs` lists all public modules

### How Agents Collaborate

**One agent, one concern.** Each agent owns one task. Tasks don't overlap in files.

**Crate boundaries are collaboration boundaries.** Two agents can work on different
crates simultaneously without conflict. Within a crate, serialize via the lead.

**Communication is through code, not chat.** Agents don't need to explain their
work to each other — the code, tests, and commit messages are the communication.
Chat is for blockers and questions only.

**Shared state is the database.** The SQLite DB is the canonical source of truth
for runtime state. The filesystem is the source of truth for code. git is the
source of truth for history. No agent stores state in memory across sessions.

### Task Lifecycle

```
PENDING → assigned to agent → IN_PROGRESS → agent completes → REVIEW
  → lead checks compile/test/API → COMPLETED
  → or: lead finds issues → back to IN_PROGRESS with feedback
```

### Agent Responsibilities

**Main agent (Opus):**
- Owns the plan. Breaks work into tasks. Assigns to sub-agents.
- Reviews results from sub-agents before integrating.
- Makes architectural calls when sub-agents disagree or get stuck.
- Never does grunt work directly — delegates to cheaper models.
- Broadcasts project-wide decisions to all agents.

**Worker agents (Sonnet):**
- Implement one module, feature, or fix per task.
- Read existing code before writing. Follow patterns already established.
- Ask the lead if requirements are unclear — don't guess.
- Run `cargo check` and `cargo test` before reporting done.
- Report: what files changed, what was tested, any open questions.

**Runner agents (Haiku):**
- Single-purpose: run tests, search for files, format code, update imports.
- No design decisions. No new public APIs. No architecture.
- Fast and cheap — use liberally for verification tasks.

### Task Assignment Rules

- **Match complexity to model.** New module with API design → Sonnet. Rename a
  variable → Haiku. Architecture decision → Opus.
- **Provide full context in the prompt.** The agent prompt should contain everything
  the agent needs — relevant struct definitions, API constraints, test requirements.
  Don't make agents re-read the full CLAUDE.md.
- **Include acceptance criteria.** Every task must specify: what files to create/modify,
  what tests must pass, what `cargo check` commands must succeed.
- **Specify what NOT to do.** "Do NOT add [[bench]] entries to Cargo.toml" prevents
  a known failure mode. Anticipate agent mistakes and guard against them.

### Parallel Execution

- **Different crates = safe to parallelize.** Agents working on vc4d-core and
  vc4d-server simultaneously will never conflict.
- **Same crate, different files = usually safe.** Two agents adding new modules
  to vc4d-core (e.g., one adds `filters.rs`, another adds `morphology.rs`) is
  fine as long as only one touches `lib.rs` (add the `pub mod` line).
- **Same file = serialize.** If two agents must edit the same file, one goes first
  and the other waits. The lead coordinates this.
- **Use worktrees for risky parallel work.** `isolation: "worktree"` gives each
  agent a clean copy. Merge results afterward.

### Quality Gates

Before any agent's work is considered done:
1. `cargo check -p <crate>` — zero errors
2. `cargo test -p <crate>` — zero failures
3. `cargo clippy -p <crate>` — zero warnings (ideally)
4. Tests cover the happy path AND at least one edge case
5. No `.unwrap()` in library code (only in tests and binaries)
6. Public functions have doc comments
7. No `[[bench]]` entries in Cargo.toml without corresponding bench files

### Human-Agent Collaboration

**Humans can:**
- Set direction with natural language ("build the approval mask system")
- Review agent output (read the code, run the tests)
- Override agent decisions ("use f32 not f64 here")
- Provide domain expertise ("annotators need this workflow because...")
- Approve PRs and merge to main

**Agents can:**
- Implement features autonomously within guidelines
- Write tests and verify correctness
- Refactor code within their assigned scope
- Suggest improvements (but not execute without approval)
- Query the codebase to understand existing patterns

**Neither should:**
- Make changes outside their assigned scope
- Guess when they can ask
- Skip tests to save time
- Add dependencies without checking the approved list
- Over-engineer beyond what's needed for the current task

### GitHub Workflow

1. **Main branch is always green.** Tests pass, workspace compiles.
2. **Feature branches for new work.** `feat/approval-masks`, `fix/render-colormap`.
3. **One PR per logical change.** Don't bundle unrelated changes.
4. **PR description from agent.** The agent that did the work writes the PR body.
5. **Human reviews and merges.** No auto-merge. Human approval required.
6. **CI runs on every PR.** `cargo check --workspace`, `cargo test --workspace`,
   `cargo clippy --workspace`.

### Anti-Patterns

- **Don't let agents argue.** If two agents produce conflicting approaches, the lead
  picks one. No back-and-forth debate — that burns tokens.
- **Don't let agents refactor beyond scope.** A worker implementing `ChunkCache` should
  not also refactor `Surface` because it "noticed an improvement." File an issue, move on.
- **Don't use Opus for research.** Use Sonnet/Haiku Explore agents to search code and
  read files. Feed the findings to Opus for decisions.
- **Don't spawn agents for trivial work.** If it's a 3-line edit, the main agent does
  it directly.
- **Don't re-read the full CLAUDE.md in every agent.** The main agent excerpts the
  relevant section into the prompt. This saves thousands of tokens.
- **Don't let agents add benchmark entries without files.** This breaks `cargo check`
  workspace-wide. Always verify bench files exist before adding `[[bench]]` entries.
