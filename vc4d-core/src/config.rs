/// Unified TOML configuration system.
///
/// One file configures everything: server, data paths, cache budgets,
/// display settings, tool defaults, keybindings, performance, storage,
/// and collaboration. Copy to ~/.config/vc4d/config.toml or pass --config.

use std::path::Path;
use serde::{Deserialize, Serialize};
use crate::error::{Result, Vc4dError};

// ---------------------------------------------------------------------------
// Sub-configs
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub port: u16,
    pub host: String,
    pub db_path: String,
    pub data_dir: String,
    pub max_concurrent_jobs: u32,
    pub log_level: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            port: 3333,
            host: "0.0.0.0".into(),
            db_path: "vc4d.db".into(),
            data_dir: ".".into(),
            max_concurrent_jobs: 16,
            log_level: "info".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DataConfig {
    pub volume_paths: Vec<String>,
    pub segment_dir: String,
    pub export_dir: String,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            volume_paths: vec![],
            segment_dir: "segments".into(),
            export_dir: "exports".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    pub ram_budget_mb: u32,
    pub disk_budget_mb: u32,
    pub disk_cache_dir: String,
    pub prefetch_radius: u32,
    pub coarsest_level_pinned: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            ram_budget_mb: 512,
            disk_budget_mb: 4096,
            disk_cache_dir: "~/.cache/vc4d".into(),
            prefetch_radius: 2,
            coarsest_level_pinned: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplayConfig {
    pub default_colormap: String,
    pub window_center: f32,
    pub window_width: f32,
    pub background_color: [f32; 3],
    pub overlay_opacity: f32,
    pub show_surface_normals: bool,
    pub sample_method: String,
}

impl Default for DisplayConfig {
    fn default() -> Self {
        Self {
            default_colormap: "grayscale".into(),
            window_center: 128.0,
            window_width: 256.0,
            background_color: [0.0, 0.0, 0.0],
            overlay_opacity: 0.5,
            show_surface_normals: false,
            sample_method: "trilinear".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolConfig {
    pub brush_radius: f32,
    pub brush_sigma: f32,
    pub line_radius: f32,
    pub push_pull_step: f32,
    pub autosave_interval_secs: u32,
    pub max_undo_steps: u32,
}

impl Default for ToolConfig {
    fn default() -> Self {
        Self {
            brush_radius: 5.0,
            brush_sigma: 2.0,
            line_radius: 3.0,
            push_pull_step: 1.0,
            autosave_interval_secs: 30,
            max_undo_steps: 100,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct KeybindConfig {
    pub brush: String,
    pub line: String,
    pub push_pull: String,
    pub approval: String,
    pub undo: String,
    pub redo: String,
    pub save: String,
    pub increase_radius: String,
    pub decrease_radius: String,
    pub next_slice: String,
    pub prev_slice: String,
}

impl Default for KeybindConfig {
    fn default() -> Self {
        Self {
            brush: "b".into(),
            line: "l".into(),
            push_pull: "p".into(),
            approval: "a".into(),
            undo: "Ctrl+z".into(),
            redo: "Ctrl+Shift+z".into(),
            save: "Ctrl+s".into(),
            increase_radius: "]".into(),
            decrease_radius: "[".into(),
            next_slice: "ArrowUp".into(),
            prev_slice: "ArrowDown".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PerformanceConfig {
    pub max_framerate: u32,
    pub low_power_mode: bool,
    pub gpu_enabled: bool,
    pub parallel_threads: u32,
}

impl Default for PerformanceConfig {
    fn default() -> Self {
        Self {
            max_framerate: 60,
            low_power_mode: false,
            gpu_enabled: true,
            parallel_threads: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    pub s3_bucket: Option<String>,
    pub s3_prefix: Option<String>,
    pub s3_region: Option<String>,
    pub s3_endpoint: Option<String>,
    pub s3_anonymous: bool,
    pub s3_profile: Option<String>,
    pub s3_read_only: bool,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            s3_bucket: None,
            s3_prefix: None,
            s3_region: None,
            s3_endpoint: None,
            s3_anonymous: false,
            s3_profile: None,
            s3_read_only: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CollaborationConfig {
    pub server_url: Option<String>,
    pub username: String,
    pub auth_token: Option<String>,
    pub auto_sync: bool,
    pub cursor_sharing: bool,
}

impl Default for CollaborationConfig {
    fn default() -> Self {
        Self {
            server_url: None,
            username: "anonymous".into(),
            auth_token: None,
            auto_sync: true,
            cursor_sharing: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Master config
// ---------------------------------------------------------------------------

/// The master vc4d configuration. One TOML file rules everything.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Vc4dConfig {
    pub server: ServerConfig,
    pub data: DataConfig,
    pub cache: CacheConfig,
    pub display: DisplayConfig,
    pub tools: ToolConfig,
    pub keybinds: KeybindConfig,
    pub performance: PerformanceConfig,
    pub storage: StorageConfig,
    pub collaboration: CollaborationConfig,
}

impl Default for Vc4dConfig {
    fn default() -> Self {
        Self {
            server: ServerConfig::default(),
            data: DataConfig::default(),
            cache: CacheConfig::default(),
            display: DisplayConfig::default(),
            tools: ToolConfig::default(),
            keybinds: KeybindConfig::default(),
            performance: PerformanceConfig::default(),
            storage: StorageConfig::default(),
            collaboration: CollaborationConfig::default(),
        }
    }
}

impl Vc4dConfig {
    /// Load from a TOML file. Missing fields get defaults.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path)
            .map_err(|e| Vc4dError::Serialization(format!("read {}: {e}", path.display())))?;
        Self::from_toml(&s)
    }

    /// Parse from a TOML string. Empty string → all defaults.
    pub fn from_toml(s: &str) -> Result<Self> {
        if s.trim().is_empty() {
            return Ok(Self::default());
        }
        toml::from_str(s).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }

    /// Serialize to a TOML string.
    pub fn to_toml(&self) -> Result<String> {
        toml::to_string_pretty(self).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }

    /// Save to a TOML file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save(&self, path: &Path) -> Result<()> {
        let s = self.to_toml()?;
        std::fs::write(path, s)
            .map_err(|e| Vc4dError::Serialization(format!("write {}: {e}", path.display())))
    }

    /// Generate a fully-commented default TOML suitable for use as a starter config file.
    pub fn default_toml_commented() -> String {
        r#"# vc4d configuration
# Copy this file to ~/.config/vc4d/config.toml or pass --config <path>
# All fields are optional — missing fields use built-in defaults.

[server]
port = 3333
host = "0.0.0.0"
db_path = "vc4d.db"
data_dir = "."
max_concurrent_jobs = 16
log_level = "info"   # trace | debug | info | warn | error

[data]
volume_paths = []    # list of directories to scan for volumes
segment_dir = "segments"
export_dir = "exports"

[cache]
ram_budget_mb = 512
disk_budget_mb = 4096
disk_cache_dir = "~/.cache/vc4d"
prefetch_radius = 2  # rings of chunks to prefetch beyond viewport
coarsest_level_pinned = true  # keep pyramid level 0 in RAM always

[display]
default_colormap = "grayscale"  # grayscale | hot | viridis | bone
window_center = 128.0
window_width = 256.0
background_color = [0.0, 0.0, 0.0]
overlay_opacity = 0.5
show_surface_normals = false
sample_method = "trilinear"  # nearest | trilinear | tricubic

[tools]
brush_radius = 5.0
brush_sigma = 2.0
line_radius = 3.0
push_pull_step = 1.0
autosave_interval_secs = 30
max_undo_steps = 100

[keybinds]
brush = "b"
line = "l"
push_pull = "p"
approval = "a"
undo = "Ctrl+z"
redo = "Ctrl+Shift+z"
save = "Ctrl+s"
increase_radius = "]"
decrease_radius = "["
next_slice = "ArrowUp"
prev_slice = "ArrowDown"

[performance]
max_framerate = 60
low_power_mode = false
gpu_enabled = true
parallel_threads = 0  # 0 = auto-detect (number of CPU cores)

[storage]
# s3_bucket = "my-scroll-bucket"
# s3_prefix = "herculaneum/"
# s3_region = "us-east-1"
# s3_endpoint = "https://s3.amazonaws.com"
s3_anonymous = false
s3_read_only = true   # prevent accidental writes to remote storage
# s3_profile = "default"

[collaboration]
# server_url = "https://vc4d.example.com"
username = "anonymous"
# auth_token = "your-token-here"
auto_sync = true
cursor_sharing = true
"#
        .to_string()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_sensible_values() {
        let c = Vc4dConfig::default();
        assert_eq!(c.server.port, 3333);
        assert_eq!(c.server.host, "0.0.0.0");
        assert_eq!(c.server.log_level, "info");
        assert_eq!(c.cache.ram_budget_mb, 512);
        assert_eq!(c.cache.disk_budget_mb, 4096);
        assert!(c.cache.coarsest_level_pinned);
        assert_eq!(c.display.default_colormap, "grayscale");
        assert!((c.display.window_center - 128.0).abs() < 1e-6);
        assert!((c.display.window_width - 256.0).abs() < 1e-6);
        assert_eq!(c.display.sample_method, "trilinear");
        assert!(c.tools.brush_radius > 0.0);
        assert_eq!(c.tools.autosave_interval_secs, 30);
        assert_eq!(c.tools.max_undo_steps, 100);
        assert_eq!(c.keybinds.brush, "b");
        assert_eq!(c.keybinds.undo, "Ctrl+z");
        assert_eq!(c.performance.max_framerate, 60);
        assert!(c.performance.gpu_enabled);
        assert!(!c.performance.low_power_mode);
        assert_eq!(c.performance.parallel_threads, 0);
        assert!(c.storage.s3_bucket.is_none());
        assert!(c.storage.s3_read_only);
        assert_eq!(c.collaboration.username, "anonymous");
        assert!(c.collaboration.auto_sync);
        assert!(c.collaboration.cursor_sharing);
    }

    #[test]
    fn from_toml_empty_string_gives_defaults() {
        let c = Vc4dConfig::from_toml("").unwrap();
        let d = Vc4dConfig::default();
        assert_eq!(c.server.port, d.server.port);
        assert_eq!(c.cache.ram_budget_mb, d.cache.ram_budget_mb);
        assert_eq!(c.display.default_colormap, d.display.default_colormap);
    }

    #[test]
    fn from_toml_partial_fills_defaults() {
        let toml = r#"
[server]
port = 8080
"#;
        let c = Vc4dConfig::from_toml(toml).unwrap();
        assert_eq!(c.server.port, 8080);
        // Everything else gets defaults
        assert_eq!(c.server.host, "0.0.0.0");
        assert_eq!(c.cache.ram_budget_mb, 512);
        assert_eq!(c.display.default_colormap, "grayscale");
    }

    #[test]
    fn from_toml_full_preserves_all_values() {
        let toml = r#"
[server]
port = 9000
host = "127.0.0.1"
db_path = "custom.db"
data_dir = "/data"
max_concurrent_jobs = 4
log_level = "debug"

[cache]
ram_budget_mb = 1024
disk_budget_mb = 8192
disk_cache_dir = "/tmp/cache"
prefetch_radius = 3
coarsest_level_pinned = false

[display]
default_colormap = "hot"
window_center = 100.0
window_width = 200.0
background_color = [0.1, 0.2, 0.3]
overlay_opacity = 0.8
show_surface_normals = true
sample_method = "nearest"

[tools]
brush_radius = 10.0
brush_sigma = 4.0
line_radius = 6.0
push_pull_step = 2.0
autosave_interval_secs = 60
max_undo_steps = 200

[keybinds]
brush = "B"
line = "L"
push_pull = "P"
approval = "A"
undo = "Ctrl+z"
redo = "Ctrl+y"
save = "Ctrl+s"
increase_radius = "="
decrease_radius = "-"
next_slice = "PageUp"
prev_slice = "PageDown"

[performance]
max_framerate = 30
low_power_mode = true
gpu_enabled = false
parallel_threads = 4

[storage]
s3_bucket = "my-bucket"
s3_prefix = "scrolls/"
s3_region = "eu-west-1"
s3_anonymous = true
s3_read_only = false

[collaboration]
server_url = "https://example.com"
username = "alice"
auth_token = "tok123"
auto_sync = false
cursor_sharing = false
"#;
        let c = Vc4dConfig::from_toml(toml).unwrap();
        assert_eq!(c.server.port, 9000);
        assert_eq!(c.server.host, "127.0.0.1");
        assert_eq!(c.server.log_level, "debug");
        assert_eq!(c.cache.ram_budget_mb, 1024);
        assert!(!c.cache.coarsest_level_pinned);
        assert_eq!(c.display.default_colormap, "hot");
        assert!((c.display.window_center - 100.0).abs() < 1e-5);
        assert!(c.display.show_surface_normals);
        assert!((c.tools.brush_radius - 10.0).abs() < 1e-5);
        assert_eq!(c.tools.max_undo_steps, 200);
        assert_eq!(c.keybinds.redo, "Ctrl+y");
        assert_eq!(c.performance.max_framerate, 30);
        assert!(c.performance.low_power_mode);
        assert_eq!(c.storage.s3_bucket, Some("my-bucket".into()));
        assert!(c.storage.s3_anonymous);
        assert!(!c.storage.s3_read_only);
        assert_eq!(c.collaboration.server_url, Some("https://example.com".into()));
        assert_eq!(c.collaboration.username, "alice");
        assert!(!c.collaboration.auto_sync);
    }

    #[test]
    fn toml_roundtrip() {
        let mut c = Vc4dConfig::default();
        c.server.port = 7777;
        c.cache.ram_budget_mb = 2048;
        c.display.default_colormap = "viridis".into();
        c.storage.s3_bucket = Some("test-bucket".into());
        c.collaboration.username = "bob".into();

        let s = c.to_toml().unwrap();
        let c2 = Vc4dConfig::from_toml(&s).unwrap();

        assert_eq!(c2.server.port, 7777);
        assert_eq!(c2.cache.ram_budget_mb, 2048);
        assert_eq!(c2.display.default_colormap, "viridis");
        assert_eq!(c2.storage.s3_bucket, Some("test-bucket".into()));
        assert_eq!(c2.collaboration.username, "bob");
    }

    #[test]
    fn from_toml_invalid_returns_error() {
        let result = Vc4dConfig::from_toml("not valid toml {{{{");
        assert!(result.is_err());
    }

    #[test]
    fn from_toml_wrong_type_returns_error() {
        // port should be u16, not a string
        let toml = r#"
[server]
port = "not_a_number"
"#;
        let result = Vc4dConfig::from_toml(toml);
        assert!(result.is_err());
    }

    #[test]
    fn to_toml_produces_valid_toml() {
        let c = Vc4dConfig::default();
        let s = c.to_toml().unwrap();
        // Must parse back without error
        let c2 = Vc4dConfig::from_toml(&s).unwrap();
        assert_eq!(c2.server.port, c.server.port);
    }

    #[test]
    fn default_toml_commented_is_parseable() {
        let s = Vc4dConfig::default_toml_commented();
        // The commented template should parse (comments and commented-out lines are OK)
        let result = Vc4dConfig::from_toml(&s);
        assert!(result.is_ok(), "default_toml_commented failed to parse: {:?}", result.err());
        let c = result.unwrap();
        assert_eq!(c.server.port, 3333);
        assert_eq!(c.cache.ram_budget_mb, 512);
    }

    #[test]
    fn default_toml_commented_has_all_sections() {
        let s = Vc4dConfig::default_toml_commented();
        for section in &["[server]", "[cache]", "[display]", "[tools]", "[keybinds]",
                          "[performance]", "[storage]", "[collaboration]"] {
            assert!(s.contains(section), "missing section {section} in commented default");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn save_and_load_roundtrip() {
        use tempfile::NamedTempFile;
        let mut c = Vc4dConfig::default();
        c.server.port = 4444;
        c.collaboration.username = "tester".into();

        let f = NamedTempFile::new().unwrap();
        c.save(f.path()).unwrap();
        let c2 = Vc4dConfig::load(f.path()).unwrap();
        assert_eq!(c2.server.port, 4444);
        assert_eq!(c2.collaboration.username, "tester");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn load_nonexistent_file_returns_error() {
        let result = Vc4dConfig::load(Path::new("/nonexistent/path/config.toml"));
        assert!(result.is_err());
    }
}
