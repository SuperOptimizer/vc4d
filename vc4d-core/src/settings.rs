/// User-configurable settings, persisted as JSON.
///
/// Stored in `localStorage` in the browser, or `~/.config/vc4d/settings.json`
/// on native. Every field carries `#[serde(default)]` so that settings files
/// written by older versions load correctly — new fields get their defaults.

use serde_json::Value;

/// User-configurable settings. Serialized to JSON, stored in localStorage
/// (browser) or ~/.config/vc4d/settings.json (native).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct UserSettings {
    // --- Display ---
    #[serde(default = "default_colormap")]
    pub default_colormap: String,
    #[serde(default = "default_window_center")]
    pub default_window_center: f32,
    #[serde(default = "default_window_width")]
    pub default_window_width: f32,
    #[serde(default = "default_background_color")]
    pub background_color: [f32; 3],

    // --- Tools ---
    #[serde(default = "default_brush_radius")]
    pub brush_radius: f32,
    #[serde(default = "default_brush_sigma")]
    pub brush_sigma: f32,
    #[serde(default = "default_line_radius")]
    pub line_radius: f32,
    #[serde(default = "default_push_pull_step")]
    pub push_pull_step: f32,

    // --- Performance ---
    #[serde(default = "default_cache_budget_mb")]
    pub cache_budget_mb: u32,
    #[serde(default = "default_prefetch_radius")]
    pub prefetch_radius: u32,
    #[serde(default = "default_max_framerate")]
    pub max_framerate: u32,
    #[serde(default = "default_low_power_mode")]
    pub low_power_mode: bool,
    #[serde(default = "default_sample_method")]
    pub sample_method: String,

    // --- Autosave ---
    #[serde(default = "default_autosave_interval_secs")]
    pub autosave_interval_secs: u32,
    #[serde(default = "default_max_undo_steps")]
    pub max_undo_steps: u32,

    // --- UI ---
    #[serde(default = "default_show_toolbar")]
    pub show_toolbar: bool,
    #[serde(default = "default_show_overlay")]
    pub show_overlay: bool,
    #[serde(default = "default_overlay_opacity")]
    pub overlay_opacity: f32,
    #[serde(default = "default_show_surface_normals")]
    pub show_surface_normals: bool,
    #[serde(default = "default_show_grid")]
    pub show_grid: bool,

    // --- Keyboard ---
    #[serde(default = "default_keybind_preset")]
    pub keybind_preset: String,
}

// ---------------------------------------------------------------------------
// Default value fns (required by #[serde(default = "...")])
// ---------------------------------------------------------------------------

fn default_colormap()             -> String  { "grayscale".into() }
fn default_window_center()        -> f32     { 128.0 }
fn default_window_width()         -> f32     { 256.0 }
fn default_background_color()     -> [f32;3] { [0.0, 0.0, 0.0] }
fn default_brush_radius()         -> f32     { 5.0 }
fn default_brush_sigma()          -> f32     { 2.0 }
fn default_line_radius()          -> f32     { 3.0 }
fn default_push_pull_step()       -> f32     { 1.0 }
fn default_cache_budget_mb()      -> u32     { 512 }
fn default_prefetch_radius()      -> u32     { 2 }
fn default_max_framerate()        -> u32     { 60 }
fn default_low_power_mode()       -> bool    { false }
fn default_sample_method()        -> String  { "trilinear".into() }
fn default_autosave_interval_secs() -> u32   { 30 }
fn default_max_undo_steps()       -> u32     { 100 }
fn default_show_toolbar()         -> bool    { true }
fn default_show_overlay()         -> bool    { true }
fn default_overlay_opacity()      -> f32     { 0.5 }
fn default_show_surface_normals() -> bool    { false }
fn default_show_grid()            -> bool    { false }
fn default_keybind_preset()       -> String  { "default".into() }

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            default_colormap: default_colormap(),
            default_window_center: default_window_center(),
            default_window_width: default_window_width(),
            background_color: default_background_color(),
            brush_radius: default_brush_radius(),
            brush_sigma: default_brush_sigma(),
            line_radius: default_line_radius(),
            push_pull_step: default_push_pull_step(),
            cache_budget_mb: default_cache_budget_mb(),
            prefetch_radius: default_prefetch_radius(),
            max_framerate: default_max_framerate(),
            low_power_mode: default_low_power_mode(),
            sample_method: default_sample_method(),
            autosave_interval_secs: default_autosave_interval_secs(),
            max_undo_steps: default_max_undo_steps(),
            show_toolbar: default_show_toolbar(),
            show_overlay: default_show_overlay(),
            overlay_opacity: default_overlay_opacity(),
            show_surface_normals: default_show_surface_normals(),
            show_grid: default_show_grid(),
            keybind_preset: default_keybind_preset(),
        }
    }
}

impl UserSettings {
    /// Load from JSON bytes. Falls back to defaults for any missing fields.
    /// Never returns an error — unknown or malformed JSON produces defaults.
    pub fn from_json(data: &[u8]) -> Self {
        serde_json::from_slice(data).unwrap_or_default()
    }

    /// Serialize to JSON bytes. Infallible for this type.
    pub fn to_json(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("UserSettings always serializes")
    }

    /// Merge a JSON patch into the current settings.
    ///
    /// Only fields present in `patch` are updated; all others remain unchanged.
    /// Unknown keys in the patch are ignored. Field values that fail to
    /// deserialize to the correct type are also ignored (field keeps old value).
    pub fn merge_patch(&mut self, patch: &Value) {
        let Value::Object(map) = patch else { return; };

        // Round-trip self to a Value map, apply patch keys, round-trip back.
        // This is safe because UserSettings is always serializable.
        let mut current: serde_json::Map<String, Value> =
            match serde_json::to_value(self as &Self) {
                Ok(Value::Object(m)) => m,
                _ => return,
            };

        for (k, v) in map {
            current.insert(k.clone(), v.clone());
        }

        if let Ok(updated) = serde_json::from_value::<UserSettings>(Value::Object(current)) {
            *self = updated;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_values_are_sensible() {
        let s = UserSettings::default();
        assert_eq!(s.default_colormap, "grayscale");
        assert!(s.default_window_center > 0.0 && s.default_window_center <= 255.0);
        assert!(s.default_window_width > 0.0);
        assert!(s.brush_radius > 0.0);
        assert!(s.brush_sigma > 0.0);
        assert!(s.line_radius > 0.0);
        assert!(s.push_pull_step > 0.0);
        assert!(s.cache_budget_mb > 0);
        assert!(s.max_framerate > 0);
        assert!(!s.low_power_mode);
        assert_eq!(s.sample_method, "trilinear");
        assert!(s.autosave_interval_secs > 0);
        assert!(s.max_undo_steps > 0);
        assert!(s.show_toolbar);
        assert!(s.show_overlay);
        assert!(s.overlay_opacity >= 0.0 && s.overlay_opacity <= 1.0);
        assert!(!s.show_surface_normals);
        assert!(!s.show_grid);
        assert_eq!(s.keybind_preset, "default");
    }

    #[test]
    fn json_roundtrip() {
        let s = UserSettings::default();
        let json = s.to_json();
        let recovered = UserSettings::from_json(&json);
        assert_eq!(recovered.default_colormap, s.default_colormap);
        assert!((recovered.default_window_center - s.default_window_center).abs() < 1e-6);
        assert!((recovered.default_window_width - s.default_window_width).abs() < 1e-6);
        assert_eq!(recovered.cache_budget_mb, s.cache_budget_mb);
        assert_eq!(recovered.max_framerate, s.max_framerate);
        assert_eq!(recovered.show_toolbar, s.show_toolbar);
        assert_eq!(recovered.keybind_preset, s.keybind_preset);
    }

    #[test]
    fn from_json_empty_object_fills_all_defaults() {
        let s = UserSettings::from_json(b"{}");
        let defaults = UserSettings::default();
        assert_eq!(s.default_colormap, defaults.default_colormap);
        assert_eq!(s.cache_budget_mb, defaults.cache_budget_mb);
        assert_eq!(s.max_framerate, defaults.max_framerate);
        assert_eq!(s.show_toolbar, defaults.show_toolbar);
    }

    #[test]
    fn from_json_partial_preserves_missing_as_defaults() {
        // Only brush_radius present; everything else should be default.
        let json = br#"{"brush_radius": 12.5}"#;
        let s = UserSettings::from_json(json);
        assert!((s.brush_radius - 12.5).abs() < 1e-6);
        // All other fields get defaults
        assert_eq!(s.default_colormap, "grayscale");
        assert_eq!(s.cache_budget_mb, 512);
    }

    #[test]
    fn from_json_invalid_falls_back_to_defaults() {
        let s = UserSettings::from_json(b"not valid json {{{{");
        let defaults = UserSettings::default();
        assert_eq!(s.default_colormap, defaults.default_colormap);
        assert_eq!(s.cache_budget_mb, defaults.cache_budget_mb);
    }

    #[test]
    fn merge_patch_updates_only_specified_fields() {
        let mut s = UserSettings::default();
        let patch = serde_json::json!({
            "brush_radius": 20.0,
            "low_power_mode": true
        });
        s.merge_patch(&patch);

        assert!((s.brush_radius - 20.0).abs() < 1e-6);
        assert!(s.low_power_mode);
        // Unchanged fields keep defaults
        assert_eq!(s.default_colormap, "grayscale");
        assert_eq!(s.cache_budget_mb, 512);
        assert_eq!(s.max_framerate, 60);
    }

    #[test]
    fn merge_patch_string_field() {
        let mut s = UserSettings::default();
        let patch = serde_json::json!({"default_colormap": "hot"});
        s.merge_patch(&patch);
        assert_eq!(s.default_colormap, "hot");
        assert_eq!(s.sample_method, "trilinear"); // unchanged
    }

    #[test]
    fn merge_patch_non_object_is_ignored() {
        let mut s = UserSettings::default();
        let original_radius = s.brush_radius;
        s.merge_patch(&serde_json::json!("string patch"));
        s.merge_patch(&serde_json::json!(42));
        s.merge_patch(&serde_json::json!(null));
        assert!((s.brush_radius - original_radius).abs() < 1e-6);
    }

    #[test]
    fn merge_patch_unknown_keys_are_ignored() {
        let mut s = UserSettings::default();
        let patch = serde_json::json!({"unknown_future_field": 999, "brush_radius": 7.0});
        s.merge_patch(&patch);
        // Known field updated, unknown field silently dropped
        assert!((s.brush_radius - 7.0).abs() < 1e-6);
    }

    #[test]
    fn merge_patch_is_idempotent() {
        let mut s = UserSettings::default();
        let patch = serde_json::json!({"brush_radius": 8.0});
        s.merge_patch(&patch);
        s.merge_patch(&patch);
        assert!((s.brush_radius - 8.0).abs() < 1e-6);
    }

    #[test]
    fn to_json_is_valid_json() {
        let s = UserSettings::default();
        let json = s.to_json();
        let parsed: serde_json::Value = serde_json::from_slice(&json).unwrap();
        assert!(parsed.is_object());
        assert!(parsed.get("default_colormap").is_some());
        assert!(parsed.get("cache_budget_mb").is_some());
    }

    #[test]
    fn modified_settings_roundtrip() {
        let mut s = UserSettings::default();
        s.brush_radius = 15.0;
        s.low_power_mode = true;
        s.default_colormap = "hot".into();
        s.cache_budget_mb = 1024;

        let json = s.to_json();
        let r = UserSettings::from_json(&json);
        assert!((r.brush_radius - 15.0).abs() < 1e-6);
        assert!(r.low_power_mode);
        assert_eq!(r.default_colormap, "hot");
        assert_eq!(r.cache_budget_mb, 1024);
    }
}
