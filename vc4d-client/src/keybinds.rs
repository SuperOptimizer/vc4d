use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    // Tools
    ToolBrush,
    ToolLine,
    ToolPushPull,
    ToolApproval,

    // Navigation
    PanMode,
    ZoomIn,
    ZoomOut,
    NextSlice,
    PrevSlice,
    JumpSlice10,
    JumpSliceBack10,

    // Edit
    Undo,
    Redo,
    Save,

    // View
    ResetView,
    ToggleOverlay,
    CycleColormap,

    // Brush modifiers
    IncreaseRadius,
    DecreaseRadius,
}

pub struct KeybindMap {
    bindings: HashMap<String, Action>,
}

impl KeybindMap {
    pub fn default_bindings() -> Self {
        let mut m = HashMap::new();
        m.insert("b".into(), Action::ToolBrush);
        m.insert("l".into(), Action::ToolLine);
        m.insert("p".into(), Action::ToolPushPull);
        m.insert("a".into(), Action::ToolApproval);
        m.insert("Space".into(), Action::PanMode);
        m.insert("+".into(), Action::ZoomIn);
        m.insert("-".into(), Action::ZoomOut);
        m.insert("ArrowUp".into(), Action::NextSlice);
        m.insert("ArrowDown".into(), Action::PrevSlice);
        m.insert("PageUp".into(), Action::JumpSlice10);
        m.insert("PageDown".into(), Action::JumpSliceBack10);
        m.insert("Ctrl+z".into(), Action::Undo);
        m.insert("Ctrl+Shift+z".into(), Action::Redo);
        m.insert("Ctrl+s".into(), Action::Save);
        m.insert("r".into(), Action::ResetView);
        m.insert("o".into(), Action::ToggleOverlay);
        m.insert("c".into(), Action::CycleColormap);
        m.insert("[".into(), Action::DecreaseRadius);
        m.insert("]".into(), Action::IncreaseRadius);
        Self { bindings: m }
    }

    pub fn lookup(&self, key: &str) -> Option<Action> {
        self.bindings.get(key).copied()
    }

    pub fn rebind(&mut self, key: String, action: Action) {
        self.bindings.insert(key, action);
    }
}

/// Process a keyboard event and return the action, if any.
/// `key` is the `KeyboardEvent.key` string from JavaScript.
/// `ctrl`, `shift`, `alt` are modifier states.
pub fn dispatch_key(map: &KeybindMap, key: &str, ctrl: bool, shift: bool, alt: bool) -> Option<Action> {
    let key_str = build_key_string(key, ctrl, shift, alt);
    map.lookup(&key_str)
}

/// Build the canonical key string used as lookup key in the map.
/// Format: `[Ctrl+][Shift+][Alt+]<key>`
pub fn build_key_string(key: &str, ctrl: bool, shift: bool, alt: bool) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if ctrl { parts.push("Ctrl"); }
    if shift { parts.push("Shift"); }
    if alt { parts.push("Alt"); }
    parts.push(key);
    parts.join("+")
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // --- default bindings ---

    #[test]
    fn default_tool_binds() {
        let m = KeybindMap::default_bindings();
        assert_eq!(m.lookup("b"), Some(Action::ToolBrush));
        assert_eq!(m.lookup("l"), Some(Action::ToolLine));
        assert_eq!(m.lookup("p"), Some(Action::ToolPushPull));
        assert_eq!(m.lookup("a"), Some(Action::ToolApproval));
    }

    #[test]
    fn default_undo_redo() {
        let m = KeybindMap::default_bindings();
        assert_eq!(m.lookup("Ctrl+z"), Some(Action::Undo));
        assert_eq!(m.lookup("Ctrl+Shift+z"), Some(Action::Redo));
    }

    #[test]
    fn default_navigation_binds() {
        let m = KeybindMap::default_bindings();
        assert_eq!(m.lookup("ArrowUp"), Some(Action::NextSlice));
        assert_eq!(m.lookup("ArrowDown"), Some(Action::PrevSlice));
        assert_eq!(m.lookup("PageUp"), Some(Action::JumpSlice10));
        assert_eq!(m.lookup("PageDown"), Some(Action::JumpSliceBack10));
    }

    #[test]
    fn default_view_binds() {
        let m = KeybindMap::default_bindings();
        assert_eq!(m.lookup("r"), Some(Action::ResetView));
        assert_eq!(m.lookup("o"), Some(Action::ToggleOverlay));
        assert_eq!(m.lookup("c"), Some(Action::CycleColormap));
        assert_eq!(m.lookup("["), Some(Action::DecreaseRadius));
        assert_eq!(m.lookup("]"), Some(Action::IncreaseRadius));
    }

    #[test]
    fn unknown_key_returns_none() {
        let m = KeybindMap::default_bindings();
        assert_eq!(m.lookup("F1"), None);
        assert_eq!(m.lookup(""), None);
        assert_eq!(m.lookup("Ctrl+b"), None); // unmodified 'b' is bound, not Ctrl+b
    }

    // --- modifier handling ---

    #[test]
    fn ctrl_z_vs_bare_z_are_distinct() {
        let m = KeybindMap::default_bindings();
        assert_ne!(m.lookup("z"), m.lookup("Ctrl+z"));
        assert_eq!(m.lookup("Ctrl+z"), Some(Action::Undo));
        assert_eq!(m.lookup("z"), None);
    }

    #[test]
    fn dispatch_key_builds_correct_string() {
        let m = KeybindMap::default_bindings();
        assert_eq!(dispatch_key(&m, "z", true, false, false), Some(Action::Undo));
        assert_eq!(dispatch_key(&m, "z", true, true, false), Some(Action::Redo));
        assert_eq!(dispatch_key(&m, "b", false, false, false), Some(Action::ToolBrush));
        assert_eq!(dispatch_key(&m, "b", true, false, false), None);
    }

    #[test]
    fn dispatch_key_unknown_returns_none() {
        let m = KeybindMap::default_bindings();
        assert_eq!(dispatch_key(&m, "F12", false, false, false), None);
        assert_eq!(dispatch_key(&m, "x", true, true, true), None);
    }

    // --- rebind ---

    #[test]
    fn rebind_changes_action() {
        let mut m = KeybindMap::default_bindings();
        assert_eq!(m.lookup("b"), Some(Action::ToolBrush));
        m.rebind("b".into(), Action::ToolLine);
        assert_eq!(m.lookup("b"), Some(Action::ToolLine));
    }

    #[test]
    fn rebind_adds_new_key() {
        let mut m = KeybindMap::default_bindings();
        assert_eq!(m.lookup("F1"), None);
        m.rebind("F1".into(), Action::ToggleOverlay);
        assert_eq!(m.lookup("F1"), Some(Action::ToggleOverlay));
    }

    #[test]
    fn rebind_does_not_affect_other_keys() {
        let mut m = KeybindMap::default_bindings();
        m.rebind("b".into(), Action::ToolLine);
        assert_eq!(m.lookup("l"), Some(Action::ToolLine)); // original l binding intact
        assert_eq!(m.lookup("Ctrl+z"), Some(Action::Undo));
    }

    // --- build_key_string ---

    #[test]
    fn build_key_string_no_modifiers() {
        assert_eq!(build_key_string("b", false, false, false), "b");
        assert_eq!(build_key_string("ArrowUp", false, false, false), "ArrowUp");
    }

    #[test]
    fn build_key_string_ctrl_only() {
        assert_eq!(build_key_string("z", true, false, false), "Ctrl+z");
        assert_eq!(build_key_string("s", true, false, false), "Ctrl+s");
    }

    #[test]
    fn build_key_string_ctrl_shift() {
        assert_eq!(build_key_string("z", true, true, false), "Ctrl+Shift+z");
    }

    #[test]
    fn build_key_string_all_modifiers() {
        assert_eq!(build_key_string("x", true, true, true), "Ctrl+Shift+Alt+x");
    }

    #[test]
    fn build_key_string_alt_only() {
        assert_eq!(build_key_string("F4", false, false, true), "Alt+F4");
    }

    #[test]
    fn build_key_string_modifier_order_is_ctrl_shift_alt() {
        // Order must always be Ctrl < Shift < Alt < key
        let s = build_key_string("k", true, true, true);
        let ctrl_pos = s.find("Ctrl").unwrap();
        let shift_pos = s.find("Shift").unwrap();
        let alt_pos = s.find("Alt").unwrap();
        let k_pos = s.rfind('k').unwrap();
        assert!(ctrl_pos < shift_pos);
        assert!(shift_pos < alt_pos);
        assert!(alt_pos < k_pos);
    }

    // --- property tests ---

    proptest! {
        /// dispatch_key(map, key, false, false, false) == map.lookup(key) for arbitrary keys.
        #[test]
        fn prop_dispatch_no_mods_equals_lookup(key in "[a-zA-Z]{1,10}") {
            let m = KeybindMap::default_bindings();
            let via_dispatch = dispatch_key(&m, &key, false, false, false);
            let via_lookup = m.lookup(&key);
            prop_assert_eq!(via_dispatch, via_lookup);
        }

        /// build_key_string always ends with the original key string.
        #[test]
        fn prop_key_string_ends_with_key(
            key in "[a-zA-Z0-9]{1,8}",
            ctrl in proptest::bool::ANY,
            shift in proptest::bool::ANY,
            alt in proptest::bool::ANY,
        ) {
            let s = build_key_string(&key, ctrl, shift, alt);
            prop_assert!(s.ends_with(&key as &str), "key_string={s} should end with {key}");
        }

        /// Rebinding a key and looking it up returns the new action.
        #[test]
        fn prop_rebind_lookup_roundtrip(key in "[a-z]{1,4}") {
            let mut m = KeybindMap::default_bindings();
            m.rebind(key.clone(), Action::Save);
            prop_assert_eq!(m.lookup(&key), Some(Action::Save));
        }
    }
}
