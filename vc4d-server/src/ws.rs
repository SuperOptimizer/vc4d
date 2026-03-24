//! WebSocket handler for real-time presence, cursor sharing, and edit streaming.
//!
//! Upgrade: `GET /api/v1/ws?user_id=alice&volume_id=vol1`
//!
//! The optional `user_name` query parameter sets the display name shown to
//! other users (defaults to `user_id`).
//!
//! Server → client events are JSON-serialized `WsEvent`.
//! Client → server messages are JSON-serialized `WsClientMsg`.
//!
//! ## Throttling
//! Cursor moves and viewport updates are throttled to 30 broadcasts per second
//! per user. Messages that arrive within 33 ms of the last broadcast for that
//! user are silently dropped.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::{
    extract::{
        Query, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    response::Response,
};
use serde::{Deserialize, Serialize};

use crate::state::{AppState, UserSession};

/// Minimum gap between cursor/viewport broadcasts per user (≈ 30 fps).
const CURSOR_THROTTLE: Duration = Duration::from_millis(33);

// ── Server → client events ────────────────────────────────────────────────

/// Events broadcast to connected WebSocket clients.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsEvent {
    // ── Presence ──────────────────────────────────────────────────────────
    /// Current presence list sent to a newly connected client.
    PresenceList {
        volume_id: String,
        users: Vec<String>,
    },
    /// A user connected to a volume.
    UserJoined {
        user_id: String,
        volume_id: String,
    },
    /// A user disconnected from a volume.
    UserLeft {
        user_id: String,
        volume_id: String,
    },

    // ── Segment lifecycle ─────────────────────────────────────────────────
    /// A segment's grid was updated.
    SegmentUpdated {
        volume_id: String,
        segment_id: String,
        updated_by: String,
    },
    /// A segment lock was acquired.
    LockAcquired {
        volume_id: String,
        segment_id: String,
        owner: String,
    },
    /// A segment lock was released.
    LockReleased {
        volume_id: String,
        segment_id: String,
    },

    // ── Legacy cursor (kept for back-compat) ──────────────────────────────
    /// A user moved their cursor (legacy z/y/x flat fields).
    CursorMoved {
        user_id: String,
        volume_id: String,
        z: f32,
        y: f32,
        x: f32,
    },

    // ── Rich cursor / viewport ────────────────────────────────────────────
    /// Real-time cursor position with display metadata.
    ///
    /// `sender_id` is stripped before forwarding; it is used server-side to
    /// suppress echoing the event back to the originating user.
    CursorUpdate {
        user_id: String,
        user_name: String,
        volume_id: String,
        position: [f32; 3],
        color: [f32; 3],
        #[serde(skip_serializing)]
        sender_id: String,
    },
    /// A user's viewport changed (slice position, zoom, pan).
    ///
    /// `sender_id` is stripped before forwarding.
    ViewportSync {
        user_id: String,
        volume_id: String,
        slice_z: u64,
        zoom: f32,
        center: [f32; 2],
        #[serde(skip_serializing)]
        sender_id: String,
    },

    // ── Edit streaming ────────────────────────────────────────────────────
    /// Edits from one annotator relayed to other viewers of the same volume.
    ///
    /// `sender_id` is stripped before forwarding.
    EditReceived {
        volume_id: String,
        segment_id: String,
        author: String,
        edits: Vec<serde_json::Value>,
        #[serde(skip_serializing)]
        sender_id: String,
    },

    // ── Misc ──────────────────────────────────────────────────────────────
    /// An async inference job completed.
    JobComplete {
        job_id: String,
        job_type: String,
        volume_id: String,
        segment_id: Option<String>,
        /// Human-readable result summary (e.g. "overlay stored at …").
        message: String,
    },
    /// Pong response.
    Pong,
}

impl WsEvent {
    /// Volume this event belongs to, if any.
    fn volume_id(&self) -> Option<&str> {
        match self {
            WsEvent::PresenceList { volume_id, .. }
            | WsEvent::UserJoined { volume_id, .. }
            | WsEvent::UserLeft { volume_id, .. }
            | WsEvent::SegmentUpdated { volume_id, .. }
            | WsEvent::LockAcquired { volume_id, .. }
            | WsEvent::LockReleased { volume_id, .. }
            | WsEvent::CursorMoved { volume_id, .. }
            | WsEvent::CursorUpdate { volume_id, .. }
            | WsEvent::ViewportSync { volume_id, .. }
            | WsEvent::EditReceived { volume_id, .. }
            | WsEvent::JobComplete { volume_id, .. } => Some(volume_id),
            WsEvent::Pong => None,
        }
    }

    /// ID of the user who originated this event; used to suppress self-echo.
    fn sender_id(&self) -> Option<&str> {
        match self {
            WsEvent::UserJoined { user_id, .. } => Some(user_id),
            WsEvent::CursorUpdate { sender_id, .. } => Some(sender_id),
            WsEvent::ViewportSync { sender_id, .. } => Some(sender_id),
            WsEvent::EditReceived { sender_id, .. } => Some(sender_id),
            _ => None,
        }
    }
}

// ── Client → server messages ──────────────────────────────────────────────

/// Messages a client can send over the WebSocket.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsClientMsg {
    // ── Legacy ────────────────────────────────────────────────────────────
    /// Legacy cursor update (flat z/y/x).
    Cursor { z: f32, y: f32, x: f32 },

    // ── Rich cursor / viewport ────────────────────────────────────────────
    /// Rich cursor position.  `volume_id` overrides the connection's volume.
    CursorMove {
        volume_id: String,
        position: [f32; 3],
    },
    /// Viewport state update.
    ViewportUpdate {
        volume_id: String,
        slice_z: u64,
        zoom: f32,
        center: [f32; 2],
    },

    // ── Edit streaming ────────────────────────────────────────────────────
    /// Broadcast in-progress edits to other viewers.
    EditBroadcast {
        segment_id: String,
        edits: Vec<serde_json::Value>,
    },

    // ── Misc ──────────────────────────────────────────────────────────────
    /// Keepalive.
    Ping,
}

// ── WS upgrade + query ────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct WsQuery {
    pub user_id: String,
    pub volume_id: String,
    /// Display name shown to other users (defaults to `user_id`).
    pub user_name: Option<String>,
    /// Cursor highlight colour as `r,g,b` floats 0–1 (defaults to white).
    pub color: Option<String>,
}

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    Query(q): Query<WsQuery>,
    State(state): State<Arc<AppState>>,
) -> Response {
    let user_name = q.user_name.unwrap_or_else(|| q.user_id.clone());
    let color = parse_color(q.color.as_deref()).unwrap_or([1.0, 1.0, 1.0]);
    ws.on_upgrade(move |socket| {
        handle_socket(socket, state, q.user_id, q.volume_id, user_name, color)
    })
}

// ── Socket loop ───────────────────────────────────────────────────────────

async fn handle_socket(
    mut socket: WebSocket,
    state: Arc<AppState>,
    user_id: String,
    volume_id: String,
    user_name: String,
    color: [f32; 3],
) {
    // Scale up resources for this new session.
    state.resources.user_connected();

    // Register presence and get current user list for this volume.
    let current_users: Vec<String> = {
        let mut presence = state.presence.lock().unwrap();
        let sessions = presence.entry(volume_id.clone()).or_default();
        sessions.push(UserSession {
            user_id: user_id.clone(),
            volume_id: volume_id.clone(),
            connected_at: Instant::now(),
        });
        sessions.iter().map(|s| s.user_id.clone()).collect()
    };

    // Send current presence list to the new client.
    let presence_msg = WsEvent::PresenceList {
        volume_id: volume_id.clone(),
        users: current_users,
    };
    if let Ok(text) = serde_json::to_string(&presence_msg) {
        if socket.send(Message::Text(text.into())).await.is_err() {
            remove_presence(&state, &user_id, &volume_id);
            state.resources.user_disconnected();
            return;
        }
    }

    // Broadcast UserJoined to all other clients.
    let _ = state.events.send(WsEvent::UserJoined {
        user_id: user_id.clone(),
        volume_id: volume_id.clone(),
    });

    let mut rx = state.events.subscribe();

    // Per-session throttle state: track when we last forwarded a cursor/viewport event.
    let mut last_cursor_broadcast = Instant::now() - CURSOR_THROTTLE;

    loop {
        tokio::select! {
            // Forward server events to this client.
            Ok(event) = rx.recv() => {
                // Filter to events for our volume.
                if event.volume_id() != Some(volume_id.as_str()) {
                    continue;
                }
                // Don't echo our own events back (UserJoined, CursorUpdate, etc.).
                if event.sender_id() == Some(user_id.as_str()) {
                    continue;
                }
                let Ok(text) = serde_json::to_string(&event) else { continue };
                if socket.send(Message::Text(text.into())).await.is_err() {
                    break;
                }
            }
            // Handle incoming client messages.
            msg = socket.recv() => {
                match msg {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<WsClientMsg>(&text) {
                            // ── Legacy cursor ──────────────────────────────
                            Ok(WsClientMsg::Cursor { z, y, x }) => {
                                let _ = state.events.send(WsEvent::CursorMoved {
                                    user_id: user_id.clone(),
                                    volume_id: volume_id.clone(),
                                    z, y, x,
                                });
                            }
                            // ── Rich cursor ────────────────────────────────
                            Ok(WsClientMsg::CursorMove { volume_id: vid, position }) => {
                                let now = Instant::now();
                                if now.duration_since(last_cursor_broadcast) >= CURSOR_THROTTLE {
                                    last_cursor_broadcast = now;
                                    let _ = state.events.send(WsEvent::CursorUpdate {
                                        user_id: user_id.clone(),
                                        user_name: user_name.clone(),
                                        volume_id: vid,
                                        position,
                                        color,
                                        sender_id: user_id.clone(),
                                    });
                                }
                            }
                            // ── Viewport ───────────────────────────────────
                            Ok(WsClientMsg::ViewportUpdate { volume_id: vid, slice_z, zoom, center }) => {
                                let now = Instant::now();
                                if now.duration_since(last_cursor_broadcast) >= CURSOR_THROTTLE {
                                    last_cursor_broadcast = now;
                                    let _ = state.events.send(WsEvent::ViewportSync {
                                        user_id: user_id.clone(),
                                        volume_id: vid,
                                        slice_z,
                                        zoom,
                                        center,
                                        sender_id: user_id.clone(),
                                    });
                                }
                            }
                            // ── Edit streaming ─────────────────────────────
                            Ok(WsClientMsg::EditBroadcast { segment_id, edits }) => {
                                let _ = state.events.send(WsEvent::EditReceived {
                                    volume_id: volume_id.clone(),
                                    segment_id,
                                    author: user_id.clone(),
                                    edits,
                                    sender_id: user_id.clone(),
                                });
                            }
                            // ── Ping ───────────────────────────────────────
                            Ok(WsClientMsg::Ping) => {
                                let Ok(pong) = serde_json::to_string(&WsEvent::Pong) else { continue };
                                if socket.send(Message::Text(pong.into())).await.is_err() {
                                    break;
                                }
                            }
                            Err(_) => {} // Ignore unknown messages
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }

    // Cleanup on disconnect.
    remove_presence(&state, &user_id, &volume_id);
    state.resources.user_disconnected();
    let _ = state.events.send(WsEvent::UserLeft {
        user_id: user_id.clone(),
        volume_id: volume_id.clone(),
    });
}

// ── Helpers ───────────────────────────────────────────────────────────────

/// Remove a user session from the presence map.
fn remove_presence(state: &AppState, user_id: &str, volume_id: &str) {
    let mut presence = state.presence.lock().unwrap();
    if let Some(sessions) = presence.get_mut(volume_id) {
        sessions.retain(|s| s.user_id != user_id);
        if sessions.is_empty() {
            presence.remove(volume_id);
        }
    }
}

/// Parse `"r,g,b"` color string into `[f32; 3]`, clamping each channel to 0–1.
fn parse_color(s: Option<&str>) -> Option<[f32; 3]> {
    let s = s?;
    let parts: Vec<f32> = s.split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok())
        .collect();
    if parts.len() == 3 {
        Some([
            parts[0].clamp(0.0, 1.0),
            parts[1].clamp(0.0, 1.0),
            parts[2].clamp(0.0, 1.0),
        ])
    } else {
        None
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tokio::time::timeout;

    fn test_state() -> Arc<AppState> {
        let conn = crate::db::open(std::path::Path::new(":memory:")).unwrap();
        AppState::new(conn, PathBuf::from("/tmp"))
    }

    // ── Presence ──────────────────────────────────────────────────────────

    #[test]
    fn presence_add_remove() {
        let state = test_state();
        {
            let mut p = state.presence.lock().unwrap();
            p.entry("vol1".into()).or_default().push(UserSession {
                user_id: "alice".into(),
                volume_id: "vol1".into(),
                connected_at: Instant::now(),
            });
        }
        assert_eq!(state.presence.lock().unwrap()["vol1"].len(), 1);
        remove_presence(&state, "alice", "vol1");
        assert!(state.presence.lock().unwrap().get("vol1").is_none());
    }

    // ── Volume filtering ──────────────────────────────────────────────────

    #[test]
    fn event_filter_correct_volume() {
        let ev = WsEvent::UserJoined { user_id: "a".into(), volume_id: "vol1".into() };
        assert_eq!(ev.volume_id(), Some("vol1"));
    }

    #[test]
    fn cursor_update_volume_id() {
        let ev = WsEvent::CursorUpdate {
            user_id: "a".into(), user_name: "A".into(),
            volume_id: "vol1".into(), position: [1.0, 2.0, 3.0],
            color: [1.0, 0.0, 0.0], sender_id: "a".into(),
        };
        assert_eq!(ev.volume_id(), Some("vol1"));
    }

    #[test]
    fn viewport_sync_volume_id() {
        let ev = WsEvent::ViewportSync {
            user_id: "a".into(), volume_id: "vol2".into(),
            slice_z: 10, zoom: 1.5, center: [0.5, 0.5],
            sender_id: "a".into(),
        };
        assert_eq!(ev.volume_id(), Some("vol2"));
    }

    #[test]
    fn pong_has_no_volume() {
        assert_eq!(WsEvent::Pong.volume_id(), None);
    }

    // ── Sender filtering ──────────────────────────────────────────────────

    #[test]
    fn sender_id_correct_for_cursor_update() {
        let ev = WsEvent::CursorUpdate {
            user_id: "alice".into(), user_name: "Alice".into(),
            volume_id: "vol1".into(), position: [0.0; 3],
            color: [1.0; 3], sender_id: "alice".into(),
        };
        assert_eq!(ev.sender_id(), Some("alice"));
    }

    #[test]
    fn sender_id_correct_for_edit_received() {
        let ev = WsEvent::EditReceived {
            volume_id: "v".into(), segment_id: "s".into(),
            author: "bob".into(), edits: vec![],
            sender_id: "bob".into(),
        };
        assert_eq!(ev.sender_id(), Some("bob"));
    }

    #[test]
    fn sender_id_none_for_segment_updated() {
        let ev = WsEvent::SegmentUpdated {
            volume_id: "v".into(), segment_id: "s".into(), updated_by: "x".into(),
        };
        assert_eq!(ev.sender_id(), None);
    }

    // ── Broadcast correctness ─────────────────────────────────────────────

    /// CursorUpdate is forwarded to subscribers on the same volume.
    #[tokio::test]
    async fn cursor_update_broadcast_to_same_volume() {
        let state = test_state();
        let mut rx = state.events.subscribe();

        state.events.send(WsEvent::CursorUpdate {
            user_id: "alice".into(), user_name: "Alice".into(),
            volume_id: "vol1".into(), position: [1.0, 2.0, 3.0],
            color: [1.0, 0.0, 0.0], sender_id: "alice".into(),
        }).unwrap();

        let ev = timeout(Duration::from_millis(100), rx.recv()).await
            .expect("timed out").expect("recv error");
        assert!(matches!(ev, WsEvent::CursorUpdate { ref user_id, .. } if user_id == "alice"));
    }

    /// CursorUpdate for vol2 is NOT delivered to a vol1 subscriber.
    #[tokio::test]
    async fn cursor_update_not_broadcast_to_different_volume() {
        let state = test_state();
        let mut rx = state.events.subscribe();

        state.events.send(WsEvent::CursorUpdate {
            user_id: "alice".into(), user_name: "Alice".into(),
            volume_id: "vol2".into(),          // different volume
            position: [1.0, 2.0, 3.0],
            color: [1.0, 0.0, 0.0], sender_id: "alice".into(),
        }).unwrap();

        let ev = timeout(Duration::from_millis(50), rx.recv()).await
            .expect("timed out").expect("recv error");
        // The event was broadcast at the channel level.  The volume filter
        // lives inside handle_socket, which we test through volume_id().
        assert_eq!(ev.volume_id(), Some("vol2"));
        // A vol1 listener would see volume_id() != "vol1" and skip it.
        assert_ne!(ev.volume_id(), Some("vol1"));
    }

    /// CursorUpdate has sender_id set so handle_socket suppresses self-echo.
    #[test]
    fn cursor_update_not_echoed_to_sender() {
        let ev = WsEvent::CursorUpdate {
            user_id: "alice".into(), user_name: "Alice".into(),
            volume_id: "vol1".into(), position: [0.0; 3],
            color: [1.0; 3], sender_id: "alice".into(),
        };
        // A socket loop for "alice" would see sender_id() == Some("alice") and skip.
        assert_eq!(ev.sender_id(), Some("alice"));
        // A socket loop for "bob" would not skip.
        assert_ne!(ev.sender_id(), Some("bob"));
    }

    /// ViewportSync broadcast is received.
    #[tokio::test]
    async fn viewport_update_broadcast_correctly() {
        let state = test_state();
        let mut rx = state.events.subscribe();

        state.events.send(WsEvent::ViewportSync {
            user_id: "bob".into(), volume_id: "vol1".into(),
            slice_z: 42, zoom: 2.0, center: [0.1, 0.2],
            sender_id: "bob".into(),
        }).unwrap();

        let ev = timeout(Duration::from_millis(100), rx.recv()).await
            .expect("timed out").expect("recv error");
        match ev {
            WsEvent::ViewportSync { user_id, slice_z, zoom, center, .. } => {
                assert_eq!(user_id, "bob");
                assert_eq!(slice_z, 42);
                assert!((zoom - 2.0).abs() < 1e-5);
                assert!((center[0] - 0.1).abs() < 1e-5);
            }
            other => panic!("expected ViewportSync, got {other:?}"),
        }
    }

    /// EditBroadcast is relayed with the correct author.
    #[tokio::test]
    async fn edit_broadcast_relayed_with_author() {
        let state = test_state();
        let mut rx = state.events.subscribe();

        let edits = vec![serde_json::json!({"op": "displace", "vertex": 1})];
        state.events.send(WsEvent::EditReceived {
            volume_id: "vol1".into(),
            segment_id: "seg1".into(),
            author: "alice".into(),
            edits: edits.clone(),
            sender_id: "alice".into(),
        }).unwrap();

        let ev = timeout(Duration::from_millis(100), rx.recv()).await
            .expect("timed out").expect("recv error");
        match ev {
            WsEvent::EditReceived { author, segment_id, edits: got, .. } => {
                assert_eq!(author, "alice");
                assert_eq!(segment_id, "seg1");
                assert_eq!(got.len(), 1);
            }
            other => panic!("expected EditReceived, got {other:?}"),
        }
    }

    /// sender_id is stripped from JSON (not visible to clients).
    #[test]
    fn sender_id_not_serialized() {
        let ev = WsEvent::CursorUpdate {
            user_id: "a".into(), user_name: "A".into(),
            volume_id: "v".into(), position: [0.0; 3],
            color: [1.0; 3], sender_id: "a".into(),
        };
        let json = serde_json::to_string(&ev).unwrap();
        assert!(!json.contains("sender_id"), "sender_id should not appear in wire JSON: {json}");
    }

    // ── Throttle ──────────────────────────────────────────────────────────

    /// Rapid cursor moves are throttled: only the first of a burst passes.
    #[test]
    fn throttle_drops_rapid_cursor_moves() {
        // Simulate the throttle logic directly.
        let mut last = Instant::now() - CURSOR_THROTTLE; // ready to send
        let mut sent = 0u32;

        for _ in 0..10 {
            let now = Instant::now();
            if now.duration_since(last) >= CURSOR_THROTTLE {
                last = now;
                sent += 1;
            }
            // No sleep — all 10 iterations happen within < 1 ms so only 1 passes.
        }
        assert_eq!(sent, 1, "burst of 10 rapid moves should produce exactly 1 broadcast");
    }

    /// After the throttle window expires the next move goes through.
    #[tokio::test]
    async fn throttle_allows_after_window() {
        let mut last = Instant::now() - CURSOR_THROTTLE;
        let mut sent = 0u32;

        // First move — should pass.
        if Instant::now().duration_since(last) >= CURSOR_THROTTLE {
            last = Instant::now();
            sent += 1;
        }

        // Wait past the window.
        tokio::time::sleep(CURSOR_THROTTLE + Duration::from_millis(5)).await;

        // Second move — should pass.
        if Instant::now().duration_since(last) >= CURSOR_THROTTLE {
            sent += 1;
        }

        assert_eq!(sent, 2);
    }

    // ── Legacy message compat ─────────────────────────────────────────────

    #[tokio::test]
    async fn broadcast_user_joined_received() {
        let state = test_state();
        let mut rx = state.events.subscribe();
        state.events.send(WsEvent::UserJoined {
            user_id: "alice".into(), volume_id: "vol1".into(),
        }).unwrap();
        let ev = timeout(Duration::from_millis(100), rx.recv()).await
            .expect("timed out").expect("recv error");
        assert!(matches!(ev, WsEvent::UserJoined { ref user_id, .. } if user_id == "alice"));
    }

    #[tokio::test]
    async fn broadcast_cursor_moved() {
        let state = test_state();
        let mut rx = state.events.subscribe();
        state.events.send(WsEvent::CursorMoved {
            user_id: "bob".into(), volume_id: "vol2".into(),
            z: 1.5, y: 2.5, x: 3.5,
        }).unwrap();
        let ev = timeout(Duration::from_millis(100), rx.recv()).await
            .expect("timed out").expect("recv error");
        match ev {
            WsEvent::CursorMoved { user_id, z, y, x, .. } => {
                assert_eq!(user_id, "bob");
                assert!((z - 1.5).abs() < 1e-5);
                assert!((y - 2.5).abs() < 1e-5);
                assert!((x - 3.5).abs() < 1e-5);
            }
            other => panic!("expected CursorMoved, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn user_left_broadcast_on_remove() {
        let state = test_state();
        let mut rx = state.events.subscribe();
        {
            let mut p = state.presence.lock().unwrap();
            p.entry("vol1".into()).or_default().push(UserSession {
                user_id: "alice".into(), volume_id: "vol1".into(), connected_at: Instant::now(),
            });
        }
        remove_presence(&state, "alice", "vol1");
        state.events.send(WsEvent::UserLeft {
            user_id: "alice".into(), volume_id: "vol1".into(),
        }).unwrap();
        let ev = timeout(Duration::from_millis(100), rx.recv()).await
            .expect("timed out").expect("recv error");
        assert!(matches!(ev, WsEvent::UserLeft { ref user_id, .. } if user_id == "alice"));
    }

    // ── Serialization ─────────────────────────────────────────────────────

    #[test]
    fn ws_event_serialization() {
        let ev = WsEvent::CursorMoved {
            user_id: "u".into(), volume_id: "v".into(), z: 1.0, y: 2.0, x: 3.0,
        };
        let s = serde_json::to_string(&ev).unwrap();
        assert!(s.contains("\"type\":\"cursor_moved\""));
        assert!(s.contains("\"z\":1.0"));
    }

    #[test]
    fn client_msg_deserialization() {
        let ping: WsClientMsg = serde_json::from_str(r#"{"type":"ping"}"#).unwrap();
        assert!(matches!(ping, WsClientMsg::Ping));

        let cursor: WsClientMsg = serde_json::from_str(
            r#"{"type":"cursor","z":1.0,"y":2.0,"x":3.0}"#
        ).unwrap();
        assert!(matches!(cursor, WsClientMsg::Cursor { z, .. } if (z - 1.0).abs() < 1e-5));
    }

    #[test]
    fn cursor_move_client_msg_deserialization() {
        let msg: WsClientMsg = serde_json::from_str(
            r#"{"type":"cursor_move","volume_id":"vol1","position":[1.0,2.0,3.0]}"#
        ).unwrap();
        match msg {
            WsClientMsg::CursorMove { volume_id, position } => {
                assert_eq!(volume_id, "vol1");
                assert!((position[0] - 1.0).abs() < 1e-5);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn viewport_update_client_msg_deserialization() {
        let msg: WsClientMsg = serde_json::from_str(
            r#"{"type":"viewport_update","volume_id":"v","slice_z":10,"zoom":2.0,"center":[0.5,0.5]}"#
        ).unwrap();
        assert!(matches!(msg, WsClientMsg::ViewportUpdate { slice_z: 10, .. }));
    }

    #[test]
    fn edit_broadcast_client_msg_deserialization() {
        let msg: WsClientMsg = serde_json::from_str(
            r#"{"type":"edit_broadcast","segment_id":"seg1","edits":[{"op":"displace"}]}"#
        ).unwrap();
        match msg {
            WsClientMsg::EditBroadcast { segment_id, edits } => {
                assert_eq!(segment_id, "seg1");
                assert_eq!(edits.len(), 1);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    // ── parse_color ───────────────────────────────────────────────────────

    #[test]
    fn parse_color_valid() {
        let c = parse_color(Some("1.0,0.5,0.0")).unwrap();
        assert!((c[0] - 1.0).abs() < 1e-5);
        assert!((c[1] - 0.5).abs() < 1e-5);
        assert!((c[2] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn parse_color_clamps() {
        let c = parse_color(Some("2.0,-1.0,0.5")).unwrap();
        assert!((c[0] - 1.0).abs() < 1e-5);
        assert!((c[1] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn parse_color_none_returns_none() {
        assert!(parse_color(None).is_none());
    }

    #[test]
    fn parse_color_invalid_returns_none() {
        assert!(parse_color(Some("not,a,color")).is_none());
        assert!(parse_color(Some("1.0,0.5")).is_none()); // only 2 components
    }
}
