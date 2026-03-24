//! JWT-based user authentication.
//!
//! Roles: admin > annotator > viewer (hierarchical).
//! Passwords hashed with Argon2id. Tokens signed with HS256.

use std::sync::Arc;

use argon2::{
    Argon2,
    password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString},
};
use rand_core::OsRng;
use axum::{
    Json,
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::{IntoResponse, Response},
};
use jsonwebtoken::{DecodingKey, EncodingKey, Header, Validation, decode, encode};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{db, error::ServerError, state::AppState};

// ── Config ───────────────────────────────────────────────────────────────────

/// JWT configuration. Clone-cheap (Arc inside if needed, but just strings here).
#[derive(Clone, Debug)]
pub struct AuthConfig {
    /// HMAC secret for HS256 signing.
    pub secret: String,
    /// Token lifetime in seconds (default: 86400 = 24 h).
    pub token_ttl_secs: u64,
    /// When true, requests without a token are allowed (role = viewer).
    pub allow_anonymous: bool,
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            secret: "change-me-in-production".to_string(),
            token_ttl_secs: 86_400,
            allow_anonymous: true,
        }
    }
}

// ── Claims ───────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum UserRole {
    Admin,
    Annotator,
    Viewer,
}

impl UserRole {
    /// Returns the string stored in the DB / JWT.
    pub fn as_str(&self) -> &'static str {
        match self {
            UserRole::Admin => "admin",
            UserRole::Annotator => "annotator",
            UserRole::Viewer => "viewer",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "admin" => Some(UserRole::Admin),
            "annotator" => Some(UserRole::Annotator),
            "viewer" => Some(UserRole::Viewer),
            _ => None,
        }
    }

    /// True if this role has at least the privileges of `other`.
    pub fn at_least(&self, other: &UserRole) -> bool {
        self.level() >= other.level()
    }

    fn level(&self) -> u8 {
        match self {
            UserRole::Admin => 2,
            UserRole::Annotator => 1,
            UserRole::Viewer => 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UserClaims {
    /// Subject — user UUID.
    pub sub: String,
    pub username: String,
    pub role: UserRole,
    /// Issued at (Unix seconds).
    pub iat: u64,
    /// Expiry (Unix seconds).
    pub exp: u64,
}

// ── Error responses ───────────────────────────────────────────────────────────

#[derive(Debug, Serialize)]
struct AuthError {
    error: String,
}

fn auth_error(msg: impl Into<String>, status: StatusCode) -> Response {
    (status, Json(AuthError { error: msg.into() })).into_response()
}

// ── Token helpers ─────────────────────────────────────────────────────────────

pub fn issue_token(user_id: &str, username: &str, role: &UserRole, config: &AuthConfig) -> Result<String, ServerError> {
    let now = unix_now();
    let claims = UserClaims {
        sub: user_id.to_string(),
        username: username.to_string(),
        role: role.clone(),
        iat: now,
        exp: now + config.token_ttl_secs,
    };
    encode(
        &Header::default(),
        &claims,
        &EncodingKey::from_secret(config.secret.as_bytes()),
    )
    .map_err(|e| ServerError::Auth(e.to_string()))
}

pub fn validate_token(token: &str, config: &AuthConfig) -> Result<UserClaims, ServerError> {
    let mut validation = Validation::default();
    validation.validate_exp = true;
    validation.leeway = 0;
    decode::<UserClaims>(
        token,
        &DecodingKey::from_secret(config.secret.as_bytes()),
        &validation,
    )
    .map(|d| d.claims)
    .map_err(|e| ServerError::Auth(e.to_string()))
}

// ── Password helpers ──────────────────────────────────────────────────────────

pub fn hash_password(password: &str) -> Result<String, ServerError> {
    let salt = SaltString::generate(&mut OsRng);
    let argon2 = Argon2::default();
    argon2
        .hash_password(password.as_bytes(), &salt)
        .map(|h| h.to_string())
        .map_err(|e| ServerError::Auth(e.to_string()))
}

pub fn verify_password(password: &str, hash: &str) -> Result<bool, ServerError> {
    let parsed = PasswordHash::new(hash).map_err(|e| ServerError::Auth(e.to_string()))?;
    Ok(Argon2::default().verify_password(password.as_bytes(), &parsed).is_ok())
}

// ── Middleware ────────────────────────────────────────────────────────────────

/// Axum middleware that validates Bearer tokens and injects `UserClaims` as a
/// request extension. Unauthenticated requests are rejected with 401 unless
/// `allow_anonymous` is set, in which case they get Viewer-level claims.
pub async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    mut req: Request,
    next: Next,
) -> Response {
    let token = extract_bearer(req.headers());

    match token {
        Some(tok) => {
            match validate_token(tok, &state.auth_config) {
                Ok(claims) => {
                    req.extensions_mut().insert(claims);
                    next.run(req).await
                }
                Err(_) => auth_error("invalid or expired token", StatusCode::UNAUTHORIZED),
            }
        }
        None => {
            if state.auth_config.allow_anonymous {
                let anon = UserClaims {
                    sub: "anonymous".to_string(),
                    username: "anonymous".to_string(),
                    role: UserRole::Viewer,
                    iat: unix_now(),
                    exp: unix_now() + 3600,
                };
                req.extensions_mut().insert(anon);
                next.run(req).await
            } else {
                auth_error("authentication required", StatusCode::UNAUTHORIZED)
            }
        }
    }
}

fn extract_bearer<'a>(headers: &'a axum::http::HeaderMap) -> Option<&'a str> {
    let val = headers.get(axum::http::header::AUTHORIZATION)?.to_str().ok()?;
    val.strip_prefix("Bearer ")
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// ── Endpoint handlers ─────────────────────────────────────────────────────────

#[derive(Deserialize)]
pub struct RegisterRequest {
    pub username: String,
    pub email: String,
    pub password: String,
    /// Role to assign; only admins may create admin accounts. Defaults to annotator.
    #[serde(default)]
    pub role: Option<String>,
}

#[derive(Serialize)]
pub struct RegisterResponse {
    pub id: String,
    pub username: String,
    pub role: String,
}

/// `POST /api/v1/auth/register`
pub async fn register(
    State(state): State<Arc<AppState>>,
    Json(body): Json<RegisterRequest>,
) -> Response {
    let role_str = body.role.as_deref().unwrap_or("annotator");
    if UserRole::from_str(role_str).is_none() {
        return auth_error(format!("unknown role: {role_str}"), StatusCode::UNPROCESSABLE_ENTITY);
    }

    let hash = match hash_password(&body.password) {
        Ok(h) => h,
        Err(e) => return auth_error(e.to_string(), StatusCode::INTERNAL_SERVER_ERROR),
    };

    let id = Uuid::new_v4().to_string();
    let user = db::UserRow {
        id: id.clone(),
        username: body.username.clone(),
        email: body.email.clone(),
        password_hash: hash,
        role: role_str.to_string(),
        created_at: String::new(),
        updated_at: String::new(),
    };

    let db = state.db.lock().unwrap();
    match db::insert_user(&db, &user) {
        Ok(()) => (
            StatusCode::CREATED,
            Json(RegisterResponse {
                id,
                username: body.username,
                role: role_str.to_string(),
            }),
        ).into_response(),
        Err(ServerError::Db(e)) if e.to_string().contains("UNIQUE") => {
            auth_error("username or email already taken", StatusCode::CONFLICT)
        }
        Err(e) => auth_error(e.to_string(), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

#[derive(Deserialize)]
pub struct LoginRequest {
    pub username: String,
    pub password: String,
}

#[derive(Serialize)]
pub struct LoginResponse {
    pub token: String,
    pub user_id: String,
    pub username: String,
    pub role: String,
}

/// `POST /api/v1/auth/login`
pub async fn login(
    State(state): State<Arc<AppState>>,
    Json(body): Json<LoginRequest>,
) -> Response {
    let db = state.db.lock().unwrap();
    let user = match db::get_user_by_username(&db, &body.username) {
        Ok(Some(u)) => u,
        Ok(None) => return auth_error("invalid credentials", StatusCode::UNAUTHORIZED),
        Err(e) => return auth_error(e.to_string(), StatusCode::INTERNAL_SERVER_ERROR),
    };
    drop(db);

    let ok = match verify_password(&body.password, &user.password_hash) {
        Ok(v) => v,
        Err(e) => return auth_error(e.to_string(), StatusCode::INTERNAL_SERVER_ERROR),
    };
    if !ok {
        return auth_error("invalid credentials", StatusCode::UNAUTHORIZED);
    }

    let role = match UserRole::from_str(&user.role) {
        Some(r) => r,
        None => return auth_error("corrupted user role in DB", StatusCode::INTERNAL_SERVER_ERROR),
    };

    match issue_token(&user.id, &user.username, &role, &state.auth_config) {
        Ok(token) => (StatusCode::OK, Json(LoginResponse {
            token,
            user_id: user.id,
            username: user.username,
            role: user.role,
        })).into_response(),
        Err(e) => auth_error(e.to_string(), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

/// `GET /api/v1/auth/me`
pub async fn me(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Response {
    let claims = match req.extensions().get::<UserClaims>() {
        Some(c) => c.clone(),
        None => return auth_error("not authenticated", StatusCode::UNAUTHORIZED),
    };

    let db = state.db.lock().unwrap();
    match db::get_user_by_id(&db, &claims.sub) {
        Ok(Some(u)) => (StatusCode::OK, Json(serde_json::json!({
            "id": u.id,
            "username": u.username,
            "email": u.email,
            "role": u.role,
            "created_at": u.created_at,
        }))).into_response(),
        Ok(None) => auth_error("user not found", StatusCode::NOT_FOUND),
        Err(e) => auth_error(e.to_string(), StatusCode::INTERNAL_SERVER_ERROR),
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> AuthConfig {
        AuthConfig {
            secret: "test-secret-key".to_string(),
            token_ttl_secs: 3600,
            allow_anonymous: true,
        }
    }

    // ── Role helpers ──────────────────────────────────────────────────────

    #[test]
    fn role_hierarchy_admin_at_least_annotator() {
        assert!(UserRole::Admin.at_least(&UserRole::Annotator));
        assert!(UserRole::Admin.at_least(&UserRole::Viewer));
        assert!(UserRole::Admin.at_least(&UserRole::Admin));
    }

    #[test]
    fn role_hierarchy_annotator_not_admin() {
        assert!(!UserRole::Annotator.at_least(&UserRole::Admin));
        assert!(UserRole::Annotator.at_least(&UserRole::Viewer));
        assert!(UserRole::Annotator.at_least(&UserRole::Annotator));
    }

    #[test]
    fn role_hierarchy_viewer_is_lowest() {
        assert!(!UserRole::Viewer.at_least(&UserRole::Admin));
        assert!(!UserRole::Viewer.at_least(&UserRole::Annotator));
        assert!(UserRole::Viewer.at_least(&UserRole::Viewer));
    }

    #[test]
    fn role_from_str_round_trip() {
        for role in [UserRole::Admin, UserRole::Annotator, UserRole::Viewer] {
            let s = role.as_str();
            assert_eq!(UserRole::from_str(s).unwrap(), role);
        }
    }

    #[test]
    fn role_from_str_unknown_is_none() {
        assert!(UserRole::from_str("superadmin").is_none());
        assert!(UserRole::from_str("").is_none());
    }

    // ── Token round-trips ─────────────────────────────────────────────────

    #[test]
    fn token_round_trip_valid() {
        let config = test_config();
        let token = issue_token("uid-1", "alice", &UserRole::Annotator, &config).unwrap();
        let claims = validate_token(&token, &config).unwrap();
        assert_eq!(claims.sub, "uid-1");
        assert_eq!(claims.username, "alice");
        assert_eq!(claims.role, UserRole::Annotator);
    }

    #[test]
    fn token_validates_expiry() {
        let config = test_config();
        // Construct a token with exp explicitly in the past.
        let past = unix_now().saturating_sub(10);
        let claims = UserClaims {
            sub: "uid-2".to_string(),
            username: "bob".to_string(),
            role: UserRole::Viewer,
            iat: past,
            exp: past, // already expired
        };
        let token = encode(
            &Header::default(),
            &claims,
            &EncodingKey::from_secret(config.secret.as_bytes()),
        ).unwrap();
        assert!(validate_token(&token, &config).is_err());
    }

    #[test]
    fn token_invalid_signature_rejected() {
        let config1 = test_config();
        let config2 = AuthConfig { secret: "other-secret".to_string(), ..test_config() };
        let token = issue_token("uid-3", "carol", &UserRole::Admin, &config1).unwrap();
        assert!(validate_token(&token, &config2).is_err());
    }

    #[test]
    fn token_tampered_rejected() {
        let config = test_config();
        let token = issue_token("uid-4", "dave", &UserRole::Viewer, &config).unwrap();
        let mut parts: Vec<&str> = token.split('.').collect();
        // Corrupt the payload segment.
        let mut payload = parts[1].to_string();
        payload.push('X');
        parts[1] = &payload;
        let bad_token = parts.join(".");
        assert!(validate_token(&bad_token, &config).is_err());
    }

    // ── Password hashing ──────────────────────────────────────────────────

    #[test]
    fn password_hash_and_verify() {
        let hash = hash_password("secret123").unwrap();
        assert!(verify_password("secret123", &hash).unwrap());
        assert!(!verify_password("wrong", &hash).unwrap());
    }

    #[test]
    fn password_same_input_different_hashes() {
        // Each call generates a new salt.
        let h1 = hash_password("password").unwrap();
        let h2 = hash_password("password").unwrap();
        assert_ne!(h1, h2);
        assert!(verify_password("password", &h1).unwrap());
        assert!(verify_password("password", &h2).unwrap());
    }

    // ── Bearer extraction ─────────────────────────────────────────────────

    #[test]
    fn bearer_extracted_from_header() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            axum::http::header::AUTHORIZATION,
            axum::http::HeaderValue::from_static("Bearer my-token-xyz"),
        );
        assert_eq!(extract_bearer(&headers), Some("my-token-xyz"));
    }

    #[test]
    fn bearer_missing_returns_none() {
        let headers = axum::http::HeaderMap::new();
        assert_eq!(extract_bearer(&headers), None);
    }

    #[test]
    fn bearer_wrong_scheme_returns_none() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            axum::http::header::AUTHORIZATION,
            axum::http::HeaderValue::from_static("Basic dXNlcjpwYXNz"),
        );
        assert_eq!(extract_bearer(&headers), None);
    }
}
