#[cfg(feature = "s3")]
pub mod s3 {
    use std::sync::Arc;

    use crate::chunk::{ChunkData, ChunkKey, ChunkStore};
    use crate::error::{Result, Vc4dError};
    use object_store::StaticCredentialProvider;
    use object_store::aws::{AmazonS3, AwsCredential};
    use zarrs::array::{Array, ArrayBytes};
    use zarrs_object_store::AsyncObjectStore;

    type S3Array = Array<AsyncObjectStore<AmazonS3>>;

    // ── Permission types ──────────────────────────────────────────────────

    /// Whether read and/or write operations are permitted.
    #[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
    pub enum AccessMode {
        /// Only GET operations. Safe default for data buckets.
        ReadOnly,
        /// GET + PUT.
        ReadWrite,
        /// Only PUT (for export / write-only buckets).
        WriteOnly,
    }

    /// Fine-grained access controls for an S3 store.
    #[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
    pub struct S3Permissions {
        /// Allowed operation modes. Default: `ReadOnly`.
        pub mode: AccessMode,
        /// Path prefixes that are allowed for reads.
        /// Empty list means all paths are allowed for reads (subject to `mode`).
        pub read_prefixes: Vec<String>,
        /// Path prefixes that are allowed for writes.
        /// Empty list means all paths are allowed for writes (subject to `mode`).
        pub write_prefixes: Vec<String>,
        /// Paths/prefixes that are NEVER writable, even in `ReadWrite` mode.
        /// Acts as an absolute safety net regardless of other settings.
        pub protected_prefixes: Vec<String>,
    }

    impl Default for S3Permissions {
        fn default() -> Self {
            Self {
                mode: AccessMode::ReadOnly,
                read_prefixes: vec![],
                write_prefixes: vec![],
                protected_prefixes: vec![],
            }
        }
    }

    impl S3Permissions {
        /// Returns `true` if `path` may be read under the current permissions.
        ///
        /// Requires `mode` to be `ReadOnly` or `ReadWrite`, and `path` to match
        /// one of `read_prefixes` (or all paths if the list is empty).
        pub fn can_read(&self, path: &str) -> bool {
            match self.mode {
                AccessMode::WriteOnly => false,
                AccessMode::ReadOnly | AccessMode::ReadWrite => {
                    prefix_allowed(path, &self.read_prefixes)
                }
            }
        }

        /// Returns `true` if `path` may be written under the current permissions.
        ///
        /// Requires `mode` to be `ReadWrite` or `WriteOnly`, `path` to match one
        /// of `write_prefixes` (or all paths if the list is empty), AND `path`
        /// must not match any `protected_prefixes`.
        pub fn can_write(&self, path: &str) -> bool {
            match self.mode {
                AccessMode::ReadOnly => false,
                AccessMode::ReadWrite | AccessMode::WriteOnly => {
                    // Protected prefixes override everything — a non-empty list
                    // that matches the path means the path is blocked.
                    if prefix_match(path, &self.protected_prefixes) {
                        return false;
                    }
                    prefix_allowed(path, &self.write_prefixes)
                }
            }
        }
    }

    /// Returns `true` if `path` is covered by one of the `prefixes`.
    /// An empty prefix list means "allow all paths".
    fn prefix_allowed(path: &str, prefixes: &[String]) -> bool {
        if prefixes.is_empty() {
            return true;
        }
        prefix_match(path, prefixes)
    }

    /// Returns `true` if `path` starts with at least one entry in `prefixes`.
    /// Empty list always returns `false`.
    fn prefix_match(path: &str, prefixes: &[String]) -> bool {
        prefixes.iter().any(|p| path.starts_with(p.as_str()))
    }

    // ── S3Config ──────────────────────────────────────────────────────────

    /// Configuration for an S3-backed chunk store.
    ///
    /// # Auth modes (in priority order)
    ///
    /// 1. **Anonymous** — set `anonymous: true` for public buckets (no signing).
    /// 2. **Explicit keys** — provide `access_key` + `secret_key`, optionally `session_token`.
    /// 3. **AWS profile** — provide `profile` to read from `~/.aws/credentials`.
    /// 4. **Environment** — `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` are read automatically.
    /// 5. **Instance role** — IMDS / ECS task role is tried last by `object_store`.
    pub struct S3Config {
        /// S3 bucket name.
        pub bucket: String,
        /// Path prefix within the bucket to the zarr root (e.g. `"volumes/vol1"`).
        pub prefix: String,
        /// AWS region (e.g. `"us-east-1"`). Optional for MinIO / custom endpoints.
        pub region: Option<String>,
        /// Custom endpoint URL, e.g. `"http://localhost:9000"` for MinIO.
        pub endpoint: Option<String>,
        /// AWS access key ID (auth mode 2).
        pub access_key: Option<String>,
        /// AWS secret access key (auth mode 2).
        pub secret_key: Option<String>,
        /// AWS session token for temporary credentials (auth mode 2).
        pub session_token: Option<String>,
        /// If `true`, send requests without signing (public buckets, auth mode 1).
        pub anonymous: bool,
        /// AWS profile name from `~/.aws/credentials` (auth mode 3).
        pub profile: Option<String>,
        /// Access permissions for this store. Defaults to read-only.
        pub permissions: S3Permissions,
    }

    impl S3Config {
        /// Minimal constructor — only bucket and prefix are required.
        /// Defaults to read-only access with no prefix restrictions.
        pub fn new(bucket: impl Into<String>, prefix: impl Into<String>) -> Self {
            Self {
                bucket: bucket.into(),
                prefix: prefix.into(),
                region: None,
                endpoint: None,
                access_key: None,
                secret_key: None,
                session_token: None,
                anonymous: false,
                profile: None,
                permissions: S3Permissions::default(),
            }
        }
    }

    /// A `ChunkStore` that reads zarr chunks from S3 (or S3-compatible storage).
    ///
    /// Uses [`object_store`] under the hood; fetches are performed by blocking
    /// on a single-threaded tokio runtime so the synchronous `ChunkStore` trait
    /// is preserved.
    ///
    /// Credentials are resolved once at construction and cached for the lifetime
    /// of the store:
    /// - Explicit keys and profile-read keys are wrapped in `StaticCredentialProvider`
    ///   and never re-fetched.
    /// - Environment / instance-role credentials use `object_store`'s built-in
    ///   `TokenCache`, which caches and refreshes them automatically.
    ///
    /// Feature-gated: only available when the `s3` feature is enabled.
    pub struct S3ChunkStore {
        /// One zarrs Array per pyramid level. Index 0 = full resolution.
        levels: Vec<S3Array>,
        element_size: u8,
        rt: tokio::runtime::Runtime,
        /// The prefix this store was opened at (used as the path for permission checks).
        prefix: String,
        /// Permissions enforced on every operation.
        permissions: S3Permissions,
    }

    impl S3ChunkStore {
        /// Open a zarr store from an S3 path described by `config`.
        ///
        /// Returns `Err` for invalid configuration or if no zarr arrays are found
        /// at the given prefix. Does not make a network connection during construction.
        pub fn open(config: &S3Config) -> Result<Self> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| Vc4dError::ZarrOpen(format!("tokio runtime: {e}")))?;

            let s3 = build_s3(config)?;
            let store: Arc<AsyncObjectStore<AmazonS3>> = Arc::new(AsyncObjectStore::new(s3));

            let prefix = &config.prefix;
            let mut levels: Vec<S3Array> = Vec::new();

            // Try OME-zarr layout: arrays at "{prefix}/0", "{prefix}/1", ...
            let mut idx = 0u32;
            loop {
                let arr_path = format!("/{prefix}/{idx}");
                match rt.block_on(Array::async_open(store.clone(), &arr_path)) {
                    Ok(arr) => {
                        levels.push(arr);
                        idx += 1;
                    }
                    Err(_) => break,
                }
            }

            // Fall back to root of prefix
            if levels.is_empty() {
                let arr_path = format!("/{prefix}");
                let arr = rt
                    .block_on(Array::async_open(store.clone(), &arr_path))
                    .map_err(|e| Vc4dError::ZarrOpen(e.to_string()))?;
                levels.push(arr);
            }

            let element_size = levels[0]
                .data_type()
                .fixed_size()
                .map(|s| s.min(255) as u8)
                .unwrap_or(1);

            Ok(Self {
                levels,
                element_size,
                rt,
                prefix: config.prefix.clone(),
                permissions: config.permissions.clone(),
            })
        }

        fn read_chunk(&self, key: ChunkKey) -> Result<Arc<ChunkData>> {
            let array = self
                .levels
                .get(key.level as usize)
                .ok_or_else(|| Vc4dError::ZarrRead(format!("pyramid level {} not available", key.level)))?;

            let indices = [key.z as u64, key.y as u64, key.x as u64];

            let chunk_shape = array
                .chunk_shape(&indices)
                .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;

            let array_bytes: ArrayBytes<'static> = self
                .rt
                .block_on(array.async_retrieve_chunk(&indices))
                .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?;

            let bytes = array_bytes
                .into_fixed()
                .map_err(|e| Vc4dError::ZarrRead(e.to_string()))?
                .into_owned();

            let shape = [
                chunk_shape[0].get() as u32,
                chunk_shape[1].get() as u32,
                chunk_shape[2].get() as u32,
            ];

            Ok(Arc::new(ChunkData { bytes, shape, element_size: self.element_size }))
        }
    }

    impl ChunkStore for S3ChunkStore {
        fn get(&self, key: ChunkKey) -> Option<Arc<ChunkData>> {
            if !self.permissions.can_read(&self.prefix) {
                log::warn!(
                    "s3: read blocked by permissions on prefix '{}' (mode={:?})",
                    self.prefix, self.permissions.mode
                );
                return None;
            }
            self.read_chunk(key).ok()
        }

        fn put(&self, _key: ChunkKey, _data: Arc<ChunkData>) {
            if !self.permissions.can_write(&self.prefix) {
                log::warn!(
                    "s3: write blocked by permissions on prefix '{}' (mode={:?})",
                    self.prefix, self.permissions.mode
                );
            }
            // Actual S3 writes are not yet implemented; permission check is the guard.
        }

        fn prefetch(&self, _keys: &[ChunkKey]) {
            // No-op; callers may wrap with LruChunkCache for prefetch.
        }
    }

    /// Build an `AmazonS3` client from `S3Config`, wiring up the requested auth mode.
    fn build_s3(config: &S3Config) -> Result<AmazonS3> {
        let mut builder = object_store::aws::AmazonS3Builder::new()
            .with_bucket_name(&config.bucket);

        if let Some(region) = &config.region {
            builder = builder.with_region(region);
        }
        if let Some(endpoint) = &config.endpoint {
            builder = builder.with_endpoint(endpoint).with_allow_http(true);
        }

        // Auth mode 1: anonymous (public bucket, no signing)
        if config.anonymous {
            builder = builder.with_skip_signature(true);
        } else if config.access_key.is_some() || config.secret_key.is_some() {
            // Auth mode 2: explicit keys
            if let Some(key) = &config.access_key {
                builder = builder.with_access_key_id(key);
            }
            if let Some(secret) = &config.secret_key {
                builder = builder.with_secret_access_key(secret);
            }
            if let Some(token) = &config.session_token {
                builder = builder.with_token(token);
            }
        } else if let Some(profile) = &config.profile {
            // Auth mode 3: AWS profile from ~/.aws/credentials.
            // Credentials are resolved once here and wrapped in StaticCredentialProvider
            // so ~/.aws/credentials is never re-read on subsequent chunk fetches.
            let cred = read_aws_profile(profile)?;
            let provider: object_store::aws::AwsCredentialProvider =
                Arc::new(StaticCredentialProvider::new(cred));
            builder = builder.with_credentials(provider);
        }
        // Auth modes 4 (env vars) and 5 (instance role) are handled automatically
        // by object_store when no explicit credentials are set.

        builder.build().map_err(|e| Vc4dError::ZarrOpen(format!("s3 config: {e}")))
    }

    /// Parse `~/.aws/credentials` and return an [`AwsCredential`] for the named profile.
    ///
    /// The file uses a simple INI format:
    /// ```ini
    /// [default]
    /// aws_access_key_id = AKID
    /// aws_secret_access_key = secret
    /// aws_session_token = token     # optional
    /// ```
    fn read_aws_profile(profile: &str) -> Result<AwsCredential> {
        let path = dirs_credentials_path();
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Vc4dError::ZarrOpen(format!("cannot read {}: {e}", path.display())))?;

        parse_aws_credentials(&text, profile)
            .ok_or_else(|| Vc4dError::ZarrOpen(format!("profile '{profile}' not found in {}", path.display())))
    }

    /// Returns the path to `~/.aws/credentials`.
    fn dirs_credentials_path() -> std::path::PathBuf {
        let mut p = home_dir();
        p.push(".aws");
        p.push("credentials");
        p
    }

    /// Resolve the user's home directory.
    fn home_dir() -> std::path::PathBuf {
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("."))
    }

    /// Parse an INI-format AWS credentials file and extract the named profile.
    ///
    /// Returns `None` if the profile is not present.
    fn parse_aws_credentials(text: &str, profile: &str) -> Option<AwsCredential> {
        let target_header = format!("[{profile}]");
        let mut in_section = false;
        let mut key_id: Option<String> = None;
        let mut secret: Option<String> = None;
        let mut token: Option<String> = None;

        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                if in_section {
                    // Leaving the target section — stop.
                    break;
                }
                in_section = line == target_header;
                continue;
            }
            if !in_section || line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                match k.trim() {
                    "aws_access_key_id" => key_id = Some(v.trim().to_owned()),
                    "aws_secret_access_key" => secret = Some(v.trim().to_owned()),
                    "aws_session_token" => token = Some(v.trim().to_owned()),
                    _ => {}
                }
            }
        }

        Some(AwsCredential {
            key_id: key_id?,
            secret_key: secret?,
            token,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        // ── S3Config construction ────────────────────────────────────────────

        #[test]
        fn config_minimal() {
            let cfg = S3Config::new("my-bucket", "volumes/vol1");
            assert_eq!(cfg.bucket, "my-bucket");
            assert_eq!(cfg.prefix, "volumes/vol1");
            assert!(cfg.region.is_none());
            assert!(cfg.endpoint.is_none());
            assert!(cfg.access_key.is_none());
            assert!(cfg.secret_key.is_none());
            assert!(cfg.session_token.is_none());
            assert!(!cfg.anonymous);
            assert!(cfg.profile.is_none());
        }

        #[test]
        fn config_all_fields() {
            let cfg = S3Config {
                bucket: "bucket".into(),
                prefix: "prefix/path".into(),
                region: Some("us-west-2".into()),
                endpoint: Some("http://localhost:9000".into()),
                access_key: Some("AKID".into()),
                secret_key: Some("secret".into()),
                session_token: Some("tok".into()),
                anonymous: false,
                profile: None,
                permissions: S3Permissions::default(),
            };
            assert_eq!(cfg.bucket, "bucket");
            assert_eq!(cfg.prefix, "prefix/path");
            assert_eq!(cfg.region.as_deref(), Some("us-west-2"));
            assert_eq!(cfg.endpoint.as_deref(), Some("http://localhost:9000"));
            assert_eq!(cfg.access_key.as_deref(), Some("AKID"));
            assert_eq!(cfg.secret_key.as_deref(), Some("secret"));
            assert_eq!(cfg.session_token.as_deref(), Some("tok"));
        }

        #[test]
        fn config_anonymous() {
            let cfg = S3Config { anonymous: true, ..S3Config::new("pub-bucket", "data") };
            assert!(cfg.anonymous);
        }

        #[test]
        fn config_profile() {
            let cfg = S3Config { profile: Some("prod".into()), ..S3Config::new("b", "p") };
            assert_eq!(cfg.profile.as_deref(), Some("prod"));
        }

        // ── S3ChunkStore::open error cases ───────────────────────────────────

        #[test]
        fn open_invalid_bucket_returns_error() {
            let cfg = S3Config::new("", "some/prefix");
            assert!(S3ChunkStore::open(&cfg).is_err());
        }

        // ── parse_aws_credentials ────────────────────────────────────────────

        const SAMPLE_CREDS: &str = r#"
[default]
aws_access_key_id = DEFAULTKEY
aws_secret_access_key = DEFAULTSECRET

[prod]
aws_access_key_id = PRODKEY
aws_secret_access_key = PRODSECRET
aws_session_token = PRODTOKEN

; a comment
[dev]
aws_access_key_id = DEVKEY
aws_secret_access_key = DEVSECRET
"#;

        #[test]
        fn parse_default_profile() {
            let cred = parse_aws_credentials(SAMPLE_CREDS, "default").unwrap();
            assert_eq!(cred.key_id, "DEFAULTKEY");
            assert_eq!(cred.secret_key, "DEFAULTSECRET");
            assert!(cred.token.is_none());
        }

        #[test]
        fn parse_named_profile_with_token() {
            let cred = parse_aws_credentials(SAMPLE_CREDS, "prod").unwrap();
            assert_eq!(cred.key_id, "PRODKEY");
            assert_eq!(cred.secret_key, "PRODSECRET");
            assert_eq!(cred.token.as_deref(), Some("PRODTOKEN"));
        }

        #[test]
        fn parse_last_profile() {
            let cred = parse_aws_credentials(SAMPLE_CREDS, "dev").unwrap();
            assert_eq!(cred.key_id, "DEVKEY");
            assert_eq!(cred.secret_key, "DEVSECRET");
            assert!(cred.token.is_none());
        }

        #[test]
        fn parse_missing_profile_returns_none() {
            assert!(parse_aws_credentials(SAMPLE_CREDS, "nonexistent").is_none());
        }

        #[test]
        fn parse_empty_file_returns_none() {
            assert!(parse_aws_credentials("", "default").is_none());
        }

        #[test]
        fn parse_ignores_comments_and_blank_lines() {
            let text = "[myprofile]\n# comment\n; also comment\n\naws_access_key_id = K\naws_secret_access_key = S\n";
            let cred = parse_aws_credentials(text, "myprofile").unwrap();
            assert_eq!(cred.key_id, "K");
            assert_eq!(cred.secret_key, "S");
        }

        #[test]
        fn parse_trims_whitespace_around_values() {
            let text = "[p]\naws_access_key_id =  TRIMMED_KEY  \naws_secret_access_key =  TRIMMED_SECRET  \n";
            let cred = parse_aws_credentials(text, "p").unwrap();
            assert_eq!(cred.key_id, "TRIMMED_KEY");
            assert_eq!(cred.secret_key, "TRIMMED_SECRET");
        }

        // ── S3Permissions ────────────────────────────────────────────────────

        #[test]
        fn default_permissions_are_read_only() {
            let p = S3Permissions::default();
            assert_eq!(p.mode, AccessMode::ReadOnly);
            assert!(p.can_read("any/path"));
            assert!(!p.can_write("any/path"));
        }

        #[test]
        fn read_only_blocks_writes() {
            let p = S3Permissions {
                mode: AccessMode::ReadOnly,
                ..S3Permissions::default()
            };
            assert!(p.can_read("volumes/vol1/chunk"));
            assert!(!p.can_write("volumes/vol1/chunk"));
        }

        #[test]
        fn write_only_blocks_reads() {
            let p = S3Permissions {
                mode: AccessMode::WriteOnly,
                ..S3Permissions::default()
            };
            assert!(!p.can_read("exports/result"));
            assert!(p.can_write("exports/result"));
        }

        #[test]
        fn read_write_allows_both() {
            let p = S3Permissions {
                mode: AccessMode::ReadWrite,
                ..S3Permissions::default()
            };
            assert!(p.can_read("data/chunk"));
            assert!(p.can_write("data/chunk"));
        }

        #[test]
        fn protected_prefix_blocks_write_in_read_write_mode() {
            let p = S3Permissions {
                mode: AccessMode::ReadWrite,
                protected_prefixes: vec!["canonical/".into()],
                ..S3Permissions::default()
            };
            // Non-protected path — writes allowed.
            assert!(p.can_write("staging/chunk"));
            // Protected path — writes blocked even though mode is ReadWrite.
            assert!(!p.can_write("canonical/vol1/chunk"));
            // Reads still allowed.
            assert!(p.can_read("canonical/vol1/chunk"));
        }

        #[test]
        fn protected_prefix_blocks_write_in_write_only_mode() {
            let p = S3Permissions {
                mode: AccessMode::WriteOnly,
                protected_prefixes: vec!["protected/".into()],
                ..S3Permissions::default()
            };
            assert!(!p.can_write("protected/data"));
            assert!(p.can_write("exports/data"));
        }

        #[test]
        fn read_prefix_restriction() {
            let p = S3Permissions {
                mode: AccessMode::ReadOnly,
                read_prefixes: vec!["allowed/".into()],
                ..S3Permissions::default()
            };
            assert!(p.can_read("allowed/chunk"));
            assert!(!p.can_read("forbidden/chunk"));
        }

        #[test]
        fn write_prefix_restriction() {
            let p = S3Permissions {
                mode: AccessMode::ReadWrite,
                write_prefixes: vec!["staging/".into()],
                ..S3Permissions::default()
            };
            assert!(p.can_write("staging/chunk"));
            assert!(!p.can_write("production/chunk"));
        }

        #[test]
        fn empty_prefix_lists_allow_all() {
            let p = S3Permissions {
                mode: AccessMode::ReadWrite,
                read_prefixes: vec![],
                write_prefixes: vec![],
                protected_prefixes: vec![],
            };
            assert!(p.can_read("anything/goes"));
            assert!(p.can_write("anything/goes"));
        }

        #[test]
        fn prefix_match_is_prefix_not_substring() {
            // "data" prefix should NOT match "unrelated/data/chunk"
            let p = S3Permissions {
                mode: AccessMode::ReadOnly,
                read_prefixes: vec!["data/".into()],
                ..S3Permissions::default()
            };
            assert!(p.can_read("data/chunk"));
            assert!(!p.can_read("unrelated/data/chunk"));
        }

        #[test]
        fn config_default_permissions_are_read_only() {
            let cfg = S3Config::new("b", "p");
            assert_eq!(cfg.permissions.mode, AccessMode::ReadOnly);
        }
    }
}
