use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use jsonwebtoken::jwk::JwkSet;
use jsonwebtoken::{Algorithm, DecodingKey, Validation, decode, decode_header};
use pdfx_core::config::{AppConfig, split_cognito_csv};
use serde::Deserialize;
use tokio::sync::RwLock;

use crate::error::ApiError;

const MAX_JWT_BYTES: usize = 16_384;
const JWKS_REFRESH_MIN_INTERVAL: Duration = Duration::from_secs(30);
const JWKS_CACHE_TTL: Duration = Duration::from_secs(3600);

#[derive(Debug, Clone, Deserialize)]
pub struct TokenClaims {
    #[serde(default)]
    pub sub: Option<String>,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub iss: Option<String>,
    #[serde(default)]
    pub exp: Option<u64>,
}

struct CachedJwks {
    keys: HashMap<String, DecodingKey>,
    fetched_at: Option<Instant>,
    last_attempt: Option<Instant>,
}

pub struct CognitoAuth {
    auth_disabled: bool,
    issuer: String,
    jwks_url: String,
    accepted_scopes: HashSet<String>,
    accepted_client_ids: HashSet<String>,
    http: reqwest::Client,
    cache: Arc<RwLock<CachedJwks>>,
}

impl CognitoAuth {
    pub fn from_config(cfg: &AppConfig) -> Self {
        let mut accepted_scopes = split_cognito_csv(&cfg.cognito_accepted_scopes);
        let req_scope = cfg.cognito_required_scope.trim();
        if !req_scope.is_empty() && req_scope != pdfx_core::config::DISABLED_OPTIONAL_AUTH_VALUE {
            accepted_scopes.insert(req_scope.to_string());
        }
        let accepted_client_ids = split_cognito_csv(&cfg.cognito_accepted_client_ids);

        let issuer = format!(
            "https://cognito-idp.{}.amazonaws.com/{}",
            cfg.cognito_region, cfg.cognito_user_pool_id
        );
        let jwks_url = format!("{issuer}/.well-known/jwks.json");

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .expect("reqwest client");

        Self {
            auth_disabled: cfg.auth_disabled,
            issuer,
            jwks_url,
            accepted_scopes,
            accepted_client_ids,
            http,
            cache: Arc::new(RwLock::new(CachedJwks {
                keys: HashMap::new(),
                fetched_at: None,
                last_attempt: None,
            })),
        }
    }

    /// Construct a `CognitoAuth` pre-seeded with static JWKs (for deterministic unit/contract tests).
    #[cfg(test)]
    pub fn with_static_keys(
        issuer: impl Into<String>,
        keys: HashMap<String, DecodingKey>,
        accepted_scopes: HashSet<String>,
        accepted_client_ids: HashSet<String>,
    ) -> Self {
        Self {
            auth_disabled: false,
            issuer: issuer.into(),
            jwks_url: String::new(),
            accepted_scopes,
            accepted_client_ids,
            http: reqwest::Client::new(),
            cache: Arc::new(RwLock::new(CachedJwks {
                keys,
                fetched_at: Some(Instant::now()),
                last_attempt: Some(Instant::now()),
            })),
        }
    }

    pub fn is_disabled(&self) -> bool {
        self.auth_disabled
    }

    pub async fn validate_authorization(&self, authorization: Option<&str>) -> Result<TokenClaims, ApiError> {
        if self.auth_disabled {
            return Ok(TokenClaims {
                sub: Some("local-dev".into()),
                client_id: Some("local-dev".into()),
                scope: Some("pdfx/extract".into()),
                iss: Some(self.issuer.clone()),
                exp: None,
            });
        }

        let header = authorization.unwrap_or("");
        let Some(token) = header.strip_prefix("Bearer ") else {
            return Err(ApiError::unauthorized("Missing or invalid Authorization header"));
        };
        if token.is_empty() {
            return Err(ApiError::unauthorized("Empty token"));
        }
        if token.len() > MAX_JWT_BYTES {
            return Err(ApiError::unauthorized("Token exceeds maximum allowed length"));
        }

        let jwt_header = decode_header(token)
            .map_err(|e| ApiError::unauthorized(format!("Invalid token: {e}")))?;
        if jwt_header.alg != Algorithm::RS256 {
            return Err(ApiError::unauthorized("Invalid token: unsupported algorithm"));
        }
        let kid = jwt_header
            .kid
            .ok_or_else(|| ApiError::unauthorized("Invalid token: missing kid"))?;

        let decoding_key = self.get_decoding_key(&kid).await?;

        let mut validation = Validation::new(Algorithm::RS256);
        validation.validate_aud = false; // M2M client_credentials tokens have no `aud`
        validation.validate_exp = true;
        validation.validate_nbf = true;
        validation.set_required_spec_claims(&["exp", "iss"]);
        validation.leeway = 0; // Exact v1 parity (no clock slack)
        validation.set_issuer(&[&self.issuer]);

        let token_data = decode::<TokenClaims>(token, &decoding_key, &validation).map_err(|e| {
            match e.kind() {
                jsonwebtoken::errors::ErrorKind::ExpiredSignature => {
                    ApiError::unauthorized("Token expired")
                }
                _ => ApiError::unauthorized(format!("Invalid token: {e}")),
            }
        })?;

        let claims = token_data.claims;

        // Exact v1 parity: allow either allow-listed client_id OR intersecting scope.
        if let Some(cid) = claims.client_id.as_deref()
            && !cid.is_empty()
            && self.accepted_client_ids.contains(cid)
        {
            return Ok(claims);
        }

        let token_scopes: HashSet<&str> = claims
            .scope
            .as_deref()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        if self.accepted_scopes.iter().any(|s| token_scopes.contains(s.as_str())) {
            return Ok(claims);
        }

        let mut sorted_scopes: Vec<&str> = self.accepted_scopes.iter().map(String::as_str).collect();
        sorted_scopes.sort_unstable();
        let scope_desc = if sorted_scopes.is_empty() {
            "(none configured)".to_string()
        } else {
            sorted_scopes.join(", ")
        };
        Err(ApiError::forbidden(format!(
            "Token is not authorized for this service. Requires scope in {{{scope_desc}}} or an allow-listed client_id."
        )))
    }

    async fn get_decoding_key(&self, kid: &str) -> Result<DecodingKey, ApiError> {
        {
            let guard = self.cache.read().await;
            let fresh = guard
                .fetched_at
                .map(|t| t.elapsed() < JWKS_CACHE_TTL)
                .unwrap_or(false);
            if fresh && let Some(key) = guard.keys.get(kid) {
                return Ok(key.clone());
            }
        }

        self.refresh_jwks().await?;

        let guard = self.cache.read().await;
        guard
            .keys
            .get(kid)
            .cloned()
            .ok_or_else(|| ApiError::unauthorized("Invalid token: unknown signing key"))
    }

    async fn refresh_jwks(&self) -> Result<(), ApiError> {
        if self.jwks_url.is_empty() {
            return Ok(());
        }
        let mut guard = self.cache.write().await;
        if let Some(last) = guard.last_attempt
            && last.elapsed() < JWKS_REFRESH_MIN_INTERVAL
            && !guard.keys.is_empty()
        {
            return Ok(());
        }
        guard.last_attempt = Some(Instant::now());

        let resp = self
            .http
            .get(&self.jwks_url)
            .send()
            .await
            .map_err(|_| ApiError::unauthorized("Invalid token: unable to fetch signing keys"))?;
        if !resp.status().is_success() {
            return Err(ApiError::unauthorized(
                "Invalid token: signing key endpoint returned error",
            ));
        }
        let jwk_set: JwkSet = resp
            .json()
            .await
            .map_err(|_| ApiError::unauthorized("Invalid token: malformed JWKS"))?;

        let mut next_keys = HashMap::new();
        for jwk in &jwk_set.keys {
            if let Some(kid) = &jwk.common.key_id
                && let Ok(dk) = DecodingKey::from_jwk(jwk)
            {
                next_keys.insert(kid.clone(), dk);
            }
        }
        if !next_keys.is_empty() {
            guard.keys = next_keys;
            guard.fetched_at = Some(Instant::now());
        }
        Ok(())
    }
}
