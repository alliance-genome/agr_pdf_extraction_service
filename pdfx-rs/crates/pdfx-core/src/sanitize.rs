//! Content-free Sentry event scrubber — exact allowlist port of `pdfx_observability.py`.
//!
//! Only reviewed structural fields leave this process. Publication text, filenames,
//! request bodies, headers, absolute paths, and local variables are stripped.

use std::sync::LazyLock;

use regex::Regex;
use sentry::protocol::{Event, Exception, Frame, Stacktrace, Value as SentryValue};
use sha2::{Digest, Sha256};

pub const STAGES: &[&str] = &[
    "submission",
    "queue",
    "extraction",
    "checkpoint",
    "finalization",
    "provider",
    "publication",
    "dispatcher",
    "proxy",
    "api",
];

pub const COMPONENTS: &[&str] = &[
    "api",
    "proxy",
    "extraction",
    "finalization",
    "dispatcher",
    "worker",
];

static IDENTIFIER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-zA-Z_][a-zA-Z0-9_.<>:-]*$").expect("identifier regex"));
static HEX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-f0-9]{32,64}$").expect("hex regex"));

pub fn hash_process_id(process_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(process_id.as_bytes());
    hex::encode(hasher.finalize())
}

pub fn sanitize_identifier(value: Option<&str>) -> String {
    match value {
        Some(v) if IDENTIFIER_RE.is_match(v) => v.to_string(),
        _ => "redacted".to_string(),
    }
}

pub fn validate_dsn_scheme(dsn: &str, allow_insecure_http: bool) -> Result<(), String> {
    if dsn.starts_with("https://") {
        return Ok(());
    }
    if allow_insecure_http && dsn.starts_with("http://") {
        return Ok(());
    }
    Err("Sentry requires HTTPS or explicit private-ingestion HTTP opt-in".to_string())
}

/// Rebuild an allowlisted Sentry `Event`, stripping all PII, request bodies, headers,
/// breadcrumbs, extra maps, absolute paths, and exception message text.
pub fn sanitize_sentry_event(mut event: Event<'static>) -> Option<Event<'static>> {
    let mut safe = Event::new();
    safe.event_id = event.event_id;
    safe.timestamp = event.timestamp;
    safe.platform = event.platform;
    safe.level = event.level;
    safe.release = event.release;
    safe.environment = event.environment;
    safe.sdk = event.sdk;
    safe.server_name = Some("pdfx".into());

    // Only allowlisted tags survive.
    for (k, v) in event.tags {
        let allowed = match k.as_str() {
            "pdfx.component" => COMPONENTS.contains(&v.as_str()),
            "pdfx.stage" => STAGES.contains(&v.as_str()),
            "pdfx.process_hash" | "pdfx.source_sha256" => HEX_RE.is_match(&v),
            "pdfx.generation" => !v.is_empty() && v.chars().all(|c| c.is_ascii_digit()),
            _ => false,
        };
        if allowed {
            safe.tags.insert(k, v);
        }
    }

    // Rebuild exception frames with basename-only filename and redacted exception message.
    let mut safe_exceptions: Vec<Exception> = Vec::new();
    for exc in event.exception.values {
        let frames: Vec<Frame> = exc
            .stacktrace
            .map(|st| {
                st.frames
                    .into_iter()
                    .map(|f| {
                        let base = f
                            .filename
                            .as_deref()
                            .unwrap_or("")
                            .replace('\\', "/")
                            .rsplit('/')
                            .next()
                            .unwrap_or("")
                            .to_string();
                        Frame {
                            filename: Some(sanitize_identifier(Some(&base))),
                            function: Some(sanitize_identifier(f.function.as_deref())),
                            lineno: f.lineno,
                            in_app: f.in_app,
                            ..Default::default()
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        safe_exceptions.push(Exception {
            ty: sanitize_identifier(Some(&exc.ty)),
            value: Some("PDFX operational failure (details in audit log)".to_string()),
            stacktrace: Some(Stacktrace {
                frames,
                ..Default::default()
            }),
            ..Default::default()
        });
    }

    if !safe_exceptions.is_empty() {
        safe.exception = safe_exceptions.into();
    } else {
        safe.message = Some("PDFX operational event".to_string());
    }

    // Preserve only trace_id / span_id / parent_span_id inside trace context (exact v1 parity).
    if let Some(sentry::protocol::Context::Trace(t)) = event.contexts.remove("trace") {
        let clean_trace = sentry::protocol::TraceContext {
            trace_id: t.trace_id,
            span_id: t.span_id,
            parent_span_id: t.parent_span_id,
            ..Default::default()
        };
        safe.contexts.insert(
            "trace".to_string(),
            sentry::protocol::Context::Trace(Box::new(clean_trace)),
        );
    }

    // Explicitly empty sensitive collections (defensive).
    safe.request = None;
    safe.user = None;
    safe.extra.clear();
    safe.breadcrumbs.values.clear();
    let _: Option<SentryValue> = None;

    Some(safe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sentry::protocol::{Request, User};

    #[test]
    fn strips_all_sensitive_fields_and_keeps_allowlisted_tags() {
        let mut ev = Event::new();
        ev.message = Some("Leaked paper title: Drosophila melanogaster secret".into());
        ev.server_name = Some("ip-10-0-1-42.ec2.internal".into());
        ev.request = Some(Request {
            url: Some("https://pdfx.alliancegenome.org/api/v1/extract".parse().unwrap()),
            ..Default::default()
        });
        ev.user = Some(User {
            email: Some("curator@example.org".into()),
            ..Default::default()
        });
        ev.tags.insert("pdfx.component".into(), "api".into());
        ev.tags.insert("pdfx.stage".into(), "submission".into());
        ev.tags
            .insert("pdfx.process_hash".into(), hash_process_id("abc-123"));
        ev.tags.insert("pdfx.generation".into(), "2".into());
        ev.tags.insert("pdfx.secret_tag".into(), "nope".into());
        ev.tags.insert("pdfx.stage_bad".into(), "bad".into());
        ev.exception = vec![Exception {
            ty: "SqlxError".into(),
            value: Some("password=supersecret".into()),
            stacktrace: Some(Stacktrace {
                frames: vec![Frame {
                    filename: Some("/home/secret/src/db.rs".into()),
                    function: Some("claim_job".into()),
                    lineno: Some(42),
                    in_app: Some(true),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        }]
        .into();

        let safe = sanitize_sentry_event(ev).unwrap();
        assert_eq!(safe.server_name.as_deref(), Some("pdfx"));
        assert!(safe.request.is_none());
        assert!(safe.user.is_none());
        assert!(safe.extra.is_empty());
        assert_eq!(safe.tags.get("pdfx.component").map(String::as_str), Some("api"));
        assert_eq!(safe.tags.get("pdfx.stage").map(String::as_str), Some("submission"));
        assert!(safe.tags.contains_key("pdfx.process_hash"));
        assert_eq!(safe.tags.get("pdfx.generation").map(String::as_str), Some("2"));
        assert!(!safe.tags.contains_key("pdfx.secret_tag"));

        let exc = &safe.exception.values[0];
        assert_eq!(exc.ty, "SqlxError");
        assert_eq!(
            exc.value.as_deref(),
            Some("PDFX operational failure (details in audit log)")
        );
        let frame = &exc.stacktrace.as_ref().unwrap().frames[0];
        assert_eq!(frame.filename.as_deref(), Some("db.rs"));
        assert_eq!(frame.function.as_deref(), Some("claim_job"));
    }

    #[test]
    fn enforces_https_or_explicit_http_opt_in() {
        assert!(validate_dsn_scheme("https://key@sentry.example.org/1", false).is_ok());
        assert!(validate_dsn_scheme("http://key@10.0.1.5:9000/1", false).is_err());
        assert!(validate_dsn_scheme("http://key@10.0.1.5:9000/1", true).is_ok());
    }
}
