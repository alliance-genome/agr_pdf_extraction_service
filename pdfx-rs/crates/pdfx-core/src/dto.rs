use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;

use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const DOWNLOAD_METHODS: &[&str] = &[
    "grobid",
    "docling",
    "marker",
    "merged",
    "audit",
    "page_provenance",
];

pub const CLEAR_CACHE_SCOPES: &[&str] = &["none", "merge", "extraction", "all"];

pub const IMAGE_METADATA_FIELDS: &[&str] = &[
    "page_index",
    "applied_rotation_deg",
    "marker_image_type",
    "marker_image_index",
    "block_id",
    "group_id",
    "bbox",
    "polygon",
    "image_width",
    "image_height",
    "is_likely_figure",
    "diagnostic_flags",
    "alt_text",
    "caption_text",
    "nearby_text",
    "figure_label",
    "figure_number",
    "heuristic_is_likely_figure",
    "figure_decision_source",
    "image_reviewed",
    "image_review_method",
    "image_review_model",
    "image_review_classification",
    "image_review_is_scientific_figure",
    "image_review_confidence",
    "image_review_reason",
    "image_review_needs_vision",
    "image_review_error",
];

static MARKER_FILENAME_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^_page_(?P<page_index>\d+)_(?P<image_type>[A-Za-z]+)_(?P<image_index>\d+)\.[A-Za-z0-9]+$")
        .expect("valid marker filename regex")
});

/// Map internal DB `extraction_run.status` to public wire status (exact v1 `status_reader.py` parity).
pub fn map_public_status(db_status: &str) -> String {
    match db_status {
        "submitting" | "queued" => "pending".to_string(),
        "submission_failed" => "failed".to_string(),
        "running" => "started".to_string(),
        "succeeded" => "complete".to_string(),
        other => other.to_string(),
    }
}

pub fn is_terminal_db_status(db_status: &str) -> bool {
    matches!(db_status, "succeeded" | "failed" | "cancelled" | "submission_failed")
}

pub fn is_completed_public_status(public_status: &str) -> bool {
    matches!(public_status, "complete" | "succeeded")
}

pub fn format_utc_rfc3339_z(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true)
}

pub fn truncate_error_message(message: &str, max_chars: usize) -> String {
    let limit = max_chars.max(1);
    let char_count = message.chars().count();
    if char_count <= limit {
        return message.to_string();
    }
    let prefix: String = message.chars().take(limit).collect();
    let omitted = char_count - limit;
    format!("{prefix}... [truncated {omitted} chars]")
}

/// Validate an S3 artifact key against the configured artifact prefix, rejecting empty,
/// `.` or `..` segments (exact parity with `proxy/app/artifacts.py:ArtifactReader.key`).
pub fn validate_s3_artifact_key<'a>(key: &'a str, artifact_s3_prefix: &str) -> Result<&'a str, &'static str> {
    let prefix = format!("{}/", artifact_s3_prefix.trim_matches('/'));
    if !key.starts_with(&prefix) {
        return Err("Invalid durable artifact receipt");
    }
    if key.split('/').any(|part| part.is_empty() || part == "." || part == "..") {
        return Err("Invalid durable artifact receipt");
    }
    Ok(key)
}

pub fn is_valid_download_method(method: &str) -> bool {
    DOWNLOAD_METHODS.contains(&method)
}

pub fn parse_bool_form(raw: Option<&str>, default: bool) -> bool {
    match raw.map(str::trim) {
        Some(v) if !v.is_empty() => {
            matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on")
        }
        _ => default,
    }
}

pub fn validate_clear_cache_scope(scope: Option<&str>) -> Result<Option<String>, String> {
    let Some(raw) = scope.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let lower = raw.to_ascii_lowercase();
    if CLEAR_CACHE_SCOPES.contains(&lower.as_str()) {
        Ok(Some(lower))
    } else {
        Err(format!(
            "Invalid clear_cache_scope '{raw}'. Must be one of: {}",
            CLEAR_CACHE_SCOPES.join(", ")
        ))
    }
}

/// Validate `methods` and `merge` parameters with 100% backward compatibility for
/// `agr_ai_curation`'s default `methods="grobid,marker", merge="true"`.
///
/// For explicit single-extractor `merge=false` with retired extractors (`grobid` or `marker`)
/// and without `docling`, returns an actionable `unsupported_method_in_v2` error.
pub fn validate_extract_methods(methods_raw: &str, merge: bool) -> Result<Vec<String>, (String, String)> {
    let requested: Vec<String> = methods_raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    if requested.is_empty() {
        return Err((
            "invalid_methods".to_string(),
            "At least one extraction method must be specified.".to_string(),
        ));
    }

    let known: HashSet<&str> = ["grobid", "docling", "marker"].into_iter().collect();
    for m in &requested {
        if !known.contains(m.as_str()) {
            return Err((
                "invalid_methods".to_string(),
                format!("Unsupported extraction method '{m}'. Allowed: grobid, docling, marker."),
            ));
        }
    }

    if !merge && requested.iter().any(|m| m != "docling") {
        return Err((
            "unsupported_method_in_v2".to_string(),
            format!(
                "PDFX v2 uses single-extractor Docling with deterministic font-layer alignment; \
                 retired unmerged extractor mode merge=false with methods='{methods_raw}' is not supported. \
                 Pass merge=true or methods=docling."
            ),
        ));
    }

    Ok(requested)
}

/// Normalize an image manifest entry (string or JSON object) into the exact canonical shape
/// produced by `pdfx_image_metadata.py:normalize_image_manifest_entry`.
pub fn normalize_image_manifest_entry(entry: &Value) -> Option<Map<String, Value>> {
    let (filename, overrides) = match entry {
        Value::String(s) if !s.trim().is_empty() => (basename(s), None),
        Value::Object(obj) => {
            let fname = obj.get("filename").and_then(Value::as_str)?;
            if fname.trim().is_empty() {
                return None;
            }
            (basename(fname), Some(obj))
        }
        _ => return None,
    };

    let mut out = build_default_image_entry(&filename);
    if let Some(obj) = overrides {
        for (k, v) in obj {
            out.insert(k.clone(), v.clone());
        }
        out.insert("filename".to_string(), Value::String(filename));
    }

    annotate_image_diagnostics(&mut out);
    Some(out)
}

pub fn copy_image_metadata(source: &Map<String, Value>, target: &mut Map<String, Value>) {
    for &key in IMAGE_METADATA_FIELDS {
        if let Some(val) = source.get(key) {
            target.insert(key.to_string(), val.clone());
        }
    }
}

fn basename(path: &str) -> String {
    Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_string()
}

fn build_default_image_entry(filename: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("filename".into(), Value::String(filename.to_string()));
    m.insert("size_bytes".into(), Value::Null);

    let (page_index, marker_image_type, marker_image_index) =
        if let Some(caps) = MARKER_FILENAME_RE.captures(filename) {
            (
                caps.name("page_index")
                    .and_then(|v| v.as_str().parse::<i64>().ok())
                    .map(Value::from)
                    .unwrap_or(Value::Null),
                caps.name("image_type")
                    .map(|v| Value::String(v.as_str().to_string()))
                    .unwrap_or(Value::Null),
                caps.name("image_index")
                    .and_then(|v| v.as_str().parse::<i64>().ok())
                    .map(Value::from)
                    .unwrap_or(Value::Null),
            )
        } else {
            (Value::Null, Value::Null, Value::Null)
        };

    m.insert("page_index".into(), page_index);
    m.insert("marker_image_type".into(), marker_image_type);
    m.insert("marker_image_index".into(), marker_image_index);

    for &key in &[
        "block_id",
        "group_id",
        "bbox",
        "polygon",
        "image_width",
        "image_height",
        "is_likely_figure",
        "alt_text",
        "caption_text",
        "nearby_text",
        "figure_label",
        "figure_number",
        "heuristic_is_likely_figure",
        "figure_decision_source",
        "image_review_method",
        "image_review_model",
        "image_review_classification",
        "image_review_is_scientific_figure",
        "image_review_confidence",
        "image_review_reason",
        "image_review_needs_vision",
        "image_review_error",
    ] {
        m.insert(key.into(), Value::Null);
    }
    m.insert("diagnostic_flags".into(), Value::Array(Vec::new()));
    m.insert("image_reviewed".into(), Value::Bool(false));
    m
}

fn annotate_image_diagnostics(entry: &mut Map<String, Value>) {
    let mut flags: Vec<Value> = Vec::new();
    let width = entry.get("image_width").and_then(Value::as_i64);
    let height = entry.get("image_height").and_then(Value::as_i64);
    let image_type = entry
        .get("marker_image_type")
        .and_then(Value::as_str)
        .unwrap_or("");

    let has_size = width.is_some() && height.is_some();
    let is_small = has_size && (width.unwrap_or(0) < 120 || height.unwrap_or(0) < 80);
    if is_small {
        flags.push(Value::String("small_image".into()));
    }
    let has_caption = entry
        .get("caption_text")
        .and_then(Value::as_str)
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let has_figure_label = entry
        .get("figure_label")
        .and_then(Value::as_str)
        .map(|s| !s.is_empty())
        .unwrap_or(false);

    if !has_caption {
        flags.push(Value::String("no_caption".into()));
    }
    if !has_figure_label {
        flags.push(Value::String("no_figure_label".into()));
    }
    if image_type == "Picture" {
        flags.push(Value::String("marker_picture_type".into()));
    }

    let heuristic = has_figure_label
        || (has_caption && matches!(image_type, "Figure" | "Picture"))
        || (image_type == "Figure" && has_size && !is_small);

    entry.insert("diagnostic_flags".into(), Value::Array(flags));
    entry.insert("heuristic_is_likely_figure".into(), Value::Bool(heuristic));
    let decision_source = entry
        .get("figure_decision_source")
        .and_then(Value::as_str)
        .unwrap_or("");
    if decision_source != "llm_text" {
        entry.insert("is_likely_figure".into(), Value::Bool(heuristic));
        entry.insert(
            "figure_decision_source".into(),
            Value::String("heuristic".into()),
        );
    }
}

/// Worker HTTP contract: request sent from `pdfx-api` to local `pdfx-worker` over loopback.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerExtractRequest {
    pub process_id: String,
    pub generation: i32,
    pub input_pdf_path: String,
    pub output_dir: String,
    pub extract_images: bool,
    pub reference_curie: Option<String>,
    pub mod_abbreviation: Option<String>,
    pub source_pdf_md5: String,
    pub requested_methods: Vec<String>,
    pub merge: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerImageOutput {
    pub filename: String,
    pub local_path: String,
    pub size_bytes: u64,
    pub page_index: i64,
    pub applied_rotation_deg: i32,
    pub image_width: Option<i64>,
    pub image_height: Option<i64>,
    pub bbox: Option<Vec<f64>>,
    pub caption_text: Option<String>,
    pub figure_label: Option<String>,
    pub figure_number: Option<String>,
    pub marker_image_type: String,
    pub marker_image_index: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerExtractResponse {
    pub status: String,
    pub docling_md_path: String,
    pub merged_md_path: String,
    pub page_provenance_path: String,
    pub audit_json_path: String,
    pub run_ndjson_path: String,
    pub images: Vec<WorkerImageOutput>,
    pub consensus_metrics_json: Value,
    pub page_count: u32,
    pub is_scanned: bool,
    pub rotated_pages: Vec<i32>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerHealthResponse {
    pub status: String,
    pub ready: bool,
    pub busy: bool,
    pub cuda_available: bool,
    pub device_name: Option<String>,
    pub active_process_id: Option<String>,
    pub active_stage: Option<String>,
    pub progress_percent: Option<u8>,
    pub rss_mb: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn maps_v1_and_v2_statuses_consistently() {
        assert_eq!(map_public_status("submitting"), "pending");
        assert_eq!(map_public_status("queued"), "pending");
        assert_eq!(map_public_status("submission_failed"), "failed");
        assert_eq!(map_public_status("running"), "started");
        assert_eq!(map_public_status("succeeded"), "complete");
        assert_eq!(map_public_status("cancelled"), "cancelled");
    }

    #[test]
    fn validates_methods_with_ai_curation_default() {
        assert!(validate_extract_methods("grobid,marker", true).is_ok());
        assert!(validate_extract_methods("grobid,docling,marker", true).is_ok());
        assert!(validate_extract_methods("docling", false).is_ok());
        let err = validate_extract_methods("grobid", false).unwrap_err();
        assert_eq!(err.0, "unsupported_method_in_v2");
        let err = validate_extract_methods("bogus", true).unwrap_err();
        assert_eq!(err.0, "invalid_methods");
    }

    #[test]
    fn rejects_invalid_s3_keys() {
        assert!(validate_s3_artifact_key("pdfx/audit/abc/merged.md", "pdfx/audit").is_ok());
        assert!(validate_s3_artifact_key("pdfx/audit/../secret", "pdfx/audit").is_err());
        assert!(validate_s3_artifact_key("pdfx/audit//merged.md", "pdfx/audit").is_err());
        assert!(validate_s3_artifact_key("other/prefix/merged.md", "pdfx/audit").is_err());
    }

    #[test]
    fn normalizes_image_manifest_entries_with_heuristics() {
        let entry = json!({
            "filename": "/tmp/dir/_page_2_Figure_0.png",
            "image_width": 640,
            "image_height": 480,
            "caption_text": "Figure 1. Expression profile"
        });
        let norm = normalize_image_manifest_entry(&entry).unwrap();
        assert_eq!(norm["filename"], "_page_2_Figure_0.png");
        assert_eq!(norm["page_index"], 2);
        assert_eq!(norm["marker_image_type"], "Figure");
        assert_eq!(norm["is_likely_figure"], true);
        assert_eq!(norm["figure_decision_source"], "heuristic");
    }

    #[test]
    fn truncates_error_messages_matching_v1() {
        assert_eq!(truncate_error_message("short", 10), "short");
        assert_eq!(
            truncate_error_message("abcdefghij", 4),
            "abcd... [truncated 6 chars]"
        );
    }
}
