//! Shared types, constants, configuration, and observability sanitization for PDFX v2.

pub mod config;
pub mod dto;
pub mod sanitize;

/// Maximum PDF upload payload size: 500 MiB (524,288,000 bytes).
/// Must remain synchronized across API, worker, nginx/ALB, docs, and tests.
pub const MAX_UPLOAD_BYTES: u64 = 500 * 1024 * 1024;

/// Multipart framing allowance on top of `MAX_UPLOAD_BYTES` (10 MiB).
pub const MAX_MULTIPART_OVERHEAD_BYTES: u64 = 10 * 1024 * 1024;

/// Exact maximum HTTP request body size accepted by `POST /api/v1/extract`.
pub const MAX_MULTIPART_BODY_BYTES: u64 = MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES;

/// Config version written to `extraction_run.config_version` for v2 extractions.
pub const PDFX_V2_CONFIG_VERSION: &str = "pdfx-v2-docling-2.156";
