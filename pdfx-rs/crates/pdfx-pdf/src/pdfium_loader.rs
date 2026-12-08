//! Dynamic loader for the bundled Apache-2.0 / BSD-3-Clause `libpdfium.so`.

use std::path::{Path, PathBuf};
use anyhow::{Context, Result};
use pdfium_render::prelude::*;

/// Locate `libpdfium.so` from `PDFIUM_LIB_PATH` or standard system paths and bind `Pdfium`.
pub fn load_pdfium(explicit_path: Option<&Path>) -> Result<Pdfium> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit_path {
        candidates.push(p.to_path_buf());
    }
    if let Ok(env_path) = std::env::var("PDFIUM_LIB_PATH")
        && !env_path.trim().is_empty()
    {
        candidates.push(PathBuf::from(env_path));
    }
    candidates.push(PathBuf::from("/usr/local/lib/libpdfium.so"));
    candidates.push(PathBuf::from("/usr/lib/libpdfium.so"));
    candidates.push(PathBuf::from("./libpdfium.so"));

    for cand in &candidates {
        if cand.exists() {
            let bindings = Pdfium::bind_to_library(cand)
                .with_context(|| format!("Failed to load libpdfium from {}", cand.display()))?;
            return Ok(Pdfium::new(bindings));
        }
    }

    let bindings = Pdfium::bind_to_system_library()
        .context("Failed to locate libpdfium.so; set PDFIUM_LIB_PATH")?;
    Ok(Pdfium::new(bindings))
}
