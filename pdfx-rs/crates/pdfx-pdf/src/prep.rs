//! Fast PDF pre-inspection: exact page count, scanned-PDF detection, and 90°/270° rotated-page uprighting.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use pdfium_render::prelude::*;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct RotatedPageSpec {
    /// 0-based PDF page index.
    pub page_index: usize,
    /// Existing `/Rotate` angle in degrees (0, 90, 180, 270).
    pub existing_rotation_deg: u16,
    /// Additional clockwise rotation applied (90 or 270) to make dominant text upright.
    pub delta_cw_deg: u16,
    /// Final composed `/Rotate` angle in degrees.
    pub final_rotation_deg: u16,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrepReport {
    pub page_count: usize,
    pub mean_chars_per_page: f64,
    pub median_chars_per_page: f64,
    pub low_text_page_count: usize,
    pub low_text_page_ratio: f64,
    pub is_scanned: bool,
    pub rotated_pages: Vec<RotatedPageSpec>,
    pub wrote_upright_pdf: bool,
    pub elapsed_ms: f64,
}

fn rotation_to_deg(r: PdfPageRenderRotation) -> u16 {
    match r {
        PdfPageRenderRotation::None => 0,
        PdfPageRenderRotation::Degrees90 => 90,
        PdfPageRenderRotation::Degrees180 => 180,
        PdfPageRenderRotation::Degrees270 => 270,
    }
}

fn deg_to_rotation(deg: u16) -> PdfPageRenderRotation {
    match deg % 360 {
        90 => PdfPageRenderRotation::Degrees90,
        180 => PdfPageRenderRotation::Degrees180,
        270 => PdfPageRenderRotation::Degrees270,
        _ => PdfPageRenderRotation::None,
    }
}

/// Compose a glyph's unrotated PDF user-space clockwise angle with the page's `/Rotate`
/// value to get its rendered visual orientation in `[0, 360)`.
pub fn visual_angle_deg(user_space_cw_deg: f32, existing_page_rotate_cw_deg: u16) -> f32 {
    (user_space_cw_deg + existing_page_rotate_cw_deg as f32).rem_euclid(360.0)
}

/// Inspect a PDF for scanned status (median/majority low-text pages) and 90°/270° rotated pages.
///
/// If `upright_out` is `Some(path)` and rotated pages are detected, writes an uprighted PDF
/// composing any delta rotation with each page's existing `/Rotate` value.
pub fn inspect_and_prepare(
    pdfium: &Pdfium,
    input_pdf: &Path,
    upright_out: Option<&Path>,
) -> Result<PrepReport> {
    let t0 = Instant::now();
    let doc = pdfium
        .load_pdf_from_file(input_pdf, None)
        .with_context(|| format!("PDFium failed to open {}", input_pdf.display()))?;

    let page_count = doc.pages().len() as usize;
    let mut per_page_chars: Vec<usize> = Vec::with_capacity(page_count);
    let mut rotated_pages: Vec<RotatedPageSpec> = Vec::new();

    for (pno, page) in doc.pages().iter().enumerate() {
        let existing = rotation_to_deg(page.rotation().unwrap_or(PdfPageRenderRotation::None));
        let mut page_chars: usize = 0;
        let mut horiz: usize = 0;
        let mut vert_up: usize = 0;
        let mut vert_down: usize = 0;

        if let Ok(text_page) = page.text() {
            for ch in text_page.chars().iter() {
                let Some(u) = ch.unicode_char() else {
                    continue;
                };
                if u.is_whitespace() {
                    continue;
                }
                page_chars += 1;
                // PDFium's char rotation is in unrotated PDF user space; compose with existing
                // page `/Rotate` (clockwise) to obtain the true rendered visual orientation.
                let angle = visual_angle_deg(ch.get_rotation_clockwise_degrees(), existing);
                // Upright horizontal text: ~0° (or ~180°); vertical text: ~90° or ~270°
                if !(45.0..=135.0).contains(&angle) && !(225.0..=315.0).contains(&angle) {
                    horiz += 1;
                } else if (225.0..=315.0).contains(&angle) {
                    // Visually rotated 90° CCW (reading bottom-to-top) -> rotate +90° CW to make upright
                    vert_up += 1;
                } else {
                    // Visually rotated 90° CW (reading top-to-bottom) -> rotate +270° CW to make upright
                    vert_down += 1;
                }
            }
        }

        per_page_chars.push(page_chars);

        if (vert_up + vert_down) > (horiz * 2).max(200) {
            let delta = if vert_up >= vert_down { 90 } else { 270 };
            let final_deg = (existing + delta) % 360;
            rotated_pages.push(RotatedPageSpec {
                page_index: pno,
                existing_rotation_deg: existing,
                delta_cw_deg: delta,
                final_rotation_deg: final_deg,
            });
        }
    }

    let total_chars: usize = per_page_chars.iter().sum();
    let mean_chars = if page_count > 0 {
        total_chars as f64 / page_count as f64
    } else {
        0.0
    };

    let mut sorted_chars = per_page_chars.clone();
    sorted_chars.sort_unstable();
    let median_chars = if sorted_chars.is_empty() {
        0.0
    } else if sorted_chars.len() % 2 == 1 {
        sorted_chars[sorted_chars.len() / 2] as f64
    } else {
        let mid = sorted_chars.len() / 2;
        (sorted_chars[mid - 1] + sorted_chars[mid]) as f64 / 2.0
    };

    let low_text_page_count = per_page_chars.iter().filter(|&&c| c < 50).count();
    let low_text_page_ratio = if page_count > 0 {
        low_text_page_count as f64 / page_count as f64
    } else {
        1.0
    };

    // Robust scanned-PDF detector: immune to born-digital JSTOR/PMC cover sheets on scanned papers!
    let is_scanned = median_chars < 50.0 || low_text_page_ratio > 0.60;

    let mut wrote_upright_pdf = false;
    if let Some(out_path) = upright_out
        && !rotated_pages.is_empty()
    {
        for spec in &rotated_pages {
            if let Ok(mut page) = doc.pages().get(spec.page_index as i32) {
                page.set_rotation(deg_to_rotation(spec.final_rotation_deg));
            }
        }
        doc.save_to_file(out_path)
            .with_context(|| format!("PDFium failed to save upright PDF to {}", out_path.display()))?;
        wrote_upright_pdf = true;
    }

    Ok(PrepReport {
        page_count,
        mean_chars_per_page: (mean_chars * 10.0).round() / 10.0,
        median_chars_per_page: (median_chars * 10.0).round() / 10.0,
        low_text_page_count,
        low_text_page_ratio: (low_text_page_ratio * 1000.0).round() / 1000.0,
        is_scanned,
        rotated_pages,
        wrote_upright_pdf,
        elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composes_existing_page_rotate_with_user_space_glyph_angle() {
        // Page with /Rotate 90 and 90° CCW text (user-space 270°) is already visually upright (0°)!
        assert!((visual_angle_deg(270.0, 90) - 0.0).abs() < 1e-3);
        // Page with /Rotate 90 and 0° user-space text is visually rotated 90° CW -> needs +270° CW (= final 0°).
        assert!((visual_angle_deg(0.0, 90) - 90.0).abs() < 1e-3);
        // Page with /Rotate 0 and 270° user-space text is visually 270° -> needs +90° CW (= final 90°).
        assert!((visual_angle_deg(270.0, 0) - 270.0).abs() < 1e-3);
    }
}
