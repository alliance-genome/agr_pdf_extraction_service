//! Context-anchored, superscript-aware deterministic PDF font-layer italicizer using Apache-2.0 PDFium.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result};
use pdfium_render::prelude::*;
use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::font_style::is_font_italic;

static WORD_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z0-9\u{0370}-\u{03ff}]+").unwrap());

static MASK_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        // Protected item-level page provenance segment markers: <pdfxseg id="123"/>
        Regex::new(r#"<pdfxseg\s+id="\d+"\s*/?>"#).unwrap(),
        // HTML comments (e.g. <!-- image -->)
        Regex::new(r"<!--[\s\S]*?-->").unwrap(),
        // Markdown images and link URLs
        Regex::new(r"!\[[^\]]*\]\([^)]+\)").unwrap(),
        Regex::new(r"\]\([^)]+\)").unwrap(),
        // HTML tags
        Regex::new(r"</?[A-Za-z][A-Za-z0-9]*(?:\s+[^<>\n]{0,200})?/?>").unwrap(),
        // Markdown pipe-table separator rows
        Regex::new(r"(?m)^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$").unwrap(),
    ]
});

#[derive(Debug, Clone)]
pub struct PdfToken {
    pub word: String,
    pub is_italic: bool,
    pub run_id: usize,
}

#[derive(Debug, Clone)]
struct LineChar {
    ch: char,
    is_italic: bool,
    eff_size: f32,
    origin_y: f32,
}

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || ('\u{0370}'..='\u{03ff}').contains(&c)
}

fn norm_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.nfkc() {
        match c {
            '\u{2212}' | '\u{2013}' | '\u{2014}' => out.push('-'),
            '\u{00ad}' => {}
            other => out.push(other),
        }
    }
    out
}

/// Extract ordered `(word_lower, is_italic, run_id)` token stream from a PDF via PDFium.
///
/// Uses true matrix-scaled font size (`scaled_font_size`) + glyph baseline `origin_y`
/// so Springer/Nature `Tf=1.0` + `Tm`-scaled superscripts are cleanly detected and split.
pub fn extract_pdf_tokens(pdfium: &Pdfium, pdf_path: &Path) -> Result<Vec<PdfToken>> {
    let doc = pdfium
        .load_pdf_from_file(pdf_path, None)
        .with_context(|| format!("PDFium failed to open {}", pdf_path.display()))?;

    let mut tokens: Vec<PdfToken> = Vec::with_capacity(16_384);
    let mut run_id: usize = 0;
    let mut in_italic_run = false;
    let mut font_cache: HashMap<String, bool> = HashMap::new();

    for page in doc.pages().iter() {
        let Ok(text_page) = page.text() else {
            continue;
        };
        let chars_col = text_page.chars();
        if chars_col.is_empty() {
            continue;
        }

        let mut lines: Vec<Vec<LineChar>> = Vec::new();
        let mut cur_line: Vec<LineChar> = Vec::new();
        let mut prev_y: Option<f32> = None;
        let mut prev_sz: f32 = 10.0;

        for ch_obj in chars_col.iter() {
            let Some(u) = ch_obj.unicode_char() else {
                continue;
            };
            if u == '\r' || u == '\n' {
                if !cur_line.is_empty() {
                    lines.push(std::mem::take(&mut cur_line));
                }
                prev_y = None;
                continue;
            }
            if u.is_whitespace() {
                cur_line.push(LineChar {
                    ch: ' ',
                    is_italic: false,
                    eff_size: prev_sz,
                    origin_y: prev_y.unwrap_or(0.0),
                });
                continue;
            }

            // Matrix-scaled effective font size (handles Springer/Nature Tf=1.0 + Tm scaling!)
            let mut eff_sz = ch_obj.scaled_font_size().value;
            if eff_sz <= 0.1 {
                eff_sz = ch_obj.unscaled_font_size().value;
            }
            if eff_sz <= 0.1 {
                eff_sz = prev_sz;
            }

            // ISO 32000-1 FontDescriptor Italic flag + explicit PostScript/publisher font-name check
            let is_it = if ch_obj.font_is_italic() {
                true
            } else {
                let fname = ch_obj.font_name();
                *font_cache
                    .entry(fname)
                    .or_insert_with_key(|f| is_font_italic(f, 0))
            };

            // PDFium's char origin is in unrotated user space. For vertically-oriented glyphs
            // (e.g., 90°/270° rotated landscape tables even after `/Rotate` uprighting), text
            // advances along Y and shares a baseline along X — so use `origin_x` as the baseline axis!
            let raw_angle = ch_obj.get_rotation_clockwise_degrees().rem_euclid(360.0);
            let is_vertical_user_space =
                (45.0..=135.0).contains(&raw_angle) || (225.0..=315.0).contains(&raw_angle);
            let oy = if is_vertical_user_space {
                ch_obj
                    .origin_x()
                    .map(|v| v.value)
                    .unwrap_or_else(|_| prev_y.unwrap_or(0.0))
            } else {
                ch_obj
                    .origin_y()
                    .map(|v| v.value)
                    .unwrap_or_else(|_| prev_y.unwrap_or(0.0))
            };
            if let Some(py) = prev_y
                && (oy - py).abs() > eff_sz.max(prev_sz).max(6.0) * 1.05
                && !cur_line.is_empty()
            {
                lines.push(std::mem::take(&mut cur_line));
            }
            prev_y = Some(oy);
            prev_sz = eff_sz;

            let mut tmp = [0u8; 4];
            let s = u.encode_utf8(&mut tmp);
            for nc in norm_text(s).chars() {
                cur_line.push(LineChar {
                    ch: nc,
                    is_italic: is_it,
                    eff_size: eff_sz,
                    origin_y: oy,
                });
            }
        }
        if !cur_line.is_empty() {
            lines.push(cur_line);
        }

        // Tokenize each geometric line with per-line superscript transitions & all-italic subheading suppression
        for ln in &lines {
            let non_ws: Vec<&LineChar> = ln.iter().filter(|c| !c.ch.is_whitespace()).collect();
            if non_ws.is_empty() {
                continue;
            }
            let ln_text: String = ln.iter().map(|c| c.ch).collect();
            let ln_trimmed = ln_text.trim();
            let ln_word_count = WORD_TOKEN_RE.find_iter(ln_trimmed).count();
            let all_ital = non_ws.iter().all(|c| c.is_italic);
            let starts_upper = ln_trimmed
                .chars()
                .next()
                .is_some_and(|c| c.is_uppercase());
            let is_ital_subheading = all_ital
                && (1..=10).contains(&ln_word_count)
                && !ln_trimmed.ends_with('.')
                && starts_upper;

            let max_sz = non_ws
                .iter()
                .map(|c| c.eff_size)
                .fold(0.0f32, f32::max);
            let mut full_ys: Vec<f32> = non_ws
                .iter()
                .filter(|c| c.eff_size >= max_sz * 0.85)
                .map(|c| c.origin_y)
                .collect();
            full_ys.sort_by(|a, b| a.total_cmp(b));
            let base_y = if !full_ys.is_empty() {
                full_ys[full_ys.len() / 2]
            } else {
                non_ws[0].origin_y
            };

            let tagged: Vec<(char, bool, u8)> = ln
                .iter()
                .map(|c| {
                    let it = if is_ital_subheading { false } else { c.is_italic };
                    let is_sup = if (max_sz > 0.0 && c.eff_size < max_sz * 0.82)
                        || (c.origin_y - base_y).abs() > max_sz * 0.22
                    {
                        1u8
                    } else {
                        0u8
                    };
                    (c.ch, it, is_sup)
                })
                .collect();

            let mut i = 0;
            let n = tagged.len();
            let mut prev_sup: Option<u8> = None;

            while i < n {
                let (ch, it, sup) = tagged[i];
                if is_word_char(ch) {
                    let mut j = i;
                    let mut w = String::new();
                    let mut ital_cnt = 0usize;
                    let mut char_cnt = 0usize;
                    while j < n && is_word_char(tagged[j].0) && tagged[j].2 == sup {
                        w.push(tagged[j].0);
                        if tagged[j].1 {
                            ital_cnt += 1;
                        }
                        char_cnt += 1;
                        j += 1;
                    }
                    let word_lower = w.to_lowercase();
                    let w_ital = (ital_cnt * 2) > char_cnt;
                    if w_ital {
                        if !in_italic_run || prev_sup.is_some_and(|ps| ps != sup) {
                            run_id += 1;
                            in_italic_run = true;
                        }
                        tokens.push(PdfToken {
                            word: word_lower,
                            is_italic: true,
                            run_id,
                        });
                        prev_sup = Some(sup);
                    } else {
                        in_italic_run = false;
                        prev_sup = None;
                        tokens.push(PdfToken {
                            word: word_lower,
                            is_italic: false,
                            run_id: 0,
                        });
                    }
                    i = j;
                } else {
                    let breaks = matches!(ch, ',' | ';' | '(' | ')' | '[' | ']' | '|' | ':')
                        || (ch == '/' && !it)
                        || (!ch.is_whitespace() && !it && !matches!(ch, '-' | '\'' | '\u{2019}' | '.'));
                    if breaks {
                        in_italic_run = false;
                        prev_sup = None;
                    }
                    i += 1;
                }
            }
            in_italic_run = false;
        }
    }

    Ok(tokens)
}

/// Align PDF italic runs onto Docling Markdown via context-anchored occurrence matching.
///
/// Explicitly preserves protected masks (`<pdfxseg id="N"/>`, HTML comments/tags, Markdown URLs,
/// pipe-table separators) and never wraps across newlines, `|`, `#`, or existing `*`.
pub fn align_italics_to_markdown(md_text: &str, pdf_tokens: &[PdfToken]) -> String {
    if md_text.is_empty() || pdf_tokens.is_empty() {
        return md_text.to_string();
    }

    let mut protected = vec![false; md_text.len()];
    for pat in MASK_PATTERNS.iter() {
        for m in pat.find_iter(md_text) {
            for b in &mut protected[m.start()..m.end()] {
                *b = true;
            }
        }
    }

    let mut md_words: Vec<(String, usize, usize)> = Vec::with_capacity(md_text.len() / 6);
    for m in WORD_TOKEN_RE.find_iter(md_text) {
        if protected[m.start()] {
            continue;
        }
        md_words.push((norm_text(m.as_str()).to_lowercase(), m.start(), m.end()));
    }
    if md_words.is_empty() {
        return md_text.to_string();
    }

    // Extract PDF italic runs with up to 4 tokens of left & right context
    struct PdfRun<'a> {
        pdf_i: usize,
        words: Vec<&'a str>,
        left_ctx: Vec<&'a str>,
        right_ctx: Vec<&'a str>,
    }

    let n_pdf = pdf_tokens.len();
    let mut pdf_runs: Vec<PdfRun<'_>> = Vec::new();
    let mut i = 0;
    while i < n_pdf {
        if pdf_tokens[i].is_italic && pdf_tokens[i].run_id > 0 {
            let rid = pdf_tokens[i].run_id;
            let mut j = i;
            while j < n_pdf && pdf_tokens[j].is_italic && pdf_tokens[j].run_id == rid {
                j += 1;
            }
            let words: Vec<&str> = pdf_tokens[i..j].iter().map(|t| t.word.as_str()).collect();
            let l_start = i.saturating_sub(4);
            let left_ctx: Vec<&str> = pdf_tokens[l_start..i].iter().map(|t| t.word.as_str()).collect();
            let r_end = (j + 4).min(n_pdf);
            let right_ctx: Vec<&str> = pdf_tokens[j..r_end].iter().map(|t| t.word.as_str()).collect();
            pdf_runs.push(PdfRun {
                pdf_i: i,
                words,
                left_ctx,
                right_ctx,
            });
            i = j;
        } else {
            i += 1;
        }
    }

    // Inverted index: word -> positions in md_words
    let n_md = md_words.len();
    let mut pos_by_word: HashMap<&str, Vec<usize>> = HashMap::with_capacity(n_md / 3);
    for (idx, (w, _, _)) in md_words.iter().enumerate() {
        pos_by_word.entry(w.as_str()).or_default().push(idx);
    }

    let mut md_ital_run = vec![0usize; n_md];
    let mut assigned_group = 0usize;

    for run in &pdf_runs {
        let len = run.words.len();
        let mut cands: Vec<(usize, usize)> = Vec::new();

        if let Some(positions) = pos_by_word.get(run.words[0]) {
            for &p in positions {
                if p + len <= n_md
                    && (0..len).all(|k| md_words[p + k].0.as_str() == run.words[k])
                {
                    cands.push((p, p + len));
                }
            }
        }

        // Fallback for split/joined superscripts (e.g. PDF "w"+"1118" <-> MD "w1118" or vice versa)
        if cands.is_empty() {
            let joined: String = run.words.concat();
            if joined.len() >= 2 {
                if let Some(positions) = pos_by_word.get(joined.as_str()) {
                    for &p in positions {
                        cands.push((p, p + 1));
                    }
                }
                if cands.is_empty() && len == 1 && joined.len() >= 3 {
                    // Find any adjacent pair whose concatenation equals joined (prefix-indexed scan)
                    for p in 0..n_md.saturating_sub(1) {
                        let w0 = md_words[p].0.as_str();
                        if joined.starts_with(w0)
                            && w0.len() < joined.len()
                            && &joined[w0.len()..] == md_words[p + 1].0.as_str()
                        {
                            cands.push((p, p + 2));
                        }
                    }
                }
            }
        }

        if cands.is_empty() {
            continue;
        }

        let pdf_rel = run.pdf_i as f64 / n_pdf.max(1) as f64;
        let left_set: HashSet<&str> = run.left_ctx.iter().copied().collect();
        let right_set: HashSet<&str> = run.right_ctx.iter().copied().collect();

        let mut best_score = -1.0f64;
        let mut best_cand: Option<(usize, usize, f64)> = None;

        for (ms, me) in cands {
            if (ms..me).any(|k| md_ital_run[k] > 0) {
                continue;
            }
            let mut ctx_score = 0.0f64;

            for dist in 1..=run.left_ctx.len() {
                if ms >= dist
                    && md_words[ms - dist].0.as_str() == run.left_ctx[run.left_ctx.len() - dist]
                {
                    ctx_score += 3.0 / dist as f64;
                }
            }
            let ml_start = ms.saturating_sub(5);
            let mut l_overlap = 0usize;
            for item in &left_set {
                if (ml_start..ms).any(|k| md_words[k].0.as_str() == *item) {
                    l_overlap += 1;
                }
            }
            ctx_score += 0.6 * l_overlap as f64;

            for dist in 1..=run.right_ctx.len() {
                let idx = me + dist - 1;
                if idx < n_md && md_words[idx].0.as_str() == run.right_ctx[dist - 1] {
                    ctx_score += 3.0 / dist as f64;
                }
            }
            let mr_end = (me + 5).min(n_md);
            let mut r_overlap = 0usize;
            for item in &right_set {
                if (me..mr_end).any(|k| md_words[k].0.as_str() == *item) {
                    r_overlap += 1;
                }
            }
            ctx_score += 0.6 * r_overlap as f64;

            let md_rel = ms as f64 / n_md.max(1) as f64;
            let pos_bonus = (1.0 - (md_rel - pdf_rel).abs() * 3.0).max(0.0);
            let total = ctx_score + 0.5 * pos_bonus;
            if total > best_score {
                best_score = total;
                best_cand = Some((ms, me, ctx_score));
            }
        }

        let Some((ms, me, ctx_score)) = best_cand else {
            continue;
        };
        let min_ctx = if len == 1 && run.words[0].chars().count() == 1 {
            1.5
        } else {
            0.6
        };
        if ctx_score < min_ctx {
            continue;
        }
        assigned_group += 1;
        for slot in &mut md_ital_run[ms..me] {
            *slot = assigned_group;
        }
    }

    // Build non-overlapping byte spans to wrap in *...*, never crossing \n, |, #, *, or masked bytes
    let mut spans_to_wrap: Vec<(usize, usize)> = Vec::new();
    let mut k = 0;
    while k < n_md {
        let gid = md_ital_run[k];
        if gid == 0 {
            k += 1;
            continue;
        }
        let mut j = k;
        while j + 1 < n_md && md_ital_run[j + 1] == gid {
            let between_start = md_words[j].2;
            let between_end = md_words[j + 1].1;
            let between = &md_text[between_start..between_end];
            let crosses_mask = protected[between_start..between_end].iter().any(|&b| b);
            if crosses_mask
                || between
                    .bytes()
                    .any(|b| matches!(b, b'\n' | b'|' | b'#' | b'*'))
            {
                break;
            }
            j += 1;
        }
        spans_to_wrap.push((md_words[k].1, md_words[j].2));
        k = j + 1;
    }

    let md_bytes = md_text.as_bytes();
    let mut out = String::with_capacity(md_text.len() + spans_to_wrap.len() * 2);
    let mut prev = 0usize;
    for (s, e) in spans_to_wrap {
        if s < prev {
            continue;
        }
        out.push_str(&md_text[prev..s]);
        let left_star = s > 0 && md_bytes[s - 1] == b'*';
        let right_star = e < md_bytes.len() && md_bytes[e] == b'*';
        if left_star && right_star {
            out.push_str(&md_text[s..e]);
        } else {
            out.push('*');
            out.push_str(&md_text[s..e]);
            out.push('*');
        }
        prev = e;
    }
    out.push_str(&md_text[prev..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_pdfxseg_markers_and_disambiguates_gene_vs_protein() {
        let md = "<pdfxseg id=\"0\"/>\n\nThe PSMF1 gene encodes the PSMF1 protein in Drosophila.\n";
        let toks = vec![
            PdfToken { word: "the".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "psmf1".into(), is_italic: true, run_id: 1 },
            PdfToken { word: "gene".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "encodes".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "the".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "psmf1".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "protein".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "in".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "drosophila".into(), is_italic: true, run_id: 2 },
        ];
        let out = align_italics_to_markdown(md, &toks);
        assert_eq!(
            out,
            "<pdfxseg id=\"0\"/>\n\nThe *PSMF1* gene encodes the PSMF1 protein in *Drosophila*.\n"
        );
    }
}
