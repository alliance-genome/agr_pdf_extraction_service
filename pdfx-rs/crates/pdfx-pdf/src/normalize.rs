//! Text-preserving Markdown normalization matching production PDFX & Alliance Markdown policy.

use std::sync::LazyLock;
use regex::Regex;

const SOFT_HYPHEN: char = '\u{00ad}';

/// Coordinating words that indicate a suspended compound (e.g. "3-\u00ad to 4"),
/// where the space after the hyphen must NOT be collapsed.
static COORD_WORD_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:and|or|nor|to|versus|vs|but|as|through|than|plus|via)\b").unwrap()
});

static H1_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^# [^\n]+").unwrap());
static ANY_HEADING_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#{1,6} ").unwrap());
static PIPE_ROW_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\|.*\|[ \t]*\r?\n?$").unwrap());
static PIPE_SEP_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\|(?:[ \t]*:?-{2,}:?[ \t]*\|)+[ \t]*\r?\n?$").unwrap());
static PIPE_SHORT_DASH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?P<l>\|[ \t]*:?)-{1,2}(?P<r>:?[ \t]*\|)").unwrap());

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SoftHyphenStats {
    pub hyphenated_compounds: usize,
    pub spaced_hyphens: usize,
    pub remaining: usize,
}

/// Exact port of `app/services/docling_service.py::normalize_docling_soft_hyphens`.
///
/// Only normalizes known Docling hyphen + soft-hyphen shapes (`-\u00ad `) so no visible
/// character is added or removed, and ambiguous standalone soft hyphens remain untouched.
pub fn normalize_docling_soft_hyphens(markdown: &str) -> (String, SoftHyphenStats) {
    if !markdown.contains(SOFT_HYPHEN) {
        return (markdown.to_string(), SoftHyphenStats::default());
    }

    let mut out = String::with_capacity(markdown.len());
    let mut stats = SoftHyphenStats::default();
    let bytes = markdown.as_bytes();
    let mut i = 0;

    while i < markdown.len() {
        let ch = markdown[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if ch == '-' && markdown[i + ch_len..].starts_with(SOFT_HYPHEN) {
            let line_start = markdown[..i].rfind('\n').map(|p| p + 1).unwrap_or(0);
            let before_on_line = &markdown[line_start..i];
            if !before_on_line.trim().is_empty() {
                let after_shy = i + ch_len + SOFT_HYPHEN.len_utf8();
                let rest = &markdown[after_shy..];
                let ws_len = rest
                    .bytes()
                    .take_while(|&b| b == b' ' || b == b'\t')
                    .count();

                if ws_len > 0 {
                    let prev_char = markdown[..i].chars().next_back();
                    let next_char = rest[ws_len..].chars().next();
                    let prev_word = prev_char.is_some_and(|c| c.is_alphanumeric());
                    let next_word = next_char.is_some_and(|c| c.is_alphanumeric());

                    if prev_word && next_word {
                        let after_ws = &rest[ws_len..];
                        let is_coord = COORD_WORD_PREFIX.find(after_ws).is_some_and(|m| {
                            !after_ws[m.end()..].starts_with('-')
                        });
                        if !is_coord {
                            out.push('-');
                            stats.hyphenated_compounds += 1;
                            i = after_shy + ws_len;
                            continue;
                        }
                    }
                    // Spaced hyphen shape: drop soft hyphen, keep space
                    out.push('-');
                    stats.spaced_hyphens += 1;
                    i = after_shy;
                    continue;
                }
            }
        }

        // Preserve byte-exact character
        let _ = bytes;
        out.push(ch);
        i += ch_len;
    }

    stats.remaining = out.chars().filter(|&c| c == SOFT_HYPHEN).count();
    (out, stats)
}

/// Text-preserving Alliance Markdown H1 hygiene (`S01` / `S02` prevention):
/// - Promotes the FIRST heading of any level (`# `..`###### `) to `# ` (prevents `S02` when
///   a running/category `## RESEARCH ARTICLE` heading appears before `# Title`).
/// - Demotes any subsequent `# ` heading to `## ` (prevents hard `S01` error).
///
/// Never alters heading text or reorders sections.
pub fn normalize_h1_headings(markdown: &str) -> String {
    let lines: Vec<&str> = markdown.split_inclusive('\n').collect();
    let mut h1_seen = false;
    let mut out = String::with_capacity(markdown.len() + 16);

    for ln in lines {
        if !h1_seen && ANY_HEADING_LINE.is_match(ln) {
            out.push_str(&ANY_HEADING_LINE.replace(ln, "# "));
            h1_seen = true;
        } else if h1_seen && H1_LINE.is_match(ln) {
            out.push('#');
            out.push_str(ln);
        } else {
            out.push_str(ln);
        }
    }
    out
}

/// Text-preserving Alliance Markdown `S07` pipe-table hygiene:
/// - Widens 2-dash separator cells (`|--|`) to 3-dash (`|---|`) required by `agr-abc-document-parsers`.
/// - For any contiguous block of `^|...|` lines lacking a separator row, inserts a standard
///   `| --- | ... |` separator immediately after the first row (matching v1 `document_skeleton.py`).
pub fn normalize_pipe_tables(markdown: &str) -> String {
    let lines: Vec<&str> = markdown.split_inclusive('\n').collect();
    let mut out = String::with_capacity(markdown.len() + 64);
    let mut i = 0;

    while i < lines.len() {
        if !PIPE_ROW_LINE.is_match(lines[i]) {
            out.push_str(lines[i]);
            i += 1;
            continue;
        }

        let start = i;
        while i < lines.len() && PIPE_ROW_LINE.is_match(lines[i]) {
            i += 1;
        }
        let block = &lines[start..i];
        let has_sep = block.iter().any(|ln| PIPE_SEP_LINE.is_match(ln));

        if has_sep {
            for ln in block {
                if PIPE_SEP_LINE.is_match(ln) {
                    // Widen any 1-2 dash cells like `|--|` to `|---|`
                    let mut fixed = ln.to_string();
                    while PIPE_SHORT_DASH.is_match(&fixed) {
                        fixed = PIPE_SHORT_DASH
                            .replace_all(&fixed, "${l}---${r}")
                            .into_owned();
                    }
                    out.push_str(&fixed);
                } else {
                    out.push_str(ln);
                }
            }
        } else {
            // Insert a matching `| --- | ... |` separator right after the first row of the block.
            let first = block[0];
            let col_count = first.trim().matches('|').count().saturating_sub(1).max(1);
            out.push_str(first);
            if !first.ends_with('\n') {
                out.push('\n');
            }
            out.push('|');
            for _ in 0..col_count {
                out.push_str(" --- |");
            }
            out.push('\n');
            for ln in &block[1..] {
                out.push_str(ln);
            }
        }
    }
    out
}

/// Ensure document ends with exactly one LF (`\n`), matching Alliance Markdown `S09`.
pub fn normalize_trailing_newline(markdown: &str) -> String {
    let trimmed = markdown.trim_end_matches(['\r', '\n']);
    let mut out = String::with_capacity(trimmed.len() + 1);
    out.push_str(trimmed);
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_docling_soft_hyphen_compounds_and_preserves_coordinating_words() {
        let (out, stats) =
            normalize_docling_soft_hyphens("A protein-\u{00ad} coding gene and 3-\u{00ad} to 4 fold.");
        assert_eq!(out, "A protein-coding gene and 3- to 4 fold.");
        assert_eq!(stats.hyphenated_compounds, 1);
        assert_eq!(stats.spaced_hyphens, 1);
        assert_eq!(stats.remaining, 0);
    }

    #[test]
    fn preserves_ambiguous_standalone_soft_hyphen() {
        let (out, stats) = normalize_docling_soft_hyphens("dpp\u{00ad} lacZ");
        assert_eq!(out, "dpp\u{00ad} lacZ");
        assert_eq!(stats.remaining, 1);
    }

    #[test]
    fn promotes_first_h2_when_no_h1_and_demotes_extra_h1s() {
        let md = "## Paper Title\n\n## Abstract\n\nBody.\n";
        assert_eq!(normalize_h1_headings(md), "# Paper Title\n\n## Abstract\n\nBody.\n");

        let md2 = "# First\n\n# Second\n";
        assert_eq!(normalize_h1_headings(md2), "# First\n\n## Second\n");

        // Pre-title H2 before H1 (S02 prevention)
        let md3 = "## RESEARCH ARTICLE\n\n# Main Title\n\n## Methods\n";
        assert_eq!(
            normalize_h1_headings(md3),
            "# RESEARCH ARTICLE\n\n## Main Title\n\n## Methods\n"
        );
    }

    #[test]
    fn repairs_s07_pipe_tables_without_separator_and_short_dashes() {
        let single_row = "# Title\n\n| Gene | Score |\n\nBody.\n";
        assert_eq!(
            normalize_pipe_tables(single_row),
            "# Title\n\n| Gene | Score |\n| --- | --- |\n\nBody.\n"
        );

        let short_sep = "| A | B |\n|--|--|\n| 1 | 2 |\n";
        assert_eq!(
            normalize_pipe_tables(short_sep),
            "| A | B |\n|---|---|\n| 1 | 2 |\n"
        );
    }
}
