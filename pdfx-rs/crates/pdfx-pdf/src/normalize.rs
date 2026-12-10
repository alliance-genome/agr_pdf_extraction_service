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
static H2_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^## ([^\r\n]+)(\r?\n?)$").unwrap());
static ANY_HEADING_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#{1,6} ").unwrap());
static SEG_SENTINEL_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^<pdfxseg\s+id="\d+"\s*/?>\r?\n?$"#).unwrap());
static LEADING_SECTION_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:\d+(?:\.\d+)*|[ivx]+)\s*(?:[.)|:]|\s)\s*").unwrap());
static PIPE_ROW_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\|.*\|[ \t]*\r?\n?$").unwrap());
static PIPE_SEP_LINE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\|(?:[ \t]*:?-{2,}:?[ \t]*\|)+[ \t]*\r?\n?$").unwrap());
static PIPE_SHORT_DASH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?P<l>\|[ \t]*:?)-{1,2}(?P<r>:?[ \t]*\|)").unwrap());

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SoftHyphenStats {
    pub hyphenated_compounds: usize,
    pub spaced_hyphens: usize,
    pub redundant_after_hyphen: usize,
    pub split_words: usize,
    pub remaining: usize,
}

/// Normalize Docling hyphen + soft-hyphen pairs and line-wrap soft-hyphen splits.
///
/// Handled shapes:
/// 1. `a-\u00ad b` (non-coordinating) -> `a-b` (`hyphenated_compounds`)
/// 2. `3-\u00ad to 4` / `a -\u00ad b` -> `3- to 4` / `a - b` (`spaced_hyphens`)
/// 3. `Dcp-\u00ad1` / `TurboID-\u00adbased` / `(CRY-\u00ad)` -> drop redundant `\u00ad` after real `-` (`redundant_after_hyphen`)
/// 4. `ver\u00ad satile` -> `versatile` (Unicode soft-hyphen line-wrap split between word chars, `split_words`)
///
/// A hyphen at the very start of a line is untouched so it cannot become a Markdown list item.
pub fn normalize_docling_soft_hyphens(markdown: &str) -> (String, SoftHyphenStats) {
    if !markdown.contains(SOFT_HYPHEN) {
        return (markdown.to_string(), SoftHyphenStats::default());
    }

    let mut out = String::with_capacity(markdown.len());
    let mut stats = SoftHyphenStats::default();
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

                // Real hyphen immediately followed by invisible soft hyphen (`Dcp-\u00ad1`):
                // keep the visible hyphen and drop the redundant U+00AD.
                out.push('-');
                stats.redundant_after_hyphen += 1;
                i = after_shy;
                continue;
            }
        } else if ch == SOFT_HYPHEN {
            // Line-wrap soft hyphen emitted by Docling as `<word>\u00ad <continuation>`:
            // Restrict to genuine typographic word splits (alphabetic >=2 chars on both sides,
            // lowercase continuation or all-caps pair, not a coordinating word) so numeric ranges,
            // single-letter prefixes (`N-terminal`), and capitalized compounds (`UAS-Gal4`) are
            // never corrupted if a PDF maps hyphen/en-dash to U+00AD.
            let after_shy = i + ch_len;
            let rest = &markdown[after_shy..];
            let ws_len = rest
                .bytes()
                .take_while(|&b| b == b' ' || b == b'\t')
                .count();
            if ws_len > 0 && is_safe_soft_hyphen_word_split(&markdown[..i], &rest[ws_len..]) {
                stats.split_words += 1;
                i = after_shy + ws_len;
                continue;
            }
        }

        out.push(ch);
        i += ch_len;
    }

    stats.remaining = out.chars().filter(|&c| c == SOFT_HYPHEN).count();
    (out, stats)
}

fn is_safe_soft_hyphen_word_split(before: &str, after_ws: &str) -> bool {
    let left_len_bytes = before
        .char_indices()
        .rev()
        .take_while(|&(_, c)| c.is_alphabetic())
        .last()
        .map(|(idx, _)| before.len() - idx)
        .unwrap_or(0);
    if left_len_bytes == 0 {
        return false;
    }
    let left_start = before.len() - left_len_bytes;
    // Do not fuse if the alphabetic prefix is immediately attached to a digit (e.g. `24h\u00ad ...`)
    if before[..left_start]
        .chars()
        .next_back()
        .is_some_and(|c| c.is_numeric())
    {
        return false;
    }
    let left_token = &before[left_start..];
    if left_token.chars().count() < 2 {
        return false;
    }

    let right_end = after_ws
        .char_indices()
        .take_while(|&(_, c)| c.is_alphabetic())
        .last()
        .map(|(idx, c)| idx + c.len_utf8())
        .unwrap_or(0);
    if right_end == 0 {
        return false;
    }
    if after_ws[right_end..]
        .chars()
        .next()
        .is_some_and(|c| c.is_numeric())
    {
        return false;
    }
    let right_token = &after_ws[..right_end];
    if right_token.chars().count() < 2 {
        return false;
    }

    if COORD_WORD_PREFIX
        .find(after_ws)
        .is_some_and(|m| !after_ws[m.end()..].starts_with('-'))
    {
        return false;
    }

    let right_starts_lower = right_token.chars().next().is_some_and(|c| c.is_lowercase());
    let both_all_upper = left_token.chars().all(|c| c.is_uppercase())
        && right_token.chars().all(|c| c.is_uppercase());
    right_starts_lower || both_all_upper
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

/// Canonicalize standard Alliance Markdown H2 section headings for `agr-abc-document-parsers`
/// (`md_reader.py` matches `"Abstract"`, `"References"`, `"Acknowledgments"`, etc. case-sensitively):
/// - Normalizes `## ABSTRACT`, `## A B S T R A C T`, `## a b s t r a c t`, and front-matter `## SUMMARY`
///   (before any body section) to `## Abstract`.
/// - Promotes an isolated front-matter all-caps `SUMMARY` or `ABSTRACT` paragraph line (after H1 and
///   before any body section, when no `## Abstract` exists yet) to `## Abstract`.
/// - Normalizes case variants and unambiguous publisher synonyms of standard back-matter H2 headings
///   (`References`, `Acknowledgments`, `Funding`, `Author Notes`, `Competing Interests`,
///   `Data Availability`, `Author Contributions`), with a whole-document duplicate-target guard so
///   an alias can never collide with or overwrite an existing canonical section.
pub fn normalize_canonical_section_headings(markdown: &str) -> String {
    let lines: Vec<&str> = markdown.split_inclusive('\n').collect();

    // First pass: count how many H2 headings resolve to each canonical back-matter target
    // (counting both exact canonical headings and aliases) so an alias is only rewritten when
    // it is the sole heading mapping to that canonical target in the document.
    let mut backmatter_target_counts: std::collections::HashMap<&'static str, usize> =
        std::collections::HashMap::new();
    for &ln in &lines {
        if let Some(caps) = H2_LINE.captures(ln) {
            let raw_text = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let key = canonical_heading_key(raw_text);
            if let Some((canon, _is_alias)) = match_backmatter_heading(&key) {
                *backmatter_target_counts.entry(canon).or_insert(0) += 1;
            }
        }
    }

    let mut out = String::with_capacity(markdown.len() + 32);
    let mut seen_h1 = false;
    let mut seen_body_heading = false;
    let mut seen_abstract = false;

    for (idx, &ln) in lines.iter().enumerate() {
        if H1_LINE.is_match(ln) {
            seen_h1 = true;
            out.push_str(ln);
            continue;
        }

        if let Some(caps) = H2_LINE.captures(ln) {
            let raw_text = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let eol = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            let key = canonical_heading_key(raw_text);
            let body_key = LEADING_SECTION_NUM.replace(&key, "").trim().to_string();

            if is_body_section_key(&body_key) {
                seen_body_heading = true;
            }

            let canonical = match key.as_str() {
                "abstract" => {
                    seen_abstract = true;
                    Some("Abstract")
                }
                "summary" if !seen_body_heading && !seen_abstract => {
                    seen_abstract = true;
                    Some("Abstract")
                }
                _ => match match_backmatter_heading(&key) {
                    Some((canon, _is_alias)) => {
                        seen_body_heading = true;
                        let already_exact = raw_text.trim() == canon;
                        if already_exact
                            || backmatter_target_counts.get(canon).copied().unwrap_or(0) == 1
                        {
                            Some(canon)
                        } else {
                            None
                        }
                    }
                    None => None,
                },
            };

            if let Some(canon) = canonical {
                out.push_str("## ");
                out.push_str(canon);
                out.push_str(eol);
            } else {
                out.push_str(ln);
            }
            continue;
        }

        // Standalone all-caps front-matter `SUMMARY` / `ABSTRACT` line (e.g. Cell Press / iScience)
        if seen_h1 && !seen_body_heading && !seen_abstract && !SEG_SENTINEL_LINE.is_match(ln) {
            let (body, eol) = split_line_ending(ln);
            let stripped = body.trim_matches(|c: char| c.is_whitespace() || matches!(c, '*' | '_' | ':'));
            if (stripped == "SUMMARY" || stripped == "ABSTRACT")
                && is_isolated_block_line(&lines, idx)
            {
                seen_abstract = true;
                out.push_str("## Abstract");
                out.push_str(eol);
                continue;
            }
        }

        out.push_str(ln);
    }

    out
}

/// Maps normalized H2 keys to `(canonical_heading, is_alias)`.
///
/// Exact canonical headings (`is_alias = false`) always normalize case; unambiguous publisher
/// synonyms (`is_alias = true`) only rewrite when no duplicate target exists in the document.
fn match_backmatter_heading(key: &str) -> Option<(&'static str, bool)> {
    match key {
        "references" => Some(("References", false)),
        "acknowledgments" | "acknowledgements" => Some(("Acknowledgments", false)),
        "funding" => Some(("Funding", false)),
        "author notes" => Some(("Author Notes", false)),
        "competing interests" => Some(("Competing Interests", false)),
        "conflict of interest"
        | "conflicts of interest"
        | "conflict of interest statement"
        | "conflicts of interest statement"
        | "declaration of competing interest"
        | "declaration of competing interests"
        | "declaration of interests"
        | "disclosure and competing interests statement" => Some(("Competing Interests", true)),
        "data availability" => Some(("Data Availability", false)),
        "data availability statement"
        | "data and code availability"
        | "data and resource availability" => Some(("Data Availability", true)),
        "author contributions" => Some(("Author Contributions", false)),
        "credit authorship contribution statement" => Some(("Author Contributions", true)),
        _ => None,
    }
}

fn split_line_ending(line: &str) -> (&str, &str) {
    if let Some(s) = line.strip_suffix("\r\n") {
        (s, "\r\n")
    } else if let Some(s) = line.strip_suffix('\n') {
        (s, "\n")
    } else {
        (line, "")
    }
}

fn canonical_heading_key(raw: &str) -> String {
    let trimmed =
        raw.trim_matches(|c: char| c.is_whitespace() || matches!(c, '*' | '_' | ':' | '.'));
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    // Collapse Elsevier-style letter-spaced small-caps headings like "A B S T R A C T"
    if tokens.len() >= 4 && tokens.iter().all(|t| t.len() == 1 && t.bytes().all(|b| b.is_ascii_alphabetic())) {
        return tokens.concat().to_ascii_lowercase();
    }
    tokens.join(" ").to_ascii_lowercase()
}

fn is_body_section_key(key: &str) -> bool {
    matches!(
        key,
        "introduction"
            | "background"
            | "results"
            | "results and discussion"
            | "methods"
            | "materials and methods"
            | "material and methods"
            | "experimental procedures"
            | "discussion"
            | "conclusions"
            | "conclusion"
            | "references"
    )
}

fn is_isolated_block_line(lines: &[&str], idx: usize) -> bool {
    let prev_blank = lines[..idx]
        .iter()
        .rev()
        .find(|&&l| !SEG_SENTINEL_LINE.is_match(l))
        .is_none_or(|&l| l.trim().is_empty());
    let next_blank = lines[idx + 1..]
        .iter()
        .find(|&&l| !SEG_SENTINEL_LINE.is_match(l))
        .is_none_or(|&l| l.trim().is_empty());
    prev_blank && next_blank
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
        assert_eq!(stats.redundant_after_hyphen, 0);
        assert_eq!(stats.split_words, 0);
        assert_eq!(stats.remaining, 0);
    }

    #[test]
    fn normalizes_redundant_soft_hyphen_after_hyphen_and_split_words() {
        let (out, stats) = normalize_docling_soft_hyphens(
            "Dcp-\u{00ad}1 and TurboID-\u{00ad}based and (CRY-\u{00ad}) are ver\u{00ad} satile INTRO\u{00ad} DUCTION.",
        );
        assert_eq!(
            out,
            "Dcp-1 and TurboID-based and (CRY-) are versatile INTRODUCTION."
        );
        assert_eq!(stats.redundant_after_hyphen, 3);
        assert_eq!(stats.split_words, 2);
        assert_eq!(stats.remaining, 0);
    }

    #[test]
    fn preserves_unsafe_soft_hyphen_shapes_without_corrupting_tokens() {
        let input = "-\u{00ad} keep\nQuanti\u{00ad}cation 10\u{00ad} 20 Dcp\u{00ad} 1 N\u{00ad} terminal UAS\u{00ad} Gal4 pre\u{00ad} and post";
        let (out, stats) = normalize_docling_soft_hyphens(input);
        assert_eq!(out, input);
        assert_eq!(stats.split_words, 0);
        assert_eq!(stats.remaining, 7);
    }

    #[test]
    fn canonicalizes_abstract_summary_and_backmatter_headings() {
        let md = "# Title\n\n## A B S T R A C T\n\nBody.\n\n## I. Introduction\n\nText.\n\n## Summary\n\nClosing summary.\n\n## ACKNOWLEDGEMENTS\n\nThanks.\n\n## REFERENCES\n\nRef 1.\n";
        assert_eq!(
            normalize_canonical_section_headings(md),
            "# Title\n\n## Abstract\n\nBody.\n\n## I. Introduction\n\nText.\n\n## Summary\n\nClosing summary.\n\n## Acknowledgments\n\nThanks.\n\n## References\n\nRef 1.\n"
        );

        // Roman numeral body heading before Summary (no prior Abstract) must NOT turn closing Summary into Abstract
        let roman = "# Title\n\n## I. Introduction\n\nText.\n\n## Summary\n\nClosing.\n";
        assert_eq!(normalize_canonical_section_headings(roman), roman);

        // Back-matter heading before Summary must NOT turn closing Summary into Abstract
        let back = "# Title\n\n## Acknowledgments\n\nThanks.\n\n## Summary\n\nClosing.\n";
        assert_eq!(normalize_canonical_section_headings(back), back);

        // Trailing colon outside bold markers
        let bold_colon = "# Title\n\n## **ABSTRACT**:\n\nAbs.\n";
        assert_eq!(
            normalize_canonical_section_headings(bold_colon),
            "# Title\n\n## Abstract\n\nAbs.\n"
        );

        // Cell Press standalone SUMMARY paragraph before INTRODUCTION (with pdfxseg sentinels)
        let cell = "# iScience\n\n<pdfxseg id=\"5\"/>\nSUMMARY\n\n<pdfxseg id=\"6\"/>\nAbstract text.\n\n## INTRODUCTION\n";
        assert_eq!(
            normalize_canonical_section_headings(cell),
            "# iScience\n\n<pdfxseg id=\"5\"/>\n## Abstract\n\n<pdfxseg id=\"6\"/>\nAbstract text.\n\n## INTRODUCTION\n"
        );

        // Non-isolated SUMMARY line immediately followed by text stays untouched (S08 safety)
        let non_isolated = "# Title\n\nSUMMARY\nImmediate next line.\n\n## Introduction\n";
        assert_eq!(
            normalize_canonical_section_headings(non_isolated),
            non_isolated
        );

        // Front-matter ## SUMMARY before body becomes ## Abstract, while ## Author summary stays untouched
        let plos = "# Title\n\n## SUMMARY\n\nAbs.\n\n## Author summary\n\nPlain.\n";
        assert_eq!(
            normalize_canonical_section_headings(plos),
            "# Title\n\n## Abstract\n\nAbs.\n\n## Author summary\n\nPlain.\n"
        );

        // Safe publisher back-matter aliases + trailing period trimming
        let aliases = "# Title\n\n## Abstract.\n\nAbs.\n\n## CRediT authorship contribution statement\n\nRoles.\n\n## Conflicts of interest.\n\nNone.\n\n## Data availability statement\n\nZenodo.\n";
        assert_eq!(
            normalize_canonical_section_headings(aliases),
            "# Title\n\n## Abstract\n\nAbs.\n\n## Author Contributions\n\nRoles.\n\n## Competing Interests\n\nNone.\n\n## Data Availability\n\nZenodo.\n"
        );

        // Cell Press / EMBO / CoB back-matter aliases
        let cell_embo = "# Title\n\n## DECLARATION OF INTERESTS\n\nNone.\n\n## Data and code availability\n\nGitHub & Zenodo.\n";
        assert_eq!(
            normalize_canonical_section_headings(cell_embo),
            "# Title\n\n## Competing Interests\n\nNone.\n\n## Data Availability\n\nGitHub & Zenodo.\n"
        );
        let cob_embo = "# Title\n\n## Disclosure and competing interests statement\n\nNone.\n\n## Data and resource availability\n\nAll data.\n";
        assert_eq!(
            normalize_canonical_section_headings(cob_embo),
            "# Title\n\n## Competing Interests\n\nNone.\n\n## Data Availability\n\nAll data.\n"
        );

        // Collision guard: never rewrite any non-exact heading (alias or dotted/cased variant)
        // when a canonical target (or second matching heading) already exists in the document.
        let collision = "# Title\n\n## Data Availability\n\nMain.\n\n## Data Availability.\n\nDotted.\n\n## Data and code availability\n\nExtra.\n\n## Conflict of interest\n\nA.\n\n## Declaration of interests\n\nB.\n";
        assert_eq!(normalize_canonical_section_headings(collision), collision);

        // Out-of-scope / ambiguous headings remain untouched
        let untouched = "# Title\n\n## Supplementary Materials\n\nS1.\n\n## Code availability\n\nGitHub.\n\n## Declarations\n\nD.\n\n## REFERENCES AND NOTES\n\n1. Ref.\n";
        assert_eq!(normalize_canonical_section_headings(untouched), untouched);
    }

    #[test]
    fn pre_italicizer_soft_hyphen_cleanup_fuses_split_italics_and_hyphenated_genes() {
        use crate::italicizer::{align_italics_to_markdown, PdfToken};

        let raw_md = "We studied Mus muscu\u{00ad} lus and 11-\u{00ad}cis and UAS-\u{00ad} lacZ.";
        let tokens = vec![
            PdfToken { word: "we".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "studied".into(), is_italic: false, run_id: 0 },
            PdfToken { word: "mus".into(), is_italic: true, run_id: 1 },
            PdfToken { word: "musculus".into(), is_italic: true, run_id: 1 },
            PdfToken { word: "and".into(), is_italic: false, run_id: 2 },
            PdfToken { word: "11".into(), is_italic: false, run_id: 2 },
            PdfToken { word: "cis".into(), is_italic: true, run_id: 3 },
            PdfToken { word: "and".into(), is_italic: false, run_id: 4 },
            PdfToken { word: "uas".into(), is_italic: false, run_id: 4 },
            PdfToken { word: "lacz".into(), is_italic: true, run_id: 5 },
        ];
        let (norm, stats) = normalize_docling_soft_hyphens(raw_md);
        assert_eq!(stats.remaining, 0);
        let ital = align_italics_to_markdown(&norm, &tokens);
        assert_eq!(ital, "We studied *Mus musculus* and 11-*cis* and UAS-*lacZ*.");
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
