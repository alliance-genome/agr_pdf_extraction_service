//! Exact PDF font-descriptor & PostScript font-name italic classifier.
//!
//! Ported from `app/services/native_style.py::font_name_is_explicit_italic` and
//! combined with ISO 32000-1 Table 123 FontDescriptor Italic bit (bit 7 = 64).

use std::sync::LazyLock;
use regex::Regex;

/// ISO 32000-1 Table 123 FontDescriptor Flags bit 7 (1 << 6 = 64): Italic.
pub const PDF_FONT_FLAG_ITALIC: i32 = 64;

static CAMEL_1: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([a-z])([A-Z])").unwrap());
static CAMEL_2: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([A-Z]+)([A-Z][a-z])").unwrap());
static FONT_STYLE_TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z]+").unwrap());
static DELIMITED_ITALIC_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\.(?:bi|i)(?:$|\+)").unwrap());
static STYLE_DELIM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[-,_]").unwrap());
static OLD_ITALIC_SCRIPT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bold\s+italic\b").unwrap());

fn is_explicit_italic_token(tok: &str) -> bool {
    matches!(
        tok,
        "it" | "ita" | "ital" | "italic" | "italics" | "oblique" | "kursiv"
    )
}

fn split_camel_and_clean(s: &str) -> String {
    let s1 = CAMEL_2.replace_all(s, "$1 $2");
    let s2 = CAMEL_1.replace_all(&s1, "$1 $2");
    OLD_ITALIC_SCRIPT.replace_all(&s2, " ").to_lowercase()
}

/// Recognize explicit PostScript-style italic/oblique name components and
/// delimited publisher `.I` / `.BI` suffixes (e.g. `AdvOT7d6df7ab.I`, `AdvOT800a3eee.I+20`).
///
/// Explicitly avoids misclassifying script family names like `NotoSansOldItalic-Regular`.
pub fn font_name_is_explicit_italic(font_name: &str) -> bool {
    let mut name = font_name.trim().trim_start_matches('/');
    if name.is_empty() {
        return false;
    }
    // Strip standard 6-letter PDF subset prefix (e.g. "ABCDEF+Times-Italic")
    if let Some((prefix, remainder)) = name.split_once('+')
        && prefix.len() == 6
        && prefix.chars().all(|c| c.is_ascii_alphabetic())
    {
        name = remainder;
    }
    if DELIMITED_ITALIC_SUFFIX.is_match(name) {
        return true;
    }
    if let Some(m) = STYLE_DELIM.find(name) {
        let family_part = &name[..m.start()];
        let style_part = &name[m.end()..];
        let style_clean = split_camel_and_clean(style_part);
        if FONT_STYLE_TOKEN
            .find_iter(&style_clean)
            .any(|t| {
                let s = t.as_str();
                is_explicit_italic_token(s) || s.contains("italic") || s.contains("oblique")
            })
        {
            return true;
        }
        let family_clean = split_camel_and_clean(family_part);
        return FONT_STYLE_TOKEN
            .find_iter(&family_clean)
            .any(|t| {
                let s = t.as_str();
                s.contains("italic") || s.contains("oblique")
            });
    }
    let clean = split_camel_and_clean(name);
    FONT_STYLE_TOKEN.find_iter(&clean).any(|t| {
        let s = t.as_str();
        is_explicit_italic_token(s) || s.contains("italic") || s.contains("oblique")
    })
}

/// Combined PDFium font-descriptor italic flag + explicit PostScript/publisher font-name check.
/// Intentionally does NOT use `matrix.c != 0` (which falsely triggers on 90°-rotated upright text).
#[inline]
pub fn is_font_italic(font_name: &str, font_descriptor_flags: i32) -> bool {
    (font_descriptor_flags & PDF_FONT_FLAG_ITALIC) != 0 || font_name_is_explicit_italic(font_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_standard_and_publisher_italic_fonts() {
        assert!(font_name_is_explicit_italic("Times-Italic"));
        assert!(font_name_is_explicit_italic("ABCDEF+Helvetica-BoldOblique"));
        assert!(font_name_is_explicit_italic("NimbusRomNo9L-ReguItal"));
        assert!(font_name_is_explicit_italic("AdvOT7d6df7ab.I"));
        assert!(font_name_is_explicit_italic("AdvOT800a3eee.I+20"));
        assert!(font_name_is_explicit_italic("AdvOT45bf69de.BI"));
        assert!(font_name_is_explicit_italic("MinionPro-SemiboldIt"));
    }

    #[test]
    fn rejects_roman_and_old_italic_script_fonts() {
        assert!(!font_name_is_explicit_italic("NotoSansOldItalic-Regular"));
        assert!(!font_name_is_explicit_italic("ArialMT"));
        assert!(!font_name_is_explicit_italic("Arial-BoldMT"));
        assert!(!font_name_is_explicit_italic("AdvOT1ef757c0+20"));
        assert!(!font_name_is_explicit_italic("AdvOT34fe1490.B"));
    }

    #[test]
    fn honors_pdf_font_descriptor_flag() {
        assert!(is_font_italic("UnnamedSubsetFont", PDF_FONT_FLAG_ITALIC));
        assert!(is_font_italic("Arial-ItalicMT", 524384)); // 524320 | 64
        assert!(!is_font_italic("ArialMT", 524320));
    }
}
