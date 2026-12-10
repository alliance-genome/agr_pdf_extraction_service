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
    LazyLock::new(|| Regex::new(r"(?i)[.\-_](?:bi|i)(?:$|\+)").unwrap());
static ADV_STYLE_ITALIC_SUFFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^adv\S*[.\-_](?:r|l|m|b|s|sb|h|c|cn|rb|bl|uvbl)?(?:i|o)(?:$|\+)").unwrap()
});
static TEX_TEXT_ITALIC_FONT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:cm(?:bx)?(?:ti|sl)|cmssi|cm(?:i|sl)tt|lm(?:r|bx|tt)(?:i|o)|lmssb?o)\d*$")
        .unwrap()
});
static STYLE_DELIM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[-,_]").unwrap());
static OLD_ITALIC_SCRIPT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bold\s+italic\b").unwrap());

fn is_explicit_italic_token(tok: &str) -> bool {
    matches!(
        tok,
        "it" | "ita" | "ital" | "italic" | "italics" | "obl" | "oblique" | "slanted" | "kursiv"
    )
}

fn split_camel_and_clean(s: &str) -> String {
    let s1 = CAMEL_2.replace_all(s, "$1 $2");
    let s2 = CAMEL_1.replace_all(&s1, "$1 $2");
    OLD_ITALIC_SCRIPT.replace_all(&s2, " ").to_lowercase()
}

/// Recognize explicit PostScript-style italic/oblique name components, delimited
/// `.I`/`.BI`/`-i`/`-bi`/`_I` suffixes, `Adv*` publisher oblique/italic style codes
/// (e.g. `AdvTimes-i`, `AdvMyriad_I`, `AdvPSUnv-LO`, `AdvPS-UVBLO`), and TeX
/// Computer Modern / Latin Modern text-italic names (`CMTI10`, `CMSL10`, `LMRI10`).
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
    if DELIMITED_ITALIC_SUFFIX.is_match(name)
        || ADV_STYLE_ITALIC_SUFFIX.is_match(name)
        || TEX_TEXT_ITALIC_FONT.is_match(name)
    {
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
        // Hyphen/underscore-delimited publisher italic/oblique fonts (Wiley/FEBS, Cell Press, Elsevier)
        assert!(font_name_is_explicit_italic("MEHKAF+AdvTimes-i"));
        assert!(font_name_is_explicit_italic("JKAENH+AdvTimes-bi"));
        assert!(font_name_is_explicit_italic("ABCDEF+AdvMyriad_I"));
        assert!(font_name_is_explicit_italic("Advhelvneue-bi"));
        assert!(font_name_is_explicit_italic("AdvHelneu-BI"));
        assert!(font_name_is_explicit_italic("MEHKAC+AdvPSUnv-LO"));
        assert!(font_name_is_explicit_italic("MEHKGI+AdvPSUnv-BO"));
        assert!(font_name_is_explicit_italic("AdvPSUnv-O"));
        assert!(font_name_is_explicit_italic("MEHJLA+AdvPS-UVBLO"));
        assert!(font_name_is_explicit_italic("AdvPSHEL-O"));
        assert!(font_name_is_explicit_italic("AdvPSHEL-BO"));
        assert!(font_name_is_explicit_italic("AdvPSMy-RI"));
        assert!(font_name_is_explicit_italic("AdvPSHN-MI"));
        // Standard PostScript Obl / Slanted tokens
        assert!(font_name_is_explicit_italic("HelveticaLTStd-Obl"));
        assert!(font_name_is_explicit_italic("HelveticaLTStd-BoldObl"));
        assert!(font_name_is_explicit_italic("UniversLTStd-LightObl"));
        assert!(font_name_is_explicit_italic("UniversLTStd-CnObl"));
        assert!(font_name_is_explicit_italic("DejaVuSans-Slanted"));
        // TeX Computer Modern / Latin Modern text italic & slanted
        assert!(font_name_is_explicit_italic("ABCDEF+CMTI10"));
        assert!(font_name_is_explicit_italic("CMSL10"));
        assert!(font_name_is_explicit_italic("CMBXTI10"));
        assert!(font_name_is_explicit_italic("CMSSI10"));
        assert!(font_name_is_explicit_italic("LMRI10"));
        assert!(font_name_is_explicit_italic("LMBXO10"));
        assert!(font_name_is_explicit_italic("LMSSBO10"));
    }

    #[test]
    fn rejects_roman_and_old_italic_script_fonts() {
        assert!(!font_name_is_explicit_italic("NotoSansOldItalic-Regular"));
        assert!(!font_name_is_explicit_italic("ArialMT"));
        assert!(!font_name_is_explicit_italic("Arial-BoldMT"));
        assert!(!font_name_is_explicit_italic("AdvOT1ef757c0+20"));
        assert!(!font_name_is_explicit_italic("AdvOT34fe1490.B"));
        // Upright Adv* siblings must remain non-italic
        assert!(!font_name_is_explicit_italic("MEHKAE+AdvTimes"));
        assert!(!font_name_is_explicit_italic("MFEEMG+AdvTimes-b"));
        assert!(!font_name_is_explicit_italic("AdvMyriad_R"));
        assert!(!font_name_is_explicit_italic("AdvPSUnv"));
        assert!(!font_name_is_explicit_italic("AdvPSUnv-L"));
        assert!(!font_name_is_explicit_italic("AdvPSUnv-B"));
        assert!(!font_name_is_explicit_italic("AdvPS-UVBL"));
        assert!(!font_name_is_explicit_italic("AdvPSHEL"));
        assert!(!font_name_is_explicit_italic("AdvPSHEL-B"));
        assert!(!font_name_is_explicit_italic("AdvPSHN-M"));
        assert!(!font_name_is_explicit_italic("AdvPSHN-H"));
        assert!(!font_name_is_explicit_italic("AdvPSMy-R"));
        assert!(!font_name_is_explicit_italic("AdvPSPAL-R"));
        assert!(!font_name_is_explicit_italic("AdvPSMPi6"));
        assert!(!font_name_is_explicit_italic("AdvTir_symb"));
        assert!(!font_name_is_explicit_italic("AdvPSSym"));
        // Upright TeX and math symbol/italic fonts must remain non-italic
        assert!(!font_name_is_explicit_italic("CMR10"));
        assert!(!font_name_is_explicit_italic("CMBX10"));
        assert!(!font_name_is_explicit_italic("CMSY10"));
        assert!(!font_name_is_explicit_italic("CMMI10"));
        assert!(!font_name_is_explicit_italic("CMSS10"));
        assert!(!font_name_is_explicit_italic("CMU10"));
        assert!(!font_name_is_explicit_italic("LMR10"));
        assert!(!font_name_is_explicit_italic("LMMI10"));
        assert!(!font_name_is_explicit_italic("LMMathSymbols9-Regular"));
        assert!(!font_name_is_explicit_italic("ComputerModern-Unslanted"));
        assert!(!font_name_is_explicit_italic("Noble-Regular"));
    }

    #[test]
    fn honors_pdf_font_descriptor_flag() {
        assert!(is_font_italic("UnnamedSubsetFont", PDF_FONT_FLAG_ITALIC));
        assert!(is_font_italic("Arial-ItalicMT", 524384)); // 524320 | 64
        assert!(!is_font_italic("ArialMT", 524320));
    }
}
