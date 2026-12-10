use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use pdfx_pdf::italicizer::{align_italics_to_markdown, extract_pdf_tokens};
use pdfx_pdf::normalize::{
    normalize_canonical_section_headings, normalize_docling_soft_hyphens, normalize_h1_headings,
    normalize_pipe_tables, normalize_trailing_newline,
};
use pdfx_pdf::pdfium_loader::load_pdfium;
use pdfx_pdf::prep::inspect_and_prepare;

#[derive(Parser)]
#[command(name = "pdfx-pdf", version, about = "Fast Apache-2.0 PDFium prep & italicizer for PDFX v2")]
struct Cli {
    /// Optional explicit path to libpdfium.so (otherwise uses PDFIUM_LIB_PATH or system paths).
    #[arg(long, global = true)]
    pdfium_lib: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect PDF for scanned status + 90°/270° rotated pages, optionally writing upright PDF.
    Prep {
        input_pdf: PathBuf,
        #[arg(long)]
        upright_out: Option<PathBuf>,
    },
    /// Align PDF font-layer italics onto Docling Markdown + run safe Alliance Markdown hygiene.
    Italicize {
        input_pdf: PathBuf,
        input_md: PathBuf,
        output_md: PathBuf,
        /// Skip H1 promotion / trailing newline normalization (for raw benchmark scoring).
        #[arg(long, default_value_t = false)]
        raw_md: bool,
    },
    /// Run safe Alliance Markdown hygiene only (soft-hyphens, H1 promotion/demotion, trailing newline).
    /// Used for scanned OCR PDFs where no PDF font layer exists.
    Normalize {
        input_md: PathBuf,
        output_md: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Normalize {
            input_md,
            output_md,
        } => {
            let t0 = Instant::now();
            let md_in = fs::read_to_string(&input_md)
                .with_context(|| format!("Failed to read {}", input_md.display()))?;
            let (mut md_out, shy_stats) = normalize_docling_soft_hyphens(&md_in);
            md_out = normalize_h1_headings(&md_out);
            md_out = normalize_canonical_section_headings(&md_out);
            md_out = normalize_pipe_tables(&md_out);
            md_out = normalize_trailing_newline(&md_out);
            fs::write(&output_md, md_out.as_bytes())
                .with_context(|| format!("Failed to write {}", output_md.display()))?;
            let stats = serde_json::json!({
                "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                "output_bytes": md_out.len(),
                "soft_hyphens": shy_stats,
            });
            println!("{}", stats);
        }
        Commands::Prep {
            input_pdf,
            upright_out,
        } => {
            let pdfium = load_pdfium(cli.pdfium_lib.as_deref())?;
            let report = inspect_and_prepare(&pdfium, &input_pdf, upright_out.as_deref())?;
            println!("{}", serde_json::to_string(&report)?);
        }
        Commands::Italicize {
            input_pdf,
            input_md,
            output_md,
            raw_md,
        } => {
            let pdfium = load_pdfium(cli.pdfium_lib.as_deref())?;
            let t0 = Instant::now();
            let md_in = fs::read_to_string(&input_md)
                .with_context(|| format!("Failed to read {}", input_md.display()))?;
            let tokens = extract_pdf_tokens(&pdfium, &input_pdf)?;
            let (pre_norm_md, shy_stats) = normalize_docling_soft_hyphens(&md_in);
            let mut md_out = align_italics_to_markdown(&pre_norm_md, &tokens);
            if !raw_md {
                md_out = normalize_h1_headings(&md_out);
                md_out = normalize_canonical_section_headings(&md_out);
                md_out = normalize_pipe_tables(&md_out);
                md_out = normalize_trailing_newline(&md_out);
            }
            fs::write(&output_md, md_out.as_bytes())
                .with_context(|| format!("Failed to write {}", output_md.display()))?;
            let stats = serde_json::json!({
                "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                "pdf_tokens": tokens.len(),
                "output_bytes": md_out.len(),
                "soft_hyphens": shy_stats,
            });
            println!("{}", stats);
        }
    }
    Ok(())
}
