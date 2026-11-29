//! Entry point for `-Z revenant-decompile=<file.ll>`: parse the contract IR
//! with rustc's LLVM, lower to `rustc_ast`, pretty-print, exit.

use std::path::Path;

use rustc_ast_pretty::pprust;
use rustc_session::Session;
use rustc_session::config::OutFileName;
use rustc_span::FileName;
use rustc_span::source_map::{FilePathMapping, SourceMap};

use crate::ir;
use crate::lower;
use crate::{body, llvm, types};

struct NoAnn;

impl pprust::PpAnn for NoAnn {}

/// Run the decompilation step for `-Z revenant-decompile`. Returns after
/// printing; reports fatal diagnostics through `sess` on failure.
pub fn run(sess: &Session, ll_path: &Path) {
    // `REVENANT_TIME=1` reports each phase on stderr (the big crates spend
    // their time in one of them).
    let timed = std::env::var_os("REVENANT_TIME").is_some();
    let mut clock = std::time::Instant::now();
    let mut lap = |phase: &str| {
        if timed {
            eprintln!("revenant: {phase} {:.1}s", clock.elapsed().as_secs_f64());
            clock = std::time::Instant::now();
        }
    };
    let dump = match llvm::dump_module(ll_path) {
        Ok(d) => d,
        Err(e) => {
            sess.dcx().fatal(format!("revenant: failed to parse {}: {e}", ll_path.display()))
        }
    };
    lap("dump");
    let module = match ir::parse_dump(&dump) {
        Ok(m) => m,
        Err(e) => sess
            .dcx()
            .fatal(format!("revenant: bad module dump for {}: {e}", ll_path.display())),
    };
    lap("parse");

    let mut types = types::new();
    let mut bodies = body::new();
    crate::image::set_module(&module);
    let krate = lower::lower_module(&module, &mut types, &mut bodies);
    lap("lower");

    // The AST we built has no source file behind it; hand the printer an
    // empty source so its comment scan is a no-op.
    let sm = SourceMap::new(FilePathMapping::empty());
    let out = pprust::print_crate(
        &sm,
        &krate,
        FileName::Custom("revenant".into()),
        String::new(),
        &NoAnn,
        false,
        sess.psess.edition,
        &sess.psess.attr_id_generator,
    );
    lap("print");

    // IR integers carry no sign: `i8 255` is the bit pattern of -1, which a
    // suffixed literal spells as `255i8`. Rust wraps such a literal to the
    // same bits once `overflowing_literals` (deny by default) is allowed.
    // The image blobs, their startup fill and the hosted `main` are plain
    // source: their shape is fixed and their size makes AST nodes costly.
    let out = "#![allow(overflowing_literals)]\n".to_string()
        + &out
        + &crate::image::items_text(&module);
    lap("image");
    match sess.io.output_file.as_ref().unwrap_or(&OutFileName::Stdout) {
        OutFileName::Real(path) => {
            if let Err(e) = std::fs::write(path, &out) {
                sess.dcx()
                    .fatal(format!("revenant: cannot write {}: {e}", path.display()));
            }
        }
        OutFileName::Stdout => print!("{out}"),
    }
}
