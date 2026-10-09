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
    let dump = match llvm::dump_module(ll_path) {
        Ok(d) => d,
        Err(e) => {
            sess.dcx().fatal(format!("revenant: failed to parse {}: {e}", ll_path.display()))
        }
    };
    let module = match ir::parse_dump(&dump) {
        Ok(m) => m,
        Err(e) => sess
            .dcx()
            .fatal(format!("revenant: bad module dump for {}: {e}", ll_path.display())),
    };

    let mut types = types::new();
    let mut bodies = body::new();
    let krate = lower::lower_module(&module, &mut types, &mut bodies);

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
