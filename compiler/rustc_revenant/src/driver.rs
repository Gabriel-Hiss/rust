//! Entry point for `-Z revenant-decompile=<file.ll>`: parse the contract IR
//! with rustc's LLVM, lower to `rustc_ast`, pretty-print, exit.

use std::io::Write as _;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_ast_pretty::pprust;
use rustc_session::Session;
use rustc_session::config::OutFileName;

use crate::ir::{self, Func};
use crate::lower;
use crate::traits::TypeBuilder;
use crate::{body, llvm, types};

/// Functions a worker claims at a time.
const CHUNK: usize = 32;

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
    // The engine writes the module dump itself (`.rvdump`), sparing the
    // bitcode round trip; a directory holds one dump per shard; any other
    // input is IR that rustc's LLVM dumps.
    let module = if ll_path.is_dir() {
        match load_dump_dir(ll_path) {
            Ok(m) => m,
            Err(e) => sess.dcx().fatal(format!("revenant: {e}")),
        }
    } else {
        let dump = if ll_path.extension().and_then(|e| e.to_str()) == Some("rvdump") {
            match std::fs::read(ll_path) {
                Ok(d) => d,
                Err(e) => sess
                    .dcx()
                    .fatal(format!("revenant: failed to read {}: {e}", ll_path.display())),
            }
        } else {
            match llvm::dump_module(ll_path) {
                Ok(d) => d,
                Err(e) => sess
                    .dcx()
                    .fatal(format!("revenant: failed to parse {}: {e}", ll_path.display())),
            }
        };
        lap("dump");
        match ir::parse_dump(&dump) {
            Ok(m) => m,
            Err(e) => sess
                .dcx()
                .fatal(format!("revenant: bad module dump for {}: {e}", ll_path.display())),
        }
    };
    lap("parse");

    let mut types = types::new();
    crate::image::set_module(&module);
    let preamble = lower::lower_preamble(&module, &mut types);
    lap("preamble-lower");
    let funcs: Vec<&Func> = module.funcs.iter().filter(|f| lower::is_emitted(f)).collect();
    // Every item prints on its own, the same text the crate printer gives
    // it: lowering and printing fan out over the functions, and the items
    // keep the module's order.
    let mut items: Vec<String> = preamble.iter().map(pprust::item_to_string).collect();
    drop(preamble);
    lap("preamble-print");
    items.extend(print_functions(sess, &module, &funcs, timed));
    lap("lower+print");

    // IR integers carry no sign: `i8 255` is the bit pattern of -1, which a
    // suffixed literal spells as `255i8`. Rust wraps such a literal to the
    // same bits once `overflowing_literals` (deny by default) is allowed.
    // The image blobs, their startup fill and the hosted `main` are plain
    // source: their shape is fixed and their size makes AST nodes costly.
    let image = crate::image::items_text(&module);
    lap("image");
    let written = match sess.io.output_file.as_ref().unwrap_or(&OutFileName::Stdout) {
        OutFileName::Real(path) => std::fs::File::create(path)
            .and_then(|f| write_crate(std::io::BufWriter::with_capacity(1 << 20, f), &items, &image))
            .map_err(|e| format!("cannot write {}: {e}", path.display())),
        OutFileName::Stdout => write_crate(std::io::stdout().lock(), &items, &image)
            .map_err(|e| format!("cannot write stdout: {e}")),
    };
    if let Err(e) = written {
        sess.dcx().fatal(format!("revenant: {e}"));
    }
    // The process exits right after `run`; the OS reclaims the module.
    std::mem::forget(module);
}

/// The `.rvdump` files of a directory, one per shard, parsed in parallel and
/// joined in file-name order: a name defined by any shard keeps the first
/// definition, a name only declared keeps its first declaration.
fn load_dump_dir(dir: &Path) -> Result<ir::Module, String> {
    let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("rvdump"))
        .collect();
    paths.sort();
    let parts: Vec<Result<ir::Module, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = paths
            .iter()
            .map(|p| {
                scope.spawn(move || {
                    let bytes = std::fs::read(p)
                        .map_err(|e| format!("cannot read {}: {e}", p.display()))?;
                    ir::parse_dump(&bytes).map_err(|e| format!("{}: {e}", p.display()))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut merged = ir::Module::default();
    let mut global_at: std::collections::HashMap<String, usize> = Default::default();
    let mut func_at: std::collections::HashMap<String, usize> = Default::default();
    for part in parts {
        let part = part?;
        if merged.lang.is_empty() {
            merged.lang = part.lang;
        }
        for mut g in part.globals {
            match global_at.get(&g.name) {
                Some(&at) => {
                    let kept = &mut merged.globals[at];
                    let order = std::cmp::min(&kept.order, &g.order).clone();
                    if kept.is_decl && !g.is_decl {
                        g.order = order;
                        *kept = g;
                    } else {
                        kept.order = order;
                    }
                }
                None => {
                    global_at.insert(g.name.clone(), merged.globals.len());
                    merged.globals.push(g);
                }
            }
        }
        for (name, words) in part.words {
            merged.words.entry(name).or_insert(words);
        }
        for (name, alias) in part.aliases {
            merged.aliases.entry(name).or_insert(alias);
        }
        for mut f in part.funcs {
            match func_at.get(&f.name) {
                Some(&at) => {
                    // One function of the whole module: the definition's
                    // body, at the earliest place any copy has.
                    let kept = &mut merged.funcs[at];
                    let order = std::cmp::min(&kept.order, &f.order).clone();
                    if kept.is_decl && !f.is_decl {
                        f.order = order;
                        *kept = f;
                    } else {
                        kept.order = order;
                    }
                }
                None => {
                    func_at.insert(f.name.clone(), merged.funcs.len());
                    merged.funcs.push(f);
                }
            }
        }
    }
    merged.funcs.sort_by(|a, b| a.order.cmp(&b.order));
    merged.globals.sort_by(|a, b| a.order.cmp(&b.order));
    Ok(merged)
}

/// The crate as `print_crate` lays it out: each item starts on a new line,
/// and a line break ends the crate (no comments remain to print).
fn write_crate(mut out: impl std::io::Write, items: &[String], image: &str) -> std::io::Result<()> {
    out.write_all(b"#![allow(overflowing_literals)]\n")?;
    let mut at_line_start = true;
    for item in items {
        if !at_line_start {
            out.write_all(b"\n")?;
        }
        out.write_all(item.as_bytes())?;
        at_line_start = item.is_empty() && at_line_start || item.ends_with('\n');
    }
    out.write_all(b"\n")?;
    out.write_all(image.as_bytes())?;
    out.flush()
}

/// `funcs` lowered and printed, in order. Each worker owns a session
/// globals (the AST's symbols live there) and a type builder set up from
/// the same module as the caller's.
fn print_functions(sess: &Session, module: &ir::Module, funcs: &[&Func], timed: bool) -> Vec<String> {
    let edition = sess.psess.edition;
    let table = crate::image::symbol_table();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(funcs.len().div_ceil(CHUNK))
        .max(1);
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<String>> = funcs.iter().map(|_| Mutex::new(String::new())).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                rustc_span::create_session_globals_then(edition, &[], None, || {
                    let t0 = std::time::Instant::now();
                    crate::image::use_symbol_table(table.clone());
                    let mut types = types::new();
                    let _ = types.preamble_items(module);
                    let mut bodies = body::new();
                    let t_setup = t0.elapsed().as_secs_f64();
                    let (mut t_lower, mut t_print, mut n) = (0.0f64, 0.0f64, 0usize);
                    let (mut worst, mut worst_name) = (0.0f64, String::new());
                    loop {
                        let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                        if start >= funcs.len() {
                            break;
                        }
                        for k in start..(start + CHUNK).min(funcs.len()) {
                            let c = std::time::Instant::now();
                            let item = lower::lower_func(funcs[k], &mut types, &mut bodies);
                            let l = c.elapsed().as_secs_f64();
                            let c2 = std::time::Instant::now();
                            *slots[k].lock().unwrap() = pprust::item_to_string(&item);
                            let p = c2.elapsed().as_secs_f64();
                            t_lower += l;
                            t_print += p;
                            n += 1;
                            if timed && l + p > worst {
                                worst = l + p;
                                worst_name = funcs[k].name.to_string();
                            }
                        }
                    }
                    if timed {
                        eprintln!(
                            "revenant: worker setup {t_setup:.1}s lower {t_lower:.1}s print {t_print:.1}s funcs {n} worst {worst_name} {worst:.1}s total {:.1}s",
                            t0.elapsed().as_secs_f64()
                        );
                    }
                })
            });
        }
    });
    slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
}
