//! The image blob (`rv_image`) and the symbols that address into it.
//!
//! The decompiler places every byte of the original image in one `[u64; N]`
//! global and turns each recovered data object into an alias at its offset.
//! Rust statics cannot hold addresses in integer words at compile time, so
//! the blob is emitted with plain values only and a startup function stores
//! the address words before the user entry runs.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::sync::Arc;

use crate::ir::{Module, Word};
use crate::lower::sanitize_ident;

/// What an IR symbol name means in the emitted crate.
#[derive(Default, Clone)]
struct Symbols {
    /// Alias -> (blob global, byte offset).
    aliases: BTreeMap<String, (String, i64)>,
    /// Blob globals (i64 arrays with dumped words).
    blobs: BTreeSet<String>,
    /// Defined function IR name -> emitted identifier.
    functions: BTreeMap<String, String>,
    /// Function identifier -> which parameters print as `bool`.
    bool_params: BTreeMap<String, Vec<bool>>,
    /// Function identifier -> its shape: which parameters are floating
    /// point, whether it returns floating point (`None`: void), and whether
    /// it is an `extern "C"` declaration (a lifted definition is a Rust
    /// `fn`).
    shapes: BTreeMap<String, (Vec<bool>, Option<bool>, bool)>,
}

thread_local! {
    static SYMBOLS: RefCell<Arc<Symbols>> = RefCell::new(Arc::default());
}

/// The calling thread's symbol table, shared read-only with emission
/// workers once the preamble recorded everything.
#[derive(Clone)]
pub(crate) struct SymbolTable(Arc<Symbols>);

pub(crate) fn symbol_table() -> SymbolTable {
    SYMBOLS.with(|cell| SymbolTable(Arc::clone(&cell.borrow())))
}

/// Makes `table` the calling thread's symbol table.
pub(crate) fn use_symbol_table(table: SymbolTable) {
    SYMBOLS.with(|cell| *cell.borrow_mut() = table.0);
}

/// Record which parameters of `ident` print as `bool`.
pub(crate) fn set_bool_params(ident: &str, bools: Vec<bool>) {
    SYMBOLS.with(|cell| {
        Arc::make_mut(&mut cell.borrow_mut()).bool_params.insert(ident.to_string(), bools);
    });
}

/// Whether parameter `k` of the function printed as `ident` is a `bool`.
pub(crate) fn param_is_bool(ident: &str, k: usize) -> bool {
    SYMBOLS.with(|cell| {
        cell.borrow().bool_params.get(ident).is_some_and(|b| b.get(k) == Some(&true))
    })
}

/// Record the shape of the function printed as `ident`.
pub(crate) fn set_shape(ident: &str, floats: Vec<bool>, ret: Option<bool>, is_decl: bool) {
    SYMBOLS.with(|cell| {
        Arc::make_mut(&mut cell.borrow_mut())
            .shapes
            .insert(ident.to_string(), (floats, ret, is_decl));
    });
}

/// When a direct call of `ident` with these argument and result classes
/// disagrees with its declaration, the ABI to call it through (`true`: C):
/// a callee the lift met with another type (`.decl` bound to the
/// definition, a library routine whose lifted signature is not the
/// runtime's) is called through a pointer typed from the call site, as the
/// original call passed its registers.
pub(crate) fn shape_mismatch(ident: &str, floats: &[bool], ret: Option<bool>) -> Option<bool> {
    SYMBOLS.with(|cell| {
        cell.borrow().shapes.get(ident).and_then(|(params, r, is_decl)| {
            let differs = params.as_slice() != floats
                || (r.is_some() && ret.is_some() && *r != ret);
            differs.then_some(*is_decl)
        })
    })
}

/// The identifier the function IR-named `name` is printed under: its debug
/// name, which the lift keeps when it renames a shared library name to
/// `sub_<VA>`.
pub(crate) fn called_ident(name: &str) -> Option<String> {
    SYMBOLS.with(|cell| cell.borrow().functions.get(name).cloned())
}

/// The identifier a function is printed under.
pub(crate) fn function_ident(name: &str, di_name: Option<&str>) -> String {
    sanitize_ident(di_name.unwrap_or(name))
}

/// Record the module's symbols for [`address_of`].
pub(crate) fn set_module(module: &Module) {
    let mut s = Symbols::default();
    s.blobs = module.words.keys().cloned().collect();
    // A thread-local word array is a blob too, even with no nonzero word.
    for g in module.globals.iter().filter(|g| g.thread_local && !g.is_decl) {
        s.blobs.insert(g.name.clone());
    }
    // An alias resolves through its base: a blob offset, or the function
    // itself.
    for (alias, (base, off)) in &module.aliases {
        s.aliases.insert(alias.clone(), (base.clone(), *off));
    }
    for f in &module.funcs {
        s.functions.insert(f.name.clone(), function_ident(&f.name, f.di_name.as_deref()));
    }
    SYMBOLS.with(|cell| *cell.borrow_mut() = Arc::new(s));
}

/// How the address of IR symbol `name` is spelled.
pub(crate) enum Address {
    /// `<blob>_addr().wrapping_add(offset)`.
    Blob(String, i64),
    /// `<function> as usize`.
    Function(String),
}

/// The address of `name` in the recompiled program, when the module knows it.
pub(crate) fn address_of(name: &str) -> Option<Address> {
    SYMBOLS.with(|cell| {
        let s = cell.borrow();
        if s.blobs.contains(name) {
            return Some(Address::Blob(sanitize_ident(name), 0));
        }
        if let Some((base, off)) = s.aliases.get(name) {
            if s.blobs.contains(base) {
                return Some(Address::Blob(sanitize_ident(base), *off));
            }
            if let Some(f) = s.functions.get(base) {
                return Some(Address::Function(f.clone()));
            }
        }
        s.functions.get(name).map(|f| Address::Function(f.clone()))
    })
}

/// std's panic runtime entry, `__rustc::__rust_start_panic`, by its symbol
/// (the source stage hands it over escaped, `__rustc_3a_3a__rust_start_panic`).
pub(crate) fn is_panic_entry(f: &crate::ir::Func) -> bool {
    let is = |n: &str| {
        let n = n.trim_matches('"');
        n == "__rustc::__rust_start_panic" || n == "__rustc_3a_3a__rust_start_panic"
    };
    is(&f.name) || f.di_name.as_deref().is_some_and(is)
}

/// C memory routines Rust's runtime declares itself: a second `extern`
/// declaration with the lifted signature is a hard error, so they become
/// Rust shims over `core::ptr`.
pub(crate) fn is_runtime_memory_routine(name: &str) -> bool {
    matches!(name, "memcpy" | "memmove" | "memset" | "memcmp" | "bcmp" | "strlen")
}

/// The shim body for `name`, reading its arguments from `a0..`. Callers pass
/// null or dangling pointers with a zero length, and `core::ptr`'s checks
/// reject null even then, so a zero length does nothing; `memcpy` copies as
/// `memmove` does, since a lifted caller may hand it equal pointers.
fn runtime_memory_body(name: &str) -> &'static str {
    match name {
        "memcpy" | "memmove" => {
            "if a2 != 0 { core::ptr::copy(a1 as *const u8, a0 as *mut u8, a2 as usize); } a0"
        }
        "memset" => "if a2 != 0 { core::ptr::write_bytes(a0 as *mut u8, a1 as u8, a2 as usize); } a0",
        "memcmp" | "bcmp" => {
            "if a2 == 0 { return 0; } \
             let l = core::slice::from_raw_parts(a0 as *const u8, a2 as usize); \
             let r = core::slice::from_raw_parts(a1 as *const u8, a2 as usize); \
             match l.iter().zip(r).find(|(x, y)| x != y) { \
             Some((x, y)) => (*x as i32 - *y as i32) as u64, None => 0 }"
        }
        _ => "let mut n = 0u64; while *(a0 as *const u8).add(n as usize) != 0 { n += 1; } n",
    }
}

/// Source text for the blobs, their startup fill, and the hosted `main`.
pub(crate) fn items_text(module: &Module) -> String {
    let mut out = String::new();
    let functions: BTreeMap<&str, String> = module
        .funcs
        .iter()
        .map(|f| (f.name.as_str(), function_ident(&f.name, f.di_name.as_deref())))
        .collect();
    let mut fill = String::new();
    for g in &module.globals {
        let words = module.words.get(&g.name);
        if words.is_none() && !g.thread_local {
            continue;
        }
        let len = match &g.ty {
            crate::ir::Ty::Array(n, _) => *n,
            _ => continue,
        };
        let ident = sanitize_ident(&g.name);
        let mut values = vec![0u64; len as usize];
        for (index, word) in words.into_iter().flatten() {
            let Some(slot) = values.get_mut(*index as usize) else { continue };
            match word {
                Word::Int(v) => *slot = *v,
                Word::Addr(symbol, off) => {
                    let base = if let Some(f) = functions.get(symbol.as_str()) {
                        format!("({f} as usize)")
                    } else if module.words.contains_key(symbol) {
                        format!("{}_addr()", sanitize_ident(symbol))
                    } else if let Some((b, o)) = module.aliases.get(symbol) {
                        if !module.words.contains_key(b) {
                            continue;
                        }
                        format!("{}_addr().wrapping_add({})", sanitize_ident(b), *o as u64)
                    } else {
                        continue;
                    };
                    let _ = writeln!(
                        fill,
                        "        {ident}[{index}] = {base}.wrapping_add({}) as u64;",
                        *off as u64
                    );
                }
            }
        }
        // The image's TLS template: one copy per thread, the address the
        // current thread's copy has.
        if g.thread_local {
            let _ = write!(
                out,
                "\nthread_local! {{\n    #[allow(non_upper_case_globals)]\n    static {ident}_cell: \
                 core::cell::UnsafeCell<[u64; {len}]> = const {{ core::cell::UnsafeCell::new(["
            );
            for (k, v) in values.iter().enumerate() {
                if k % 16 == 0 {
                    out.push_str("\n        ");
                }
                let _ = write!(out, "{v}, ");
            }
            let _ = write!(
                out,
                "\n    ]) }};\n}}\n#[inline(always)]\npub fn {ident}_addr() -> usize {{ \
                 {ident}_cell.with(|c| c.get() as usize) }}\n"
            );
            continue;
        }
        let _ = write!(out, "\n#[allow(non_upper_case_globals)]\npub static mut {ident}: [u64; {len}] = [");
        for (k, v) in values.iter().enumerate() {
            if k % 16 == 0 {
                out.push_str("\n    ");
            }
            let _ = write!(out, "{v}, ");
        }
        out.push_str("\n];\n");
        let _ = write!(
            out,
            "#[inline(always)]\npub fn {ident}_addr() -> usize {{ &raw mut {ident} as usize }}\n"
        );
    }
    if module.globals.iter().any(|g| g.name == "__ImageBase") {
        out.push_str(
            "\nunsafe extern \"C\" {\n    static __ImageBase: u8;\n}\n\
             #[inline(always)]\npub fn rv_module_base() -> usize { &raw const __ImageBase as usize }\n",
        );
    }
    // `llvm.memcpy`/`llvm.memmove`/`llvm.memset`: a zero length may come with
    // null pointers, which `core::ptr`'s checks reject, and a memcpy's source
    // may equal its destination.
    out.push_str(
        "\n#[inline(always)]\npub unsafe fn rv_mem_copy(dst: *mut u8, src: *const u8, n: usize) {\n    \
         if n != 0 { unsafe { core::ptr::copy(src, dst, n) } }\n}\n\
         #[inline(always)]\npub unsafe fn rv_mem_set(dst: *mut u8, v: u8, n: usize) {\n    \
         if n != 0 { unsafe { core::ptr::write_bytes(dst, v, n) } }\n}\n",
    );
    // The lifted panic runtime would throw an exception whose canary is the
    // original image's, which the host std's catch rejects as foreign. The
    // payload (`&mut dyn PanicPayload` as data, vtable) hands its
    // `Box<dyn Any + Send>` to the host runtime instead: `take_box` is the
    // vtable slot after drop, size, align and `Display::fmt`, a lifted Rust
    // `fn` returning the box's two words packed in a u128.
    for f in module.funcs.iter().filter(|f| !f.is_decl && is_panic_entry(f)) {
        let ident = function_ident(&f.name, f.di_name.as_deref());
        let params: Vec<String> =
            (0..f.params.len().max(2)).map(|k| format!("a{k}: u64")).collect();
        let ret = match &f.ret {
            crate::ir::Ty::Int(32) => "u32",
            _ => "u64",
        };
        let _ = write!(
            out,
            "\n#[allow(unused_variables)]\npub fn {ident}({}) -> {ret} {{\n    unsafe {{\n        \
             let take: fn(u64) -> u128 = core::mem::transmute(*((a1 as *const usize).add(4)));\n        \
             let words = take(a0);\n        \
             let boxed: Box<dyn core::any::Any + Send> =\n            \
             core::mem::transmute([words as u64 as usize, (words >> 64) as u64 as usize]);\n        \
             std::panic::resume_unwind(boxed)\n    }}\n}}\n",
            params.join(", ")
        );
    }
    let _ = write!(
        out,
        "\n/// Stores the address words of the image blobs.\npub unsafe fn rv_image_init() {{\n    unsafe {{\n{fill}    }}\n}}\n"
    );
    // `revenant.segbase.gs` is the TEB address, which gs:[0x30] holds;
    // fs has no base on Win64.
    for f in module.funcs.iter().filter(|f| f.is_decl) {
        let Some(segment) = f.name.strip_prefix("revenant.segbase.") else { continue };
        let ident = sanitize_ident(&f.name);
        let read = if segment == "gs" {
            "core::arch::asm!(\"mov {}, gs:[0x30]\", out(reg) base, \
             options(nostack, readonly, preserves_flags));"
        } else {
            "base = 0;"
        };
        let _ = write!(
            out,
            "\n#[inline(always)]\npub unsafe fn {ident}() -> u64 {{\n    let base: u64;\n    \
             unsafe {{ {read} }}\n    base\n}}\n"
        );
    }
    // `revenant.x86.<name>` (engine `lowerX86Intrinsics`): the instruction
    // itself through `core::arch`, vectors passed as u128.
    let mut helpers = BTreeSet::new();
    for f in module.funcs.iter().filter(|f| f.is_decl) {
        if let Some(op) = f.name.strip_prefix("revenant.x86.") {
            if helpers.insert(f.name.clone()) {
                out.push_str(&x86_helper(&sanitize_ident(&f.name), op));
            }
        }
    }
    // An intrinsic or instruction with no translation stops the program
    // where it runs, never computes a stand-in value.
    out.push_str(
        "\n#[cold]\n#[inline(never)]\npub fn rv_unsupported(what: &str) -> ! {\n    \
         eprintln!(\"revenant: no source translation for {what}\");\n    \
         std::process::abort()\n}\n",
    );
    // `lock cmpxchg`: the old value whether or not the exchange happened.
    for (bits, atomic) in [(8, "AtomicU8"), (16, "AtomicU16"), (32, "AtomicU32"), (64, "AtomicU64")] {
        let _ = write!(
            out,
            "\n#[inline(always)]\npub unsafe fn rv_cmpxchg_u{bits}(p: *mut u{bits}, e: u{bits}, n: u{bits}) -> u{bits} {{\n    \
             match unsafe {{ core::sync::atomic::{atomic}::from_ptr(p) }}.compare_exchange(\n        \
             e, n, core::sync::atomic::Ordering::SeqCst, core::sync::atomic::Ordering::SeqCst) {{\n        \
             Ok(old) | Err(old) => old,\n    }}\n}}\n"
        );
    }
    let mut shims = std::collections::BTreeSet::new();
    for f in module.funcs.iter().filter(|f| f.is_decl) {
        if !is_runtime_memory_routine(&f.name) || !shims.insert(f.name.clone()) {
            continue;
        }
        // The lifted call passes the declaration's argument count; the
        // shim takes that many words (`as _` at the call converts each).
        let used = if f.name == "strlen" { 1 } else { 3 };
        let params: Vec<String> =
            (0..f.params.len().max(used)).map(|k| format!("a{k}: u64")).collect();
        let _ = write!(
            out,
            "\n#[allow(unused_variables)]\npub unsafe fn {}({}) -> u64 {{\n    unsafe {{ {} }}\n}}\n",
            f.name,
            params.join(", "),
            runtime_memory_body(&f.name)
        );
    }
    if let Some(entry) = module.funcs.iter().find(|f| f.name == "rv_user_main" && !f.is_decl) {
        let ident = function_ident(&entry.name, entry.di_name.as_deref());
        let zeros: Vec<&str> =
            entry.params.iter().map(|_| "core::mem::zeroed()").collect();
        // A C-level `main` returns the process exit code.
        let call = format!("{ident}({})", zeros.join(", "));
        let run = if matches!(entry.ret, crate::ir::Ty::Int(_)) {
            format!("let code = {call};\n        std::process::exit(code as i32);")
        } else {
            format!("{call};")
        };
        let _ = write!(
            out,
            "\nfn main() {{\n    unsafe {{\n        rv_image_init();\n        {run}\n    }}\n}}\n"
        );
    }
    out
}

/// The definition of one `revenant.x86.<op>` helper: the `core::arch`
/// intrinsic of the instruction the lift met, under its target feature.
/// Vectors are u128; an immediate operand dispatches to the const-generic
/// intrinsic.
fn x86_helper(ident: &str, op: &str) -> String {
    let arms = |count: u32, mask: u32, call: &str| -> String {
        let mut s = String::from("match imm as u32 & ");
        let _ = write!(s, "{mask} {{");
        for k in 0..count {
            let value = if mask == 0x11 { [0x00, 0x01, 0x10, 0x11][k as usize] } else { k };
            let arm = if k + 1 == count { "_".to_string() } else { value.to_string() };
            let _ = write!(s, " {arm} => {},", call.replace("IMM", &value.to_string()));
        }
        s.push_str(" }");
        s
    };
    let (feature, params, ret, body): (&str, &str, &str, String) = match op {
        "aesni.aesenc" => ("aes", "a: u128, b: u128", "u128", "t(_mm_aesenc_si128(t(a), t(b)))".into()),
        "aesni.aesenclast" => {
            ("aes", "a: u128, b: u128", "u128", "t(_mm_aesenclast_si128(t(a), t(b)))".into())
        }
        "aesni.aesdec" => ("aes", "a: u128, b: u128", "u128", "t(_mm_aesdec_si128(t(a), t(b)))".into()),
        "aesni.aesdeclast" => {
            ("aes", "a: u128, b: u128", "u128", "t(_mm_aesdeclast_si128(t(a), t(b)))".into())
        }
        "aesni.aesimc" => ("aes", "a: u128", "u128", "t(_mm_aesimc_si128(t(a)))".into()),
        "aesni.aeskeygenassist" => (
            "aes",
            "a: u128, imm: u8",
            "u128",
            arms(256, 0xff, "t(_mm_aeskeygenassist_si128::<IMM>(t(a)))"),
        ),
        "pclmulqdq" => (
            "pclmulqdq",
            "a: u128, b: u128, imm: u8",
            "u128",
            arms(4, 0x11, "t(_mm_clmulepi64_si128::<IMM>(t(a), t(b)))"),
        ),
        "sha1rnds4" => (
            "sha",
            "a: u128, b: u128, imm: u8",
            "u128",
            arms(4, 3, "t(_mm_sha1rnds4_epu32::<IMM>(t(a), t(b)))"),
        ),
        "sha1nexte" => ("sha", "a: u128, b: u128", "u128", "t(_mm_sha1nexte_epu32(t(a), t(b)))".into()),
        "sha1msg1" => ("sha", "a: u128, b: u128", "u128", "t(_mm_sha1msg1_epu32(t(a), t(b)))".into()),
        "sha1msg2" => ("sha", "a: u128, b: u128", "u128", "t(_mm_sha1msg2_epu32(t(a), t(b)))".into()),
        "sha256rnds2" => (
            "sha",
            "a: u128, b: u128, k: u128",
            "u128",
            "t(_mm_sha256rnds2_epu32(t(a), t(b), t(k)))".into(),
        ),
        "sha256msg1" => ("sha", "a: u128, b: u128", "u128", "t(_mm_sha256msg1_epu32(t(a), t(b)))".into()),
        "sha256msg2" => ("sha", "a: u128, b: u128", "u128", "t(_mm_sha256msg2_epu32(t(a), t(b)))".into()),
        "sse.rcp.ps" => ("sse", "a: u128", "u128", "t(_mm_rcp_ps(t(a)))".into()),
        "sse.rsqrt.ss" => ("sse", "a: u128", "u128", "t(_mm_rsqrt_ss(t(a)))".into()),
        "sse42.crc32.32.8" => ("sse4.2", "c: u32, v: u8", "u32", "_mm_crc32_u8(c, v)".into()),
        "sse42.crc32.32.16" => ("sse4.2", "c: u32, v: u16", "u32", "_mm_crc32_u16(c, v)".into()),
        "sse42.crc32.32.32" => ("sse4.2", "c: u32, v: u32", "u32", "_mm_crc32_u32(c, v)".into()),
        "sse42.crc32.64.64" => ("sse4.2", "c: u64, v: u64", "u64", "_mm_crc32_u64(c, v)".into()),
        "xgetbv" => ("xsave", "x: u32", "u64", "_xgetbv(x)".into()),
        "cpuid" => (
            "",
            "leaf: u32, sub: u32",
            "u128",
            "let r = __cpuid_count(leaf, sub);\n        (r.eax as u128) | ((r.ebx as u128) << 32) \
             | ((r.ecx as u128) << 64) | ((r.edx as u128) << 96)"
                .into(),
        ),
        // `{ iN value, i32 success }` packed: the value in the low bits, the
        // success flag at bit 64.
        _ if op.starts_with("rdrand.") || op.starts_with("rdseed.") => {
            let (inst, bits) = op.split_once('.').unwrap();
            let feature = if inst == "rdrand" { "rdrand" } else { "rdseed" };
            (
                feature,
                "",
                "u128",
                format!(
                    "let mut v: u{bits} = 0;\n        let ok = _{inst}{bits}_step(&mut v);\n        \
                     (v as u128) | ((ok as u32 as u128) << 64)"
                ),
            )
        }
        // `int N` (`int3`, `int 0x29` = __fastfail): the same exception the
        // original raises.
        _ if op.starts_with("int.") => {
            let vector: u8 = op[4..].parse().unwrap_or_else(|_| panic!("revenant: bad {op}"));
            ("", "", "()", format!("core::arch::asm!(\"int {vector}\", options(nomem, nostack))"))
        }
        _ => panic!("revenant: no definition for the x86 helper {op}"),
    };
    let feature =
        if feature.is_empty() { String::new() } else { format!("#[target_feature(enable = \"{feature}\")]\n") };
    let body = qualify_arch(&body);
    format!(
        "\n#[inline]\n{feature}#[allow(unnecessary_transmutes)]\npub unsafe fn {ident}({params}) -> {ret} {{\n    \
         unsafe {{\n        {body}\n    }}\n}}\n"
    )
}

/// Spells the helper bodies' `core::arch` intrinsics and `t(..)` transmutes
/// as full paths: the emitted crate is 2015 edition, where `use` paths are
/// crate-relative, while expression paths reach `core` from anywhere.
fn qualify_arch(body: &str) -> String {
    let mut out = String::with_capacity(body.len() * 2);
    let bytes = body.as_bytes();
    let mut k = 0;
    while k < body.len() {
        let boundary = k == 0 || !(bytes[k - 1].is_ascii_alphanumeric() || bytes[k - 1] == b'_' || bytes[k - 1] == b':');
        let rest = &body[k..];
        if boundary
            && (rest.starts_with("_mm_")
                || rest.starts_with("__cpuid")
                || rest.starts_with("_xgetbv")
                || rest.starts_with("_rdrand")
                || rest.starts_with("_rdseed"))
        {
            out.push_str("core::arch::x86_64::");
        } else if boundary && rest.starts_with("t(") {
            out.push_str("core::mem::transmute(");
            k += 2;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        out.push(ch);
        k += ch.len_utf8();
    }
    out
}
