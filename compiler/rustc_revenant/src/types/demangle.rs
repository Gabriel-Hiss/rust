//! Demangled symbol names.
//!
//! Ports `crates/demangle` (`revenant-demangle`): MSVC (`?x@@`), Rust legacy
//! (`_ZN…17h…E`), Rust v0 (`_R…`), Itanium (`_Z…`). Since the rustc fork
//! only vendors `rustc-demangle`, that scheme is exact; MSVC and Itanium
//! come from small textual fallbacks good enough for display names and
//! identifier recovery. Rust v0 additionally goes through
//! `rustc-demangle::try_demangle` (same crate the reference uses).
//!
//! The entry point is [`demangle`]; [`short_name`] and [`ident_name`] build
//! the display and identifier forms the lowering core consumes.

/// Which mangling a symbol used, if any.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Scheme {
    Msvc,
    RustLegacy,
    RustV0,
    Itanium,
    /// Not mangled or not recognized.
    #[default]
    None,
}

/// A demangled symbol: full text, parameter-free short form, scheme.
#[derive(Clone, Debug)]
pub struct Demangled {
    pub full: String,
    pub short: String,
    pub scheme: Scheme,
}

/// Demangle `sym` with the reference's dispatch order.
pub fn demangle(sym: &str) -> Demangled {
    // PE import names may carry one leading `_` or a leading 0x01 byte.
    let sym = sym.strip_prefix('\x01').unwrap_or(sym);

    if sym.starts_with('?') {
        return msvc(sym);
    }
    if sym.starts_with("_R") {
        return rust_v0(sym);
    }
    if sym.starts_with("_ZN") || sym.starts_with("__ZN") {
        // `_ZN` is shared between Rust-legacy and Itanium manglings. The
        // legacy scheme always ends in `17h<16 hex>E`; anything else that
        // parses is Itanium.
        if looks_like_legacy_rust(sym) {
            if let Some(d) = try_rust(sym, Scheme::RustLegacy) {
                return d;
            }
        }
        return itanium(sym);
    }
    if sym.starts_with("_Z") || sym.starts_with("__Z") {
        return itanium(sym);
    }
    plain(sym)
}

/// Display name for a function/global: `short` when a scheme matched, the
/// raw symbol otherwise.
pub fn short_name(sym: &str) -> String {
    demangle(sym).short
}

/// Identifier-safe name derived from the demangled short form (sanitizing
/// itself stays in `lower.rs`; this only picks the source text).
pub fn ident_name(sym: &str) -> String {
    let d = demangle(sym);
    match d.scheme {
        // Rust paths use `::` separators; the last segment is the item.
        Scheme::RustLegacy | Scheme::RustV0 => {
            d.short.rsplit("::").next().unwrap_or(&d.short).to_string()
        }
        Scheme::Msvc => {
            // `Shape::area` / `area`: take the trailing segment too.
            d.short.rsplit("::").next().unwrap_or(&d.short).to_string()
        }
        _ => d.short,
    }
}

fn plain(sym: &str) -> Demangled {
    Demangled { full: sym.to_string(), short: sym.to_string(), scheme: Scheme::None }
}

/// `?name@...` decor: the short form is the `::`-joined scope plus the bare
/// name, params dropped. Falls back to the raw symbol on shapes we do not
/// parse.
fn msvc(sym: &str) -> Demangled {
    match msvc_short(sym) {
        Some(short) => Demangled { full: short.clone(), short, scheme: Scheme::Msvc },
        None => plain(sym),
    }
}

/// Parse `?name@scope1@scope2@...` into `scope1::scope2::name`. Returns
/// `None` when the symbol is not in that shape.
fn msvc_short(sym: &str) -> Option<String> {
    let body = sym.strip_prefix('?')?;
    let end = body.find("@@").unwrap_or(body.len());
    let head = &body[..end];
    let mut parts: Vec<&str> = head.split('@').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return None;
    }
    let name = parts.remove(0);
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$') {
        return None;
    }
    let mut out = String::new();
    for scope in parts.iter().rev() {
        out.push_str(scope);
        out.push_str("::");
    }
    out.push_str(name);
    Some(out)
}

/// Legacy rustc symbols end `17h<16 lowercase hex>E` before the final E.
fn looks_like_legacy_rust(sym: &str) -> bool {
    let sym = sym.trim_start_matches('_');
    if !sym.starts_with('Z') {
        return false;
    }
    let Some(body) = sym.strip_suffix('E') else {
        return false;
    };
    let Some(pos) = body.rfind("17h") else {
        return false;
    };
    body.len() - (pos + 3) == 16 && body[pos + 3..].bytes().all(|b| b.is_ascii_hexdigit())
}

fn try_rust(sym: &str, scheme: Scheme) -> Option<Demangled> {
    rustc_demangle::try_demangle(sym).ok().map(|d| Demangled {
        short: strip_rust_hash(&d.to_string()),
        full: d.to_string(),
        scheme,
    })
}

fn rust_v0(sym: &str) -> Demangled {
    // Windows Rust symbols carry a leading `_` (`_R…`); the demangler
    // wants the bare `R…` form.
    let bare = sym.strip_prefix('_').unwrap_or(sym);
    try_rust(bare, Scheme::RustV0)
        .or_else(|| try_rust(sym, Scheme::RustV0))
        .unwrap_or_else(|| plain(sym))
}

fn strip_rust_hash(full: &str) -> String {
    // rustc-demangle renders legacy symbols as "path::name::h<16 hex>".
    if let Some(pos) = full.rfind("::h") {
        let tail = &full[pos + 3..];
        if tail.len() == 16 && tail.bytes().all(|b| b.is_ascii_hexdigit()) {
            return full[..pos].to_string();
        }
    }
    full.to_string()
}

/// `_Z3foov` -> `foo()`: short form drops the top-level parameter list, the
/// same rule as the reference's `short_from_full`. Parsing here is minimal
/// (nested-name scopes only); anything fancier falls back to the raw symbol.
fn itanium(sym: &str) -> Demangled {
    let sym = sym.trim_start_matches('_');
    match itanium_name(sym) {
        Some(full) => {
            let short = short_from_full(&full);
            Demangled { full, short, scheme: Scheme::Itanium }
        }
        None => plain(sym),
    }
}

/// Decode the leading name of an Itanium symbol: `_ZN…E…` nested scopes or
/// a bare `_Z<len><name>…` function. Returns the `::` path plus `()`.
fn itanium_name(sym: &str) -> Option<String> {
    let body = sym.strip_prefix("_Z")?;
    if let Some(rest) = body.strip_prefix('N') {
        let mut scopes = Vec::new();
        let mut s = rest;
        loop {
            if let Some(tail) = s.strip_prefix('E') {
                let _ = tail;
                break;
            }
            // Optional ABI tags (`B…`) and templates (`I…E`) are skipped:
            // only the scope path matters for a display name.
            s = s.strip_prefix('B').map(|t| skip_abi_tag(t)).unwrap_or(s);
            let (len, tail) = split_len(s)?;
            let (scope, tail) = tail.split_at_checked(len)?;
            if scope.is_empty() || !scope.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return None;
            }
            scopes.push(scope);
            // Skip a trailing template-args block after a scope.
            s = tail.strip_prefix('I').map(|t| skip_balanced(t)).unwrap_or(tail);
        }
        if scopes.is_empty() {
            return None;
        }
        Some(format!("{}()", scopes.join("::")))
    } else {
        let (len, tail) = split_len(body)?;
        let (name, _) = tail.split_at_checked(len)?;
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return None;
        }
        Some(format!("{name}()"))
    }
}

/// Read `<decimal><tail>` into the length and the tail.
fn split_len(s: &str) -> Option<(usize, &str)> {
    let digits = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let len: usize = s[..digits].parse().ok()?;
    Some((len, &s[digits..]))
}

/// Skip an ABI tag (`B<len><name>`) after a scope separator.
fn skip_abi_tag(s: &str) -> &str {
    match split_len(s) {
        Some((len, tail)) => tail.get(len..).unwrap_or(tail),
        None => s,
    }
}

/// Skip balanced `<…>`-style template args (`I…E`), one nesting level is
/// enough for a display name; unbalanced input stops the skip.
fn skip_balanced(mut s: &str) -> &str {
    let mut depth = 1usize;
    while depth > 0 && !s.is_empty() {
        if s.starts_with('I') {
            depth += 1;
            s = &s[1..];
        } else if s.starts_with('E') {
            depth -= 1;
            s = &s[1..];
        } else {
            match split_len(s) {
                // Skip a `<len><chars>` component wholesale.
                Some((len, tail)) => s = tail.get(len..).unwrap_or(""),
                None => s = &s[1.min(s.len())..],
            }
        }
    }
    s
}

/// Drop the top-level parameter list (the first `(` outside `<>`).
fn short_from_full(full: &str) -> String {
    let mut depth = 0i32;
    for (i, c) in full.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            '(' if depth == 0 => return full[..i].to_string(),
            _ => {}
        }
    }
    full.to_string()
}
