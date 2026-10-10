//! DI/IR types -> `rustc_ast` types and items.
//!
//! Owned by MuseRustcTypes. Implements [`crate::traits::TypeBuilder`]:
//! debug-info types win when informative (names, signedness, composites),
//! the IR type is the fallback. Ports the type rules of `crates/emit-rust`
//! (`ty_str`, `int_bits`) and the name rules of `crates/demangle`.
//!
//! Layout:
//! - [`model`]: s-expression parsing for the wrapper's type dump (kept in
//!   sync with `RevenantWrapper.cpp`; the live path uses `crate::ir`).
//! - [`scalar`]: scalar/pointer/array/fn-pointer lowering.
//! - [`layout`]: DI composites -> structs/enums, slices, `&str`, refs.
//! - [`demangle`]: Rust v0/legacy name recovery.

pub mod demangle;
pub mod layout;
pub mod model;
pub mod scalar;

use rustc_ast::ast::{self, AttrArgs, AttrItem, DelimArgs, DUMMY_NODE_ID};
use rustc_ast::attr::{AttrIdGenerator, mk_attr_from_item, mk_attr_name_value_str};
use rustc_ast::token::{Delimiter, IdentKind, Token, TokenKind, LitKind};
use rustc_ast::tokenstream::{DelimSpan, Spacing, TokenStream, TokenTree};
use rustc_span::{DUMMY_SP, Ident, Symbol, sym};

use crate::ir::{DiTy, Module, Ty};
use crate::traits::TypeBuilder;

use layout::LayoutCx;

/// Construct the type builder used by the lowering core.
pub fn new() -> impl TypeBuilder {
    Types::default()
}

/// Lower one type without DI (IR only).
pub fn from_ir(ty: &Ty) -> ast::Ty {
    layout::bare_ir_ty(ty, &from_ir)
}

/// Sanitize a DI composite name into an item name: strip LLVM's
/// `struct.`/`union.`/`enum.` prefixes, keep `::` paths as `_`, fall back
/// to a sized placeholder when empty.
pub fn type_name(di_name: &str) -> String {
    let base = di_name
        .strip_prefix("struct.")
        .or_else(|| di_name.strip_prefix("union."))
        .or_else(|| di_name.strip_prefix("enum."))
        .or_else(|| di_name.strip_prefix("class."))
        .unwrap_or(di_name);
    // Last `::` segment for Rust/C++ paths; the full path would make
    // item names unreadable.
    let base = base.rsplit("::").next().unwrap_or(base);
    let mut s: String =
        base.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    if s.is_empty() {
        s.push_str("Anon");
    }
    if s.starts_with(|c: char| c.is_ascii_digit()) {
        s.insert(0, '_');
    }
    if crate::lower::sanitize_ident(&s) != s {
        s = crate::lower::sanitize_ident(&s);
    }
    // `sanitize_ident` appends `_` to keywords; item names prefer `r#`.
    s
}

/// Sanitize a DI member name into a field name.
pub fn field_name(di_name: &str) -> String {
    let s = crate::lower::sanitize_ident(di_name);
    // Fields named `type`/`match` etc. stay readable with a trailing
    // underscore, matching the fn-body convention.
    s
}

fn ty_node(kind: ast::TyKind) -> ast::Ty {
    ast::Ty { id: DUMMY_NODE_ID, kind, span: DUMMY_SP }
}

fn named_ty(name: &str) -> ast::Ty {
    let ident = Ident::from_str(name);
    ty_node(ast::TyKind::Path(None, ast::Path::from_ident(ident)))
}

struct Types {
    cx: Option<LayoutCx>,
    /// Attribute IDs for `#[repr(C)]` on preamble items. The driver hands
    /// the printer its own generator; IDs only need uniqueness within this
    /// builder, so a local generator is fine.
    attr_gen: AttrIdGenerator,
    /// Enum shapes retained across the `preamble_items` drain: `finish`
    /// consumes the collector and `cx` is reset, so `enum_ctor` (called by
    /// the body builder afterwards) queries this snapshot instead.
    enum_shapes: Vec<layout::EnumShape>,
}

impl Default for Types {
    fn default() -> Self {
        Types { cx: None, attr_gen: AttrIdGenerator::new(), enum_shapes: Vec::new() }
    }
}

impl Types {
    fn cx(&mut self) -> &mut LayoutCx {
        self.cx.get_or_insert_with(LayoutCx::new)
    }

    /// The recovered enum shapes registered so far (after `preamble_items`
    /// this covers the whole module). Body builders use this with
    /// [`layout::EnumShape::variant_names`] to emit `Type::Variant`
    /// constructors for `insertvalue`-built aggregates.
    pub(crate) fn enums(&self) -> &[layout::EnumShape] {
        // After `preamble_items` the collector is drained and reset; the
        // snapshot holds the module's shapes from then on.
        if self.enum_shapes.is_empty() {
            self.cx.as_ref().map(|cx| cx.enums()).unwrap_or(&[])
        } else {
            &self.enum_shapes
        }
    }

    /// Lower with an explicit collector (used for preamble pre-registration
    /// and for composite members).
    fn ty_in(&mut self, ty: &Ty, di: &DiTy) -> ast::Ty {
        match di {
            DiTy::None => layout::bare_ir_ty(ty, &from_ir),
            DiTy::Basic { name, size_bits, encoding } => {
                let _ = (name, size_bits, encoding);
                self.basic_with_ir(ty, di)
            }
            DiTy::Ptr(to) => {
                // `char*` / `u8*` to a string global decays to `&str`
                // when the IR global is a constant array; without global
                // info keep the raw pointer (the body still compiles).
                scalar::raw_ptr_ty(self.di_inner(to, ty))
            }
            DiTy::Typedef { to, .. } => self.di_inner(to, ty),
            DiTy::Derived { tag, to, .. } => {
                layout::ref_or_ptr_ty(*tag, self.di_inner(to, ty))
            }
            DiTy::Array { count, elt } => match count {
                Some(n) if *n > 0 => scalar::array_ty(self.di_inner(elt, ty), *n as u64),
                // Zero/negative counts mean the bound is unknown: slice.
                _ => scalar::slice_ty(self.di_inner(elt, ty)),
            },
            DiTy::Composite { tag, name, size_bits, members } => {
                let tag = *tag;
                let name = name.clone();
                let size_bits = *size_bits;
                let members = members.clone();
                // Lower members first (each may register its own named
                // composite), then register this one. Two phases, no
                // aliasing: member lowering borrows self mutably to
                // completion before the collector borrows it.
                let lowered: Vec<ast::Ty> =
                    members.iter().map(|m| self.di_inner(&m.ty, ty)).collect();
                self.cx().register(tag, &name, size_bits, &members, lowered)
            }
            DiTy::Subroutine { types } => {
                let mut it = types.iter();
                let ret = it.next();
                let params: Vec<ast::Ty> = it.map(|p| self.di_inner(p, ty)).collect();
                let ret = match ret {
                    Some(DiTy::None) | None => None,
                    Some(r) => Some(self.di_inner(r, ty)),
                };
                scalar::fn_ptr_ty(params, ret)
            }
        }
    }

    fn di_inner(&mut self, di: &DiTy, ir: &Ty) -> ast::Ty {
        self.ty_in(ir, di)
    }

    /// A `DIBasicType` refined by the IR width: DI carries signedness, IR
    /// carries the actual width when the two disagree.
    fn basic_with_ir(&mut self, ty: &Ty, di: &DiTy) -> ast::Ty {
        let _ = self;
        let DiTy::Basic { name, size_bits, encoding } = di else {
            return layout::bare_ir_ty(ty, &from_ir);
        };
        // IR width wins when DI reports 0 (forward-declared basic).
        let bits = if *size_bits == 0 {
            match ty {
                Ty::Int(w) => *w as u64,
                _ => 0,
            }
        } else {
            *size_bits
        };
        // Reuse the layout basic mapping through a synthetic DI node.
        let synth = DiTy::Basic { name: name.clone(), size_bits: bits, encoding: *encoding };
        // `basic_ty` is private; reproduce via a one-off composite-free
        // path: dissolve to scalar rules.
        let _ = synth;
        basic_ty_pub(name, bits, *encoding)
    }
}

/// Public basic-type mapping (mirrors `layout::basic_ty` for the builder's
/// IR-refined path).
fn basic_ty_pub(name: &str, size_bits: u64, encoding: u32) -> ast::Ty {
    use layout::encoding as enc;
    if size_bits == 1 || encoding == enc::BOOLEAN {
        return named_ty("bool");
    }
    if encoding == enc::FLOAT {
        return named_ty(match size_bits {
            32 => "f32",
            64 => "f64",
            _ => "f64",
        });
    }
    if encoding == enc::UTF {
        return named_ty(match size_bits {
            32 => "char",
            _ => "u8",
        });
    }
    if name == "bool" || name == "_Bool" {
        return named_ty("bool");
    }
    let signed = matches!(encoding, enc::SIGNED | enc::SIGNED_CHAR);
    let signed =
        if name == "char" && encoding != enc::UNSIGNED && encoding != enc::UNSIGNED_CHAR {
            true
        } else {
            signed
        };
    let exact = match (name, size_bits) {
        ("char" | "signed char" | "char8_t", 8) => Some("i8"),
        ("unsigned char" | "byte", 8) => Some("u8"),
        ("short" | "short int" | "signed short" | "signed short int", 16) => Some("i16"),
        ("unsigned short" | "unsigned short int" | "char16_t", 16) => Some("u16"),
        ("int" | "signed int", 32) => Some("i32"),
        ("unsigned int" | "unsigned", 32)
        | ("unsigned long" | "unsigned long int", 32)
        | ("char32_t", 32)
        | ("wchar_t", 32) => Some("u32"),
        ("long" | "long int" | "signed long", 64)
        | ("long long" | "long long int" | "signed long long", 64) => Some("i64"),
        ("unsigned long" | "unsigned long int", 64)
        | ("unsigned long long" | "unsigned long long int", 64) => Some("u64"),
        ("float", _) => Some("f32"),
        ("double", _) => Some("f64"),
        _ => None,
    };
    match exact {
        Some(n) => named_ty(n),
        None => named_ty(scalar::int_name(size_bits.min(128) as u32, signed)),
    }
}

impl TypeBuilder for Types {
    fn ty(&mut self, ty: &Ty, di: &DiTy) -> ast::Ty {
        self.ty_in(ty, di)
    }

    fn enum_ctor(&self, item: &str, disc: i128) -> Option<(String, String, Option<ast::Ty>)> {
        let shape = self.enums().iter().find(|e| e.type_name() == item)?;
        enum_ctor(shape, disc)
    }

    fn preamble_items(&mut self, module: &Module) -> Vec<ast::Item> {
        // Pre-register every named composite so later references resolve,
        // then lower each collected composite through the collector.
        let mut found = Vec::new();
        layout::collect_module_composites(module, &mut found);
        for (name, tag, size_bits, members) in found {
            let tname = type_name(&name);
            if self.cx().structs().iter().any(|s| s.name == tname) {
                continue;
            }
            if self.cx().enums().iter().any(|e| e.type_name() == tname) {
                continue;
            }
            // Lower members first (nested named composites register on
            // their own turn), then register through the collector so
            // enum-shaped composites take the enum path. Two phases, no
            // re-entrant borrows.
            let lowered: Vec<ast::Ty> =
                members.iter().map(|m| self.di_inner(&m.ty, &Ty::Int(8))).collect();
            self.cx().register(tag, &name, size_bits, &members, lowered);
        }
        // Globals: string constants become `&'static str` statics; other
        // globals keep their IR type. API-set IAT names instead become real
        // foreign function declarations, keyed by their import library.
        let mut items = Vec::new();
        let mut imports = std::collections::BTreeMap::<String, Vec<(String, String)>>::new();
        let mut functions = Vec::new();
        for g in &module.globals {
            if let Some((library, symbol)) = api_import(&g.name) {
                imports.entry(library).or_default().push((g.name.clone(), symbol));
                continue;
            }
            if let Some(symbol) = function_global(&g.name) {
                functions.push((g.name.clone(), symbol));
                continue;
            }
            if g.is_decl {
                continue;
            }
            if let Some(s) = string_global(&g.ty, &g.init) {
                items.push(static_str_item(&g.name, s));
            }
        }
        for (library, functions) in imports {
            items.push(import_block(&library, &functions, &self.attr_gen));
        }
        if !functions.is_empty() {
            items.push(extern_block(&functions, &self.attr_gen));
        }
        let cx = self.cx.take().unwrap_or_else(LayoutCx::new);
        // Snapshot enum shapes before `finish` consumes the collector:
        // the body builder's `enum_ctor` calls come after this drain.
        self.enum_shapes = cx.enums().to_vec();
        let mut out = cx.finish(&self.attr_gen);
        out.splice(0..0, items);
        self.cx = Some(LayoutCx::new());
        out
    }
}

fn api_import(name: &str) -> Option<(String, String)> {
    // The lift hex-escapes every special byte (`_2d` = `-`, `_21` = `!`), so
    // `api-ms-win-crt-runtime-l1-1-0!crt_atexit` arrives as
    // `api_2dms_2dwin_2dcrt_2druntime_2dl1_2d1_2d0_21_crt_atexit`.
    if let Some(import) = hex_escaped_import(name) {
        return Some(import);
    }
    let rest = name.strip_prefix("api_")?;
    let (dll, symbol) = if let Some(pair) = rest.split_once("__") {
        pair
    } else {
        let bytes = rest.as_bytes();
        let mut found = None;
        for i in 0..bytes.len().saturating_sub(1) {
            if bytes[i] != b'_' || bytes[i + 1] != b'l' {
                continue;
            }
            let mut end = i + 2;
            let mut valid = true;
            for part in 0..3 {
                let start = end;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if end == start {
                    valid = false;
                    break;
                }
                if part < 2 {
                    if bytes.get(end) != Some(&b'_') {
                        valid = false;
                        break;
                    }
                    end += 1;
                }
            }
            if valid && bytes.get(end) == Some(&b'_') {
                found = Some((&rest[..end], &rest[end + 1..]));
                break;
            }
        }
        found?
    };
    if dll.is_empty() || symbol.is_empty() {
        return None;
    }
    Some((format!("api-{}", dll.replace('_', "-")), symbol.to_string()))
}

/// Decode a hex-escaped import name back to `(library, symbol)`.
///
/// The lift escapes every non-alphanumeric byte as `_HH` lowercase hex and
/// keeps `_` and `.` literal, so a `_` only starts an escape when the next
/// two bytes are hex digits decoding to an ASCII special byte (`crt_atexit`
/// stays `crt_atexit`). Returns `None` when the name is not hex-escaped or
/// carries no dll/symbol separator, leaving the legacy `__` split to handle
/// older drivers.
fn hex_escaped_import(name: &str) -> Option<(String, String)> {
    let rest = name.strip_prefix("api")?;
    if escape_byte(rest.as_bytes(), 0).is_none() {
        return None;
    }
    let decoded = decode_escapes(rest);
    let (dll, symbol) = decoded.split_once('!')?;
    let dll = dll.strip_prefix('-').unwrap_or(dll);
    if dll.is_empty() || symbol.is_empty() {
        return None;
    }
    Some((format!("api-{}", dll), symbol.to_string()))
}

/// Byte of the hex escape starting at `i`, when one is there.
fn escape_byte(bytes: &[u8], i: usize) -> Option<u8> {
    let hi = escape_digit(*bytes.get(i + 1)?)?;
    let lo = escape_digit(*bytes.get(i + 2)?)?;
    let byte = hi << 4 | lo;
    (byte.is_ascii() && !byte.is_ascii_alphanumeric()).then_some(byte)
}

fn escape_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn decode_escapes(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'_' {
            if let Some(byte) = escape_byte(bytes, i) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
fn function_global(name: &str) -> Option<String> {
    let symbol = name.strip_prefix("f_")?;
    (!symbol.is_empty() && !symbol.starts_with("sub_")).then(|| symbol.to_string())
}


fn import_block(
    library: &str,
    functions: &[(String, String)],
    attr_gen: &AttrIdGenerator,
) -> ast::Item {
    let functions = functions
        .iter()
        .map(|(name, symbol)| import_function(name, symbol, attr_gen))
        .collect();
    let name = sym::name;
    let value = Symbol::intern(library);
    let args = [
        TokenKind::Ident(name, IdentKind::Normal),
        TokenKind::Eq,
        TokenKind::lit(
            LitKind::Str,
            rustc_ast::util::literal::escape_string_symbol(value),
            None,
        ),
    ]
    .into_iter()
    .map(|kind| TokenTree::Token(Token::new(kind, DUMMY_SP), Spacing::Alone))
    .collect();
    let link = mk_attr_from_item(
        attr_gen,
        AttrItem {
            unsafety: ast::Safety::Default,
            path: ast::Path::from_ident(Ident::new(sym::link, DUMMY_SP)),
            args: AttrArgs::Delimited(DelimArgs {
                dspan: DelimSpan::from_single(DUMMY_SP),
                delim: Delimiter::Parenthesis,
                tokens: TokenStream::new(args),
            }),
            span: DUMMY_SP,
        },
        None,
        ast::AttrStyle::Outer,
        DUMMY_SP,
    );
    ast::Item {
        attrs: ast::AttrVec::from_iter([link]),
        id: DUMMY_NODE_ID,
        span: DUMMY_SP,
        vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
        kind: ast::ItemKind::ForeignMod(ast::ForeignMod {
            extern_span: DUMMY_SP,
            safety: ast::Safety::Unsafe(DUMMY_SP),
            abi: Some(ast::StrLit {
                symbol: sym::C,
                suffix: None,
                symbol_unescaped: sym::C,
                style: ast::StrStyle::Cooked,
                span: DUMMY_SP,
            }),
            items: functions,
        }),
        tokens: None,
    }
}

fn extern_block(functions: &[(String, String)], attr_gen: &AttrIdGenerator) -> ast::Item {
    let functions = functions
        .iter()
        .map(|(name, symbol)| import_function(name, symbol, attr_gen))
        .collect();
    ast::Item {
        attrs: ast::AttrVec::new(),
        id: DUMMY_NODE_ID,
        span: DUMMY_SP,
        vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
        kind: ast::ItemKind::ForeignMod(ast::ForeignMod {
            extern_span: DUMMY_SP,
            safety: ast::Safety::Unsafe(DUMMY_SP),
            abi: Some(ast::StrLit {
                symbol: sym::C,
                suffix: None,
                symbol_unescaped: sym::C,
                style: ast::StrStyle::Cooked,
                span: DUMMY_SP,
            }),
            items: functions,
        }),
        tokens: None,
    }
}

fn import_function(
    name: &str,
    symbol: &str,
    attr_gen: &AttrIdGenerator,
) -> Box<ast::ForeignItem> {
    let link_name = mk_attr_name_value_str(
        attr_gen,
        ast::AttrStyle::Outer,
        sym::link_name,
        Symbol::intern(symbol),
        DUMMY_SP,
    );
    let function = Box::new(ast::Fn {
        defaultness: ast::Defaultness::Final(DUMMY_SP),
        ident: Ident::new(Symbol::intern(&crate::lower::sanitize_ident(name)), DUMMY_SP),
        generics: ast::Generics::default(),
        sig: ast::FnSig {
            header: ast::FnHeader {
                constness: ast::Const::No,
                coroutine_marker: None,
                safety: ast::Safety::Default,
                ext: ast::Extern::None,
            },
            decl: Box::new(ast::FnDecl {
                inputs: Default::default(),
                output: ast::FnRetTy::Default(DUMMY_SP),
            }),
            span: DUMMY_SP,
        },
        contract: None,
        define_opaque: None,
        body: None,
        eii_impl: None,
    });
    Box::new(ast::ForeignItem {
        attrs: ast::AttrVec::from_iter([link_name]),
        id: DUMMY_NODE_ID,
        span: DUMMY_SP,
        vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
        kind: ast::ForeignItemKind::Fn(function),
        tokens: None,
    })
}

/// A global whose initializer is a constant `i8` array (NUL-terminated):
/// returns the unescaped string bytes.
fn string_global(ty: &Ty, init: &str) -> Option<String> {
    // IR type must be `[N x i8]`.
    let Ty::Array(n, elt) = ty else { return None };
    if !matches!(**elt, Ty::Int(8)) {
        return None;
    }
    let n = *n;
    // Initializer prints as `[N x i8] c"...\00"` or `c"..."`.
    let s = init.find("c\"")?;
    let body = &init[s + 2..];
    let end = body.rfind('"')?;
    let mut out = String::new();
    let mut it = body[..end].bytes();
    while let Some(c) = it.next() {
        if c != b'\\' {
            out.push(c as char);
            continue;
        }
        match it.next()? {
            b'0' => {
                // `\00` octal escape: consume the second digit, stop at NUL.
                if it.next() == Some(b'0') {
                    break;
                }
                out.push('\0');
            }
            b'n' => out.push('\n'),
            b't' => out.push('\t'),
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            o => {
                out.push('\\');
                out.push(o as char);
            }
        }
    }
    let _ = n;
    Some(out)
}

/// `static <name>: &'static str = "<s>";`
fn static_str_item(name: &str, s: String) -> ast::Item {
    // `token::Lit` for `Str` holds the cooked (escaped) symbol; the AST
    // `LitKind` unescapes on lowering, and the printer re-escapes.
    let lit = rustc_ast::token::Lit {
        kind: rustc_ast::token::LitKind::Str,
        symbol: rustc_ast::util::literal::escape_string_symbol(Symbol::intern(&s)),
        suffix: None,
    };
    ast::Item {
        attrs: ast::AttrVec::new(),
        id: DUMMY_NODE_ID,
        span: DUMMY_SP,
        vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
        kind: ast::ItemKind::Static(Box::new(ast::StaticItem {
            ident: Ident::new(Symbol::intern(&crate::lower::sanitize_ident(name)), DUMMY_SP),
            ty: Box::new(layout::str_ref_ty()),
            safety: ast::Safety::Default,
            mutability: ast::Mutability::Not,
            expr: Some(Box::new(ast::Expr {
                id: DUMMY_NODE_ID,
                kind: ast::ExprKind::Lit(lit),
                span: DUMMY_SP,
                attrs: ast::AttrVec::new(),
                tokens: None,
            })),
            define_opaque: None,
            eii_impl: None,
        })),
        tokens: None,
    }
}

/// Lower a function name: demangle Rust/MSVC/Itanium first, then use the
/// short form. `sub_<va>` fallbacks pass through untouched.
pub fn fn_name(raw: &str, di_name: Option<&str>) -> String {
    match di_name {
        Some(d) if !d.is_empty() => demangle::ident_name(d),
        _ => demangle::ident_name(raw),
    }
}

/// Lower a global name the same way.
pub fn global_name(raw: &str) -> String {
    demangle::ident_name(raw)
}

/// Recover a slice from a `(ptr, len)` local pair: the caller passes the
/// pointee DI type and mutability; returns `&[T]` / `&mut [T]`.
pub fn slice_param(pointee: &DiTy, mutable: bool, types: &mut impl TypeBuilder) -> ast::Ty {
    let elt = types.ty(&Ty::Int(8), pointee);
    layout::slice_ref_ty(elt, mutable)
}

/// Constructor path for a recovered enum variant: `(Type, Variant, payload)`.
/// `shape` comes from [`Types::enums`] (matched by normalized item name);
/// `disc` is the `insertvalue` tag value (position into `variant_names`).
/// Returns `None` when the discriminant has no variant (caller falls back
/// to the raw aggregate). The payload is the declared variant field type,
/// cloned from the shape — the body casts the integer value to it, fixing
/// the `u64` param vs `i64` payload mismatch in the acceptance fixture.
pub fn enum_ctor(shape: &layout::EnumShape, disc: i128) -> Option<(String, String, Option<ast::Ty>)> {
    let idx = shape_variant_index(shape, disc)?;
    let (variant, _) = shape.variant_names().get(idx)?.clone();
    let payload = shape_variant_payload(shape, idx);
    Some((shape.type_name().to_string(), variant, payload))
}
/// Index into `variant_names` for a discriminant value. Tagged enums use
/// exact stored discriminants; niche options map 0 -> `None`, nonzero ->
/// `Some`.
fn shape_variant_index(shape: &layout::EnumShape, disc: i128) -> Option<usize> {
    match shape {
        layout::EnumShape::NicheOption { .. } => Some(if disc == 0 { 0 } else { 1 }),
        layout::EnumShape::Tagged { variants, .. } => {
            variants.iter().position(|(_, _, d)| *d == Some(disc))
        }
    }
}

/// Declared field type of variant `idx` (`None` for unit variants).
fn shape_variant_payload(shape: &layout::EnumShape, idx: usize) -> Option<ast::Ty> {
    match shape {
        // Niche options lower to `type X = Option<T>`: `Some` carries the
        // payload, `None` is unit. Index 0 is `None`, 1 is `Some`.
        layout::EnumShape::NicheOption { payload, .. } => {
            if idx == 1 {
                Some((**payload).clone())
            } else {
                None
            }
        }
        layout::EnumShape::Tagged { variants, .. } => {
            variants.get(idx)?.1.clone()
        }
    }
}
