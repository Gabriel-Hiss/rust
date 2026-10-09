//! Scalar and pointer type lowering.
//!
//! Ports the `Ty -> Rust text` rules of `crates/emit-rust` (`ty_str`,
//! `int_bits`, `ret_arrow`): 1-bit ints are `bool`, other widths snap to
//! the next Rust integer width, `Void` is `()`, function pointers are
//! `extern "C" fn`, unknown widths become unsigned. Composite, slice and
//! reference forms live in `layout.rs`; this module only covers what the IR
//! type alone determines.

use rustc_ast::ast::{self, DUMMY_NODE_ID};
use rustc_span::{DUMMY_SP, Ident};

use crate::ir::Ty;

/// Make a path type (`u32`, `bool`, `str`, …).
pub fn named_ty(name: &str) -> ast::Ty {
    let ident = Ident::from_str(name);
    ty_node(ast::TyKind::Path(None, ast::Path::from_ident(ident)))
}

/// Make a fresh type node with dummy span/id (the printer never resolves
/// spans for generated items).
pub fn ty_node(kind: ast::TyKind) -> ast::Ty {
    ast::Ty { id: DUMMY_NODE_ID, kind, span: DUMMY_SP }
}

/// The unit type `()`.
pub fn unit_ty() -> ast::Ty {
    ty_node(ast::TyKind::Tup(Default::default()))
}

/// Snap a bit width to a Rust integer width (ports `int_bits`).
pub fn snap_int_bits(bits: u32) -> u32 {
    match bits {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        _ => 128,
    }
}

/// Signed/unsigned integer type name for `bits` (snapped).
pub fn int_name(bits: u32, signed: bool) -> &'static str {
    match (snap_int_bits(bits), signed) {
        (8, true) => "i8",
        (8, false) => "u8",
        (16, true) => "i16",
        (16, false) => "u16",
        (32, true) => "i32",
        (32, false) => "u32",
        (64, true) => "i64",
        (64, false) => "u64",
        (_, true) => "i128",
        (_, false) => "u128",
    }
}

/// Lower an IR integer of `bits` width with unknown signedness: unsigned,
/// matching the reference (signedness comes from DI, handled by the caller).
pub fn ir_int_ty(bits: u32) -> ast::Ty {
    if bits == 1 {
        return named_ty("bool");
    }
    named_ty(int_name(bits, false))
}

/// Lower an IR float type to the nearest Rust float; non-Rust widths
/// (`half`, `x86_fp80`, `fp128`) fall back to `f64` like the reference.
pub fn ir_float_ty(ty: &Ty) -> ast::Ty {
    named_ty(match ty {
        Ty::Float => "f32",
        Ty::Double => "f64",
        // The reference maps every other float kind to f64 so the output
        // stays compilable.
        _ => "f64",
    })
}

/// `*mut <pointee>`: every recovered pointer is a raw mut pointer (ports
/// `Ty::Ptr` in `ty_str`; references only come from DI, see `layout.rs`).
pub fn raw_ptr_ty(pointee: ast::Ty) -> ast::Ty {
    ty_node(ast::TyKind::Ptr(Box::new(pointee), ast::Mutability::Mut))
}

/// Unnamed pointee fallback: `*mut u8`, as in the reference stub.
pub fn opaque_ptr_ty() -> ast::Ty {
    raw_ptr_ty(named_ty("u8"))
}

/// `[<elt>; <n>]` with an unsuffixed integer length.
pub fn array_ty(elt: ast::Ty, n: u64) -> ast::Ty {
    ty_node(ast::TyKind::Array(Box::new(elt), length_const(n)))
}

/// `[<elt>]`: unsized slice type for fat-pointer construction.
pub fn slice_ty(elt: ast::Ty) -> ast::Ty {
    ty_node(ast::TyKind::Slice(Box::new(elt)))
}

/// Integer literal expression for an array length (`[T; N]`).
pub fn length_const(n: u64) -> ast::AnonConst {
    ast::AnonConst {
        id: DUMMY_NODE_ID,
        value: Box::new(ast::Expr {
            id: DUMMY_NODE_ID,
            kind: ast::ExprKind::Lit(rustc_ast::token::Lit {
                kind: rustc_ast::token::LitKind::Integer,
                symbol: rustc_span::Symbol::intern(&n.to_string()),
                suffix: None,
            }),
            span: DUMMY_SP,
            attrs: ast::AttrVec::new(),
            tokens: None,
        }),
    }
}

/// `extern "C" fn(<params>)<ret>`: indirect-call targets and `fn` IR types.
/// `Void` return is omitted from the signature (ports `ret_arrow`).
pub fn fn_ptr_ty(params: Vec<ast::Ty>, ret: Option<ast::Ty>) -> ast::Ty {
    let inputs = params
        .into_iter()
        .map(|ty| ast::Param {
            attrs: ast::AttrVec::new(),
            ty: Box::new(ty),
            pat: Box::new(ast::Pat {
                id: DUMMY_NODE_ID,
                kind: ast::PatKind::Wild,
                span: DUMMY_SP,
            }),
            id: DUMMY_NODE_ID,
            span: DUMMY_SP,
            is_placeholder: false,
        })
        .collect();
    let output = match ret {
        Some(ty) => ast::FnRetTy::Ty(Box::new(ty)),
        None => ast::FnRetTy::Default(DUMMY_SP),
    };
    ty_node(ast::TyKind::FnPtr(Box::new(ast::FnPtrTy {
        safety: ast::Safety::Default,
        ext: ast::Extern::Explicit(
            ast::StrLit {
                symbol: rustc_span::Symbol::intern("C"),
                suffix: None,
                symbol_unescaped: rustc_span::Symbol::intern("C"),
                style: ast::StrStyle::Cooked,
                span: DUMMY_SP,
            },
            DUMMY_SP,
        ),
        generic_params: Default::default(),
        decl: Box::new(ast::FnDecl { inputs, output }),
        decl_span: DUMMY_SP,
    })))
}
