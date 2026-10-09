//! Builder interfaces between the lowering core and the per-area backends.
//!
//! - [`TypeBuilder`]: implemented under `src/types/` (MuseRustcTypes). Maps
//!   IR/DI types to `rustc_ast` types and provides any `struct` items needed
//!   by composite DI types.
//! - [`BodyBuilder`]: implemented under `src/body/` (MuseRustcBody). Lowers a
//!   function's blocks/locals into an `ast::Block`, using a `&mut dyn
//!   TypeBuilder` for local types.
//!
//! Everything uses `DUMMY_SP`/`DUMMY_NODE_ID`; the output only feeds
//! `rustc_ast_pretty`, so spans never need to resolve to real source.

use rustc_ast::ast;
use thin_vec::ThinVec;

use crate::ir::{DiTy, Func, Insn, Module, Ty};

/// IR/DI type -> `rustc_ast` type lowering.
///
/// Implementors own `src/types/`. `ty` is the IR type (always present);
/// `di` is the debug-info type for the same slot when known (`DiTy::None`
/// otherwise). Prefer `di` when it carries a name/repr that the IR type lost.
pub trait TypeBuilder {
    /// Lower the IR type alone (no debug info).
    fn ir_ty(&mut self, ty: &Ty) -> ast::Ty {
        self.ty(ty, &DiTy::None)
    }

    /// Lower a value type, preferring the DI type when it is informative.
    fn ty(&mut self, ty: &Ty, di: &DiTy) -> ast::Ty;

    /// Recover a constructor path for an enum value built from an LLVM
    /// aggregate and its discriminant.
    fn enum_ctor(&self, item: &str, disc: i128) -> Option<(String, String, Option<ast::Ty>)> {
        let _ = (item, disc);
        None
    }

    /// Extra items (structs, etc.) this module needs for its DI composite
    /// types. Called once per module before functions are lowered.
    fn preamble_items(&mut self, module: &Module) -> Vec<ast::Item> {
        let _ = module;
        Vec::new()
    }
}

/// Function body lowering.
///
/// Implementors own `src/body/`. The entry point gets the whole `Func` (with
/// blocks, insns, locals, merged dbg info) plus a type builder for `let`
/// statements. Return the function's body block; the core wraps it in
/// `ItemKind::Fn`.
pub trait BodyBuilder {
    fn body(&mut self, func: &Func, types: &mut dyn TypeBuilder) -> ast::Block;

    /// Lower one instruction (helper for callers that interleave control
    /// flow). The default maps it to a comment-free no-op statement.
    /// Implementors may ignore this and drive everything from `body`.
    fn insn(&mut self, insn: &Insn, types: &mut dyn TypeBuilder) -> Option<ast::Stmt> {
        let _ = (insn, types);
        None
    }
}

/// Convenience: an empty statement list for implementations that start from
/// a scratch block.
pub fn empty_block() -> ast::Block {
    ast::Block {
        stmts: ThinVec::new(),
        id: ast::DUMMY_NODE_ID,
        rules: ast::BlockCheckMode::Default,
        span: rustc_span::DUMMY_SP,
    }
}
