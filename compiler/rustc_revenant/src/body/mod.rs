//! CFG + `!revenant.region` -> `rustc_ast` statement/expression lowering.
//!
//! Owned by MuseRustcBody (ports `crates/emit-rust` rules). Structure:
//!
//! - [`values`]: parses each instruction's printed text into SSA values
//!   (result name, operands, constants) shared by both passes.
//! - [`expr`]: SSA value -> `rustc_ast` expression, with the emit-rust rules
//!   (wrapping arithmetic, `!= 0` int conditions, `unsafe` around raw-pointer
//!   work and foreign calls, pointer `wrapping_add`/`wrapping_sub`).
//! - [`flow`]: terminators + region annotations -> structured control flow
//!   (`if`/`while`/`loop`+`for` ranges/`match`), labels + `break`/`continue`
//!   for irreducible exits (Rust has no goto).
//!
//! Keep the `fn new() -> impl BodyBuilder` entry point.

mod expr;
mod flow;
mod values;

use rustc_ast::ast::{self, DUMMY_NODE_ID};
use rustc_span::DUMMY_SP;

use crate::ir::Func;
use crate::traits::{BodyBuilder, TypeBuilder, empty_block};

/// Construct the body builder used by the lowering core.
pub fn new() -> impl BodyBuilder {
    Bodies
}

struct Bodies;

impl BodyBuilder for Bodies {
    fn body(&mut self, func: &Func, types: &mut dyn TypeBuilder) -> ast::Block {
        let mut cx = flow::FlowCx::new(func, types);
        cx.lower()
    }

    fn insn(
        &mut self,
        insn: &crate::ir::Insn,
        types: &mut dyn TypeBuilder,
    ) -> Option<ast::Stmt> {
        let mut cx = expr::ExprCx::standalone(types);
        cx.lower_insn_as_stmt(insn)
    }
}

pub(crate) fn dummy_expr_kind(kind: ast::ExprKind) -> Box<ast::Expr> {
    Box::new(ast::Expr { id: DUMMY_NODE_ID, kind, span: DUMMY_SP, attrs: ast::AttrVec::new(), tokens: None })
}

pub(crate) fn dummy_stmt(kind: ast::StmtKind) -> ast::Stmt {
    ast::Stmt { id: DUMMY_NODE_ID, kind, span: DUMMY_SP }
}

pub(crate) fn dummy_block(stmts: Vec<ast::Stmt>) -> Box<ast::Block> {
    Box::new(ast::Block {
        stmts: stmts.into_iter().collect(),
        id: DUMMY_NODE_ID,
        rules: ast::BlockCheckMode::Default,
        span: DUMMY_SP,
    })
}

pub(crate) fn empty_ast_block() -> ast::Block {
    empty_block()
}
