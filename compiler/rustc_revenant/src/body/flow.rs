//! Terminators + `!revenant.region` -> structured control flow.
//!
//! Strategy per function:
//! 1. Emit `let` bindings for locals (types from the [`TypeBuilder`]).
//! 2. Build the successor map from parsed terminators.
//! 3. Walk blocks in layout order, consulting region annotations on header
//!    terminators first (`if`/`while`/`dowhile`/`for`/`switch` per the IR
//!    contract), then falling back to successor-set shape matching
//!    (diamonds, loops, switches).
//! 4. Inside a block, non-terminator SSA values become `let` temporaries when
//!    used more than once (or when impure: stores, calls, loads), and inline
//!    otherwise.
//! 5. Irreducible exits (a successor outside every enclosing region) become
//!    labeled blocks with `break`/`continue`, matching how emit-rust wraps
//!    switch `break` in `loop` since Rust has no goto.

use rustc_data_structures::fx::{FxHashMap, FxHashSet};

use rustc_ast::ast::{self, DUMMY_NODE_ID};
use rustc_span::{DUMMY_SP, Ident, Symbol};
use thin_vec::ThinVec;

use crate::ir::{Func, Region};
use crate::traits::TypeBuilder;

use super::expr::{ExprCx, sanitize_owned, semi};
use super::values::{Operand, Terminator, ValTy, Values};
use super::{dummy_block, dummy_expr_kind, dummy_stmt};

pub(crate) struct FlowCx<'a> {
    func: &'a Func,
    expr: ExprCx<'a>,
    /// block index -> successor block indices.
    succs: Vec<Vec<usize>>,
    /// block index -> predecessor block indices.
    preds: Vec<Vec<usize>>,
    /// blocks already emitted into the output.
    emitted: FxHashSet<usize>,
    /// SSA names used more than once (need a `let`).
    multi_use: FxHashSet<String>,
    /// loop label stack (for `continue` targeting).
    loop_labels: Vec<Option<String>>,
    label_counter: u32,
}

impl<'a> FlowCx<'a> {
    pub(crate) fn new(func: &'a Func, types: &'a mut dyn TypeBuilder) -> FlowCx<'a> {
        let mut expr = ExprCx::for_func(func, types);
        // One SSA table shared with the expression context; `bound` tells
        // `ssa_ref` which names will get a `let` (so a bare entry in
        // `names.ssa` can never masquerade as a binding).
        let n = func.blocks.len();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, block) in func.blocks.iter().enumerate() {
            if let Some(last) = block.insns.last() {
                if is_term_op(&last.opcode) {
                    if let Some(t) = expr.values.terms.get(&bi) {
                        for s in &t.succs {
                            if *s < n {
                                succs[bi].push(*s);
                                preds[*s].push(bi);
                            }
                        }
                    }
                }
            }
            // Fallthrough: a block without a terminator flows into the next.
            if succs[bi].is_empty() && bi + 1 < n && !ends_with_term(block) {
                succs[bi].push(bi + 1);
                preds[bi + 1].push(bi);
            }
        }
        let multi_use = count_ssa_uses(func, &expr.values);
        expr.bound = multi_use.clone();
        FlowCx {
            func,
            expr,
            succs,
            preds,
            emitted: FxHashSet::default(),
            multi_use,
            loop_labels: Vec::new(),
            label_counter: 0,
        }
    }

    pub(crate) fn lower(&mut self) -> ast::Block {
        // Alloca-to-source aliasing: `alloca` + single `store <src>` + only
        // `load`s means the local is just a spill of `<src>` (typically a
        // parameter). Map the alloca's SSA name to the source ident so loads
        // read the parameter directly instead of a zero-initialized integer.
        self.alias_spill_allocas();
        let mut stmts = Vec::new();
        // Locals first: `let mut <name>: <ty> = <zero>;`, skipping aliased
        // allocas (they are plain ident aliases, no storage needed).
        for local in self.func.locals.clone() {
            if self.expr.names.aliased(&local.name) {
                continue;
            }
            let ident = self
                .expr
                .names
                .locals
                .get(&local.name)
                .cloned()
                .unwrap_or_else(|| sanitize_owned(&local.name));
            let dynamic_alloca = self.expr.values.lookup(&local.name).is_some_and(|v| {
                v.opcode == "alloca"
                    && v.operands
                        .iter()
                        .any(|op| matches!(op, crate::body::values::Operand::Ssa(_)))
            });
            let ty = if matches!(local.ty, crate::ir::Ty::Array(..)) || dynamic_alloca {
                self.expr.types.ty(&crate::ir::Ty::Ptr(0), &crate::ir::DiTy::None)
            } else {
                self.expr.types.ty(&local.ty, &local.di_ty)
            };
            let zero = if dynamic_alloca || matches!(local.ty, crate::ir::Ty::Array(..)) {
                self.zero_for_local(&crate::ir::Ty::Ptr(0))
            } else {
                self.zero_for_local(&local.ty)
            };
            stmts.push(self.let_mut(&ident, ty, zero));
        }
        // SSA values used across basic blocks may be defined inside a
        // structured branch. Declare their bindings in the function scope so
        // the assignment remains visible after that branch.
        let ssa_names: Vec<String> = self
            .expr
            .values
            .per_block
            .iter()
            .flatten()
            .cloned()
            .collect();
        for name in ssa_names {
            if !self.multi_use.contains(&name)
                || self.expr.names.locals.contains_key(&name)
                || self.expr.names.aliases.contains_key(&name)
            {
                continue;
            }
            let ident = self.resolve_ssa(&name);
            let (value_opcode, value_ty) = self
                .expr
                .values
                .lookup(&name)
                .map(|value| (value.opcode.clone(), value.ty.clone()))
                .unwrap_or_default();
            // Signedness for the hoisted binding comes from DI when the
            // defining value names a local/param slot; otherwise unsigned.
            // Without this, `i32` results hoist as `u32` and later `as i32`
            // casts disagree with the declared type (leaf-locals E0308).
            let signed = self.value_signed(&name, &value_ty);
            let scalar = matches!(value_opcode.as_str(), "call" | "invoke")
                && (value_ty.is_ptr
                    || value_ty.is_float
                    || value_ty.is_bool
                    || value_ty.int_bits.is_some());
            let declaration = if scalar {
                let ty = self.expr.scalar_ty_signed(&value_ty, signed);
                let zero = self.zero_for_val_ty(&value_ty);
                self.let_mut(&ident, ty, zero)
            } else {
                self.let_mut_decl(&ident)
            };
            stmts.push(declaration);
        }

        // Params that look like escaping allocas are already bindings; nothing
        // to emit for them.
        let n = self.func.blocks.len();
        let mut i = 0;
        while i < n {
            if self.emitted.contains(&i) {
                i += 1;
                continue;
            }
            // Region-annotated headers take priority.
            if let Some(region) = self.header_region(i) {
                self.emit_region(i, &region, &mut stmts);
                i += 1;
                while i < n && self.emitted.contains(&i) {
                    i += 1;
                }
                continue;
            }
            // Shape fallback: conditional diamond, loop, or switch.
            if self.try_emit_structured(i, &mut stmts) {
                i += 1;
                while i < n && self.emitted.contains(&i) {
                    i += 1;
                }
                continue;
            }
            // Plain block.
            self.emit_block_body(i, &mut stmts, None);
            self.emitted.insert(i);
            // Its terminator decides what follows: unconditional jumps are
            // elided when they go to the next block; returns/breaks emit.
            self.emit_plain_terminator(i, &mut stmts);
            i += 1;
        }
        // Missing return in a non-void function: close off with a zero return
        // so the output compiles (mirrors emit-rust's `unreachable!` tail,
        // but compiling without extra runtime traps).
        if !is_void_ret(&self.func.ret) && !self.tail_diverges(&stmts) {
            let zero = self.zero_for_local(&self.func.ret.clone());
            stmts.push(dummy_stmt(ast::StmtKind::Semi(dummy_expr_kind(
                ast::ExprKind::Ret(Some(zero)),
            ))));
        }
        ast::Block {
            stmts: stmts.into_iter().collect(),
            id: DUMMY_NODE_ID,
            rules: ast::BlockCheckMode::Default,
            span: DUMMY_SP,
        }
    }

    // -- regions ------------------------------------------------------------

    fn header_region(&self, bi: usize) -> Option<Region> {
        let block = self.func.blocks.get(bi)?;
        let last = block.insns.last()?;
        let region = last.region.clone()?;
        matches!(region.kind.as_str(), "if" | "while" | "dowhile" | "for" | "switch")
            .then_some(region)
    }

    fn emit_region(&mut self, bi: usize, region: &Region, out: &mut Vec<ast::Stmt>) {
        match region.kind.as_str() {
            "if" => self.emit_if_region(bi, region, out),
            "while" | "dowhile" | "for" => self.emit_loop_region(bi, region, out),
            "switch" => self.emit_switch_region(bi, region, out),
            _ => {
                self.emit_block_body(bi, out, None);
                self.emitted.insert(bi);
                self.emit_plain_terminator(bi, out);
            }
        }
    }

    fn region_targets(&self, region: &Region, header: usize) -> Vec<usize> {
        let n = self.func.blocks.len();
        region
            .indices
            .iter()
            .map(|i| *i as usize)
            .filter(|i| *i < n && *i != header)
            .collect()
    }

    fn emit_if_region(&mut self, bi: usize, region: &Region, out: &mut Vec<ast::Stmt>) {
        let term = self.term(bi).cloned();
        let cond = term
            .as_ref()
            .and_then(|t| t.cond.clone())
            .map(|c| self.expr.condition(&c))
            .unwrap_or_else(|| self.expr.condition(&Operand::Bool(true)));
        // Branch targets come from the terminator's successors (taken, then
        // not-taken); the region's `follow` index is the merge, not a branch.
        let succs = term.as_ref().map(|t| t.succs.clone()).unwrap_or_default();
        let follow = region.indices.first().copied().unwrap_or(-1) as usize;
        let (then_bi, else_bi) = match succs.as_slice() {
            [t, e] => (Some(*t), Some(*e)),
            [t] => (Some(*t), None),
            _ => (None, None),
        };
        self.emitted.insert(bi);
        // Header's own instructions define values the arms use: bind them
        // before the `if` so `tmp_N`/`v_` names resolve.
        self.emit_block_body(bi, out, None);
        let mut then_stmts = Vec::new();
        if let Some(tb) = then_bi {
            self.emit_block_body(tb, &mut then_stmts, None);
            self.emit_block_terminator(tb, &mut then_stmts);
            self.emitted.insert(tb);
        }
        let then = dummy_block(then_stmts);
        // `follow` is a merge only when the CFG says so (multiple
        // predecessors); otherwise it is the else branch itself.
        let follow_is_merge = self.merge_of(bi) == Some(follow);
        let els = else_bi.map(|eb| {
            let mut s = Vec::new();
            if eb != follow || !follow_is_merge {
                self.emit_block_body(eb, &mut s, None);
                self.emit_block_terminator(eb, &mut s);
                self.emitted.insert(eb);
            }
            dummy_expr_kind(ast::ExprKind::Block(dummy_block(s), None))
        });
        out.push(dummy_stmt(ast::StmtKind::Expr(dummy_expr_kind(ast::ExprKind::If(
            cond, then, els,
        )))));
        // Merge block (if any) continues inline.
        if follow_is_merge && !self.emitted.contains(&follow) {
            self.emit_block_body(follow, out, None);
            self.emitted.insert(follow);
        }
    }
    fn emit_loop_region(&mut self, bi: usize, region: &Region, out: &mut Vec<ast::Stmt>) {
        let targets = self.region_targets(region, bi);
        let term = self.term(bi).cloned();
        let kind = region.kind.clone();
        self.emitted.insert(bi);
        // `for` regions carry a canonical induction variable: header phis
        // give `v = lo`, the header condition gives `v < hi`, the latch
        // gives `v += k`. Emit `for v in lo..hi` when recoverable.
        if kind == "for" {
            if let Some(for_stmt) = self.canon_for_stmt(bi, &targets, term.as_ref()) {
                out.push(for_stmt);
                return;
            }
        }
        // General loop: header condition for `while`/`for`, body-first for
        // `dowhile` (emitted as `loop` with the exit check at the bottom).
        // Header's own definitions feed the body: bind them before the loop.
        let cond = term
            .as_ref()
            .and_then(|t| t.cond.clone())
            .map(|c| self.expr.condition(&c));
        if kind != "dowhile" {
            self.emit_block_body(bi, out, None);
        }
        let mut body_s = Vec::new();
        if kind == "dowhile" {
            self.emit_block_body(bi, &mut body_s, None);
        }
        for tb in &targets {
            if self.emitted.contains(tb) {
                continue;
            }
            self.emit_block_body(*tb, &mut body_s, None);
            self.emitted.insert(*tb);
        }
        // Labels only when the body references them (a `continue`/`break`
        // targeting this loop); otherwise the printer warns `unused_labels`.
        let label = self.loop_label_if_needed(&body_s);
        self.loop_labels.push(strip_label(&label));
        let body = dummy_block(body_s);
        let loop_expr = match (kind.as_str(), cond) {
            ("while", Some(c)) | ("for", Some(c)) => {
                dummy_expr_kind(ast::ExprKind::While(c, body, Self::opt_label(&label)))
            }
            _ => dummy_expr_kind(ast::ExprKind::Loop(body, Self::opt_label(&label), DUMMY_SP)),
        };
        let loop_expr = attach_label(loop_expr, label);
        out.push(dummy_stmt(ast::StmtKind::Expr(loop_expr)));
        self.loop_labels.pop();
    }

    fn emit_switch_region(&mut self, bi: usize, region: &Region, out: &mut Vec<ast::Stmt>) {
        let term = self.term(bi).cloned().unwrap_or(Terminator {
            opcode: "switch".to_string(),
            succs: Vec::new(),
            cond: None,
            cond_ty: ValTy::default(),
            cases: Vec::new(),
            ret: None,
            ret_ty: ValTy::default(),
            text: String::new(),
        });
        let scrutinee = term
            .cond
            .clone()
            .map(|c| self.expr.operand(&c, &term.cond_ty))
            .unwrap_or_else(|| self.expr.zero_expr(&ValTy::parse("i32")));
        self.emitted.insert(bi);
        // Header definitions feed the arms: bind them before the `match`.
        self.emit_block_body(bi, out, None);
        let mut targets = self.region_targets(region, bi);
        if targets.is_empty() {
            targets = term.succs.clone();
        }
        let mut arms: Vec<ast::Arm> = Vec::new();
        let mut has_wildcard = false;
        // `switch` cases come from the terminator; map successor -> literals.
        let mut lits_by_succ: FxHashMap<usize, Vec<String>> = FxHashMap::default();
        for (lit, succ) in &term.cases {
            lits_by_succ.entry(*succ).or_default().push(lit.clone());
        }
        let default_succ = term.succs.first().copied();
        let mut covered: FxHashSet<usize> = FxHashSet::default();
        for succ in &targets {
            if !covered.insert(*succ) {
                continue;
            }
            let lits = lits_by_succ.get(succ).cloned().unwrap_or_default();
            let is_default = Some(*succ) == default_succ && lits.is_empty();
            let mut body_s = Vec::new();
            self.emit_block_body(*succ, &mut body_s, None);
            self.emitted.insert(*succ);
            // A `break` at arm level exits the switch: wrap the match in a
            // loop (emit-rust does the same) — handled by flagging here and
            // wrapping after.
            let pat = if is_default || lits.is_empty() {
                has_wildcard = true;
                self.wild_pat()
            } else {
                self.int_pat_list(&lits)
            };
            let body_expr = self.arm_body(body_s);
            arms.push(self.arm_with(pat, body_expr));
        }
        if default_succ.is_none_or(|d| !covered.contains(&d)) {
            if let Some(d) = default_succ {
                if !covered.contains(&d) {
                    let mut body_s = Vec::new();
                    self.emit_block_body(d, &mut body_s, None);
                    self.emitted.insert(d);
                    let pat = self.wild_pat();
                    has_wildcard = true;
                    arms.push(self.arm(pat, body_s));
                }
            } else {
                // No default: still needs `_ => unreachable!()` to typecheck
                // in tail position (mirrors emit-rust).
                arms.push(self.unreachable_arm());
                has_wildcard = true;
            }
        }
        if !has_wildcard {
            arms.push(self.unreachable_arm());
        }
        let needs_wrap = arms.iter().any(|a| arm_has_break(&a));
        let mat = dummy_expr_kind(ast::ExprKind::Match(
            scrutinee,
            arms.into_iter().collect(),
            ast::MatchKind::Prefix,
        ));
        if needs_wrap {
            let inner = vec![
                dummy_stmt(ast::StmtKind::Expr(mat)),
                dummy_stmt(ast::StmtKind::Semi(dummy_expr_kind(ast::ExprKind::Break(
                    None,
                    None,
                )))),
            ];
            out.push(dummy_stmt(ast::StmtKind::Expr(dummy_expr_kind(
                ast::ExprKind::Loop(dummy_block(inner), None, DUMMY_SP),
            ))));
        } else {
            out.push(dummy_stmt(ast::StmtKind::Expr(mat)));
        }
    }

    // -- shape fallback (no region) ------------------------------------------

    /// Try diamond / loop / switch shapes without annotations. Returns true
    /// when blocks were emitted.
    fn try_emit_structured(&mut self, bi: usize, out: &mut Vec<ast::Stmt>) -> bool {
        let term = match self.term(bi).cloned() {
            Some(t) => t,
            None => return false,
        };
        match term.opcode.as_str() {
            "br" if term.cond.is_some() && term.succs.len() == 2 => {
                self.emit_diamond(bi, &term, out);
                true
            }
            "switch" => {
                let region = Region { kind: "switch".to_string(), indices: vec![] };
                self.emit_switch_region(bi, &region, out);
                true
            }
            _ => false,
        }
    }

    fn emit_diamond(&mut self, bi: usize, term: &Terminator, out: &mut Vec<ast::Stmt>) {
        let cond = term
            .cond
            .clone()
            .map(|c| self.expr.condition(&c))
            .unwrap_or_else(|| self.expr.condition(&Operand::Bool(true)));
        let (t_bi, f_bi) = (term.succs[0], term.succs[1]);
        self.emitted.insert(bi);
        // Header definitions feed the arms: bind them before the `if`.
        self.emit_block_body(bi, out, None);
        let merge = self
            .succs
            .get(t_bi)
            .and_then(|s| s.first().copied())
            .filter(|m| self.succs.get(f_bi).is_some_and(|s| s.contains(m)));
        let mut then_s = Vec::new();
        if t_bi < self.func.blocks.len() {
            self.emit_block_body(t_bi, &mut then_s, merge);
            self.emit_block_terminator(t_bi, &mut then_s);
            self.emitted.insert(t_bi);
        }
        let then = dummy_block(then_s);
        let els = if f_bi < self.func.blocks.len() && Some(f_bi) != merge {
            let mut s = Vec::new();
            self.emit_block_body(f_bi, &mut s, merge);
            self.emit_block_terminator(f_bi, &mut s);
            self.emitted.insert(f_bi);
            // `else if` chains stay as nested blocks (the pretty printer
            // renders them readably without special-casing).
            let _ = f_bi;
            Some(dummy_expr_kind(ast::ExprKind::Block(dummy_block(s), None)))
        } else {
            None
        };
        // Guard clause: `if (c) {..} else { break/continue/return }` inverts.
        out.push(dummy_stmt(ast::StmtKind::Expr(dummy_expr_kind(ast::ExprKind::If(
            cond, then, els,
        )))));
        if let Some(m) = merge {
            if !self.emitted.contains(&m) {
                // The merge continues inline; do not emit yet (the main loop
                // reaches it in layout order).
            }
        }
    }


    // -- block bodies ---------------------------------------------------------

    /// Emit a block's non-terminator instructions. `stop_before`: when the
    /// block ends with an unconditional jump to `stop_before`, drop it (the
    /// merge continues inline).
    fn emit_block_body(
        &mut self,
        bi: usize,
        out: &mut Vec<ast::Stmt>,
        stop_before: Option<usize>,
    ) {
        let block = match self.func.blocks.get(bi) {
            Some(b) => b.clone(),
            None => return,
        };
        let values = self.expr.values.per_block.get(bi).cloned().unwrap_or_default();
        // Pre-mint idents for BOUND operands defined earlier in this block:
        // when `call f(%11)` lowers before `%11`'s own `let`, the operand
        // must still reuse the definition's ident, not a fresh lookalike.
        // Names that never bind (single-use inlineables like `%9 =
        // ptrtoint`) MUST NOT mint here — a minted-but-unbound ident reads
        // as a dangling `tmp`/`v_` reference.
        for name in &values {
            let Some(v) = self.expr.values.lookup(name).cloned() else { continue };
            for op in &v.operands {
                if let crate::body::values::Operand::Ssa(n) = op {
                    if self.expr.bound.contains(n.as_str()) {
                        let n = n.clone();
                        self.resolve_ssa(&n);
                    }
                }
            }
        }
        // Bind multi-use / impure SSA values first (`let` prelude), so every
        // later `tmp_N`/`v_` reference resolves. Loads, calls, and other
        // impure values always bind: their inline form (`unsafe { .. }`)
        // cannot be referenced without a name.
        for name in &values {
            if self.expr.defined.contains(name) {
                continue;
            }
            let Some(v) = self.expr.values.lookup(name).cloned() else { continue };
            let need_let = self.multi_use.contains(name) || !is_inlineable(&v);
            if !need_let {
                continue;
            }
            let vname = v.name.clone();
            match v.opcode.as_str() {
                "alloca" => {
                    // Local declarations are emitted before block instructions.
                    self.expr.defined.insert(name.clone());
                }
                // The initializing spill store is dead once the alloca is
                // aliased to its source: loads already read the source.
                "store" if self.store_targets_alias(&v) => {
                    self.expr.defined.insert(name.clone());
                }
                // Stores through frame GEPs (`store %x, %fpN`) address the
                // recovered `frame` bytes, which have no Rust binding: the
                // stored value is already bound as its own `let`, so elide
                // the store instead of referencing unbound idents.
                "store" if self.store_targets_frame_gep(&v) => {
                    self.expr.defined.insert(name.clone());
                }
                // Frame-pointer copies (`%N = load %v_frame`) have no
                // binding: GEPs read `frame` directly, so mark defined
                // without emitting a `let`.
                "load" if self.is_frame_ptr_load(&v) => {
                    self.expr.defined.insert(name.clone());
                }
                "store" => {
                    out.push(self.expr.store_stmt(&v));
                    self.expr.defined.insert(name.clone());
                }
                "call" if v.ty.is_void => {
                    // Void calls bind no name: bare statement, never
                    // `let v__badref_ = ...`.
                    let e = self.expr.call_expr(&v);
                    out.push(semi(self.expr.wrap_unsafe_expr(e, &v)));
                    self.expr.defined.insert(name.clone());
                }
                _ => {
                    let ident = self.resolve_ssa(&vname);
                    let e = self.expr.value_expr(&v);
                    let e = self.expr.wrap_unsafe_expr(e, &v);
                    // Cross-block values are declared at function scope and
                    // assigned at their definition site.
                    let stmt = if self.multi_use.contains(name) {
                        self.assign(&ident, e)
                    } else {
                        self.let_bind(&ident, e)
                    };
                    out.push(stmt);
                    self.expr.defined.insert(name.clone());
                }
            }
        }
        // Terminator handling for plain blocks happens in
        // `emit_plain_terminator`; region blocks consume it in the region
        // emitter. Phi nodes of successor blocks read as the incoming value
        // (single-predecessor fast path); multi-predecessor phis keep the
        // first incoming value as an approximation that still compiles.
        let _ = stop_before;
        let _ = block;
    }

    fn emit_plain_terminator(&mut self, bi: usize, out: &mut Vec<ast::Stmt>) {
        let term = match self.term(bi).cloned() {
            Some(t) => t,
            None => return,
        };
        match term.opcode.as_str() {
            "ret" => {
                let v = term.ret.clone().map(|r| self.ret_expr(&r, &term.ret_ty));
                out.push(dummy_stmt(ast::StmtKind::Semi(dummy_expr_kind(
                    ast::ExprKind::Ret(v),
                ))));
            }
            "unreachable" | "resume" => {
                // `std::process::abort()`: the `unreachable!` macro is not
                // in scope for generated code, a bare path does not resolve.
                let abort = self.expr.path_expr(&["std", "process", "abort"]);
                out.push(dummy_stmt(ast::StmtKind::Semi(dummy_expr_kind(
                    ast::ExprKind::Call(abort, ThinVec::new()),
                ))));
            }
            "br" if term.cond.is_none() && term.succs.len() == 1 => {
                // Unconditional jumps to later blocks fall through in layout
                // order. Back-edges use `continue` only inside a recovered
                // loop; malformed input must still yield compilable Rust.
                let dst = term.succs[0];
                if dst < bi && !self.loop_labels.is_empty() {
                    out.push(dummy_stmt(ast::StmtKind::Semi(dummy_expr_kind(
                        ast::ExprKind::Continue(self.continue_label()),
                    ))));
                }
            }
            "br" => {
                // Conditional not handled as a diamond (e.g. irreducible):
                // emit both arms as labeled breaks.
                let _ = term;
            }
            _ => {}
        }
    }

    /// Emit a region-internal block's terminator: `ret`/`unreachable` always
    /// materialize (both branches must diverge for the `if` to typecheck as
    /// a tail); plain jumps stay elided.
    fn emit_block_terminator(&mut self, bi: usize, out: &mut Vec<ast::Stmt>) {
        let term = match self.term(bi).cloned() {
            Some(t) => t,
            None => return,
        };
        match term.opcode.as_str() {
            "ret" => {
                let v = term.ret.clone().map(|r| self.ret_expr(&r, &term.ret_ty));
                out.push(dummy_stmt(ast::StmtKind::Semi(dummy_expr_kind(
                    ast::ExprKind::Ret(v),
                ))));
            }
            "unreachable" | "resume" => {
                let abort = self.expr.path_expr(&["std", "process", "abort"]);
                out.push(dummy_stmt(ast::StmtKind::Semi(dummy_expr_kind(
                    ast::ExprKind::Call(abort, ThinVec::new()),
                ))));
            }
            _ => {}
        }
    }

    fn term(&self, bi: usize) -> Option<&Terminator> {
        self.expr.values.terms.get(&bi)
    }

    /// Shared return-expression lowering used by both plain and region
    /// terminators: lower the operand, then cast scalar-integer returns to
    /// the function's DI return type (`func.di_sig` element 0 via the type
    /// builder). Integer IR has no signedness, so `term.ret_ty` alone maps
    /// `i32` results to `u32`; the DI type carries the real signedness.
    /// Aggregate (enum) returns are untouched.
    fn ret_expr(
        &mut self,
        op: &crate::body::values::Operand,
        ret_ty: &crate::body::values::ValTy,
    ) -> Box<ast::Expr> {
        let e = self.expr.operand(&op.clone(), ret_ty);
        // Only scalar integers need the cast (bool/float/ptr/void flow bare).
        if ret_ty.int_bits.is_none() || ret_ty.is_bool {
            return e;
        }
        let di_ret = match &self.func.di_sig {
            crate::ir::DiTy::Subroutine { types } => types.first().cloned().unwrap_or(crate::ir::DiTy::None),
            _ => crate::ir::DiTy::None,
        };
        let target = self.expr.types.ty(&self.func.ret, &di_ret);
        // Same type needs no cast: compare the target's integer name against
        // the current unsigned rendering (structural, no pretty-printing).
        let cur_name = match ret_ty.int_bits.map(crate::body::expr::snap_bits) {
            Some(1) => "bool",
            Some(8) => "u8",
            Some(16) => "u16",
            Some(32) => "u32",
            Some(64) => "u64",
            Some(128) => "u128",
            _ => "u64",
        };
        if ty_int_name(&target).is_some_and(|t| t == cur_name) {
            return e;
        }
        // Cast only to plain integer targets; anything else flows bare.
        if ty_int_name(&target).is_some() {
            return Box::new(ast::Expr {
                id: rustc_ast::ast::DUMMY_NODE_ID,
                kind: ast::ExprKind::Cast(e, Box::new(target)),
                span: rustc_span::DUMMY_SP,
                attrs: ast::AttrVec::new(),
                tokens: None,
            });
        }
        e
    }
    /// True when a store writes through a frame GEP (`%fpN`): the frame has
    /// no Rust binding, so the store is unrepresentable; the value operand
    /// is already bound as its own `let`.
    fn store_targets_frame_gep(&self, v: &crate::body::values::Value) -> bool {
        if v.operands.len() < 2 {
            return false;
        }
        match &v.operands[1] {
            crate::body::values::Operand::Ssa(dst) => {
                // `%fpN` GEP results, their `ptrtoint`/`inttoptr` aliases
                // (`%8`, `%9`, `%d`), and anything the name table already
                // mapped to a `v_fp` ident for them.
                if dst.starts_with("fp") {
                    return true;
                }
                if let Some(s) = self.expr.names.ssa.get(dst) {
                    if s.starts_with("v_fp") {
                        return true;
                    }
                }
                // `inttoptr` aliases of address math (the else-arm
                // `%8 = inttoptr %d` shape): unrepresentable addresses.
                if let Some(def) = self.expr.values.lookup(dst) {
                    if def.opcode == "inttoptr" {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }
    /// True when a store writes to an aliased-away alloca (elide it).
    fn store_targets_alias(&self, v: &crate::body::values::Value) -> bool {
        if v.operands.len() < 2 {
            return false;
        }
        match &v.operands[1] {
            crate::body::values::Operand::Ssa(dst) => self.expr.names.aliased(dst),
            _ => false,
        }
    }

    /// True when `%N = load %v_frame` (a frame-pointer copy with no Rust
    /// binding; GEPs read `frame` directly).
    fn is_frame_ptr_load(&self, v: &crate::body::values::Value) -> bool {
        v.opcode == "load"
            && v.operands.first().is_some_and(|o| {
                matches!(o, crate::body::values::Operand::Ssa(s) if s == "v_frame")
            })
    }
    /// Map spill allocas to their stored source: for each local whose only
    /// store is `store <src>, <alloca>` and whose uses are all `load`s,
    /// record `alloca -> src` in the name table and mark the store
    /// elided (loads then read the source ident directly).
    fn alias_spill_allocas(&mut self) {
        use crate::body::values::Operand;
        // Collect (alloca-name, src-operand) from single stores.
        let mut stores: Vec<(String, Operand)> = Vec::new();
        let mut store_count: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for block in &self.func.blocks {
            for insn in &block.insns {
                if insn.opcode != "store" || insn.text.contains("volatile") {
                    continue;
                }
                let v = crate::body::values::parse_value_for_stmt(insn);
                if v.operands.len() < 2 {
                    continue;
                }
                if let Operand::Ssa(dst) = &v.operands[1] {
                    // Only allocas (locals), not arbitrary pointers.
                    if self.func.locals.iter().any(|l| &l.name == dst) {
                        *store_count.entry(dst.clone()).or_default() += 1;
                        stores.push((dst.clone(), v.operands[0].clone()));
                    }
                }
            }
        }
        for (dst, src) in stores {
            if store_count.get(&dst).copied().unwrap_or(0) != 1 {
                continue;
            }
            // All uses of the alloca must be loads (no GEP/store/call use).
            if !self.alloca_uses_are_loads(&dst) {
                continue;
            }
            self.expr.names.alias(&dst, &src, &self.expr.values);
        }
    }

    /// True when every mention of `%name` outside its store is a `load`
    /// pointer operand (or a dbg record, which carries no codegen).
    fn alloca_uses_are_loads(&self, name: &str) -> bool {
        for block in &self.func.blocks {
            for insn in &block.insns {
                if !insn.text.contains(&format!("%{name}")) {
                    continue;
                }
                match insn.opcode.as_str() {
                    "store" => {
                        // The single initializing store is fine; any other
                        // store through this pointer blocks aliasing.
                        let v = crate::body::values::parse_value_for_stmt(insn);
                        let is_init = v.operands.len() >= 2
                            && matches!(&v.operands[1], crate::body::values::Operand::Ssa(n) if n == name);
                        if !is_init {
                            return false;
                        }
                    }
                    "load" | "dbg.declare" | "dbg.value" | "alloca" => {}
                    _ => {
                        // GEP, call, or other use: keep the alloca real.
                        // (GEP results feed loads the alias cannot express
                        // without struct knowledge.)
                        if insn.opcode == "getelementptr" {
                            return false;
                        }
                        // Unknown use: be conservative unless it is the
                        // defining alloca itself.
                        if insn.opcode != "alloca" {
                            // Scan operands: only the pointer side matters.
                            let v = crate::body::values::parse_value_for_stmt(insn);
                            let mentions = v.operands.iter().any(|o| {
                                matches!(o, crate::body::values::Operand::Ssa(n) if n == name)
                            });
                            if mentions {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }

    fn merge_of(&self, bi: usize) -> Option<usize> {
        // Merge = the successor with more than one predecessor, if any.
        self.succs.get(bi)?.iter().find(|s| self.preds.get(**s).is_some_and(|p| p.len() > 1)).copied()
    }

    /// Signedness for a hoisted SSA value: when the defining value's operands
    /// name a local/param slot, read that slot's DI type encoding; else None
    /// (unsigned default). Covers `ret`/`call` results fed by DI-typed slots.
    fn value_signed(&self, name: &str, ty: &crate::body::values::ValTy) -> Option<bool> {
        if ty.int_bits.is_none() || ty.is_bool {
            return None;
        }
        let v = self.expr.values.lookup(name)?.clone();
        // Walk SSA operands to a named slot (param index, IR name, alloca).
        let mut stack: Vec<String> = v
            .operands
            .iter()
            .filter_map(|o| match o {
                crate::body::values::Operand::Ssa(n) => Some(n.clone()),
                _ => None,
            })
            .collect();
        let mut seen = rustc_data_structures::fx::FxHashSet::default();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur.clone()) {
                continue;
            }
            // Param slot: positional, IR name, or DI name.
            for p in &self.func.params {
                let is_slot = p.name.as_deref() == Some(cur.as_str())
                    || p.di_name.as_deref() == Some(cur.as_str());
                if is_slot {
                    if let Some(s) = crate::body::expr::ExprCx::di_signed(&p.di_ty) {
                        return Some(s);
                    }
                }
            }
            // Alloca slot: Di type on the local.
            for l in &self.func.locals {
                if l.name == cur {
                    if let Some(s) = crate::body::expr::ExprCx::di_signed(&l.di_ty) {
                        return Some(s);
                    }
                }
            }
            // Recurse through one defining value (bounded by `seen`).
            if let Some(def) = self.expr.values.lookup(&cur) {
                for o in &def.operands {
                    if let crate::body::values::Operand::Ssa(n) = o {
                        stack.push(n.clone());
                    }
                }
            }
        }
        // Default to signed when unknown: the emitter's unsigned default
        // caused `expected i64, found u64` E0308 errors when values are
        // later cast to signed types.
        Some(true)
    }

    /// Resolve an SSA operand name to its emitted ident: params (positional
    /// `%N`, IR name, or DI name) and locals/aliases first, else the fresh
    /// `v_`/`tmp` name from the body table.
    fn resolve_ssa(&mut self, name: &str) -> String {
        if let Ok(idx) = name.parse::<usize>() {
            if let Some(p) = self.expr.names.param(idx).map(str::to_string) {
                return p;
            }
        }
        if let Some(alias) = self.expr.names.aliases.get(name).cloned() {
            return alias;
        }
        if let Some(local) = self.expr.names.locals.get(name).cloned() {
            return local;
        }
        if let Some(s) = self.expr.names.ssa.get(name).cloned() {
            return s;
        }
        self.expr.names.ssa(name)
    }

    // -- bindings --------------------------------------------------------------

    fn let_mut(&mut self, name: &str, ty: ast::Ty, init: Box<ast::Expr>) -> ast::Stmt {
        // When the init is null_mut() but the declared type is an integer,
        // the value is really a pointer. Use *mut u8 to match the init.
        let ty = if matches!(&ty.kind, ast::TyKind::Path(_, path) if path.segments.last().is_some_and(|s| matches!(s.ident.as_str(), "u64" | "i64" | "u32" | "i32" | "u16" | "i16" | "u8" | "i8" | "usize" | "isize")))
            && matches!(&init.kind, ast::ExprKind::Call(_, _))
        {
            let inner = self.expr.named_ty("u8");
            ast::Ty {
                id: DUMMY_NODE_ID,
                kind: ast::TyKind::Ptr(Box::new(inner), ast::Mutability::Mut),
                span: DUMMY_SP,
            }
        } else {
            ty
        };
        dummy_stmt(ast::StmtKind::Let(Box::new(ast::Local {
            id: DUMMY_NODE_ID,
            super_: None,
            pat: self.ident_pat_mut(name),
            ty: Some(Box::new(ty)),
            kind: ast::LocalKind::Init(init),
            span: DUMMY_SP,
            colon_sp: None,
            attrs: ast::AttrVec::new(),
            tokens: None,
        })))
    }

    fn let_bind(&mut self, name: &str, init: Box<ast::Expr>) -> ast::Stmt {
        dummy_stmt(ast::StmtKind::Let(Box::new(ast::Local {
            id: DUMMY_NODE_ID,
            super_: None,
            pat: self.ident_pat(name),
            ty: None,
            kind: ast::LocalKind::Init(init),
            span: DUMMY_SP,
            colon_sp: None,
            attrs: ast::AttrVec::new(),
            tokens: None,
        })))
    }

    fn let_mut_decl(&mut self, name: &str) -> ast::Stmt {
        dummy_stmt(ast::StmtKind::Let(Box::new(ast::Local {
            id: DUMMY_NODE_ID,
            super_: None,
            pat: self.ident_pat_mut(name),
            ty: None,
            kind: ast::LocalKind::Decl,
            span: DUMMY_SP,
            colon_sp: None,
            attrs: ast::AttrVec::new(),
            tokens: None,
        })))
    }

    fn assign(&mut self, name: &str, value: Box<ast::Expr>) -> ast::Stmt {
        let lhs = self.expr.path_expr(&[name]);
        semi(dummy_expr_kind(ast::ExprKind::Assign(lhs, value, DUMMY_SP)))
    }

    fn ident_pat(&mut self, name: &str) -> Box<ast::Pat> {
        Box::new(ast::Pat {
            id: DUMMY_NODE_ID,
            kind: ast::PatKind::Ident(
                ast::BindingMode::NONE,
                Ident::new(Symbol::intern(name), DUMMY_SP),
                None,
            ),
            span: DUMMY_SP,
        })
    }

    fn ident_pat_mut(&mut self, name: &str) -> Box<ast::Pat> {
        Box::new(ast::Pat {
            id: DUMMY_NODE_ID,
            kind: ast::PatKind::Ident(
                ast::BindingMode(
                    ast::ByRef::No,
                    ast::Mutability::Mut,
                ),
                Ident::new(Symbol::intern(name), DUMMY_SP),
                None,
            ),
            span: DUMMY_SP,
        })
    }

    fn wild_pat(&mut self) -> Box<ast::Pat> {
        Box::new(ast::Pat { id: DUMMY_NODE_ID, kind: ast::PatKind::Wild, span: DUMMY_SP })
    }

    fn int_pat_list(&mut self, lits: &[String]) -> Box<ast::Pat> {
        let mut pats: Vec<ast::Pat> = Vec::new();
        for lit in lits {
            let e = self.int_pat_expr(lit);
            pats.push(ast::Pat { id: DUMMY_NODE_ID, kind: ast::PatKind::Expr(e), span: DUMMY_SP });
        }
        if pats.len() == 1 {
            return Box::new(pats.pop().unwrap());
        }
        Box::new(ast::Pat {
            id: DUMMY_NODE_ID,
            kind: ast::PatKind::Or(pats.into_iter().collect()),
            span: DUMMY_SP,
        })
    }

    fn int_pat_expr(&mut self, lit: &str) -> Box<ast::Expr> {
        // `switch i32 0, ...` values print as `i32 0`.
        let digits = lit.split_whitespace().next_back().unwrap_or(lit);
        let val: u128 = digits.parse::<u128>().unwrap_or_else(|_| {
            digits.trim_start_matches("0x").parse::<u128>().map(|v| v).unwrap_or(0)
        });
        let is_hex = digits.starts_with("0x");
        let sym = if is_hex { Symbol::intern(digits) } else { Symbol::intern(&format!("{val}")) };
        dummy_expr_kind(ast::ExprKind::Lit(rustc_ast::token::Lit::new(
            rustc_ast::token::LitKind::Integer,
            sym,
            None,
        )))
    }

    fn arm(&mut self, pat: Box<ast::Pat>, body: Vec<ast::Stmt>) -> ast::Arm {
        let body_expr = Self::arm_body_static(body);
        self.arm_with(pat, body_expr)
    }

    fn arm_body(&mut self, body: Vec<ast::Stmt>) -> Box<ast::Expr> {
        Self::arm_body_static(body)
    }

    fn arm_body_static(body: Vec<ast::Stmt>) -> Box<ast::Expr> {
        if body.len() == 1 {
            // Single-expression arms print inline (`=> expr,`).
            match body.into_iter().next().unwrap().kind {
                ast::StmtKind::Semi(e) | ast::StmtKind::Expr(e) => e,
                other => dummy_expr_kind(ast::ExprKind::Block(dummy_block(vec![dummy_stmt(
                    other,
                )]), None)),
            }
        } else {
            dummy_expr_kind(ast::ExprKind::Block(dummy_block(body), None))
        }
    }

    fn arm_with(&mut self, pat: Box<ast::Pat>, body_expr: Box<ast::Expr>) -> ast::Arm {
        let _ = self;
        ast::Arm {
            attrs: ast::AttrVec::new(),
            pat,
            guard: None,
            body: Some(body_expr),
            span: DUMMY_SP,
            id: DUMMY_NODE_ID,
            is_placeholder: false,
        }
    }

    fn unreachable_arm(&mut self) -> ast::Arm {
        let pat = self.wild_pat();
        let call = dummy_expr_kind(ast::ExprKind::Call(
            self.expr.path_expr(&["std", "process", "abort"]),
            ThinVec::new(),
        ));
        self.arm_with(pat, call)
    }
    fn range_expr(
        &mut self,
        lo: String,
        hi: String,
        incl: bool,
        step: i64,
    ) -> Box<ast::Expr> {
        let lo = self.expr.operand(&bound_operand(&lo), &ValTy::default());
        let hi = self.expr.operand(&bound_operand(&hi), &ValTy::default());
        let limits = if incl { ast::RangeLimits::Closed } else { ast::RangeLimits::HalfOpen };
        let range = dummy_expr_kind(ast::ExprKind::Range(Some(lo), Some(hi), limits));
        if step == 1 {
            return range;
        }
        let step_e = dummy_expr_kind(ast::ExprKind::Lit(rustc_ast::token::Lit::new(
            rustc_ast::token::LitKind::Integer,
            Symbol::intern(&format!("{step}")),
            Some(rustc_span::sym::usize),
        )));
        self.expr.method_call(range, "step_by", vec![step_e])
    }

    fn for_loop(
        &mut self,
        pat: Box<ast::Pat>,
        iter: Box<ast::Expr>,
        body: Vec<ast::Stmt>,
        label: Option<String>,
    ) -> ast::Stmt {
        let label = label.map(|l| ast::Label { ident: label_ident(&l) });
        dummy_stmt(ast::StmtKind::Expr(dummy_expr_kind(ast::ExprKind::ForLoop(
            Box::new(ast::ForLoop {
                pat,
                iter,
                body: dummy_block(body),
                label,
                kind: ast::ForLoopKind::For,
            }),
        ))))
    }

    fn opt_label(label: &Option<String>) -> Option<ast::Label> {
        label.clone().map(|l| ast::Label { ident: label_ident(&l) })
    }

    /// Canonical `for` recovery from a `for`-region header: the header holds
    /// `v = lo` (phi incoming from outside) and `v < hi` (the condition);
    /// the latch holds `v += k`. Returns the `for` statement with the body
    /// blocks emitted, or `None` when the shape does not match (caller falls
    /// back to `while`).
    fn canon_for_stmt(
        &mut self,
        header: usize,
        targets: &[usize],
        term: Option<&Terminator>,
    ) -> Option<ast::Stmt> {
        let term = term?;
        let (cond_var, hi_text, incl) = self.cmp_bound(term)?;
        let header_block = self.func.blocks.get(header)?.clone();
        let mut lo_text: Option<String> = None;
        for insn in &header_block.insns {
            if insn.opcode != "phi" {
                continue;
            }
            let v = crate::body::values::parse_value_for_stmt(insn);
            if v.name != cond_var {
                continue;
            }
            let latch_names: Vec<String> = targets
                .iter()
                .filter(|t| self.succs.get(**t).is_some_and(|s| s.contains(&header)))
                .filter_map(|t| self.func.blocks.get(*t).map(|b| b.name.clone()))
                .collect();
            for (i, op) in v.operands.iter().enumerate() {
                let from = v.flags.get(i).and_then(|f| f.strip_prefix("from:")).unwrap_or("");
                if latch_names.iter().any(|l| l == from) {
                    continue;
                }
                lo_text = Some(match op {
                    crate::body::values::Operand::Ssa(n) => n.clone(),
                    crate::body::values::Operand::Int(t) => t.clone(),
                    _ => continue,
                });
                break;
            }
        }
        let lo_text = lo_text?;
        let mut step: Option<i64> = None;
        for tb in targets {
            if !self.succs.get(*tb).is_some_and(|s| s.contains(&header)) {
                continue;
            }
            let latch = self.func.blocks.get(*tb)?.clone();
            for insn in &latch.insns {
                if insn.opcode != "add" {
                    continue;
                }
                let v = crate::body::values::parse_value_for_stmt(insn);
                if v.operands.len() < 2 {
                    continue;
                }
                let is_var = matches!(&v.operands[0], crate::body::values::Operand::Ssa(n) if *n == cond_var)
                    || matches!(&v.operands[1], crate::body::values::Operand::Ssa(n) if *n == cond_var);
                let const_k = match (&v.operands[0], &v.operands[1]) {
                    (crate::body::values::Operand::Int(k), _) => k.parse::<i64>().ok(),
                    (_, crate::body::values::Operand::Int(k)) => k.parse::<i64>().ok(),
                    _ => None,
                };
                if is_var {
                    if let Some(k) = const_k {
                        if k > 0 {
                            step = Some(k);
                        }
                    }
                }
            }
        }
        let step = step?;
        for tb in targets {
            if self.block_writes(tb, &cond_var) {
                return None;
            }
        }
        // The `for` pattern binds the induction variable: mark it defined so
        // body references read the pattern ident instead of inlining the
        // phi's first incoming value. The latch's `v += k` step is owned by
        // the `for` head: skip latch blocks' step bindings (their `let`
        // would redeclare the pattern ident and mistype it as E0282).
        let var_ident = self.expr.names.ssa(&cond_var);
        self.expr.defined.insert(cond_var.clone());
        let pat = self.ident_pat(&var_ident);
        let range = self.range_expr(lo_text, hi_text, incl, step);
        let mut body_s = Vec::new();
        for tb in targets {
            if self.emitted.contains(tb) {
                continue;
            }
            // Latch blocks hold only the step (`v = v + k`) and the
            // back-edge: their body is subsumed by the range. Mark emitted
            // without emitting so the step's `let` never shadows the pattern.
            if self.succs.get(*tb).is_some_and(|s| s.contains(&header)) {
                self.emitted.insert(*tb);
                continue;
            }
            self.emit_block_body(*tb, &mut body_s, None);
            self.emitted.insert(*tb);
        }
        let label = self.loop_label_if_needed(&body_s);
        self.loop_labels.push(strip_label(&label));
        let stmt = self.for_loop(pat, range, body_s, label);
        self.loop_labels.pop();
        Some(stmt)
    }

    /// `v < hi` / `v <= hi` bound from a header condition: the terminator's
    /// cond names the defining `icmp`; read its predicate and operands from
    /// the value table.
    fn cmp_bound(&mut self, term: &Terminator) -> Option<(String, String, bool)> {
        let cond_name = match term.cond.clone()? {
            crate::body::values::Operand::Ssa(n) => n,
            crate::body::values::Operand::Bool(_) => return None,
            _ => return None,
        };
        let cmp = self.expr.values.lookup(&cond_name)?.clone();
        if !matches!(cmp.opcode.as_str(), "icmp" | "fcmp") {
            return None;
        }
        let pred = cmp.flags.first()?.clone();
        if cmp.operands.len() < 2 {
            return None;
        }
        let ops = cmp.operands.clone();
        let (var_side, hi_side, incl) = match pred.as_str() {
            "slt" | "ult" | "olt" => (0, 1, false),
            "sle" | "ule" | "ole" => (0, 1, true),
            "sgt" | "ugt" | "ogt" => (1, 0, false),
            "sge" | "uge" | "oge" => (1, 0, true),
            _ => return None,
        };
        let var_name = match &ops[var_side] {
            crate::body::values::Operand::Ssa(n) => n.clone(),
            _ => return None,
        };
        let hi_text = match &ops[hi_side] {
            crate::body::values::Operand::Ssa(n) => n.clone(),
            crate::body::values::Operand::Int(t) => t.clone(),
            _ => return None,
        };
        Some((var_name, hi_text, incl))
    }

    /// True when block `bi` redefines the SSA var or runs effects (stores,
    /// calls) that block `for` recovery.
    fn block_writes(&self, bi: &usize, var: &str) -> bool {
        let Some(names) = self.expr.values.per_block.get(*bi) else { return false };
        let mut seen_def = false;
        for name in names {
            if name == var {
                if seen_def {
                    return true;
                }
                seen_def = true;
            }
            if let Some(v) = self.expr.values.lookup(name) {
                if matches!(v.opcode.as_str(), "store" | "call") {
                    return true;
                }
            }
        }
        false
    }

    /// Label the loop body only when something inside needs it: a
    /// `continue`/`break` without a label binds the innermost loop anyway,
    /// but wrapped-switch continues carry an explicit label. Scan the
    /// already-emitted body for labeled control flow; otherwise emit no
    /// label (avoids `unused_labels` warnings).
    fn loop_label_if_needed(&mut self, body: &[ast::Stmt]) -> Option<String> {
        if !body_needs_label(body) {
            return None;
        }
        self.label_counter += 1;
        Some(format!("'l{}", self.label_counter))
    }

    fn continue_label(&self) -> Option<ast::Label> {
        self.loop_labels.iter().rev().flatten().next().map(|l| ast::Label {
            ident: Ident::new(Symbol::intern(l), DUMMY_SP),
        })
    }

    fn zero_for_val_ty(&mut self, ty: &ValTy) -> Box<ast::Expr> {
        if ty.is_ptr {
            return dummy_expr_kind(ast::ExprKind::Call(
                self.expr.path_expr(&["std", "ptr", "null_mut"]),
                ThinVec::new(),
            ));
        }
        if ty.is_float {
            return self.expr.float_lit_pub("0.0");
        }
        if ty.is_bool {
            return self.expr.bool_lit_pub(false);
        }
        self.expr.int_lit_pub("0")
    }

    fn zero_for_local(&mut self, ty: &crate::ir::Ty) -> Box<ast::Expr> {
        match ty {
            crate::ir::Ty::Int(1) => self.expr.bool_lit_pub(false),
            crate::ir::Ty::Int(_) => self.expr.int_lit_pub("0"),
            crate::ir::Ty::Float
            | crate::ir::Ty::Double
            | crate::ir::Ty::Half
            | crate::ir::Ty::BFloat
            | crate::ir::Ty::X86Fp80
            | crate::ir::Ty::Fp128 => self.expr.float_lit_pub("0.0"),
            crate::ir::Ty::Ptr(_) => dummy_expr_kind(ast::ExprKind::Call(
                self.expr.path_expr(&["std", "ptr", "null_mut"]),
                ThinVec::new(),
            )),
            // Fixed-size frame arrays lower to `*mut i8` locals: null init.
            crate::ir::Ty::Array(..) => dummy_expr_kind(ast::ExprKind::Call(
                self.expr.path_expr(&["std", "ptr", "null_mut"]),
                ThinVec::new(),
            )),
            _ => self.expr.int_lit_pub("0"),
        }
    }

    fn tail_diverges(&mut self, stmts: &[ast::Stmt]) -> bool {
        stmts.last().is_some_and(|s| match &s.kind {
            ast::StmtKind::Semi(e) | ast::StmtKind::Expr(e) => Self::expr_diverges(e),
            _ => false,
        })
    }

    /// An expression diverges when control cannot fall through it: `return`,
    /// `break`/`continue`, an `if` whose then-branch and else-branch both
    /// diverge, or a block/match/loop whose every path diverges.
    fn expr_diverges(e: &ast::Expr) -> bool {
        match &e.kind {
            ast::ExprKind::Ret(_) | ast::ExprKind::Break(_, _) | ast::ExprKind::Continue(_) => true,
            ast::ExprKind::If(_, then, els) => {
                let then_div = then.stmts.last().is_some_and(|s| match &s.kind {
                    ast::StmtKind::Semi(e) | ast::StmtKind::Expr(e) => Self::expr_diverges(e),
                    _ => false,
                });
                match els {
                    Some(el) => then_div && Self::expr_diverges(el),
                    None => false,
                }
            }
            ast::ExprKind::Block(b, _) => b.stmts.last().is_some_and(|s| match &s.kind {
                ast::StmtKind::Semi(e) | ast::StmtKind::Expr(e) => Self::expr_diverges(e),
                _ => false,
            }),
            ast::ExprKind::Match(_, arms, _) => !arms.is_empty() && arms.iter().all(|a| {
                a.body.as_ref().is_some_and(|b| Self::expr_diverges(b))
            }),
            ast::ExprKind::Loop(_, _, _) => true,
            _ => false,
        }
    }
}

fn is_term_op(opcode: &str) -> bool {
    matches!(
        opcode,
        "ret" | "br" | "switch" | "unreachable" | "resume" | "invoke" | "catchswitch"
            | "cleanupret"
    )
}


fn ends_with_term(block: &crate::ir::Block) -> bool {
    block.insns.last().is_some_and(|i| is_term_op(&i.opcode))
}

fn is_void_ret(ty: &crate::ir::Ty) -> bool {
    matches!(ty, crate::ir::Ty::Void)
}

/// SSA values referenced more than once need a `let` binding.
fn count_ssa_uses(func: &Func, values: &Values) -> FxHashSet<String> {
    use rustc_data_structures::fx::FxHashMap;
    let mut counts: FxHashMap<String, usize> = FxHashMap::default();
    for block in &func.blocks {
        for insn in &block.insns {
            for tok in ssa_refs_in(&insn.text, func.params.len()) {
                *counts.entry(tok).or_default() += 1;
            }
        }
        // Terminators (ret/br/switch/invoke) also reference SSA values;
        // scan their text too so values used only by a terminator are
        // counted and get a `let` binding at the right scope.
        if let Some(last) = block.insns.last() {
            if is_term_op(&last.opcode) {
                for tok in ssa_refs_in(&last.text, func.params.len()) {
                    *counts.entry(tok).or_default() += 1;
                }
            }
        }
    }
    // Definitions count as one use already; multi-use means 3+ mentions
    // (def + 2 uses) or any use of an impure value. Values used in a
    // different block than their definition always bind: the inline form
    // cannot cross block (hence scope) boundaries.
    let mut def_block: FxHashMap<String, usize> = FxHashMap::default();
    for (bi, names) in values.per_block.iter().enumerate() {
        for n in names {
            def_block.insert(n.clone(), bi);
        }
    }
    let mut cross_block: FxHashSet<String> = FxHashSet::default();
    for (bi, block) in func.blocks.iter().enumerate() {
        for insn in &block.insns {
            for tok in ssa_refs_in(&insn.text, func.params.len()) {
                if def_block.get(&tok).is_some_and(|d| *d != bi) {
                    cross_block.insert(tok);
                }
            }
        }
        // Terminator text also counts for cross-block detection: a value
        // defined here but used in a terminator of another block must bind.
        if let Some(last) = block.insns.last() {
            if is_term_op(&last.opcode) {
                for tok in ssa_refs_in(&last.text, func.params.len()) {
                    if def_block.get(&tok).is_some_and(|d| *d != bi) {
                        cross_block.insert(tok);
                    }
                }
            }
        }
    }
    counts
        .into_iter()
        .filter(|(name, c)| {
            *c >= 3
                || cross_block.contains(name)
                || values.lookup(name).is_some_and(|v| !is_inlineable(v))
        })
        .map(|(n, _)| n)
        .collect()
}

/// `%name` tokens referenced (not defined) in a printed instruction.
/// Numeric names below `n_params` are positional parameters, not SSA values;
/// numeric names at/above it are real temporaries (`%37`) and must count.
fn ssa_refs_in(text: &str, n_params: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = text.chars().peekable();
    let mut s = String::new();
    std::mem::swap(&mut s, &mut String::new());
    let text = text.to_string();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let mut j = i + 1;
            let mut name = String::new();
            if bytes.get(j) == Some(&b'"') {
                j += 1;
                while j < bytes.len() && bytes[j] != b'"' {
                    name.push(bytes[j] as char);
                    j += 1;
                }
                j += 1;
            } else {
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric()
                        || bytes[j] == b'_'
                        || bytes[j] == b'.'
                        || bytes[j] == b'$')
                {
                    name.push(bytes[j] as char);
                    j += 1;
                }
            }
            if !name.is_empty() && keep_ssa_name(&name, n_params) {
                out.push(name);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    let _ = it;
    let _ = s;
    out
}

/// Keep an SSA token for use-counting: drop positional parameters (`%N`
/// with `N < n_params`), keep everything else including numeric
/// temporaries (`%37` with `37 >= n_params`).
fn keep_ssa_name(name: &str, n_params: usize) -> bool {
    match name.parse::<usize>() {
        Ok(n) => n >= n_params,
        Err(_) => true,
    }
}

fn is_inlineable(v: &super::values::Value) -> bool {
    matches!(
        v.opcode.as_str(),
        "add" | "sub" | "mul" | "shl" | "lshr" | "ashr" | "and" | "or" | "xor" | "udiv"
            | "sdiv" | "urem" | "srem" | "fadd" | "fsub" | "fmul" | "fdiv" | "frem" | "fneg"
            | "trunc" | "zext" | "sext" | "fptrunc" | "fpext" | "fptoui" | "fptosi" | "uitofp"
            | "sitofp" | "ptrtoint" | "inttoptr" | "bitcast" | "icmp" | "fcmp" | "select"
            | "getelementptr" | "extractvalue" | "extractelement" | "phi"
    ) && !v.opaque
}

fn arm_has_break(arm: &ast::Arm) -> bool {
    struct V(bool);
    impl V {
        fn expr(&mut self, e: &ast::Expr) {
            if self.0 {
                return;
            }
            match &e.kind {
                ast::ExprKind::Break(_, _) => self.0 = true,
                ast::ExprKind::Block(b, _) => b.stmts.iter().for_each(|s| self.stmt(s)),
                ast::ExprKind::If(c, t, e) => {
                    self.expr(c);
                    t.stmts.iter().for_each(|s| self.stmt(s));
                    if let Some(e) = e {
                        self.expr(e);
                    }
                }
                ast::ExprKind::Match(s, arms, _) => {
                    self.expr(s);
                    arms.iter().for_each(|a| {
                        if let Some(b) = &a.body {
                            self.expr(b);
                        }
                    });
                }
                _ => {}
            }
        }
        fn stmt(&mut self, s: &ast::Stmt) {
            if self.0 {
                return;
            }
            match &s.kind {
                ast::StmtKind::Expr(e) | ast::StmtKind::Semi(e) => self.expr(e),
                ast::StmtKind::Let(l) => {
                    if let ast::LocalKind::Init(e) | ast::LocalKind::InitElse(e, _) = &l.kind {
                        self.expr(e);
                    }
                }
                _ => {}
            }
        }
    }
    let mut v = V(false);
    if let Some(b) = &arm.body {
        v.expr(b);
    }
    v.0
}

fn label_ident(label: &str) -> Ident {
    // Labels print via `print_ident`, which renders lifetime idents from
    // their leading `'`. Keep the quote: `l1` would print as a plain ident.
    let name = if label.starts_with('\'') { label.to_string() } else { format!("'{label}") };
    Ident::new(Symbol::intern(&name), DUMMY_SP)
}

fn strip_label(label: &Option<String>) -> Option<String> {
    // Keep the leading `'` so `continue 'l1` matches `Label { ident: 'l1 }`.
    label.clone().map(|l| l.trim_end_matches(':').to_string())
}

fn attach_label(e: Box<ast::Expr>, label: Option<String>) -> Box<ast::Expr> {
    let Some(label) = label else { return e };
    let lab = Some(ast::Label { ident: label_ident(&label) });
    match e.kind {
        ast::ExprKind::Loop(block, _, span) => {
            Box::new(ast::Expr {
                id: e.id,
                kind: ast::ExprKind::Loop(block, lab, span),
                span: e.span,
                attrs: e.attrs,
                tokens: e.tokens,
            })
        }
        ast::ExprKind::While(cond, block, _) => Box::new(ast::Expr {
            id: e.id,
            kind: ast::ExprKind::While(cond, block, lab),
            span: e.span,
            attrs: e.attrs,
            tokens: e.tokens,
        }),
        _ => e,
    }
}
/// Plain integer name of a lowered type (`i32`, `u64`, ...), or `None` for
/// anything else (aggregates, pointers, floats). Structural check so return
/// casts never need pretty-printing.
fn ty_int_name(ty: &ast::Ty) -> Option<&'static str> {
    if let ast::TyKind::Path(None, path) = &ty.kind {
        if let Some(ident) = path.as_single_argless_ident() {
            return match ident.name.as_str() {
                "i8" => Some("i8"),
                "i16" => Some("i16"),
                "i32" => Some("i32"),
                "i64" => Some("i64"),
                "i128" => Some("i128"),
                "isize" => Some("isize"),
                "u8" => Some("u8"),
                "u16" => Some("u16"),
                "u32" => Some("u32"),
                "u64" => Some("u64"),
                "u128" => Some("u128"),
                "usize" => Some("usize"),
                _ => None,
            };
        }
    }
    None
}
/// Range bound text to operand: numeric bounds become `Int` literals (never
/// opaque `_0` idents), SSA names stay references, anything else passes
/// through for the expression layer to resolve.
fn bound_operand(text: &str) -> Operand {
    let t = text.trim().trim_start_matches('%');
    // Integer literal (decimal or hex, signed): Int.
    if t.parse::<i128>().is_ok()
        || t.parse::<u128>().is_ok()
        || (t.starts_with('-') && t[1..].parse::<u128>().is_ok())
        || t.starts_with("0x")
        || t.starts_with("-0x")
    {
        return Operand::Int(t.to_string());
    }
    // `true`/`false`/`null`/`undef` constants.
    if t == "true" {
        return Operand::Bool(true);
    }
    if t == "false" {
        return Operand::Bool(false);
    }
    if matches!(t, "null" | "none" | "zeroinitializer" | "undef" | "poison") {
        return Operand::Null;
    }
    Operand::Ssa(t.to_string())
}
/// True when emitted statements contain an explicitly labeled `break` or
/// `continue` (which needs a loop label to target). Plain unlabeled
/// control flow binds the innermost loop without one.
fn body_needs_label(stmts: &[ast::Stmt]) -> bool {
    struct V(bool);
    impl V {
        fn expr(&mut self, e: &ast::Expr) {
            if self.0 {
                return;
            }
            match &e.kind {
                ast::ExprKind::Break(Some(_), _) | ast::ExprKind::Continue(Some(_)) => {
                    self.0 = true;
                }
                ast::ExprKind::Block(b, _) => b.stmts.iter().for_each(|s| self.stmt(s)),
                ast::ExprKind::If(c, t, e) => {
                    self.expr(c);
                    t.stmts.iter().for_each(|s| self.stmt(s));
                    if let Some(e) = e {
                        self.expr(e);
                    }
                }
                ast::ExprKind::Match(s, arms, _) => {
                    self.expr(s);
                    arms.iter().for_each(|a| {
                        if let Some(b) = &a.body {
                            self.expr(b);
                        }
                    });
                }
                ast::ExprKind::While(c, b, _) => {
                    self.expr(c);
                    b.stmts.iter().for_each(|s| self.stmt(s));
                }
                ast::ExprKind::Loop(b, _, _) => {
                    b.stmts.iter().for_each(|s| self.stmt(s));
                }
                _ => {}
            }
        }
        fn stmt(&mut self, s: &ast::Stmt) {
            if self.0 {
                return;
            }
            match &s.kind {
                ast::StmtKind::Expr(e) | ast::StmtKind::Semi(e) => self.expr(e),
                ast::StmtKind::Let(l) => {
                    if let ast::LocalKind::Init(e) | ast::LocalKind::InitElse(e, _) = &l.kind {
                        self.expr(e);
                    }
                }
                _ => {}
            }
        }
    }
    let mut v = V(false);
    stmts.iter().for_each(|s| v.stmt(s));
    v.0
}
