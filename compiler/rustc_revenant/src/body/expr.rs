//! SSA value -> `rustc_ast` expression lowering (ports `crates/emit-rust`).
//!
//! Rules carried over:
//! - integer `+`/`-`/`*` render as `wrapping_*` method calls so fixed-width
//!   arithmetic wraps like the machine code;
//! - integer conditions coerce with `!= 0`;
//! - raw-pointer derefs, stores, indirect calls and foreign calls sit inside
//!   `unsafe` blocks;
//! - pointer arithmetic renders as `wrapping_add`/`wrapping_sub` with
//!   `as usize` offsets;
//! - negative literals against unsigned siblings render masked.

use rustc_data_structures::fx::{FxHashMap, FxHashSet};

use rustc_ast::ast::{self, DUMMY_NODE_ID};
use rustc_ast::token;
use rustc_span::{DUMMY_SP, Ident, Symbol, kw, sym};
use thin_vec::ThinVec;

use crate::ir::{Func, Insn};
use crate::traits::TypeBuilder;

use super::values::{Operand, ValTy, Value, Values, parse_typed_operand, parse_value_for_stmt};
use super::{dummy_block, dummy_expr_kind, dummy_stmt};

/// Names the body assigns to SSA values, params and locals.
pub(crate) struct Names {
    /// SSA name (without `%`) -> emitted ident.
    pub(crate) ssa: FxHashMap<String, String>,
    /// param index -> emitted ident.
    pub(crate) params: Vec<String>,
    /// local (alloca) name -> emitted ident.
    pub(crate) locals: FxHashMap<String, String>,
    /// alloca name -> source ident it aliases (`store <src>, <alloca>` with
    /// only loads otherwise; set by the flow pass before lowering).
    pub(crate) aliases: FxHashMap<String, String>,
    taken: FxHashSet<String>,
}

impl Names {
    pub(crate) fn new(func: &Func) -> Names {
        let mut n = Names {
            ssa: FxHashMap::default(),
            params: Vec::new(),
            locals: FxHashMap::default(),
            aliases: FxHashMap::default(),
            taken: FxHashSet::default(),
        };
        for (i, p) in func.params.iter().enumerate() {
            // Canonical `argN`, matching the signature the lowering core
            // emits: positional `%N` and IR-name operands resolve to it.
            let base = format!("arg{i}");
            let fresh = n.fresh(&base);
            // Map both the positional `%<i>` reference and the LLVM IR name
            // (when present) to the same emitted ident, so `%x` operands in
            // the body resolve to the `fn` parameter instead of a fresh `v_`.
            n.ssa.insert(format!("{i}"), fresh.clone());
            if let Some(ir_name) = p.name.as_deref() {
                n.ssa.insert(ir_name.to_string(), fresh.clone());
            }
            if let Some(di_name) = p.di_name.as_deref() {
                n.ssa.insert(di_name.to_string(), fresh.clone());
            }
            n.params.push(fresh);
            let _ = p;
        }
        for l in &func.locals {
            // When the alloca's DI name matches a parameter's name, the slot
            // is the-debug-info spelling of that parameter (`%self` local
            // with DI name `p` for param `%p`): map the alloca SSA name to
            // the existing parameter ident, no duplicate local.
            if let Some(di) = l.di_name.as_deref() {
                // Compare raw DI names (not sanitized idents): params lower
                // as `a1`/`a2` when nameless, so sanitized comparison misses
                // (`p` vs `a1`). Raw match on `p`/`a`/`this` is exact.
                let mut matched: Option<String> = None;
                for (i, p) in func.params.iter().enumerate() {
                    let raw_matches = p.di_name.as_deref() == Some(di)
                        || p.name.as_deref() == Some(di);
                    if raw_matches {
                        matched = n.params.get(i).cloned();
                        break;
                    }
                }
                if let Some(param_ident) = matched {
                    n.ssa.insert(l.name.clone(), param_ident.clone());
                    n.aliases.insert(l.name.clone(), param_ident);
                    continue;
                }
            }
            let base = l
                .di_name
                .as_deref()
                .map(sanitize_owned)
                .filter(|s| !s.is_empty() && s != "_")
                .unwrap_or_else(|| sanitize_owned(&l.name));
            let base = if base.is_empty() { "v".to_string() } else { base };
            let fresh = n.fresh(&base);
            n.locals.insert(l.name.clone(), fresh);
        }
        n
    }

    pub(crate) fn fresh(&mut self, base: &str) -> String {
        let mut base = sanitize_owned(base);
        if base.is_empty() {
            base = "v".to_string();
        }
        // Keywords get a trailing underscore (matches lower::sanitize_ident).
        if is_keyword(&base) {
            base.push('_');
        }
        if !self.taken.contains(&base) {
            self.taken.insert(base.clone());
            return base;
        }
        let mut i = 1u32;
        loop {
            let cand = format!("{base}_{i}");
            if !self.taken.contains(&cand) {
                self.taken.insert(cand.clone());
                return cand;
            }
            i += 1;
        }
    }

    /// Emitted ident for an SSA value, allocating `v_<name>` on first use.
    pub(crate) fn ssa(&mut self, name: &str) -> String {
        if name.starts_with("__rv_") {
            return self.fresh("tmp");
        }
        if let Some(s) = self.ssa.get(name) {
            return s.clone();
        }
        // Numeric/empty names cannot become idents directly: give them a
        // numbered temporary instead of `v_0` (which collides with the
        // positional-param mapping).
        let base = sanitize_owned(name);
        let s = if name.parse::<u64>().is_ok() || base.trim_matches('_').is_empty() {
            self.fresh("tmp")
        } else {
            self.fresh(&format!("v_{base}"))
        };
        self.ssa.insert(name.to_string(), s.clone());
        s
    }

    pub(crate) fn param(&self, idx: usize) -> Option<&str> {
        self.params.get(idx).map(String::as_str)
    }

    /// Record that alloca `%dst` is just a spill of `src`: resolve `%dst`
    /// (and its local ident, when present) to the source's emitted ident.
    /// Only SSA/positional sources become aliases; anything else keeps the
    /// alloca real.
    pub(crate) fn alias(
        &mut self,
        dst: &str,
        src: &crate::body::values::Operand,
        values: &Values,
    ) {
        let _ = values;
        let src_ident = match src {
            crate::body::values::Operand::Ssa(n) => {
                // Locals and existing bindings win over minting: the frame
                // array `%frame` is itself a local, so aliasing `%v_frame`
                // to it must produce `frame`, never a fresh `v_frame_1`
                // that no `let` will ever bind.
                if let Some(s) = self.aliases.get(n) {
                    s.clone()
                } else if let Some(s) = self.locals.get(n) {
                    s.clone()
                } else if let Some(s) = self.ssa.get(n) {
                    s.clone()
                } else if let Ok(idx) = n.parse::<usize>() {
                    if let Some(p) = self.param(idx).map(str::to_string) {
                        p
                    } else {
                        return;
                    }
                } else {
                    self.ssa(n)
                }
            }
            _ => return,
        };
        self.ssa.insert(dst.to_string(), src_ident.clone());
        if let Some(local) = self.locals.get(dst).cloned() {
            self.ssa.insert(local, src_ident);
        }
    }

    /// True when the alloca was aliased away (no storage to emit).
    pub(crate) fn aliased(&self, alloca: &str) -> bool {
        self.aliases.contains_key(alloca)
    }
}

pub(crate) fn sanitize_owned(s: &str) -> String {
    let mut o: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if o.is_empty() {
        o = "_".to_string();
    }
    if o.starts_with(|c: char| c.is_ascii_digit()) {
        o.insert(0, '_');
    }
    o
}


fn is_keyword(s: &str) -> bool {
    matches!(
        s,
        "as" | "async" | "await" | "break" | "const" | "continue" | "crate" | "dyn" | "else"
            | "enum" | "extern" | "false" | "fn" | "for" | "if" | "impl" | "in" | "let"
            | "loop" | "match" | "mod" | "move" | "mut" | "pub" | "ref" | "return" | "self"
            | "Self" | "static" | "struct" | "super" | "trait" | "true" | "try" | "type"
            | "unsafe" | "use" | "where" | "while" | "yield" | "gen"
    )
}

/// Expression lowering context. `types` provides `let` types; integer type
/// knowledge comes from the parsed operand types in [`Values`].
pub(crate) struct ExprCx<'a> {
    pub(crate) values: Values,
    pub(crate) names: Names,
    pub(crate) types: &'a mut dyn TypeBuilder,
    /// Extern callee names seen so far (drives `unsafe` for foreign calls).
    pub(crate) externs: FxHashSet<String>,
    /// Normalized enum item name from the function's return DI composite
    /// (e.g. `Result_i64__i64_`); `insertvalue` tags build its variants.
    pub(crate) enum_ret: Option<String>,
    /// SSA names whose `let` statement has already been emitted. Owned here
    /// (not in the flow pass) so `ssa_ref` can tell a real binding from a
    /// speculative mint.
    pub(crate) defined: FxHashSet<String>,
    /// SSA names the flow pass binds with `let` (multi-use or impure).
    /// Filled by the flow pass before lowering.
    pub(crate) bound: FxHashSet<String>,
    cache: FxHashMap<String, ast::ExprKind>,
    active: FxHashSet<String>,
    /// IR storage types for alloca-backed names, used to coerce stores to the
    /// binding type when LLVM writes through an opaque pointer.
    local_tys: FxHashMap<String, (crate::ir::Ty, crate::ir::DiTy)>,
}

impl<'a> ExprCx<'a> {
    pub(crate) fn for_func(func: &Func, types: &'a mut dyn TypeBuilder) -> ExprCx<'a> {
        let mut externs = FxHashSet::default();
        for b in &func.blocks {
            for insn in &b.insns {
                if matches!(insn.opcode.as_str(), "call" | "invoke") {
                    let t = insn.text.trim();
                    if let Some(at) = t.find('@') {
                        let name: String = t[at + 1..]
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.')
                            .collect();
                        if !name.is_empty() && !name.starts_with("llvm.") {
                            externs.insert(sanitize_owned(&name));
                        }
                    }
                }
            }
        }
        ExprCx {
            values: Values::build(func),
            names: Names::new(func),
            types,
            externs,
            enum_ret: enum_ret_of(func),
            defined: FxHashSet::default(),
            bound: FxHashSet::default(),
            cache: FxHashMap::default(),
            active: FxHashSet::default(),
            local_tys: func
                .locals
                .iter()
                .map(|l| (l.name.clone(), (l.ty.clone(), l.di_ty.clone())))
                .collect(),
        }
    }

    pub(crate) fn standalone(types: &'a mut dyn TypeBuilder) -> ExprCx<'a> {
        ExprCx {
            values: Values::default(),
            names: Names {
                ssa: FxHashMap::default(),
                params: Vec::new(),
                locals: FxHashMap::default(),
                aliases: FxHashMap::default(),
                taken: FxHashSet::default(),
            },
            types,
            externs: FxHashSet::default(),
            enum_ret: None,
            defined: FxHashSet::default(),
            bound: FxHashSet::default(),
            cache: FxHashMap::default(),
            active: FxHashSet::default(),
            local_tys: FxHashMap::default(),
        }
    }


    /// Lower one instruction as a statement (the `insn()` trait helper).
    pub(crate) fn lower_insn_as_stmt(&mut self, insn: &Insn) -> Option<ast::Stmt> {
        match insn.opcode.as_str() {
            "store" => {
                let v = parse_value_for_stmt(insn);
                Some(self.store_stmt(&v))
            }
            "call" => {
                let v = parse_value_for_stmt(insn);
                let e = self.call_expr(&v);
                Some(semi(self.wrap_unsafe_expr(e, &v)))
            }
            _ => None,
        }
    }

    pub(crate) fn ident(&self, name: &str) -> Ident {
        Ident::new(Symbol::intern(name), DUMMY_SP)
    }

    pub(crate) fn ident_sym(&self, name: rustc_span::Symbol) -> Ident {
        Ident::new(name, DUMMY_SP)
    }

    pub(crate) fn path(&self, name: &str) -> Box<ast::Expr> {
        dummy_expr_kind(ast::ExprKind::Path(None, ast::Path::from_ident(self.ident(name))))
    }

    fn int_lit(&self, text: &str) -> Box<ast::Expr> {
        let (digits, neg) = match text.strip_prefix('-') {
            Some(rest) => (rest, true),
            None => (text, false),
        };
        let val: u128 = if let Some(h) = digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
            u128::from_str_radix(h, 16).unwrap_or(0)
        } else if let Some(h) = digits.strip_prefix("0b") {
            u128::from_str_radix(h, 2).unwrap_or(0)
        } else if let Some(h) = digits.strip_prefix("0o") {
            u128::from_str_radix(h, 8).unwrap_or(0)
        } else {
            digits.parse::<u128>().unwrap_or(0)
        };
        if neg {
            let lit = self.int_lit_suffixed(val, sym::i8);
            let neg = dummy_expr_kind(ast::ExprKind::Unary(ast::UnOp::Neg, lit));
            return dummy_expr_kind(ast::ExprKind::Paren(neg));
        }
        dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
            token::LitKind::Integer,
            Symbol::intern(&format!("{val}")),
            None,
        )))
    }

    fn int_lit_suffixed(&self, val: u128, suffix: rustc_span::Symbol) -> Box<ast::Expr> {
        dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
            token::LitKind::Integer,
            Symbol::intern(&format!("{val}")),
            Some(suffix),
        )))
    }

    fn float_lit(&self, text: &str) -> Box<ast::Expr> {
        dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
            token::LitKind::Float,
            Symbol::intern(text),
            None,
        )))
    }

    fn bool_lit(&self, b: bool) -> Box<ast::Expr> {
        dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
            token::LitKind::Bool,
            if b { kw::True } else { kw::False },
            None,
        )))
    }

    /// Lower an operand to an expression.
    pub(crate) fn operand(&mut self, op: &Operand, want_ty: &ValTy) -> Box<ast::Expr> {
        match op {
            Operand::Ssa(name) => {
                let value = self.ssa_ref(name);
                if want_ty.is_ptr || want_ty.is_float || want_ty.int_bits.is_some() {
                    let ty = self.scalar_ty(want_ty);
                    dummy_expr_kind(ast::ExprKind::Cast(value, Box::new(ty)))
                } else {
                    value
                }
            }
            Operand::Int(text) if want_ty.is_bool => {
                self.bool_lit(text.trim_start_matches('-') != "0")
            }
            Operand::Int(text) => {
                let value = self.int_lit(text);
                if want_ty.int_bits.is_some() {
                    let ty = self.scalar_ty(want_ty);
                    dummy_expr_kind(ast::ExprKind::Cast(value, Box::new(ty)))
                } else {
                    value
                }
            }
            Operand::Float(text) => self.float_lit(text),
            Operand::Bool(b) => self.bool_lit(*b),
            Operand::Null => self.null_expr(want_ty),
            Operand::Global(g) => self.global_ref(g),
            Operand::Label(l) => self.path(&sanitize_owned(l)),
            // `Other` covers textual leftovers: resolve through the SSA
            // table first so names like `tmp` (from `%tmp`) bind. Constant
            // expressions like `ptrtoint (ptr @g to i64)` lower through the
            // value path; only the true fallback sanitizes to an ident.
            Operand::Other(s) => {
                let s = s.trim();
                if let Some(inner) = s.strip_prefix("splat (").and_then(|s| s.strip_suffix(')')) {
                    let (_, scalar) = parse_typed_operand(inner);
                    return self.operand(&scalar, want_ty);
                }
                if let Some(e) = self.const_expr(s, want_ty) {
                    return e;
                }
                let (ty, typed) = parse_typed_operand(s);
                if !ty.raw.is_empty() && !matches!(typed, Operand::Other(_)) {
                    return self.operand(&typed, &ty);
                }
                // Constant vector literals (`<N x T> c"..."`) parse as Other
                // with no resolvable ident. Emit a zero of the wanted type
                // instead of an invalid sanitized path name.
                if s.starts_with('<') {
                    return self.zero_expr(want_ty);
                }
                self.path(&sanitize_owned(s))
            }
        }
    }

    /// Lower an LLVM constant-expression operand (`opcode (operands...)`)
    /// by parsing it into a synthetic [`Value`] and running `value_expr`.
    /// Returns `None` when the text is not a recognized constant expr.
    fn const_expr(&mut self, s: &str, want_ty: &ValTy) -> Option<Box<ast::Expr>> {
        let s = s.trim();
        let open = s.find('(')?;
        if !s.ends_with(')') {
            return None;
        }
        let head = s[..open].trim();
        let inner = &s[open + 1..s.len() - 1];
        let mut head_parts = head.splitn(2, |c: char| c.is_whitespace());
        let opcode = head_parts.next()?;
        // Flags between the opcode and `(` (`inbounds`, `nuw`, ...) get
        // prepended to the operand text so the shared parsers consume them.
        let inner_owned;
        let rest: &str = match head_parts.next() {
            Some(flags) if !flags.is_empty() => {
                inner_owned = format!("{flags} {inner}");
                &inner_owned
            }
            _ => inner,
        };
        let mut v = Value {
            name: String::new(),
            opcode: opcode.to_string(),
            ty: ValTy::default(),
            op_ty: ValTy::default(),
            operands: Vec::new(),
            flags: Vec::new(),
            callee: None,
            callee_indirect: false,
            text: s.to_string(),
            opaque: false,
        };
        match opcode {
            // Reuse the instruction parser so casts handle both SSA and literal
            // sources identically in normal instructions and constant expressions.
            "ptrtoint" | "inttoptr" | "bitcast" | "trunc" | "zext" | "sext"
            | "fptoui" | "fptosi" | "uitofp" | "sitofp" | "fptrunc" | "fpext"
            | "addrspacecast" => super::values::parse_cast(rest, &mut v),
            "getelementptr" => {
                let mut rest = rest;
                super::values::take_flags(&mut rest, &mut v);
                super::values::parse_gep(rest, &mut v);
            }
            "icmp" | "fcmp" => {
                let mut rest = rest;
                super::values::parse_cmp(rest, &mut v);
            }
            "select" => {
                let mut rest = rest;
                super::values::parse_select(rest, &mut v);
            }
            "insertvalue" | "insertelement" => {
                super::values::parse_insert(rest, &mut v);
            }
            "extractvalue" | "extractelement" | "add" | "sub" | "mul" | "and"
            | "or" | "xor" | "shl" | "lshr" | "ashr" | "udiv" | "sdiv" | "urem"
            | "srem" => {
                let mut rest = rest;
                super::values::parse_generic(rest, &mut v);
            }
            _ => return None,
        }
        let e = self.value_expr(&v);
        // Adapt the result to the context type when known (`ptr @g as u64`
        // when a u64 parameter expects an integer).
        if (want_ty.int_bits.is_some() && v.ty.int_bits != want_ty.int_bits)
            || (want_ty.is_ptr && !v.ty.is_ptr)
        {
            let ty = self.scalar_ty(want_ty);
            return Some(dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(ty))));
        }
        Some(e)
    }

    fn ssa_ref(&mut self, name: &str) -> Box<ast::Expr> {
        // Function arguments print as `%0`, `%1`, ... when nameless.
        if let Ok(idx) = name.parse::<usize>() {
            if let Some(p) = self.names.param(idx).map(str::to_string) {
                return self.path(&p);
            }
        }
        // Alloca-backed locals (and their aliases) resolve to the local
        // ident before any fresh SSA naming: `%buf` reads `buf`, never
        // a `v_buf` temporary.
        if let Some(alias) = self.names.aliases.get(name).cloned() {
            return self.path(&alias);
        }
        if let Some(local) = self.names.locals.get(name).cloned() {
            return self.path(&local);
        }
        // A bound value that already has its `let` printed reads the ident.
        // The name map alone is NOT proof of a binding: mints happen on
        // speculative paths too, so only `defined` (emitted) counts.
        if self.defined.contains(name) {
            let ident = self.names.ssa(name).to_string();
            return self.path(&ident);
        }
        if let Some(v) = self.values.lookup(name).cloned() {
            if is_pure_value(&v) {
                // Pure values are always safe to inline at the use site:
                // when the value is bound later this duplicates the
                // expression, which beats a use-before-def reference.
                if self.active.contains(name) {
                    let ident = self.names.ssa(name).to_string();
                    return self.path(&ident);
                }
                if let Some(kind) = self.cache.get(name).cloned() {
                    return dummy_expr_kind(kind);
                }
                self.active.insert(name.to_string());
                let e = self.value_expr(&v);
                self.active.remove(name);
                let kind = e.kind.clone();
                self.cache.insert(name.to_string(), kind.clone());
                return dummy_expr_kind(kind);
            }
            let ident = self.names.ssa(name).to_string();
            return self.path(&ident);
        }
        let ident = self.names.ssa(name).to_string();
        self.path(&ident)
    }
    fn null_expr(&mut self, want_ty: &ValTy) -> Box<ast::Expr> {
        if want_ty.is_ptr {
            return dummy_expr_kind(ast::ExprKind::Call(
                self.path_expr(&["std", "ptr", "null_mut"]),
                ThinVec::new(),
            ));
        }
        if want_ty.is_bool {
            return self.bool_lit(false);
        }
        self.int_lit("0")
    }

    fn global_ref(&mut self, g: &str) -> Box<ast::Expr> {
        // Recovered data and function placeholders encode their VA in the
        // symbol. Use that address directly instead of inventing a Rust item.
        let va = g.strip_prefix("g_").or_else(|| g.strip_prefix("f_sub_"));
        if let Some(va) = va {
            let va = va.trim_matches('"');
            if let Ok(v) = u64::from_str_radix(va.trim_start_matches("0x"), 16) {
                return self.int_lit_suffixed(v as u128, sym::usize);
            }
            return self.int_lit_suffixed(0, sym::usize);
        }
        if g.starts_with("api_") {
            let symbol = self.path(&sanitize_owned(g));
            return self.cast_usize(symbol);
        }
        if g.starts_with("f_") {
            let function = self.path(&sanitize_owned(g));
            return self.cast_usize(function);
        }
        let symbol = self.path(&sanitize_owned(g));
        let address = self.method_call(symbol, "as_ptr", Vec::new());
        self.cast_usize(address)
    }

    pub(crate) fn path_expr(&mut self, segs: &[&str]) -> Box<ast::Expr> {
        let segments: ThinVec<ast::PathSegment> =
            segs.iter().map(|s| ast::PathSegment::from_ident(self.ident(s))).collect();
        dummy_expr_kind(ast::ExprKind::Path(None, ast::Path { span: DUMMY_SP, segments }))
    }
    /// Public integer literal (used by the flow pass for zero inits).
    pub(crate) fn int_lit_pub(&self, text: &str) -> Box<ast::Expr> {
        self.int_lit(text)
    }

    /// Public float literal.
    pub(crate) fn float_lit_pub(&self, text: &str) -> Box<ast::Expr> {
        self.float_lit(text)
    }

    /// Public bool literal.
    pub(crate) fn bool_lit_pub(&self, b: bool) -> Box<ast::Expr> {
        self.bool_lit(b)
    }


    /// Lower a parsed value to an expression (pure inline path).
    pub(crate) fn value_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        match v.opcode.as_str() {
            "add" | "sub" | "mul" | "shl" | "lshr" | "ashr" | "and" | "or" | "xor"
            | "udiv" | "sdiv" | "urem" | "srem" | "fadd" | "fsub" | "fmul" | "fdiv"
            | "frem" | "fneg" => self.bin_expr(v),
            "icmp" | "fcmp" => self.cmp_expr(v),
            "trunc" | "zext" | "sext" | "fptrunc" | "fpext" | "fptoui" | "fptosi"
            | "uitofp" | "sitofp" | "ptrtoint" | "inttoptr" | "bitcast" | "addrspacecast" => {
                self.cast_expr(v)
            }
            "select" => self.select_expr(v),
            "phi" => self.phi_expr(v),
            "getelementptr" => self.gep_expr(v),
            "load" => self.load_expr(v),
            "call" => self.call_expr(v),
            "insertvalue" | "insertelement" => self.insert_expr(v),
            "extractvalue" | "extractelement" => self.extract_expr(v),
            _ => {
                if v.operands.is_empty() {
                    return self.zero_expr(&v.ty);
                }
                for op in &v.operands {
                    if let Operand::Ssa(name) = op {
                        let name = name.clone();
                        return self.ssa_ref(&name);
                    }
                }
                self.zero_expr(&v.ty)
            }
        }
    }

    fn bin_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let ops: Vec<Operand> = v.operands.clone();
        if v.opcode == "fneg" {
            if let Some(first) = ops.first() {
                let x = self.operand(&first.clone(), &v.op_ty);
                return dummy_expr_kind(ast::ExprKind::Unary(ast::UnOp::Neg, x));
            }
            return self.zero_expr(&v.ty);
        }
        if ops.len() < 2 {
            if let Some(first) = ops.first() {
                let f = first.clone();
                return self.operand(&f, &v.op_ty);
            }
            return self.zero_expr(&v.ty);
        }
        if v.op_ty.is_ptr && (v.opcode == "add" || v.opcode == "sub") {
            return self.ptr_arith(v, &ops);
        }
        let (op, a, b) = (v.opcode.clone(), ops[0].clone(), ops[1].clone());
        match op.as_str() {
            "add" | "sub" | "mul" => {
                if let Some(method) = wrapping_method(&op, &v.op_ty) {
                    let l = self.operand(&a, &v.op_ty);
                    let l = self.coerce_ir_int(l, &v.op_ty);
                    let r = self.operand(&b, &v.op_ty);
                    let r = self.coerce_ir_int(r, &v.op_ty);
                    return self.method_call(l, &method, vec![r]);
                }
                self.plain_bin(&op, a, b, v)
            }
            _ => self.plain_bin(&op, a, b, v),
        }
    }

    fn plain_bin(&mut self, op: &str, a: Operand, b: Operand, v: &Value) -> Box<ast::Expr> {
        let kind = match op {
            "add" | "fadd" => ast::BinOpKind::Add,
            "sub" | "fsub" => ast::BinOpKind::Sub,
            "mul" | "fmul" => ast::BinOpKind::Mul,
            "udiv" | "sdiv" | "fdiv" => ast::BinOpKind::Div,
            "urem" | "srem" | "frem" => ast::BinOpKind::Rem,
            "shl" => ast::BinOpKind::Shl,
            "lshr" | "ashr" => ast::BinOpKind::Shr,
            "and" => ast::BinOpKind::BitAnd,
            "or" => ast::BinOpKind::BitOr,
            "xor" => ast::BinOpKind::BitXor,
            _ => ast::BinOpKind::Add,
        };
        // `x + -k` prints as `x - k`.
        if op == "add" {
            if let Operand::Int(text) = &b {
                if text.starts_with('-') {
                    let neg = Operand::Int(text[1..].to_string());
                    let l = self.operand(&a, &v.op_ty);
                    let r = self.operand(&neg, &v.op_ty);
                    return self.binary(ast::BinOpKind::Sub, l, r);
                }
            }
        }
        let operand_ty = if v.op_ty.raw.starts_with('<') {
            ValTy::parse("i128")
        } else {
            v.op_ty.clone()
        };
        let l = self.operand(&a, &operand_ty);
        let r = self.operand(&b, &operand_ty);
        let l = self.coerce_ir_value(l, &operand_ty);
        let r = self.coerce_ir_value(r, &operand_ty);
        let l = self.mask_neg_lit(l, &a, &operand_ty);
        let r = self.mask_neg_lit(r, &b, &operand_ty);
        self.binary(kind, l, r)
    }

    fn binary(
        &mut self,
        kind: ast::BinOpKind,
        l: Box<ast::Expr>,
        r: Box<ast::Expr>,
    ) -> Box<ast::Expr> {
        dummy_expr_kind(ast::ExprKind::Binary(rustc_span::dummy_spanned(kind), l, r))
    }

    /// Wrap shift/bitwise binary expressions in parens so an enclosing
    /// comparison prints with its intended grouping.
    fn paren_binary(&self, e: Box<ast::Expr>) -> Box<ast::Expr> {
        match &e.kind {
            ast::ExprKind::Binary(sp, _, _) => match sp.node {
                ast::BinOpKind::Shl
                | ast::BinOpKind::Shr
                | ast::BinOpKind::BitAnd
                | ast::BinOpKind::BitOr
                | ast::BinOpKind::BitXor => {
                    dummy_expr_kind(ast::ExprKind::Paren(e))
                }
                _ => e,
            },
            _ => e,
        }
    }

    fn mask_neg_lit(
        &mut self,
        e: Box<ast::Expr>,
        op: &Operand,
        sibling_ty: &ValTy,
    ) -> Box<ast::Expr> {
        let bits = match sibling_ty.int_bits {
            Some(b) if b > 1 => snap_bits(b),
            _ => return e,
        };
        if let Operand::Int(text) = op {
            if text.starts_with('-') {
                let mag: u128 = text[1..].parse::<u128>().unwrap_or(0);
                let mask: u128 = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
                let masked = 0u128.wrapping_sub(mag) & mask;
                let suffix = match bits {
                    8 => sym::u8,
                    16 => sym::u16,
                    32 => sym::u32,
                    64 => sym::u64,
                    _ => sym::u128,
                };
                return self.int_lit_suffixed(masked, suffix);
            }
        }
        e
    }

    fn cmp_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let pred = v.flags.first().cloned().unwrap_or_default();
        // `true`/`false` predicates (from `icmp` constant folding) first.
        if pred == "true" {
            return self.bool_lit(true);
        }
        if pred == "false" {
            return self.bool_lit(false);
        }
        let kind = match pred.as_str() {
            "eq" | "oeq" | "ueq" => ast::BinOpKind::Eq,
            "ne" | "one" | "une" => ast::BinOpKind::Ne,
            "slt" | "ult" | "olt" | "uno" => ast::BinOpKind::Lt,
            "sle" | "ule" | "ole" => ast::BinOpKind::Le,
            "sgt" | "ugt" | "ogt" => ast::BinOpKind::Gt,
            "sge" | "uge" | "oge" => ast::BinOpKind::Ge,
            _ => ast::BinOpKind::Eq,
        };
        let ops = v.operands.clone();
        if ops.len() < 2 {
            return self.bool_lit(false);
        }
        let l = self.operand(&ops[0], &v.op_ty);
        let r = self.operand(&ops[1], &v.op_ty);
        let l = self.mask_neg_lit(l, &ops[0], &v.op_ty);
        let r = self.mask_neg_lit(r, &ops[1], &v.op_ty);
        // Rust parses `a << b | c < k` as a generic-arg error: parenthesize
        // bitwise/shift operands so comparisons keep their meaning.
        let l = self.paren_binary(l);
        let r = self.paren_binary(r);
        self.binary(kind, l, r)
    }
    fn cast_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let ops = v.operands.clone();
        if ops.is_empty() {
            return self.zero_expr(&v.ty);
        }
        // Rust does not permit integer `as bool` casts. LLVM i1 is a
        // predicate, so truncating an integer to i1 becomes a nonzero test.
        if v.ty.is_bool && !v.op_ty.is_bool {
            let inner = self.operand(&ops[0].clone(), &v.op_ty);
            return self.binary(ast::BinOpKind::Ne, inner, self.int_lit("0"));
        }
        let inner = self.operand(&ops[0].clone(), &v.op_ty);
        let ty = self.scalar_ty(&v.ty);
        dummy_expr_kind(ast::ExprKind::Cast(inner, Box::new(ty)))
    }

    fn select_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let ops = v.operands.clone();
        if ops.len() < 3 {
            return self.zero_expr(&v.ty);
        }
        let c = self.condition(&ops[0]);
        let t = self.operand(&ops[1].clone(), &v.ty);
        let f = self.operand(&ops[2].clone(), &v.ty);
        let then = dummy_block(vec![dummy_stmt(ast::StmtKind::Expr(t))]);
        let els = dummy_expr_kind(ast::ExprKind::Block(
            dummy_block(vec![dummy_stmt(ast::StmtKind::Expr(f))]),
            None,
        ));
        dummy_expr_kind(ast::ExprKind::If(c, then, Some(els)))
    }

    fn phi_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        // Lowered properly by the flow pass (block args); the inline fallback
        // references the first incoming value.
        if let Some(first) = v.operands.first().cloned() {
            return self.operand(&first, &v.op_ty);
        }
        self.zero_expr(&v.ty)
    }

    fn gep_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let ops = v.operands.clone();
        if ops.is_empty() {
            return self.zero_expr(&v.ty);
        }
        // GEPs off a frame-pointer load read the `frame` local directly:
        // the base `%N = load %v_frame` has no Rust binding of its own.
        if let Operand::Ssa(base) = &ops[0] {
            if self.is_frame_load(base) {
                // The `%N = load %v_frame` copy is elided by the flow pass;
                // resolve through ssa_ref so the base prints as the `frame`
                // local ident, never `v_frame`.
                let mut out = self.ssa_ref("v_frame");
                let mut idx = 1;
                if ops.len() > 2 && is_zero_operand(&ops[1]) {
                    idx = 2;
                }
                for op in ops.iter().skip(idx) {
                    let off = self.operand(&op.clone(), &ValTy::parse("i64"));
                    let off = self.cast_usize(off);
                    out = self.method_call(out, "wrapping_add", vec![off]);
                }
                return out;
            }
        }
        let mut base = self.operand(&ops[0].clone(), &ValTy::parse("ptr"));
        let mut idx = 1;
        if ops.len() > 2 && is_zero_operand(&ops[1]) {
            idx = 2;
        }
        for op in ops.iter().skip(idx) {
            let off = self.operand(&op.clone(), &ValTy::parse("i64"));
            let off = self.cast_usize(off);
            base = self.method_call(base, "wrapping_add", vec![off]);
        }
        base
    }

    /// True when `%name` is a `load %v_frame` result (a frame-pointer copy
    /// with no Rust binding of its own).
    fn is_frame_load(&self, name: &str) -> bool {
        self.values.lookup(name).is_some_and(|v| {
            v.opcode == "load"
                && v.operands.first().is_some_and(|o| matches!(o, Operand::Ssa(s) if s == "v_frame"))
        })
    }

    fn load_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let ops = v.operands.clone();
        if ops.is_empty() {
            return self.zero_expr(&v.ty);
        }
        if let Operand::Global(name) = &ops[0] {
            if name.starts_with("api_") {
                return self.global_ref(name);
            }
        }
        // Alloca-backed sources (locals the name table maps) read the slot
        // directly, never `*slot`. The frame pointer is one: `%v_frame`
        // loads read the `frame` local ident, never a `v_frame_1` temporary.
        if let Operand::Ssa(src) = &ops[0] {
            if self.names.locals.contains_key(src) || self.names.aliased(src) {
                let name = src.clone();
                return self.ssa_ref(&name);
            }
            if src == "v_frame" {
                if let Some(local) = self.names.locals.get("v_frame").cloned() {
                    return self.path(&local);
                }
            }
        }
        // The IR's opaque pointer may be a field address or an integer
        // absolute VA. Cast it to the load's result type before dereferencing.
        let ptr = self.operand(&ops[0].clone(), &ValTy::parse("ptr"));
        let ptr = dummy_expr_kind(ast::ExprKind::Cast(
            ptr,
            Box::new(self.ptr_to(&v.ty, false)),
        ));
        let deref = dummy_expr_kind(ast::ExprKind::Unary(ast::UnOp::Deref, ptr));
        self.wrap_unsafe_expr(deref, v)
    }

    pub(crate) fn call_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let callee = v.callee.clone().unwrap_or_default();
        if v.callee_indirect {
            let arg_ty = self.scalar_ty(&v.op_ty);
            let args: Vec<Box<ast::Expr>> = v
                .operands
                .iter()
                .map(|op| {
                    let arg = self.operand(op, &v.op_ty);
                    if v.op_ty.is_ptr {
                        dummy_expr_kind(ast::ExprKind::Cast(arg, Box::new(arg_ty.clone())))
                    } else {
                        arg
                    }
                })
                .collect();
            let fn_ty = self.indirect_fn_ty(v, &arg_ty);
            let ptr = self.ssa_ref(&callee);
            let callee = self.transmute_fn_ptr(ptr, fn_ty);
            let call = dummy_expr_kind(ast::ExprKind::Call(callee, args.into_iter().collect()));
            return self.wrap_unsafe_expr(call, v);
        }
        let args: Vec<Box<ast::Expr>> =
            v.operands.iter().map(|o| self.operand(o, &ValTy::default())).collect();
        // Strip `f_` prefix from callee names: LLVM uses `@f_sub_...` for
        // functions but the Rust definition uses `sub_...` (no `f_` prefix).
        let callee = callee.strip_prefix("f_").unwrap_or(&callee).to_string();
        let name = sanitize_owned(&callee);
        if callee.starts_with("llvm.") && !v.opaque {
            return self.intrinsic(&callee, args, v);
        }
        // Opaque asm has no Rust declaration or recoverable call signature.
        // Keep a typed placeholder instead of emitting an unresolved symbol.
        if v.opaque {
            let value = if v.ty.is_void {
                dummy_expr_kind(ast::ExprKind::Block(dummy_block(Vec::new()), None))
            } else {
                let zero = self.zero_expr(&v.ty);
                dummy_expr_kind(ast::ExprKind::Cast(zero, Box::new(self.scalar_ty(&v.ty))))
            };
            let sink = self.path_expr(&["core", "hint", "black_box"]);
            return dummy_expr_kind(ast::ExprKind::Call(
                sink,
                [value].into_iter().collect(),
            ));
        }
        let name = if name.is_empty() || name == "_" { "revenant_asm_op".to_string() } else { name };
        let f = self.path(&name);
        let call = dummy_expr_kind(ast::ExprKind::Call(f, args.into_iter().collect()));
        if self.externs.contains(&name) {
            return self.wrap_unsafe_expr(call, v);
        }
        call
    }
    fn indirect_fn_ty(&mut self, v: &Value, arg_ty: &ast::Ty) -> ast::Ty {
        let inputs: ThinVec<ast::Param> = v
            .operands
            .iter()
            .map(|_| ast::Param {
                attrs: ast::AttrVec::new(),
                ty: Box::new(arg_ty.clone()),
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
        let output = if v.ty.is_void {
            ast::FnRetTy::Default(DUMMY_SP)
        } else {
            ast::FnRetTy::Ty(Box::new(self.scalar_ty(&v.ty)))
        };
        let abi = ast::Extern::Explicit(
            ast::StrLit {
                symbol: sym::C,
                suffix: None,
                symbol_unescaped: sym::C,
                style: ast::StrStyle::Cooked,
                span: DUMMY_SP,
            },
            DUMMY_SP,
        );
        ast::Ty {
            id: DUMMY_NODE_ID,
            kind: ast::TyKind::FnPtr(Box::new(ast::FnPtrTy {
                safety: ast::Safety::Unsafe(DUMMY_SP),
                ext: abi,
                generic_params: ThinVec::new(),
                decl: Box::new(ast::FnDecl { inputs, output }),
                decl_span: DUMMY_SP,
            })),
            span: DUMMY_SP,
        }
    }

    /// Convert an opaque data pointer to the function type inferred from its
    /// indirect call site.
    fn transmute_fn_ptr(&self, ptr: Box<ast::Expr>, fn_ty: ast::Ty) -> Box<ast::Expr> {
        let segments: ThinVec<ast::PathSegment> = ["std", "mem", "transmute"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                let mut segment = ast::PathSegment::from_ident(self.ident(name));
                if i == 2 {
                    let infer = ast::Ty {
                        id: DUMMY_NODE_ID,
                        kind: ast::TyKind::Infer,
                        span: DUMMY_SP,
                    };
                    let args: ThinVec<ast::AngleBracketedArg> = [
                        ast::AngleBracketedArg::Arg(ast::GenericArg::Type(Box::new(infer))),
                        ast::AngleBracketedArg::Arg(ast::GenericArg::Type(Box::new(fn_ty.clone()))),
                    ]
                    .into_iter()
                    .collect();
                    segment.args = Some(Box::new(ast::GenericArgs::AngleBracketed(
                        ast::AngleBracketedArgs { span: DUMMY_SP, args },
                    )));
                }
                segment
            })
            .collect();
        let callee = dummy_expr_kind(ast::ExprKind::Path(
            None,
            ast::Path { span: DUMMY_SP, segments },
        ));
        dummy_expr_kind(ast::ExprKind::Call(callee, [ptr].into_iter().collect()))
    }

    fn intrinsic(&mut self, name: &str, args: Vec<Box<ast::Expr>>, v: &Value) -> Box<ast::Expr> {
        // `llvm.smin/smax/umin/umax.*` -> `.min()` / `.max()`.
        if (name.starts_with("llvm.smin.")
            || name.starts_with("llvm.smax.")
            || name.starts_with("llvm.umin.")
            || name.starts_with("llvm.umax."))
            && args.len() == 2
        {
            let m =
                if name.contains("smin") || name.contains("umin") { "min" } else { "max" };
            let mut it = args.into_iter();
            let l = it.next().unwrap();
            let mut r = it.next().unwrap();
            if v.op_ty.raw.starts_with('<') {
                r = dummy_expr_kind(ast::ExprKind::Cast(
                    r,
                    Box::new(self.scalar_ty(&ValTy::parse("i64"))),
                ));
            }
            return self.method_call(l, m, vec![r]);
        }
        if (name.starts_with("llvm.ctpop.")
            || name.starts_with("llvm.ctlz.")
            || name.starts_with("llvm.cttz."))
            && !args.is_empty()
        {
            let m = if name.contains("ctpop") {
                "count_ones"
            } else if name.contains("ctlz") {
                "leading_zeros"
            } else {
                "trailing_zeros"
            };
            let mut it = args.into_iter();
            let l = it.next().unwrap();
            return self.method_call(l, m, vec![]);
        }
        if name.starts_with("llvm.bswap.") && !args.is_empty() {
            let mut it = args.into_iter();
            let l = it.next().unwrap();
            return self.method_call(l, "swap_bytes", vec![]);
        }
        if name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove.") {
            if args.len() >= 3 {
                let mut it = args.into_iter();
                let dst = it.next().unwrap();
                let src = it.next().unwrap();
                let len = it.next().unwrap();
                let len = self.cast_usize(len);
                // `std::ptr::copy_nonoverlapping(src, dst, len)`.
                let f = self.path_expr(&["std", "ptr", "copy_nonoverlapping"]);
                let call = dummy_expr_kind(ast::ExprKind::Call(
                    f,
                    [src, dst, len].into_iter().collect(),
                ));
                return self.wrap_unsafe_expr(call, v);
            }
            return self.zero_expr(&v.ty);
        }
        if name.starts_with("llvm.memset.") && !args.is_empty() {
            if args.len() >= 3 {
                let mut it = args.into_iter();
                let dst = it.next().unwrap();
                let val = it.next().unwrap();
                let len = it.next().unwrap();
                let len = self.cast_usize(len);
                let f = self.path_expr(&["std", "ptr", "write_bytes"]);
                let call = dummy_expr_kind(ast::ExprKind::Call(
                    f,
                    [dst, val, len].into_iter().collect(),
                ));
                return self.wrap_unsafe_expr(call, v);
            }
            return self.zero_expr(&v.ty);
        }
        if name.starts_with("llvm.trap") || name.starts_with("llvm.debugtrap") {
            let f = self.path_expr(&["std", "process", "abort"]);
            return dummy_expr_kind(ast::ExprKind::Call(f, ThinVec::new()));
        }
        // Unknown intrinsic: zero of the result type.
        self.zero_expr(&v.ty)
    }

    fn extract_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        if let Some(Operand::Ssa(name)) = v.operands.first() {
            let name = name.clone();
            return self.ssa_ref(&name);
        }
        self.zero_expr(&v.ty)
    }

    /// `insertvalue` builds an aggregate from an element. When the function
    /// returns a recovered enum and the base aggregate carries its tag
    /// (`{ i64 0, ... }` / `{ i64 1, ... }`), emit the variant constructor
    /// (`Type::Ok(payload)` / `Type::Err(payload)` by tag); otherwise lower
    /// to the inserted element itself (base is usually `undef`).
    fn insert_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        if v.operands.len() >= 2 {
            let elt = v.operands[1].clone();
            let payload = self.operand(&elt, &v.op_ty);
            if let Some(item) = self.enum_ret.clone() {
                if let Some(tag) = insert_tag(&v.operands[0]) {
                    // Ask the type builder first (knows registered shapes and
                    // the declared payload type); fall back to the
                    // conventional Ok/Err mapping with no cast.
                    let (variant, payload_ty) = match self.types.enum_ctor(&item, tag as i128) {
                        Some((_, variant, payload_ty)) => (variant, payload_ty),
                        None => (
                            if tag == 0 { "Ok".to_string() } else { "Err".to_string() },
                            None,
                        ),
                    };
                    // Cast scalar-integer payloads to the declared variant
                    // type (`x: u64` into `Ok(i64)` needs `x as i64`).
                    let payload = match payload_ty {
                        Some(ty) if is_int_cast_target(&ty) => dummy_expr_kind(
                            ast::ExprKind::Cast(payload, Box::new(ty)),
                        ),
                        _ => payload,
                    };
                    let f = self.path_expr(&[&item, &variant]);
                    return dummy_expr_kind(ast::ExprKind::Call(f, [payload].into_iter().collect()));
                }
            }
            return payload;
        }
        self.extract_expr(v)
    }

    fn ptr_arith(&mut self, v: &Value, ops: &[Operand]) -> Box<ast::Expr> {
        let base = self.operand(&ops[0].clone(), &ValTy::parse("ptr"));
        let off = self.operand(&ops[1].clone(), &ValTy::parse("i64"));
        let off = self.cast_usize(off);
        let m = if v.opcode == "sub" { "wrapping_sub" } else { "wrapping_add" };
        self.method_call(base, m, vec![off])
    }

    pub(crate) fn method_call(
        &mut self,
        recv: Box<ast::Expr>,
        method: &str,
        args: Vec<Box<ast::Expr>>,
    ) -> Box<ast::Expr> {
        dummy_expr_kind(ast::ExprKind::MethodCall(Box::new(ast::MethodCall {
            seg: ast::PathSegment::from_ident(self.ident(method)),
            receiver: recv,
            args: args.into_iter().collect(),
            span: DUMMY_SP,
        })))
    }

    fn cast_usize(&mut self, e: Box<ast::Expr>) -> Box<ast::Expr> {
        dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(self.usize_ty())))
    }

    pub(crate) fn usize_ty(&mut self) -> ast::Ty {
        ast::Ty {
            id: DUMMY_NODE_ID,
            kind: ast::TyKind::Path(None, ast::Path::from_ident(self.ident_sym(sym::usize))),
            span: DUMMY_SP,
        }
    }

    pub(crate) fn scalar_ty(&mut self, ty: &ValTy) -> ast::Ty {
        self.scalar_ty_signed(ty, None)
    }

    /// Scalar type with DI signedness override: IR integers are signless, so
    /// callers pass the debug-info type when known (`Some(true)` signed,
    /// `Some(false)` unsigned); `None` keeps the legacy unsigned default.
    pub(crate) fn scalar_ty_signed(&mut self, ty: &ValTy, signed: Option<bool>) -> ast::Ty {
        if ty.is_bool {
            return self.named_ty("bool");
        }
        if ty.is_ptr {
            // Casts to pointer go through `*mut u8` (element type is unknown
            // at this layer; the types module refines locals).
            let inner = self.named_ty("u8");
            return ast::Ty {
                id: DUMMY_NODE_ID,
                kind: ast::TyKind::Ptr(Box::new(inner), ast::Mutability::Mut),
                span: DUMMY_SP,
            };
        }
        if ty.is_float {
            return self.named_ty("f64");
        }
        let name = match ty.int_bits.map(snap_bits) {
            Some(1) => "bool",
            Some(8) => if signed.unwrap_or(false) { "i8" } else { "u8" },
            Some(16) => if signed.unwrap_or(false) { "i16" } else { "u16" },
            Some(32) => if signed.unwrap_or(false) { "i32" } else { "u32" },
            Some(64) => if signed.unwrap_or(false) { "i64" } else { "u64" },
            Some(128) => if signed.unwrap_or(false) { "i128" } else { "u128" },
            _ => if signed.unwrap_or(false) { "i64" } else { "u64" },
        };
        self.named_ty(name)
    }

    /// Signedness of a value from its debug-info type: `Some(true)` signed,
    /// `Some(false)` unsigned, `None` unknown (caller keeps unsigned).
    /// Follows typedef/derived chains to the basic type encoding.
    pub(crate) fn di_signed(di: &crate::ir::DiTy) -> Option<bool> {
        match di {
            crate::ir::DiTy::Basic { encoding, .. } => match *encoding {
                0x05 | 0x06 => Some(true),
                0x07 | 0x08 => Some(false),
                _ => None,
            },
            crate::ir::DiTy::Typedef { to, .. } | crate::ir::DiTy::Derived { to, .. } => {
                Self::di_signed(to)
            }
            crate::ir::DiTy::Ptr(_) => None,
            _ => None,
        }
    }

    fn coerce_ir_int(&mut self, e: Box<ast::Expr>, ty: &ValTy) -> Box<ast::Expr> {
        if ty.int_bits.is_some() && !ty.is_bool {
            let target = self.scalar_ty(ty);
            dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(target)))
        } else {
            e
        }
    }

    fn coerce_ir_value(&mut self, e: Box<ast::Expr>, ty: &ValTy) -> Box<ast::Expr> {
        if ty.int_bits.is_some() && !ty.is_bool || ty.is_float {
            let target = self.scalar_ty(ty);
            dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(target)))
        } else {
            e
        }
    }

    /// `*const T` / `*mut T` for the loaded value type (used when an
    /// integer/global address needs a pointer cast before dereference).
    fn ptr_to(&mut self, ty: &ValTy, mutable: bool) -> ast::Ty {
        let inner = self.scalar_ty(ty);
        ast::Ty {
            id: DUMMY_NODE_ID,
            kind: ast::TyKind::Ptr(
                Box::new(inner),
                if mutable { ast::Mutability::Mut } else { ast::Mutability::Not },
            ),
            span: DUMMY_SP,
        }
    }

    pub(crate) fn named_ty(&mut self, name: &str) -> ast::Ty {
        ast::Ty {
            id: DUMMY_NODE_ID,
            kind: ast::TyKind::Path(None, ast::Path::from_ident(self.ident(name))),
            span: DUMMY_SP,
        }
    }

    /// Zero value of a type (for stubbed temporaries and void slots).
    pub(crate) fn zero_expr(&mut self, ty: &ValTy) -> Box<ast::Expr> {
        if ty.is_bool {
            return self.bool_lit(false);
        }
        if ty.is_float {
            return self.float_lit("0.0");
        }
        if ty.is_ptr {
            return dummy_expr_kind(ast::ExprKind::Call(
                self.path_expr(&["std", "ptr", "null_mut"]),
                ThinVec::new(),
            ));
        }
        self.int_lit("0")
    }

    /// String global as a pointer (`"<s>".as_ptr() as *mut u8`). Byte-string
    /// literals cannot go through `token::Lit` (no `ByteStr` variant there),
    /// so plain string literals carry the bytes; non-UTF8 degrades to null.
    pub(crate) fn str_ptr_expr(&mut self, s: &str) -> Box<ast::Expr> {
        let Ok(s) = std::str::from_utf8(s.as_bytes()).map(str::to_string) else {
            return self.null_expr(&ValTy::parse("ptr"));
        };
        let lit = dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
            token::LitKind::Str,
            Symbol::intern(&s),
            None,
        )));
        let as_ptr = self.method_call(lit, "as_ptr", vec![]);
        dummy_expr_kind(ast::ExprKind::Cast(
            as_ptr,
            Box::new(ast::Ty {
                id: DUMMY_NODE_ID,
                kind: ast::TyKind::Ptr(Box::new(self.named_ty("u8")), ast::Mutability::Mut),
                span: DUMMY_SP,
            }),
        ))
    }

    /// Bool-coerced condition (`%c` -> `%c != 0` unless already bool).
    pub(crate) fn condition(&mut self, op: &Operand) -> Box<ast::Expr> {
        match op {
            Operand::Bool(b) => return self.bool_lit(*b),
            Operand::Ssa(name) => {
                let is_bool = self
                    .values
                    .lookup(name)
                    .is_some_and(|v| v.ty.is_bool || v.opcode == "icmp" || v.opcode == "fcmp");
                if is_bool {
                    let name = name.clone();
                    return self.ssa_ref(&name);
                }
            }
            _ => {}
        }
        let e = self.operand(&op.clone(), &ValTy::parse("i32"));
        self.binary(ast::BinOpKind::Ne, e, self.int_lit("0"))
    }

    /// Wrap in `unsafe { .. }` when the expression does raw-pointer work or
    /// calls a foreign function.
    pub(crate) fn wrap_unsafe_expr(&mut self, e: Box<ast::Expr>, v: &Value) -> Box<ast::Expr> {
        if !self.value_needs_unsafe(v) {
            return e;
        }
        make_unsafe(e)
    }

    fn value_needs_unsafe(&self, v: &Value) -> bool {
        match v.opcode.as_str() {
            "load" | "store" | "atomicrmw" | "cmpxchg" => true,
            "call" => {
                if v.callee_indirect {
                    return true;
                }
                match v.callee.as_deref() {
                    Some(c)
                        if c.starts_with("llvm.memcpy")
                            || c.starts_with("llvm.memmove")
                            || c.starts_with("llvm.memset") =>
                    {
                        true
                    }
                    Some(c) if c.starts_with("llvm.") => false,
                    Some(c) => self.externs.contains(&sanitize_owned(c)),
                    None => true,
                }
            }
            _ => false,
        }
    }

    /// `*p = v;` statement for a parsed store. Alloca-backed destinations
    /// (locals the name table maps) lower to direct assignment (`slot = v`),
    /// never `*slot`.
    pub(crate) fn store_stmt(&mut self, v: &Value) -> ast::Stmt {
        let ops = v.operands.clone();
        if ops.len() < 2 {
            return dummy_stmt(ast::StmtKind::Semi(self.zero_expr(&v.ty)));
        }
        // `store <val>, <ptr>`: value first, pointer second.
        let val = self.operand(&ops[0].clone(), &v.op_ty);
        if let Operand::Ssa(dst) = &ops[1] {
            if self.names.locals.contains_key(dst) || self.names.aliased(dst) {
                let val = match self.local_tys.get(dst).cloned() {
                    Some((crate::ir::Ty::Int(bits), di))
                        if Some(bits) != v.op_ty.int_bits =>
                    {
                        let signed = ExprCx::di_signed(&di).unwrap_or(true);
                        let mut ty = super::values::ValTy::default();
                        ty.int_bits = Some(bits);
                        let target = self.scalar_ty_signed(&ty, Some(signed));
                        dummy_expr_kind(ast::ExprKind::Cast(val, Box::new(target)))
                    }
                    Some((ty @ crate::ir::Ty::Ptr(_), di)) if !v.op_ty.is_ptr => {
                        let target = self.types.ty(&ty, &di);
                        dummy_expr_kind(ast::ExprKind::Cast(val, Box::new(target)))
                    }
                    _ => val,
                };
                let slot = self.ssa_ref(dst);
                let assign = dummy_expr_kind(ast::ExprKind::Assign(slot, val, DUMMY_SP));
                return dummy_stmt(ast::StmtKind::Semi(assign));
            }
        }
        let ptr = self.operand(&ops[1].clone(), &ValTy::parse("ptr"));
        let ptr =
            dummy_expr_kind(ast::ExprKind::Cast(ptr, Box::new(self.ptr_to(&v.op_ty, true))));
        let deref = dummy_expr_kind(ast::ExprKind::Unary(ast::UnOp::Deref, ptr));
        let assign = dummy_expr_kind(ast::ExprKind::Assign(deref, val, DUMMY_SP));
        let block = dummy_block(vec![dummy_stmt(ast::StmtKind::Semi(assign))]);
        let unsafe_blk = make_unsafe(dummy_expr_kind(ast::ExprKind::Block(block, None)));
        dummy_stmt(ast::StmtKind::Expr(unsafe_blk))
    }
}
/// Normalized enum item name from the function's return DI composite, when
/// the return type is a recovered enum (e.g. `Result<i64, i64>`). Uses the
/// same normalization as `types::type_name` so constructor paths match the
/// emitted item; falls back to the raw last-`::`-segment sanitization.
fn enum_ret_of(func: &Func) -> Option<String> {
    let name = match &func.di_sig {
        crate::ir::DiTy::Subroutine { types } => match types.first() {
            Some(crate::ir::DiTy::Composite { name, .. }) => name.clone(),
            // DITypeRefArray convention puts `None` first for void; an enum
            // return still lands at element 0 as a composite.
            _ => return None,
        },
        _ => return None,
    };
    if name.is_empty() {
        return None;
    }
    // Mirror types::type_name: strip LLVM prefixes, keep last :: segment.
    let base = name
        .strip_prefix("struct.")
        .or_else(|| name.strip_prefix("union."))
        .or_else(|| name.strip_prefix("enum."))
        .or_else(|| name.strip_prefix("class."))
        .unwrap_or(&name);
    let base = base.rsplit("::").next().unwrap_or(base);
    let mut o: String = base
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if o.is_empty() {
        return None;
    }
    if o.starts_with(|c: char| c.is_ascii_digit()) {
        o.insert(0, '_');
    }
    Some(o)
}

/// Tag carried by an `insertvalue` base aggregate (`{ i64 0, ... }`).
/// The base parses as `Other` (aggregate literal); read its leading integer.
fn insert_tag(base: &Operand) -> Option<i64> {
    let text = match base {
        Operand::Other(t) => t.trim(),
        Operand::Int(t) => return t.parse::<i64>().ok(),
        _ => return None,
    };
    let inner = text.strip_prefix('{')?.split('}').next()?;
    let first = inner.split(',').next()?.trim();
    // `i64 0` or bare `0`.
    let digits = first.split_whitespace().next_back()?;
    digits.parse::<i64>().ok()
}

/// True when `ty` is a plain integer path (`i32`/`u64`/...) that an integer
/// payload can `as`-cast to. Guards the enum payload cast so aggregate or
/// pointer payloads never get a bogus `as`.
fn is_int_cast_target(ty: &ast::Ty) -> bool {
    if let ast::TyKind::Path(None, path) = &ty.kind {
        if let Some(name) = path.as_single_argless_ident() {
            let s = name.as_str();
            return matches!(
                s,
                "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "u8" | "u16" | "u32" | "u64"
                    | "u128" | "usize"
            );
        }
    }
    false
}

fn is_pure_value(v: &Value) -> bool {
    matches!(
        v.opcode.as_str(),
        "add" | "sub" | "mul" | "shl" | "lshr" | "ashr" | "and" | "or" | "xor" | "udiv"
            | "sdiv" | "urem" | "srem" | "fadd" | "fsub" | "fmul" | "fdiv" | "frem" | "fneg"
            | "trunc" | "zext" | "sext" | "fptrunc" | "fpext" | "fptoui" | "fptosi" | "uitofp"
            | "sitofp" | "ptrtoint" | "inttoptr" | "bitcast" | "icmp" | "fcmp" | "select"
            | "getelementptr" | "extractvalue" | "extractelement" | "phi"
    ) && !v.opaque
}

fn is_zero_operand(op: &Operand) -> bool {
    matches!(op, Operand::Int(t) if t.trim() == "0")
}

fn wrapping_method(op: &str, ty: &ValTy) -> Option<String> {
    let bits = ty.int_bits?;
    if bits <= 1 {
        return None;
    }
    match op {
        "add" => Some("wrapping_add".to_string()),
        "sub" => Some("wrapping_sub".to_string()),
        "mul" => Some("wrapping_mul".to_string()),
        _ => None,
    }
}

pub(crate) fn snap_bits(bits: u32) -> u32 {
    match bits {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        _ => 128,
    }
}

pub(crate) fn semi(e: Box<ast::Expr>) -> ast::Stmt {
    dummy_stmt(ast::StmtKind::Semi(e))
}

pub(crate) fn make_unsafe(e: Box<ast::Expr>) -> Box<ast::Expr> {
    match e.kind {
        ast::ExprKind::Block(block, label) => Box::new(ast::Expr {
            id: e.id,
            kind: ast::ExprKind::Block(
                Box::new(ast::Block {
                    stmts: block.stmts,
                    id: block.id,
                    rules: ast::BlockCheckMode::Unsafe(ast::UnsafeSource::CompilerGenerated),
                    span: block.span,
                }),
                label,
            ),
            span: e.span,
            attrs: e.attrs,
            tokens: e.tokens,
        }),
        _ => {
            let block = dummy_block(vec![dummy_stmt(ast::StmtKind::Expr(e))]);
            Box::new(ast::Expr {
                id: DUMMY_NODE_ID,
                kind: ast::ExprKind::Block(
                    Box::new(ast::Block {
                        stmts: block.stmts,
                        id: block.id,
                        rules: ast::BlockCheckMode::Unsafe(ast::UnsafeSource::CompilerGenerated),
                        span: block.span,
                    }),
                    None,
                ),
                span: DUMMY_SP,
                attrs: ast::AttrVec::new(),
                tokens: None,
            })
        }
    }
}
