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
    /// base -> the suffix to try first: `taken` only grows, so the smallest
    /// free `<base>_<i>` never moves back, and probing from 1 each time made
    /// minting k temporaries cost k².
    next_suffix: FxHashMap<String, u32>,
}

impl Names {
    pub(crate) fn new(func: &Func) -> Names {
        let mut n = Names {
            ssa: FxHashMap::default(),
            params: Vec::new(),
            locals: FxHashMap::default(),
            aliases: FxHashMap::default(),
            taken: FxHashSet::default(),
            next_suffix: FxHashMap::default(),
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
        let next = self.next_suffix.entry(base.clone()).or_insert(1);
        let mut i = *next;
        loop {
            let cand = format!("{base}_{i}");
            if !self.taken.contains(&cand) {
                self.taken.insert(cand.clone());
                *next = i + 1;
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


/// An alloca whose bytes the code addresses piece by piece: an array (the
/// frame, a buffer), a vector slot or an integer wider than 128 bits. Its
/// local is a pointer to byte storage, never a value.
pub(crate) fn is_storage_local(ty: &crate::ir::Ty) -> bool {
    match ty {
        crate::ir::Ty::Array(..) | crate::ir::Ty::Vector(..) => true,
        crate::ir::Ty::Int(bits) => *bits > 128,
        _ => false,
    }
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
    /// The body is one dispatch loop: every bound name has a function-scope
    /// binding the defining block assigns, and dominance runs that block
    /// before any use, whatever the emission order.
    pub(crate) dispatch: bool,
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
            dispatch: false,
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
                next_suffix: FxHashMap::default(),
            },
            types,
            externs: FxHashSet::default(),
            enum_ret: None,
            defined: FxHashSet::default(),
            bound: FxHashSet::default(),
            dispatch: false,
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
            // i128 holds every IR integer's negation; the `as` cast that
            // follows truncates to the target width, two's complement.
            let lit = self.int_lit_suffixed(val, sym::i128);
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

    /// A float literal from LLVM text. Hex constants (`0x3FF0000000000000`)
    /// are the bits of a double; non-finite values become
    /// `f64::from_bits(..)`.
    fn float_lit(&mut self, text: &str) -> Box<ast::Expr> {
        let (negative, body) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text.strip_prefix('+').unwrap_or(text)),
        };
        let hex = body.strip_prefix("0x").or_else(|| body.strip_prefix("f0x"));
        // LLVM's named NaNs: `qnan` is the default quiet NaN, `nan(0xP)` a
        // quiet NaN with payload P, `snan(0xP)` a signaling one.
        let payload = |s: &str| {
            s.strip_suffix(')')
                .and_then(|p| u64::from_str_radix(p.trim_start_matches("0x"), 16).ok())
        };
        let value = if let Some(hex) = hex {
            u64::from_str_radix(hex, 16).ok().map(f64::from_bits)
        } else if body == "qnan" {
            Some(f64::from_bits(0x7FF8_0000_0000_0000))
        } else if let Some(p) = body.strip_prefix("nan(").and_then(payload) {
            Some(f64::from_bits(0x7FF8_0000_0000_0000 | p))
        } else if let Some(p) = body.strip_prefix("snan(").and_then(payload) {
            Some(f64::from_bits(0x7FF0_0000_0000_0000 | p))
        } else {
            body.parse::<f64>().ok()
        };
        let Some(mut value) = value else {
            return dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
                token::LitKind::Float,
                Symbol::intern(&format!("{:?}", 0.0f64)),
                None,
            )));
        };
        if negative {
            value = -value;
        }
        if !value.is_finite() || value.is_sign_negative() {
            let bits = self.int_lit_suffixed(value.to_bits() as u128, sym::u64);
            let from_bits = self.path_expr(&["f64", "from_bits"]);
            return dummy_expr_kind(ast::ExprKind::Call(from_bits, [bits].into_iter().collect()));
        }
        dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
            token::LitKind::Float,
            Symbol::intern(&format!("{value:?}")),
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
                // An alloca read as a pointer value is the local's address:
                // its loads and stores go through the slot directly, so any
                // other pointer use means `&raw mut slot`. The frame and the
                // other storage allocas are already pointers to their bytes.
                let array = self
                    .local_tys
                    .get(name.as_str())
                    .is_some_and(|(ty, _)| is_storage_local(ty));
                if want_ty.is_ptr
                    && name != "v_frame"
                    && !array
                    && self.names.locals.contains_key(name)
                {
                    let name = name.clone();
                    let slot = self.ssa_ref(&name);
                    let address = dummy_expr_kind(ast::ExprKind::AddrOf(
                        ast::BorrowKind::Raw,
                        ast::Mutability::Mut,
                        slot,
                    ));
                    let ty = self.scalar_ty(want_ty);
                    return dummy_expr_kind(ast::ExprKind::Cast(address, Box::new(ty)));
                }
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
            Operand::Global(g) => {
                let address = self.global_ref(g);
                if want_ty.is_ptr {
                    let ty = self.scalar_ty(want_ty);
                    dummy_expr_kind(ast::ExprKind::Cast(address, Box::new(ty)))
                } else {
                    address
                }
            }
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
                // Hex constants whose type the parser did not see: a float
                // when the use wants one, else the integer bits.
                if s.trim_start_matches('-').starts_with("0x") {
                    return if want_ty.is_float { self.float_lit(s) } else { self.int_lit(s) };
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
            arg_tys: Vec::new(),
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
                // In a dispatch loop a bound value is read through its
                // binding even before its block is printed: inlining it
                // there also inlines its own unprinted operands, unfolding
                // a DAG into a tree (exponential on backupD's byte shuffles).
                if self.dispatch && self.bound.contains(name) {
                    let ident = self.names.ssa(name).to_string();
                    return self.path(&ident);
                }
                // Elsewhere pure values are safe to inline at the use site:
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
                // Only a value used more than once is read again. Copying
                // each level of a single-use chain into the cache copied the
                // whole subtree per level: quadratic, and 25 GB on backupD's
                // 28k-instruction `or`/`shl` chains.
                if self.bound.contains(name) {
                    self.cache.insert(name.to_string(), e.kind.clone());
                }
                return e;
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
        // `undef`/`zeroinitializer` of a float (`truncf(float undef)`).
        if want_ty.is_float {
            return self.float_lit("0.0");
        }
        self.int_lit("0")
    }

    fn global_ref(&mut self, g: &str) -> Box<ast::Expr> {
        // The linker's `__ImageBase`: the recompiled module's own base
        // (runtime RVAs such as panic_unwind's ThrowInfo resolve against it).
        if g.trim_matches('"') == "__ImageBase" {
            return dummy_expr_kind(ast::ExprKind::Call(
                self.path("rv_module_base"),
                ThinVec::new(),
            ));
        }
        // Image data lives in the blob, and a function's address is the
        // function item cast to an integer.
        match crate::image::address_of(g.trim_matches('"')) {
            Some(crate::image::Address::Blob(blob, off)) => {
                let call = dummy_expr_kind(ast::ExprKind::Call(
                    self.path(&format!("{blob}_addr")),
                    ThinVec::new(),
                ));
                if off == 0 {
                    return call;
                }
                let offset = self.int_lit_suffixed(off as u64 as u128, sym::usize);
                return self.method_call(call, "wrapping_add", vec![offset]);
            }
            Some(crate::image::Address::Function(f)) => {
                let function = self.path(&f);
                return self.cast_usize(function);
            }
            None => {}
        }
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
    pub(crate) fn float_lit_pub(&mut self, text: &str) -> Box<ast::Expr> {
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
            "atomicrmw" => self.atomicrmw_expr(v),
            "cmpxchg" => self.cmpxchg_expr(v),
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
        let operand_ty = if v.op_ty.raw.starts_with('<') {
            ValTy::parse("i128")
        } else {
            v.op_ty.clone()
        };
        // `x + -k` prints as `x - k`.
        if op == "add" {
            if let Operand::Int(text) = &b {
                if text.starts_with('-') && operand_ty.int_bits.is_some() {
                    let neg = Operand::Int(text[1..].to_string());
                    let l = self.operand(&a, &operand_ty);
                    let r = self.operand(&neg, &operand_ty);
                    return self.method_call(l, "wrapping_sub", vec![r]);
                }
            }
        }
        // Integer division, remainder and shifts take the signedness the
        // opcode names, and wrap like the machine instead of panicking.
        if operand_ty.int_bits.is_some() && !operand_ty.is_bool {
            let unsigned = matches!(op, "udiv" | "urem" | "lshr");
            let method = match op {
                "udiv" | "sdiv" => Some("wrapping_div"),
                "urem" | "srem" => Some("wrapping_rem"),
                "lshr" | "ashr" => Some("wrapping_shr"),
                "shl" => Some("wrapping_shl"),
                _ => None,
            };
            if let Some(method) = method {
                let signed_ty = self.scalar_ty(&operand_ty);
                let l = self.operand(&a, &operand_ty);
                let r = self.operand(&b, &operand_ty);
                let (l, r) = if unsigned {
                    let uty = self.unsigned_ty(&operand_ty);
                    (
                        dummy_expr_kind(ast::ExprKind::Cast(l, Box::new(uty.clone()))),
                        dummy_expr_kind(ast::ExprKind::Cast(r, Box::new(uty))),
                    )
                } else {
                    (l, r)
                };
                let r = if method.ends_with("shl") || method.ends_with("shr") {
                    let u32_ty = self.named_ty("u32");
                    dummy_expr_kind(ast::ExprKind::Cast(r, Box::new(u32_ty)))
                } else {
                    r
                };
                let l = dummy_expr_kind(ast::ExprKind::Paren(l));
                let result = self.method_call(l, method, vec![r]);
                return dummy_expr_kind(ast::ExprKind::Cast(result, Box::new(signed_ty)));
            }
        }
        let l = self.operand(&a, &operand_ty);
        let r = self.operand(&b, &operand_ty);
        let l = self.coerce_ir_value(l, &operand_ty);
        let r = self.coerce_ir_value(r, &operand_ty);
        let l = self.mask_neg_lit(l, &a, &operand_ty);
        let r = self.mask_neg_lit(r, &b, &operand_ty);
        self.binary(kind, l, r)
    }

    /// The unsigned integer type of an IR integer's width (`u8`..`u128`).
    fn unsigned_ty(&mut self, ty: &ValTy) -> ast::Ty {
        let bits = snap_bits(ty.int_bits.unwrap_or(64)).max(8);
        self.named_ty(&format!("u{bits}"))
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
                    8 => sym::i8,
                    16 => sym::i16,
                    32 => sym::i32,
                    64 => sym::i64,
                    _ => sym::i128,
                };
                return self.int_lit_suffixed(masked, suffix);
            }
        }
        e
    }

    fn cmp_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let pred = cmp_predicate(v).unwrap_or_default();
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
        // Float predicates beyond the ordered relations Rust's operators
        // already are: NaN tests and the unordered-or-relation forms.
        if v.opcode == "fcmp" {
            let read = |cx: &mut Self, k: usize| {
                let e = cx.operand(&ops[k], &v.op_ty);
                let ty = cx.scalar_ty(&v.op_ty);
                dummy_expr_kind(ast::ExprKind::Paren(dummy_expr_kind(ast::ExprKind::Cast(
                    e,
                    Box::new(ty),
                ))))
            };
            let nan = |cx: &mut Self, k: usize| {
                let e = read(cx, k);
                cx.method_call(e, "is_nan", vec![])
            };
            let rel = |cx: &mut Self, kind: ast::BinOpKind| {
                let l = read(cx, 0);
                let r = read(cx, 1);
                dummy_expr_kind(ast::ExprKind::Paren(cx.binary(kind, l, r)))
            };
            let not = |e: Box<ast::Expr>| dummy_expr_kind(ast::ExprKind::Unary(ast::UnOp::Not, e));
            match pred.as_str() {
                "uno" => {
                    let (a, b) = (nan(self, 0), nan(self, 1));
                    return self.binary(ast::BinOpKind::BitOr, a, b);
                }
                "ord" => {
                    let (a, b) = (nan(self, 0), nan(self, 1));
                    let either = dummy_expr_kind(ast::ExprKind::Paren(
                        self.binary(ast::BinOpKind::BitOr, a, b),
                    ));
                    return not(either);
                }
                "one" => {
                    let (lt, gt) = (rel(self, ast::BinOpKind::Lt), rel(self, ast::BinOpKind::Gt));
                    return self.binary(ast::BinOpKind::BitOr, lt, gt);
                }
                "ueq" => {
                    let (lt, gt) = (rel(self, ast::BinOpKind::Lt), rel(self, ast::BinOpKind::Gt));
                    let either = dummy_expr_kind(ast::ExprKind::Paren(
                        self.binary(ast::BinOpKind::BitOr, lt, gt),
                    ));
                    return not(either);
                }
                "ult" => return not(rel(self, ast::BinOpKind::Ge)),
                "ule" => return not(rel(self, ast::BinOpKind::Gt)),
                "ugt" => return not(rel(self, ast::BinOpKind::Le)),
                "uge" => return not(rel(self, ast::BinOpKind::Lt)),
                _ => {}
            }
        }
        let l = self.operand(&ops[0], &v.op_ty);
        let r = self.operand(&ops[1], &v.op_ty);
        let l = self.mask_neg_lit(l, &ops[0], &v.op_ty);
        let r = self.mask_neg_lit(r, &ops[1], &v.op_ty);
        // `ult`..`uge` order the operands as unsigned numbers; `slt`..`sge`
        // on pointers order their addresses as signed ones (`len >= 0` on a
        // pointer-typed value), which Rust's pointer comparison never does.
        let (l, r) = if matches!(pred.as_str(), "ult" | "ule" | "ugt" | "uge")
            && v.op_ty.int_bits.is_some_and(|b| b > 1)
        {
            let uty = self.unsigned_ty(&v.op_ty);
            (
                dummy_expr_kind(ast::ExprKind::Cast(l, Box::new(uty.clone()))),
                dummy_expr_kind(ast::ExprKind::Cast(r, Box::new(uty))),
            )
        } else if matches!(pred.as_str(), "slt" | "sle" | "sgt" | "sge") && v.op_ty.is_ptr {
            // `null_mut()` has no pointee for `as i64` to go through.
            let as_i64 = |cx: &mut Self, e: Box<ast::Expr>, op: &Operand| {
                if matches!(op, Operand::Null) {
                    return cx.int_lit_suffixed(0, sym::i64);
                }
                let ity = cx.named_ty("i64");
                dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(ity)))
            };
            (as_i64(self, l, &ops[0]), as_i64(self, r, &ops[1]))
        } else {
            (l, r)
        };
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
        // Rust does not permit integer `as bool` casts. Truncating to i1
        // keeps the low bit.
        if v.ty.is_bool && !v.op_ty.is_bool {
            let inner = self.operand(&ops[0].clone(), &v.op_ty);
            let inner = dummy_expr_kind(ast::ExprKind::Paren(inner));
            let low = self.binary(ast::BinOpKind::BitAnd, inner, self.int_lit("1"));
            let low = dummy_expr_kind(ast::ExprKind::Paren(low));
            return self.binary(ast::BinOpKind::Ne, low, self.int_lit("0"));
        }
        let inner = self.operand(&ops[0].clone(), &v.op_ty);
        let ty = self.scalar_ty(&v.ty);
        // `zext`, `uitofp` read the source as unsigned and `fptoui` makes an
        // unsigned value; signed integer types alone would sign-extend.
        let inner = match v.opcode.as_str() {
            "zext" | "uitofp" if v.op_ty.int_bits.is_some_and(|b| b > 1) => {
                let uty = self.unsigned_ty(&v.op_ty);
                dummy_expr_kind(ast::ExprKind::Cast(inner, Box::new(uty)))
            }
            "fptoui" if v.ty.int_bits.is_some_and(|b| b > 1) => {
                let uty = self.unsigned_ty(&v.ty);
                dummy_expr_kind(ast::ExprKind::Cast(inner, Box::new(uty)))
            }
            "sext" if v.op_ty.is_bool => {
                // i1 true sign-extends to all ones.
                let wide = dummy_expr_kind(ast::ExprKind::Cast(inner, Box::new(ty.clone())));
                let wide = dummy_expr_kind(ast::ExprKind::Paren(wide));
                return self.method_call(wide, "wrapping_neg", vec![]);
            }
            // No `bool as f64`: through an integer, and `sitofp` reads true
            // as -1.
            "uitofp" if v.op_ty.is_bool => {
                let u8_ty = self.named_ty("u8");
                dummy_expr_kind(ast::ExprKind::Cast(inner, Box::new(u8_ty)))
            }
            "sitofp" if v.op_ty.is_bool => {
                let i8_ty = self.named_ty("i8");
                let small = dummy_expr_kind(ast::ExprKind::Cast(inner, Box::new(i8_ty)));
                let small = dummy_expr_kind(ast::ExprKind::Paren(small));
                self.method_call(small, "wrapping_neg", vec![])
            }
            _ => inner,
        };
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
        // the base `%N = load %v_frame` has no Rust binding of its own. The
        // `%N = load %v_frame` copy is elided by the flow pass; resolve
        // through ssa_ref so the base prints as the `frame` local ident.
        let mut base = match &ops[0] {
            Operand::Ssa(base) if self.is_frame_load(base) => self.ssa_ref("v_frame"),
            _ => self.operand(&ops[0].clone(), &ValTy::parse("ptr")),
        };
        // Each index steps over its type's layout: the first over the source
        // element type, the next ones into arrays (element size) or structs
        // (constant field offset).
        let mut cur: Option<String> = v
            .flags
            .iter()
            .find_map(|f| f.strip_prefix("eltty:"))
            .map(|t| t.trim().to_string());
        for (k, op) in ops.iter().skip(1).enumerate() {
            let (scale, next) = match cur.as_deref() {
                None => (1, None),
                Some(t) if k == 0 => (ir_text_layout(t).map_or(1, |l| l.0), Some(t.to_string())),
                Some(t) => match ir_text_aggregate(t) {
                    Some(Aggregate::Sequence(elt)) => {
                        (ir_text_layout(&elt).map_or(1, |l| l.0), Some(elt))
                    }
                    Some(Aggregate::Struct(fields, packed)) => {
                        let index = match op {
                            Operand::Int(text) => text.parse::<usize>().ok(),
                            _ => None,
                        };
                        let Some(index) = index.filter(|i| *i < fields.len()) else {
                            cur = None;
                            continue;
                        };
                        let offset = struct_field_offset(&fields, packed, index);
                        if offset != 0 {
                            let off = self.int_lit_suffixed(offset as u128, sym::usize);
                            base = self.method_call(base, "wrapping_add", vec![off]);
                        }
                        cur = Some(fields[index].clone());
                        continue;
                    }
                    None => (1, None),
                },
            };
            cur = next;
            if is_zero_operand(op) {
                continue;
            }
            let off = self.operand(&op.clone(), &ValTy::parse("i64"));
            let mut off = self.cast_usize(off);
            if scale != 1 {
                let factor = self.int_lit_suffixed(scale as u128, sym::usize);
                off = self.method_call(off, "wrapping_mul", vec![factor]);
            }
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
        // A storage local's ident is already the address of its bytes, so a
        // whole load of it reads through that pointer below.
        if let Operand::Ssa(src) = &ops[0] {
            if (self.names.locals.contains_key(src) || self.names.aliased(src))
                && !self.is_storage_slot(src)
            {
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
        // absolute VA. Cast it to the load's result type before reading;
        // x86 code tolerates any alignment, so the read does too.
        let ptr = self.operand(&ops[0].clone(), &ValTy::parse("ptr"));
        let ptr = dummy_expr_kind(ast::ExprKind::Cast(
            ptr,
            Box::new(self.ptr_to(&v.ty, false)),
        ));
        let read = self.method_call(ptr, "read_unaligned", vec![]);
        self.wrap_unsafe_expr(read, v)
    }

    /// `atomicrmw <op> ptr %p, iN %v` as `AtomicXN::from_ptr(p).fetch_<op>(v,
    /// SeqCst)`. Every recovered ordering is seq_cst on x86 (lock prefix).
    fn atomicrmw_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let operation = v.flags.iter().find_map(|f| f.strip_prefix("op:")).unwrap_or("");
        let method = match operation {
            "xchg" => "swap",
            "add" => "fetch_add",
            "sub" => "fetch_sub",
            "and" => "fetch_and",
            "or" => "fetch_or",
            "xor" => "fetch_xor",
            "nand" => "fetch_nand",
            "max" | "umax" => "fetch_max",
            "min" | "umin" => "fetch_min",
            _ => "",
        };
        let bits = match (v.ty.int_bits, v.ty.is_ptr) {
            (Some(b @ (8 | 16 | 32 | 64)), _) => Some(b.to_string()),
            (_, true) => Some("size".to_string()),
            _ => None,
        };
        let (Some(bits), false, true) = (bits, method.is_empty(), v.operands.len() == 2) else {
            return self.zero_expr(&v.ty);
        };
        let sign = if matches!(operation, "max" | "min") { "i" } else { "u" };
        let scalar = format!("{sign}{bits}");
        let atomic = format!("Atomic{}{bits}", sign.to_uppercase());
        let ptr = self.operand(&v.operands[0].clone(), &ValTy::parse("ptr"));
        let int_ty = self.named_ty(&scalar);
        let ptr = dummy_expr_kind(ast::ExprKind::Cast(
            ptr,
            Box::new(ast::Ty {
                id: DUMMY_NODE_ID,
                kind: ast::TyKind::Ptr(Box::new(int_ty.clone()), ast::Mutability::Mut),
                span: DUMMY_SP,
            }),
        ));
        let from_ptr = self.path_expr(&["core", "sync", "atomic", &atomic, "from_ptr"]);
        let cell = dummy_expr_kind(ast::ExprKind::Call(from_ptr, [ptr].into_iter().collect()));
        let value = self.operand(&v.operands[1].clone(), &ValTy::default());
        let value = dummy_expr_kind(ast::ExprKind::Cast(value, Box::new(int_ty)));
        let order = self.path_expr(&["core", "sync", "atomic", "Ordering", "SeqCst"]);
        let call = self.method_call(cell, method, vec![value, order]);
        let call = self.wrap_unsafe_expr(call, v);
        let ty = self.scalar_ty(&v.ty);
        dummy_expr_kind(ast::ExprKind::Cast(call, Box::new(ty)))
    }

    /// `cmpxchg ptr %p, iN %e, iN %n` as `rv_cmpxchg_uN(p, e, n)` (image.rs),
    /// the old value; `compare_exchange` with SeqCst like `lock cmpxchg`.
    fn cmpxchg_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let bits = match (v.ty.int_bits, v.ty.is_ptr) {
            (Some(b @ (8 | 16 | 32 | 64)), _) => b,
            (_, true) => 64,
            _ => 0,
        };
        if bits == 0 || v.operands.len() != 3 {
            return self.unsupported_typed(&format!("the {}-bit cmpxchg", v.ty.raw), &v.ty);
        }
        let scalar = format!("u{bits}");
        let int_ty = self.named_ty(&scalar);
        let ptr = self.operand(&v.operands[0].clone(), &ValTy::parse("ptr"));
        let ptr = dummy_expr_kind(ast::ExprKind::Cast(
            ptr,
            Box::new(ast::Ty {
                id: DUMMY_NODE_ID,
                kind: ast::TyKind::Ptr(Box::new(int_ty.clone()), ast::Mutability::Mut),
                span: DUMMY_SP,
            }),
        ));
        let mut args = vec![ptr];
        for k in 1..3 {
            let e = self.operand(&v.operands[k].clone(), &v.ty);
            args.push(dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(int_ty.clone()))));
        }
        let f = self.path(&format!("rv_cmpxchg_{scalar}"));
        let call = dummy_expr_kind(ast::ExprKind::Call(f, args.into_iter().collect()));
        let call = self.wrap_unsafe_expr(call, v);
        let ty = self.scalar_ty(&v.ty);
        dummy_expr_kind(ast::ExprKind::Cast(call, Box::new(ty)))
    }

    pub(crate) fn call_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        let callee = v.callee.clone().unwrap_or_default();
        if v.callee_indirect {
            let args = self.site_args(v);
            let fn_ty = self.site_fn_ty(v, v.ty.int_bits != Some(128));
            let ptr = self.ssa_ref(&callee);
            let callee = self.transmute_fn_ptr(ptr, fn_ty);
            let call = dummy_expr_kind(ast::ExprKind::Call(callee, args.into_iter().collect()));
            return self.wrap_unsafe_expr(call, v);
        }
        // The callee's printed signature can type a parameter more precisely
        // than the IR operand (`*mut T` for `ptr`, `u64` for `i64`): `as _`
        // converts each scalar argument to whatever the parameter is. A
        // `bool` parameter (an `i1` argument, or a debug-typed `bool`) is out
        // of reach of an integer `as`, and the operand may be bound as an
        // integer: test its low bit instead.
        let callee = callee.strip_prefix("f_").unwrap_or(&callee).to_string();
        let name = sanitize_owned(&callee);
        let intrinsic = callee.starts_with("llvm.");
        // The memory intrinsics cast their arguments to byte pointers
        // themselves (see `intrinsic`).
        let raw_args = callee.starts_with("llvm.memcpy.")
            || callee.starts_with("llvm.memmove.")
            || callee.starts_with("llvm.memset.");
        let arg_tys = v.arg_tys.clone();
        let args: Vec<Box<ast::Expr>> = v
            .operands
            .iter()
            .enumerate()
            .map(|(k, o)| {
                // An integer literal takes its IR width before `as _`: an
                // unsuffixed literal cast to an inferred type is an `i32`,
                // and `0x0c0d0e0f08090a0b as _` passed 0x08090a0b (sha2's
                // byte-swap mask for `_mm_set_epi64x`, every digest wrong).
                let want = match o {
                    Operand::Int(_) => arg_tys.get(k).cloned().unwrap_or_default(),
                    _ => ValTy::default(),
                };
                let arg = self.operand(o, &want);
                if matches!(o, Operand::Label(_)) || raw_args {
                    return arg;
                }
                let to_bool = !intrinsic
                    && !matches!(o, Operand::Bool(_))
                    && (arg_tys.get(k).is_some_and(|t| t.is_bool)
                        || crate::image::param_is_bool(&name, k));
                if to_bool {
                    let i64_ty = self.scalar_ty(&ValTy::parse("i64"));
                    let wide = dummy_expr_kind(ast::ExprKind::Cast(arg, Box::new(i64_ty)));
                    let wide = dummy_expr_kind(ast::ExprKind::Paren(wide));
                    let low = self.binary(ast::BinOpKind::BitAnd, wide, self.int_lit("1"));
                    let low = dummy_expr_kind(ast::ExprKind::Paren(low));
                    return self.binary(ast::BinOpKind::Ne, low, self.int_lit("0"));
                }
                self.cast_infer(arg)
            })
            .collect();
        if callee.starts_with("llvm.") && !v.opaque {
            return self.intrinsic(&callee, args, v);
        }
        // An instruction the lift left opaque has no Rust spelling: `pause`
        // is a spin-wait hint; anything else stops the program where it runs
        // instead of computing a stand-in.
        if v.opaque {
            // `call void (...) @revenant.asm.<mnemonic>(...)`: the variadic
            // form leaves the parsed callee empty, the text names it.
            let mnemonic: String = v
                .text
                .split_once("@revenant.asm.")
                .map(|(_, rest)| {
                    rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '.').collect()
                })
                .unwrap_or_default();
            if mnemonic == "pause" {
                let f = self.path_expr(&["core", "hint", "spin_loop"]);
                return dummy_expr_kind(ast::ExprKind::Call(f, ThinVec::new()));
            }
            let what = if mnemonic.is_empty() {
                "a call through an undefined pointer".to_string()
            } else {
                format!("the instruction `{mnemonic}`")
            };
            return self.unsupported_typed(&what, &v.ty);
        }
        let name = if name.is_empty() || name == "_" { "revenant_asm_op".to_string() } else { name };
        let wrap = self.externs.contains(&name);
        let name = crate::image::called_ident(&callee).unwrap_or(name);
        let floats: Vec<bool> = v.arg_tys.iter().map(|t| t.is_float).collect();
        let ret = if v.ty.is_void { None } else { Some(v.ty.is_float) };
        if let Some(c_abi) = crate::image::shape_mismatch(&name, &floats, ret) {
            let args = self.site_args(v);
            let fn_ty = self.site_fn_ty(v, c_abi);
            let byte_ptr = ast::Ty {
                id: DUMMY_NODE_ID,
                kind: ast::TyKind::Ptr(Box::new(self.named_ty("u8")), ast::Mutability::Not),
                span: DUMMY_SP,
            };
            let ptr = dummy_expr_kind(ast::ExprKind::Cast(self.path(&name), Box::new(byte_ptr)));
            let callee = self.transmute_fn_ptr(ptr, fn_ty);
            let call = dummy_expr_kind(ast::ExprKind::Call(callee, args.into_iter().collect()));
            return self.wrap_unsafe_expr(call, v);
        }
        let f = self.path(&name);
        let call = dummy_expr_kind(ast::ExprKind::Call(f, args.into_iter().collect()));
        let call = if wrap { self.wrap_unsafe_expr(call, v) } else { call };
        // Likewise the printed return type can differ from the IR one.
        if (v.ty.int_bits.is_some() && !v.ty.is_bool) || v.ty.is_ptr || v.ty.is_float {
            let ty = self.scalar_ty(&v.ty);
            return dummy_expr_kind(ast::ExprKind::Cast(call, Box::new(ty)));
        }
        call
    }

    /// `e as _`: the target type comes from the context (a parameter or the
    /// function's return type).
    pub(crate) fn cast_infer(&self, e: Box<ast::Expr>) -> Box<ast::Expr> {
        let infer = ast::Ty { id: DUMMY_NODE_ID, kind: ast::TyKind::Infer, span: DUMMY_SP };
        dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(infer)))
    }
    /// The arguments of a call typed by the call site: each operand as its
    /// own IR type, pointers as raw pointers.
    fn site_args(&mut self, v: &Value) -> Vec<Box<ast::Expr>> {
        v.operands
            .iter()
            .zip(v.arg_tys.clone())
            .map(|(op, ty)| {
                let arg = self.operand(op, &ty);
                if ty.is_ptr {
                    dummy_expr_kind(ast::ExprKind::Cast(arg, Box::new(self.scalar_ty(&ty))))
                } else {
                    arg
                }
            })
            .collect()
    }

    /// The function pointer type a call site implies: its operand types and
    /// result, through the C ABI or the Rust one.
    fn site_fn_ty(&mut self, v: &Value, c_abi: bool) -> ast::Ty {
        let inputs: ThinVec<ast::Param> = v
            .arg_tys
            .clone()
            .iter()
            .map(|ty| ast::Param {
                attrs: ast::AttrVec::new(),
                ty: Box::new(self.scalar_ty(ty)),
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
        // A lifted function is a Rust `fn`, which returns a 128-bit pair in
        // rax:rdx; `extern "C"` returns i128 in xmm0 on Win64. A pair-
        // returning indirect call (a vtable method handing back `&dyn Any`)
        // targets lifted code, so it calls through the Rust ABI.
        let abi = if !c_abi {
            ast::Extern::None
        } else {
            ast::Extern::Explicit(
                ast::StrLit {
                    symbol: sym::C,
                    suffix: None,
                    symbol_unescaped: sym::C,
                    style: ast::StrStyle::Cooked,
                    span: DUMMY_SP,
                },
                DUMMY_SP,
            )
        };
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
        // The memory intrinsics take byte pointers: `as _` cannot name the
        // pointee, so the arguments come raw and are cast here.
        let byte_ptr = |cx: &mut Self, e: Box<ast::Expr>, m: ast::Mutability| {
            let u8_ty = cx.named_ty("u8");
            let ty = ast::Ty {
                id: DUMMY_NODE_ID,
                kind: ast::TyKind::Ptr(Box::new(u8_ty), m),
                span: DUMMY_SP,
            };
            dummy_expr_kind(ast::ExprKind::Cast(e, Box::new(ty)))
        };
        if name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove.") {
            if args.len() >= 3 {
                let mut it = args.into_iter();
                let dst = byte_ptr(self, it.next().unwrap(), ast::Mutability::Mut);
                let src = byte_ptr(self, it.next().unwrap(), ast::Mutability::Not);
                let len = it.next().unwrap();
                let len = self.cast_usize(len);
                // `rv_mem_copy(dst, src, len)` (image.rs): LLVM's memcpy lets
                // the source equal the destination and a zero length come
                // with null, both of which `core::ptr`'s checks reject.
                let f = self.path("rv_mem_copy");
                let call = dummy_expr_kind(ast::ExprKind::Call(
                    f,
                    [dst, src, len].into_iter().collect(),
                ));
                return self.wrap_unsafe_expr(call, v);
            }
            return self.zero_expr(&v.ty);
        }
        if name.starts_with("llvm.memset.") && !args.is_empty() {
            if args.len() >= 3 {
                let mut it = args.into_iter();
                let dst = byte_ptr(self, it.next().unwrap(), ast::Mutability::Mut);
                let val = it.next().unwrap();
                let u8_ty = self.named_ty("u8");
                let val = dummy_expr_kind(ast::ExprKind::Cast(val, Box::new(u8_ty)));
                let len = it.next().unwrap();
                let len = self.cast_usize(len);
                let f = self.path("rv_mem_set");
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
        // An intrinsic with no Rust spelling stops the program where it runs.
        self.unsupported_typed(&format!("the intrinsic `{name}`"), &v.ty)
    }

    /// `rv_unsupported("...")` (image.rs): the `!` call standing for an
    /// operation the emitter cannot spell.
    fn unsupported(&mut self, what: &str) -> Box<ast::Expr> {
        let f = self.path("rv_unsupported");
        let lit = dummy_expr_kind(ast::ExprKind::Lit(token::Lit::new(
            token::LitKind::Str,
            Symbol::intern(&what.replace('\\', "\\\\").replace('"', "\\\"")),
            None,
        )));
        dummy_expr_kind(ast::ExprKind::Call(f, [lit].into_iter().collect()))
    }

    /// `unsupported` typed as `ty`: `if true { rv_unsupported(..) } else {
    /// 0 as T }`. A local bound to a bare `!` call falls back to `()`
    /// (rustc rejects that around unsafe calls); the else arm only names
    /// the type and never runs.
    fn unsupported_typed(&mut self, what: &str, ty: &ValTy) -> Box<ast::Expr> {
        let call = self.unsupported(what);
        if ty.is_void {
            return call;
        }
        let zero = self.zero_expr(ty);
        let typed = dummy_expr_kind(ast::ExprKind::Cast(zero, Box::new(self.scalar_ty(ty))));
        let els = dummy_expr_kind(ast::ExprKind::Block(
            dummy_block(vec![dummy_stmt(ast::StmtKind::Expr(typed))]),
            None,
        ));
        dummy_expr_kind(ast::ExprKind::If(
            self.bool_lit(true),
            dummy_block(vec![dummy_stmt(ast::StmtKind::Expr(call))]),
            Some(els),
        ))
    }

    fn extract_expr(&mut self, v: &Value) -> Box<ast::Expr> {
        if let Some(Operand::Ssa(name)) = v.operands.first() {
            let name = name.clone();
            // A `cmpxchg` local holds the old value (field 0); field 1, the
            // success bit, is whether it matched the expected operand.
            if v.opcode == "extractvalue"
                && matches!(v.operands.get(1), Some(Operand::Int(i)) if i.trim() == "1")
            {
                if let Some(cx) = self.values.lookup(&name).filter(|c| c.opcode == "cmpxchg").cloned() {
                    if cx.operands.len() == 3 {
                        let ty = self.scalar_ty(&cx.ty);
                        let old = self.ssa_ref(&name);
                        let old = dummy_expr_kind(ast::ExprKind::Cast(old, Box::new(ty.clone())));
                        let expected = self.operand(&cx.operands[1], &cx.ty);
                        let expected = dummy_expr_kind(ast::ExprKind::Cast(expected, Box::new(ty)));
                        let eq = self.binary(
                            ast::BinOpKind::Eq,
                            dummy_expr_kind(ast::ExprKind::Paren(old)),
                            dummy_expr_kind(ast::ExprKind::Paren(expected)),
                        );
                        return dummy_expr_kind(ast::ExprKind::Paren(eq));
                    }
                }
            }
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
        // `72 as _ as usize` leaves the inner `_` uninferable (E0282): a
        // constant memcpy length arrives as an inferred cast, so retarget it.
        let inferred = matches!(&e.kind, ast::ExprKind::Cast(_, ty) if matches!(ty.kind, ast::TyKind::Infer));
        let e = if inferred {
            match (*e).kind {
                ast::ExprKind::Cast(inner, _) => inner,
                _ => unreachable!(),
            }
        } else {
            e
        };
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
            Some(8) => if signed.unwrap_or(true) { "i8" } else { "u8" },
            Some(16) => if signed.unwrap_or(true) { "i16" } else { "u16" },
            Some(32) => if signed.unwrap_or(true) { "i32" } else { "u32" },
            Some(64) => if signed.unwrap_or(true) { "i64" } else { "u64" },
            Some(128) => if signed.unwrap_or(true) { "i128" } else { "u128" },
            _ => if signed.unwrap_or(true) { "i64" } else { "u64" },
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
        // Numerics are unsigned by default: `icmp` on bare `1` should test
        // `1u32 != 0`, never `1i64 != 0` (E0277 against u32 operands).
        let want = if matches!(op, Operand::Int(_)) {
            ValTy::parse("u32")
        } else {
            ValTy::parse("i32")
        };
        let e = self.operand(&op.clone(), &want);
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
    /// never `*slot`; a storage local writes through the pointer it binds.
    pub(crate) fn store_stmt(&mut self, v: &Value) -> ast::Stmt {
        let ops = v.operands.clone();
        if ops.len() < 2 {
            return dummy_stmt(ast::StmtKind::Semi(self.zero_expr(&v.ty)));
        }
        // `store <val>, <ptr>`: value first, pointer second.
        let val = self.operand(&ops[0].clone(), &v.op_ty);
        if let Operand::Ssa(dst) = &ops[1] {
            if (self.names.locals.contains_key(dst) || self.names.aliased(dst))
                && !self.is_storage_slot(dst)
            {
                let val = match self.local_tys.get(dst).cloned() {
                    Some((crate::ir::Ty::Int(bits), di))
                        if Some(bits) != v.op_ty.int_bits =>
                    {
                        let target = self.types.ty(&crate::ir::Ty::Int(bits), &di);
                        dummy_expr_kind(ast::ExprKind::Cast(val, Box::new(target)))
                    }
                    Some((ty @ crate::ir::Ty::Ptr(_), di)) if !v.op_ty.is_ptr => {
                        let target = self.types.ty(&ty, &di);
                        dummy_expr_kind(ast::ExprKind::Cast(val, Box::new(target)))
                    }
                    // Same width with the other signedness: convert to
                    // whatever the local was declared as.
                    Some((
                        crate::ir::Ty::Int(_)
                        | crate::ir::Ty::Ptr(_)
                        | crate::ir::Ty::Float
                        | crate::ir::Ty::Double,
                        _,
                    )) if (v.op_ty.int_bits.is_some() && !v.op_ty.is_bool)
                        || v.op_ty.is_ptr
                        || v.op_ty.is_float =>
                    {
                        self.cast_infer(val)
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
        let write = self.method_call(ptr, "write_unaligned", vec![val]);
        let block = dummy_block(vec![dummy_stmt(ast::StmtKind::Semi(write))]);
        let unsafe_blk = make_unsafe(dummy_expr_kind(ast::ExprKind::Block(block, None)));
        dummy_stmt(ast::StmtKind::Expr(unsafe_blk))
    }

    /// A local declared as storage (an array, a vector slot, a wide integer:
    /// `is_storage_local`) binds a pointer to its bytes, so whole loads and
    /// stores go through that pointer. The frame and spill aliases keep
    /// their own handling.
    fn is_storage_slot(&self, name: &str) -> bool {
        name != "v_frame"
            && !self.names.aliased(name)
            && self.local_tys.get(name).is_some_and(|(ty, _)| is_storage_local(ty))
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

/// The `icmp`/`fcmp` predicate among a compare's flags. LLVM prints
/// `samesign` (and fast-math flags on `fcmp`) before the predicate, so the
/// first flag is not always it.
fn cmp_predicate(v: &Value) -> Option<String> {
    const PREDICATES: &[&str] = &[
        "eq", "ne", "ugt", "uge", "ult", "ule", "sgt", "sge", "slt", "sle", "false", "true",
        "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "une", "uno",
    ];
    v.flags.iter().find(|f| PREDICATES.contains(&f.as_str())).cloned()
}

/// An aggregate IR type's shape, from its printed text.
enum Aggregate {
    /// `[N x T]` / `<N x T>`: the element type.
    Sequence(String),
    /// `{ T1, T2 }` (`<{ ... }>` packed): field types and packedness.
    Struct(Vec<String>, bool),
}

/// Top-level comma split of an aggregate's member list.
fn split_members(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '[' | '{' | '<' | '(' => depth += 1,
            ']' | '}' | '>' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn ir_text_aggregate(t: &str) -> Option<Aggregate> {
    let t = t.trim();
    if let Some(inner) = t.strip_prefix("<{").and_then(|s| s.strip_suffix("}>")) {
        return Some(Aggregate::Struct(split_members(inner), true));
    }
    if let Some(inner) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        return Some(Aggregate::Struct(split_members(inner), false));
    }
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .or_else(|| t.strip_prefix('<').and_then(|s| s.strip_suffix('>')))?;
    let (_, elt) = inner.split_once(" x ")?;
    Some(Aggregate::Sequence(elt.trim().to_string()))
}

/// Byte size and alignment of an IR type from its printed text (x86-64
/// data layout); `None` for named types this text cannot resolve.
fn ir_text_layout(t: &str) -> Option<(u64, u64)> {
    let t = t.trim();
    match t {
        "ptr" => return Some((8, 8)),
        "half" | "bfloat" => return Some((2, 2)),
        "float" => return Some((4, 4)),
        "double" => return Some((8, 8)),
        "x86_fp80" | "fp128" => return Some((16, 16)),
        _ => {}
    }
    if let Some(bits) = t.strip_prefix('i').and_then(|b| b.parse::<u64>().ok()) {
        let size = bits.div_ceil(8).next_power_of_two();
        return Some((size, size.min(16)));
    }
    let count = |s: &str| -> Option<u64> {
        let s = s.trim();
        let inner = s
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .or_else(|| s.strip_prefix('<').and_then(|s| s.strip_suffix('>')))?;
        inner.split_once(" x ")?.0.trim().parse().ok()
    };
    match ir_text_aggregate(t)? {
        Aggregate::Sequence(elt) => {
            let (size, align) = ir_text_layout(&elt)?;
            let n = count(t)?;
            if t.starts_with('<') {
                let total = (n * size).next_power_of_two();
                Some((total, total.min(16)))
            } else {
                Some((n * size, align))
            }
        }
        Aggregate::Struct(fields, packed) => {
            let mut offset = 0u64;
            let mut max_align = 1u64;
            for field in &fields {
                let (size, align) = ir_text_layout(field)?;
                let align = if packed { 1 } else { align };
                offset = offset.next_multiple_of(align) + size;
                max_align = max_align.max(align);
            }
            Some((offset.next_multiple_of(max_align), max_align))
        }
    }
}

/// Byte offset of field `index` in a struct with these field types.
fn struct_field_offset(fields: &[String], packed: bool, index: usize) -> u64 {
    let mut offset = 0u64;
    for (k, field) in fields.iter().enumerate() {
        let (size, align) = ir_text_layout(field).unwrap_or((8, 8));
        let align = if packed { 1 } else { align };
        offset = offset.next_multiple_of(align);
        if k == index {
            return offset;
        }
        offset += size;
    }
    offset
}
