//! SSA value table: parses each instruction's printed text into operands.
//!
//! The dump gives one printed line per instruction (e.g.
//! `%x = add i32 %a, 1`). Both the expression pass and the control-flow pass
//! read from this table: expressions resolve `%name` operands to the value
//! that defined them, and the flow pass reads terminators (`br`, `switch`,
//! `ret`, ...) for successors.

use rustc_data_structures::fx::FxHashMap;

use crate::ir::{Func, Insn};

/// A parsed operand reference inside an instruction's text.
#[derive(Debug, Clone)]
pub(crate) enum Operand {
    /// `%name` SSA value.
    Ssa(String),
    /// Integer literal text as written (`1`, `-4`, `0x10`).
    Int(String),
    /// Float literal text as written.
    Float(String),
    /// `true` / `false`.
    Bool(bool),
    /// `null`, `none`, `zeroinitializer`, `undef`, `poison`.
    Null,
    /// A global or function name (`@g_...`, `@sub_...`).
    Global(String),
    /// A basic-block label (`label %bb_...`).
    Label(String),
    /// Anything else (kept so lowering degrades to a zero init, never fails).
    Other(String),
}

/// Type text of one operand or result, as printed (`i32`, `ptr`, `float`...).
#[derive(Debug, Clone, Default)]
pub(crate) struct ValTy {
    pub(crate) raw: String,
    /// Integer width when the type is `iN`; `None` otherwise.
    pub(crate) int_bits: Option<u32>,
    pub(crate) is_ptr: bool,
    pub(crate) is_float: bool,
    pub(crate) is_bool: bool,
    pub(crate) is_void: bool,
}

impl ValTy {
    pub(crate) fn parse(raw: &str) -> ValTy {
        let raw = raw.trim().to_string();
        let mut v = ValTy { raw: raw.clone(), ..Default::default() };
        if raw == "void" {
            v.is_void = true;
        } else if raw == "i1" {
            v.is_bool = true;
            v.int_bits = Some(1);
        } else if let Some(bits) = raw.strip_prefix('i').and_then(|b| b.parse::<u32>().ok()) {
            v.int_bits = Some(bits);
        } else if raw == "ptr" || raw.starts_with("ptr ") || raw.ends_with('*') {
            v.is_ptr = true;
        } else if matches!(raw.as_str(), "half" | "float" | "double" | "fp128" | "x86_fp80" | "bfloat") {
            v.is_float = true;
        }
        v
    }

    pub(crate) fn int_or_bool_bits(&self) -> Option<u32> {
        self.int_bits
    }
}

/// One non-terminator instruction, parsed for expression lowering.
#[derive(Debug, Clone)]
pub(crate) struct Value {
    /// SSA result name without `%`; empty for void instructions.
    pub(crate) name: String,
    pub(crate) opcode: String,
    /// Type of the result (for `call`, the return type).
    pub(crate) ty: ValTy,
    /// Operand type as printed (shared by both operands for most opcodes).
    pub(crate) op_ty: ValTy,
    pub(crate) operands: Vec<Operand>,
    /// For `call`/`invoke`: each argument's IR type, by position.
    pub(crate) arg_tys: Vec<ValTy>,
    /// Extra flags parsed from the text: `nuw`/`nsw`, predicate for
    /// `icmp`/`fcmp`, `inbounds` for `getelementptr`, calling convention
    /// noise is dropped.
    pub(crate) flags: Vec<String>,
    /// Callee for `call` instructions (`@name` without `@`, or `%ptr`).
    pub(crate) callee: Option<String>,
    pub(crate) callee_indirect: bool,
    /// Full original text (used for opaque fallback comments).
    pub(crate) text: String,
    /// Whether the wrapper marked this `!revenant.opaque`.
    pub(crate) opaque: bool,
}

impl Value {
    fn void(opcode: &str, text: &str) -> Value {
        Value {
            name: String::new(),
            opcode: opcode.to_string(),
            ty: ValTy::parse("void"),
            op_ty: ValTy::default(),
            operands: Vec::new(),
            arg_tys: Vec::new(),
            flags: Vec::new(),
            callee: None,
            callee_indirect: false,
            text: text.to_string(),
            opaque: true,
        }
    }
}

/// Terminator of one block: successors plus the condition/select value.
#[derive(Debug, Clone)]
pub(crate) struct Terminator {
    pub(crate) opcode: String,
    /// Successor block indices (resolved against [`Func::blocks`]).
    pub(crate) succs: Vec<usize>,
    /// Condition operand for conditional `br` / `switch` value.
    pub(crate) cond: Option<Operand>,
    pub(crate) cond_ty: ValTy,
    /// `switch` cases as (value text, successor index).
    pub(crate) cases: Vec<(String, usize)>,
    /// Return operand for `ret`.
    pub(crate) ret: Option<Operand>,
    pub(crate) ret_ty: ValTy,
    pub(crate) text: String,
}

/// Per-function SSA table.
#[derive(Default)]
pub(crate) struct Values {
    /// result name -> defining value.
    pub(crate) by_name: FxHashMap<String, Value>,
    /// block index -> values defined in that block, in order.
    pub(crate) per_block: Vec<Vec<String>>,
    /// block index -> terminator, if the last instruction parsed as one.
    pub(crate) terms: FxHashMap<usize, Terminator>,
    /// block index -> raw successor names (unresolved), for diagnostics.
    pub(crate) raw_succs: FxHashMap<usize, Vec<String>>,
}

impl Values {
    pub(crate) fn build(func: &Func) -> Values {
        let mut v = Values::default();
        v.per_block.resize(func.blocks.len(), Vec::new());
        let name_to_idx: FxHashMap<&str, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        for (bi, block) in func.blocks.iter().enumerate() {
            for insn in &block.insns {
                if is_terminator(&insn.opcode) {
                    let term = parse_terminator(insn, &name_to_idx);
                    v.raw_succs.insert(
                        bi,
                        term.succs.iter().map(|s| s.to_string()).collect(),
                    );
                    v.terms.insert(bi, term);
                    if insn.opcode == "invoke" {
                        let mut value = parse_value(insn);
                        value.opcode = "call".to_string();
                        if value.name.is_empty() {
                            value.name = format!("__rv_invoke_{bi}_{}", v.by_name.len());
                        }
                        v.per_block[bi].push(value.name.clone());
                        v.by_name.insert(value.name.clone(), value);
                    }
                    continue;
                }
                let value = parse_value(insn);
                if !value.name.is_empty() {
                    v.per_block[bi].push(value.name.clone());
                    v.by_name.insert(value.name.clone(), value);
                } else if !matches!(
                    insn.opcode.as_str(),
                    "store" | "fence" | "call" | "invoke" | "dbg.declare" | "dbg.value"
                ) {
                    // Void non-store instructions (e.g. `call void`) still
                    // carry call effects; keep them under a synthetic name so
                    // the expression pass emits them.
                    let synth = format!("__rv_void_{bi}_{}", v.by_name.len());
                    let mut vv = parse_value(insn);
                    vv.name = synth.clone();
                    v.per_block[bi].push(synth.clone());
                    v.by_name.insert(synth, vv);
                } else if insn.opcode == "call" {
                    let synth = format!("__rv_void_{bi}_{}", v.by_name.len());
                    let mut vv = parse_value(insn);
                    vv.name = synth.clone();
                    v.per_block[bi].push(synth.clone());
                    v.by_name.insert(synth, vv);
                } else if insn.opcode == "store" {
                    let synth = format!("__rv_store_{bi}_{}", v.by_name.len());
                    let mut vv = parse_value(insn);
                    vv.name = synth.clone();
                    v.per_block[bi].push(synth.clone());
                    v.by_name.insert(synth, vv);
                }
            }
        }
        v
    }

    pub(crate) fn lookup(&self, name: &str) -> Option<&Value> {
        self.by_name.get(name)
    }
}

fn is_terminator(opcode: &str) -> bool {
    matches!(
        opcode,
        "ret" | "br" | "switch" | "unreachable" | "resume" | "invoke" | "catchswitch" | "cleanupret"
    )
}

/// Strip trailing `, !metadata ...` attachments from a printed instruction:
/// the dump keeps them in `text`, but operands end before the first
/// top-level `!` (e.g. `ret i32 %v, !dbg !12` or `br ..., !revenant.va !15`).
pub(crate) fn strip_metadata_suffix(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quote = !in_quote,
            b'(' | b'[' | b'{' | b'<' if !in_quote => depth += 1,
            b')' | b']' | b'}' | b'>' if !in_quote && depth > 0 => depth -= 1,
            b'!' if !in_quote && depth == 0 => {
                // `!=` never starts an attachment; metadata does.
                if bytes.get(i + 1).is_some_and(|b| *b != b'=') {
                    // Trim BOTH ends: `I.print` indents every instruction
                    // with two leading spaces, and only the no-metadata path
                    // below used to drop them. Keeping them left the opcode
                    // word inside `rest` (`"  call void @f(..)"` parsed as
                    // call-type `call`), which made void calls bind bogus
                    // `let`s and poisoned store op types.
                    return text[..i].trim().trim_end_matches(',');
                }
            }
            _ => {}
        }
        i += 1;
    }
    text.trim()
}

/// Split `%x = opcode ...` into (result, rest).
fn split_result(text: &str) -> (String, &str) {
    let t = strip_metadata_suffix(text);
    if let Some(eq) = t.find(" = ") {
        let lhs = t[..eq].trim();
        if let Some(name) = lhs.strip_prefix('%').or_else(|| lhs.strip_prefix('@')) {
            return (unquote_ssa(name), t[eq + 3..].trim());
        }
    }
    (String::new(), t)
}

fn unquote_ssa(name: &str) -> String {
    let name = name.trim();
    if name.starts_with('"') && name.ends_with('"') && name.len() >= 2 {
        name[1..name.len() - 1].to_string()
    } else {
        name.to_string()
    }
}

/// Split a comma-separated operand list at depth zero (ignores commas inside
/// parens/brackets and inside quoted SSA names).
fn split_operands(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' if !in_quote => in_quote = true,
            b'"' if in_quote => in_quote = false,
            b'(' | b'[' | b'<' | b'{' if !in_quote => depth += 1,
            b')' | b']' | b'>' | b'}' if !in_quote && depth > 0 => depth -= 1,
            b',' if !in_quote && depth == 0 => {
                out.push(s[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Parse one `type value` operand (`i32 %x`, `i32 4`, `ptr @g`, ...).
pub(crate) fn parse_typed_operand(s: &str) -> (ValTy, Operand) {
    let s = s.trim();
    // `label %bb_x` form.
    if let Some(rest) = s.strip_prefix("label ") {
        return (ValTy::default(), Operand::Label(ssa_or_bare(rest.trim())));
    }
    // Find the split between the type and the value: the value starts at the
    // last top-level token boundary. Types never contain `%`, `@`, or a bare
    // leading `-`/digit, so split there when present.
    if let Some(pos) = split_ty_val(s) {
        let val = s[pos..].trim().to_string();
        let ty = ValTy::parse(&s[..pos]);
        let operand = parse_value_token(&val, &ty);
        return (ty, operand);
    }
    // Bare tokens with no type prefix (`0`, `undef`, `true` in case lists):
    // parse them as values so they lower to literals, not opaque idents.
    return (ValTy::default(), parse_value_token(s, &ValTy::default()));
}

/// Index in `s` where the value starts, or `None` if `s` is a bare token.
fn split_ty_val(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut last_space: Option<usize> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' if depth == 0 => {
                let prefix = s[..i].trim_end();
                // The value starts at the opcode, before any flags between it
                // and `(` (`getelementptr inbounds (...)`).
                let token = |at: usize| prefix[at..].split([' ', '\t']).next().unwrap_or("");
                let mut start = prefix.rfind([' ', '\t']).map_or(0, |sp| sp + 1);
                while matches!(
                    token(start),
                    "inbounds" | "nuw" | "nsw" | "nusw" | "inrange" | "exact" | "disjoint"
                ) && start > 0
                {
                    let before = prefix[..start].trim_end();
                    start = before.rfind([' ', '\t']).map_or(0, |sp| sp + 1);
                }
                if is_const_expr_opcode(token(start)) {
                    return if start == 0 { None } else { Some(start) };
                }
                depth += 1;
            }
            b'(' => depth += 1,
            b'[' | b'<' | b'{' => depth += 1,
            b')' | b']' | b'>' | b'}' if depth > 0 => depth -= 1,
            b' ' | b'\t' if depth == 0 => last_space = Some(i),
            b'%' | b'@' if depth == 0 => {
                // `%x` / `@g` always start the value; the type is everything
                // before the preceding space.
                if let Some(sp) = last_space {
                    return Some(sp + 1);
                }
                return Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    // No sigil: `i32 4`, `i1 true`, `ptr null`.
    last_space.map(|sp| sp + 1)
}
fn is_const_expr_opcode(opcode: &str) -> bool {
    matches!(
        opcode,
        "getelementptr"
            | "ptrtoint"
            | "inttoptr"
            | "bitcast"
            | "addrspacecast"
            | "trunc"
            | "zext"
            | "sext"
            | "fptrunc"
            | "fpext"
            | "fptoui"
            | "fptosi"
            | "uitofp"
            | "sitofp"
            | "icmp"
            | "fcmp"
            | "select"
            | "extractvalue"
            | "insertvalue"
            | "splat"
            | "add"
            | "sub"
            | "mul"
            | "and"
            | "or"
            | "xor"
            | "shl"
            | "lshr"
            | "ashr"
            | "udiv"
            | "sdiv"
            | "urem"
            | "srem"
    )
}

fn ssa_or_bare(s: &str) -> String {
    let s = s.trim().trim_start_matches('%');
    unquote_ssa(s)
}

fn parse_value_token(tok: &str, ty: &ValTy) -> Operand {
    let tok = tok.trim();
    if let Some(rest) = tok.strip_prefix('%') {
        return Operand::Ssa(unquote_ssa(rest));
    }
    if let Some(rest) = tok.strip_prefix('@') {
        return Operand::Global(unquote_ssa(rest));
    }
    if tok == "true" {
        return Operand::Bool(true);
    }
    if tok == "false" {
        return Operand::Bool(false);
    }
    if matches!(tok, "null" | "none" | "zeroinitializer" | "undef" | "poison") {
        return Operand::Null;
    }
    let decimal_float = tok.contains(['.', 'e']) && tok.parse::<f64>().is_ok();
    // Newer LLVM prints hex float bits as `f0x...`, and special values by
    // name: `+inf`, `-qnan`, `+nan(0x1)`, `-snan(0x2)`.
    let unsigned = tok.trim_start_matches(['-', '+']);
    let hex_float = unsigned.starts_with("f0x")
        || unsigned == "inf"
        || unsigned == "qnan"
        || unsigned.starts_with("nan(")
        || unsigned.starts_with("snan(");
    if ty.is_float || decimal_float || hex_float {
        if tok.parse::<f64>().is_ok()
            || hex_float
            || tok.starts_with("0x")
            || tok.starts_with("-0x")
        {
            return Operand::Float(tok.to_string());
        }
        return Operand::Other(tok.to_string());
    }
    if tok.parse::<i128>().is_ok()
        || tok.parse::<u128>().is_ok()
        || (tok.starts_with('-') && tok[1..].parse::<u128>().is_ok())
        || tok.starts_with("0x")
        || tok.starts_with("-0x")
    {
        return Operand::Int(tok.to_string());
    }
    Operand::Other(tok.to_string())
}
/// Parse one instruction for the `insn()` statement helper (public so the
/// expression module can reuse it without rebuilding the whole table).
pub(crate) fn parse_value_for_stmt(insn: &Insn) -> Value {
    parse_value(insn)
}


fn parse_value(insn: &Insn) -> Value {
    // Opaque asm calls parse like normal calls (keeping the callee) and get
    // flagged below; dropping them to void loses the name (`_()`).
    let (name, mut rest) = split_result(&insn.text);
    // Drop the opcode word: rest starts with it (`add i32 ...`). Trim any
    // leading whitespace the dump's instruction indentation left behind so
    // the first token is the opcode, not an empty string.
    rest = rest.trim_start();
    if let Some(sp) = rest.find([' ', '\t']) {
        let (op, tail) = (&rest[..sp], rest[sp..].trim());
        if op == insn.opcode || insn.opcode.ends_with(op) {
            rest = tail;
        }
    }
    let mut v = Value {
        // The dump writes `ValueName()` for the result slot: unnamed void
        // instructions come through as `<badref>`, and unnamed values keep
        // their `%` sigil. Normalize both to a usable name (or empty for
        // void) so every void instruction doesn't share one `<badref>` key.
        name: {
            if !name.is_empty() {
                name
            } else {
                let raw = insn.result.trim().trim_start_matches('%');
                if raw.is_empty() || raw == "-" || raw.starts_with('<') {
                    String::new()
                } else {
                    raw.to_string()
                }
            }
        },
        opcode: insn.opcode.clone(),
        ty: ValTy::default(),
        op_ty: ValTy::default(),
        operands: Vec::new(),
        arg_tys: Vec::new(),
        flags: Vec::new(),
        callee: None,
        callee_indirect: false,
        text: insn.text.clone(),
        opaque: false,
    };
    match insn.opcode.as_str() {
        "call" | "invoke" => parse_call(rest, &mut v),
        "phi" => parse_phi(rest, &mut v),
        "getelementptr" => parse_gep(rest, &mut v),
        "icmp" | "fcmp" => parse_cmp(rest, &mut v),
        "select" => parse_select(rest, &mut v),
        "load" => parse_typed_first(rest, &mut v),
        "atomicrmw" => parse_atomicrmw(rest, &mut v),
        "cmpxchg" => parse_cmpxchg(rest, &mut v),
        "store" => parse_store(rest, &mut v),
        "alloca" => parse_alloca(rest, &mut v),
        "extractvalue" => {
            parse_generic(rest, &mut v);
            type_flag_pair_field(&mut v);
        }
        "extractelement" => parse_generic(rest, &mut v),
        "insertvalue" | "insertelement" | "shufflevector" => parse_insert(rest, &mut v),
        "ptrtoint" | "inttoptr" | "bitcast" | "trunc" | "zext" | "sext"
        | "fptoui" | "fptosi" | "uitofp" | "sitofp" | "fptrunc" | "fpext"
        | "addrspacecast" => parse_cast(rest, &mut v),
        _ => parse_generic(rest, &mut v),
    }
    if insn.text.contains("revenant.asm") {
        v.opaque = true;
    }
    v
}

/// Parse `cast <source-ty> <source> to <result-ty>`.
pub(crate) fn parse_cast(rest: &str, v: &mut Value) {
    let Some((source, result)) = rest.rsplit_once(" to ") else {
        return;
    };
    let (source_ty, operand) = parse_typed_operand(source);
    v.op_ty = source_ty;
    v.operands.push(operand);
    v.ty = ValTy::parse(result);
}

/// `insertvalue <agg-ty> <agg>, <elt-ty> <elt>, <idx>, ...`: keep the
/// aggregate and element operands plus the index path in flags.
pub(crate) fn parse_insert(rest: &str, v: &mut Value) {
    let parts = split_operands(rest);
    if parts.len() < 2 {
        parse_generic(rest, v);
        return;
    }
    // First part is `<agg-ty> <agg>`; the aggregate type is the result type.
    let (agg_ty, agg) = parse_typed_operand(&parts[0]);
    v.ty = agg_ty.clone();
    v.op_ty = agg_ty;
    v.operands.push(agg);
    // Second part is `<elt-ty> <elt>`.
    let (elt_ty, elt) = parse_typed_operand(&parts[1]);
    v.operands.push(elt);
    let _ = elt_ty;
    // Remaining parts are plain indices.
    for idx in parts.iter().skip(2) {
        v.flags.push(format!("idx:{}", idx.trim()));
    }
}

pub(crate) fn take_flags(rest: &mut &str, v: &mut Value) {
    const FLAGS: &[&str] = &[
        "nuw", "nsw", "exact", "inbounds", "nneg", "disjoint", "samesign", "inrange", "fast",
        "nnan", "ninf", "nsz", "arcp",
        "contract", "afn", "reassoc", "volatile", "atomic", "unordered", "monotonic",
        "acquire", "release", "acq_rel", "seq_cst", "tail", "notail", "musttail", "fastcc",
    ];
    loop {
        let mut hit = false;
        for f in FLAGS {
            if let Some(tail) = rest.strip_prefix(f).filter(|t| t.starts_with([' ', '\t', ','])) {
                v.flags.push(f.to_string());
                *rest = tail.trim_start_matches([' ', '\t']).trim_start_matches(',').trim();
                hit = true;
                break;
            }
        }
        if !hit {
            break;
        }
    }
}

pub(crate) fn parse_generic(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    // Leading result type (`add i32 %a, %b`, `fadd float ...`).
    let parts = split_operands(rest);
    if parts.is_empty() {
        return;
    }
    // The first part carries `type value`; later parts too.
    let mut first = true;
    for p in &parts {
        let (ty, op) = parse_typed_operand(p);
        if first {
            // For binary ops the printed type is the operand type; keep it.
            v.op_ty = ty.clone();
            v.ty = ty;
            first = false;
        }
        v.operands.push(op);
    }
    // Unary ops (`fneg float %x`) parse the same way.
}

fn parse_atomicrmw(rest: &str, v: &mut Value) {
    let rest = rest.trim_start();
    let rest = rest.strip_prefix("volatile").map(str::trim_start).unwrap_or(rest);
    let Some((operation, rest)) = rest.split_once(char::is_whitespace) else {
        return;
    };
    v.flags.push(format!("op:{operation}"));
    let parts = split_operands(rest);
    if parts.len() < 2 {
        return;
    }
    let (_, ptr) = parse_typed_operand(&parts[0]);
    let mut value = parts[1].trim();
    if let Some((head, order)) = value.rsplit_once(char::is_whitespace) {
        if matches!(
            order.trim(),
            "unordered" | "monotonic" | "acquire" | "release" | "acq_rel" | "seq_cst"
        ) {
            value = head.trim_end();
        }
    }
    let (ty, value) = parse_typed_operand(value);
    v.ty = ty.clone();
    v.op_ty = ty;
    v.operands.push(ptr);
    v.operands.push(value);
}

/// `cmpxchg [weak] [volatile] ptr %p, iN %expected, iN %new <ord> <ord>`:
/// operands `[p, expected, new]`, typed as the old value it yields.
fn parse_cmpxchg(rest: &str, v: &mut Value) {
    let mut rest = rest.trim_start();
    for word in ["weak", "volatile"] {
        rest = rest.strip_prefix(word).map(str::trim_start).unwrap_or(rest);
    }
    let parts = split_operands(rest);
    if parts.len() < 3 {
        return;
    }
    let mut new = parts[2].trim();
    while let Some((head, word)) = new.rsplit_once(char::is_whitespace) {
        let word = word.trim();
        if !matches!(word, "unordered" | "monotonic" | "acquire" | "release" | "acq_rel" | "seq_cst")
            && !word.starts_with("syncscope(")
        {
            break;
        }
        new = head.trim_end();
    }
    let (_, ptr) = parse_typed_operand(&parts[0]);
    let (_, expected) = parse_typed_operand(&parts[1]);
    let (ty, new) = parse_typed_operand(new);
    v.ty = ty.clone();
    v.op_ty = ty;
    v.operands.extend([ptr, expected, new]);
}

/// `extractvalue { iN, i1 } %agg, K` reads field K's type; the `{ iN, i1 }`
/// pair is the shape `cmpxchg` yields (old value, success).
fn type_flag_pair_field(v: &mut Value) {
    let Some(fields) = v.ty.raw.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
        return;
    };
    let fields: Vec<&str> = fields.split(',').map(str::trim).collect();
    let index = match v.operands.get(1) {
        Some(Operand::Int(text)) => text.trim().parse::<usize>().ok(),
        _ => None,
    };
    if let ([value, "i1"], Some(index @ (0 | 1))) = (fields.as_slice(), index) {
        v.ty = ValTy::parse(if index == 0 { value } else { "i1" });
    }
}

fn parse_typed_first(rest: &str, v: &mut Value) {
    // `load i32, ptr %p` — first the result type, then operands.
    let mut rest = rest;
    take_flags(&mut rest, v);
    let parts = split_operands(rest);
    if parts.is_empty() {
        return;
    }
    // `load <res-ty>, <ptr-ty> <ptr>` or legacy `load <ty>* <ptr>`.
    // Modern form: parts[0] is a bare result type (`i32`), not a
    // `type value` pair — parse it as a type directly. Legacy single-part
    // form keeps the operand parse.
    if parts.len() == 1 {
        let (first_ty, first_op) = parse_typed_operand(&parts[0]);
        // Legacy form: operand type is the pointee, result type derived.
        v.op_ty = first_ty.clone();
        v.ty = first_ty;
        v.operands.push(first_op);
        return;
    }
    v.ty = ValTy::parse(parts[0].trim());
    for p in &parts[1..] {
        let (ty, op) = parse_typed_operand(p);
        if v.op_ty.raw.is_empty() {
            v.op_ty = ty;
        }
        v.operands.push(op);
    }
}

fn parse_store(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    let parts = split_operands(rest);
    // `store i32 %v, ptr %p` — value first, pointer second.
    for (i, p) in parts.iter().enumerate() {
        let (ty, op) = parse_typed_operand(p);
        if i == 0 {
            v.op_ty = ty;
        }
        v.operands.push(op);
    }
}

fn parse_alloca(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    // `alloca i32` or `alloca [4 x i32]`; optional `, i32 <n>`.
    let parts = split_operands(rest);
    if let Some(first) = parts.first() {
        // Count form `alloca i32, i32 4` keeps the element type.
        v.ty = ValTy::parse(first);
        v.op_ty = v.ty.clone();
    }
    for p in parts.iter().skip(1) {
        let (_, op) = parse_typed_operand(p);
        v.operands.push(op);
    }
}

pub(crate) fn parse_cmp(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    // Predicate first (`eq`, `slt`, `olt`, ...).
    if let Some(sp) = rest.find([' ', '\t']) {
        v.flags.push(rest[..sp].to_string());
        rest = rest[sp..].trim();
    }
    let parts = split_operands(rest);
    for (i, p) in parts.iter().enumerate() {
        let (ty, op) = parse_typed_operand(p);
        if i == 0 {
            v.op_ty = ty;
            v.ty = ValTy::parse("i1");
        }
        v.operands.push(op);
    }
}

pub(crate) fn parse_select(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    let parts = split_operands(rest);
    for (i, p) in parts.iter().enumerate() {
        let (ty, op) = parse_typed_operand(p);
        if i == 1 {
            v.ty = ty.clone();
            v.op_ty = ty;
        }
        v.operands.push(op);
    }
}

pub(crate) fn parse_gep(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    // `getelementptr [4 x i32], ptr %p, i32 0, i32 %i`.
    let parts = split_operands(rest);
    for (i, p) in parts.iter().enumerate() {
        if i == 0 && !p.contains('%') && !p.contains('@') {
            // Source element type (`[4 x i32]`, `i8`, ...).
            v.flags.push(format!("eltty:{p}"));
            continue;
        }
        let (ty, op) = parse_typed_operand(p);
        if i == 1 {
            v.op_ty = ty;
            v.ty = ValTy::parse("ptr");
        }
        v.operands.push(op);
    }
}

fn parse_phi(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    // `phi i32 [ %a, %bb_1 ], [ %b, %bb_2 ]`.
    let mut depth = 0usize;
    let mut cur = String::new();
    let mut pairs: Vec<String> = Vec::new();
    for c in rest.chars() {
        match c {
            '[' => {
                if depth > 0 {
                    cur.push(c);
                }
                depth += 1;
            }
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    pairs.push(cur.trim().to_string());
                    cur.clear();
                } else {
                    cur.push(c);
                }
            }
            _ if depth > 0 => cur.push(c),
            _ => {}
        }
    }
    // Leading type before the first `[`.
    if let Some(br) = rest.find('[') {
        v.ty = ValTy::parse(rest[..br].trim());
        v.op_ty = v.ty.clone();
    }
    for pair in pairs {
        let ops = split_operands(&pair);
        // `[ value, block ]` — keep (value, block-name).
        if ops.len() >= 2 {
            let (_, val) = parse_typed_operand(&ops[0]);
            let block = ops[1]
                .trim()
                .trim_start_matches('%')
                .trim_matches('"')
                .to_string();
            v.operands.push(val);
            v.flags.push(format!("from:{block}"));
        }
    }
}

fn parse_call(rest: &str, v: &mut Value) {
    let mut rest = rest;
    take_flags(&mut rest, v);
    // Optional `retattrs`, calling convention (`ccc`, `fastcc`), then the
    // return type, then `@callee(args)` or `%ptr(args)`.
    if let Some(paren) = rest.find('(') {
        let head = rest[..paren].trim();
        let args_text = &rest[paren + 1..];
        // The argument list ends at its matching paren: operand bundles
        // (`[ "funclet"(token %pad) ]`) and attribute groups follow it.
        let mut depth = 0i32;
        let mut end = args_text.len();
        for (i, c) in args_text.char_indices() {
            match c {
                '(' | '[' | '{' | '<' => depth += 1,
                ')' if depth == 0 => {
                    end = i;
                    break;
                }
                ')' | ']' | '}' | '>' => depth -= 1,
                _ => {}
            }
        }
        let args_text = &args_text[..end];
        // Head: `<ret-ty> <callee>` possibly with attributes between.
        if let Some(at) = head.rfind('@') {
            let callee = head[at + 1..].trim().trim_matches('"').to_string();
            v.callee = Some(callee);
            v.callee_indirect = false;
            // Return type: last token before the callee (`next_back` on
            // `rsplit` returns the FIRST split, not the last — this used to
            // read `call`/`tail`/`noundef` as the type and broke voidness).
            v.ty = ValTy::parse(head[..at].trim().rsplit([' ', '\t']).next().unwrap_or("i32"));
        } else if let Some(pct) = head.rfind('%') {
            v.callee = Some(unquote_ssa(head[pct + 1..].trim()));
            v.callee_indirect = true;
            v.ty = ValTy::parse(head[..pct].trim().rsplit([' ', '\t']).next().unwrap_or("i32"));
        } else {
            // No callee symbol: `invoke i64 poison(...)` (a call the
            // optimizer proved unreachable) or an inline asm head. The
            // result type is the token before a poison/undef callee.
            let toks: Vec<&str> = head.split_whitespace().collect();
            if toks.len() >= 2 && matches!(toks[toks.len() - 1], "poison" | "undef" | "null") {
                v.ty = ValTy::parse(toks[toks.len() - 2]);
            }
            v.opaque = true;
        }
        // Return type is the token before the callee.
        for a in split_operands(args_text) {
            let a = a.trim();
            if a.is_empty() {
                continue;
            }
            // Drop parameter attributes (`noundef i32 %x`).
            let a = strip_param_attrs(a);
            let (ty, op) = parse_typed_operand(&a);
            if v.op_ty.raw.is_empty() {
                v.op_ty = ty.clone();
            }
            v.operands.push(op);
            v.arg_tys.push(ty);
        }
        rest = "";
    }
    if v.callee.is_none() {
        v.opaque = true;
    }
    let _ = rest;
}

/// Drop LLVM parameter attributes printed before the type (`noundef`,
/// `nonnull`, `byval(i32)`, ...).
fn strip_param_attrs(s: &str) -> String {
    let mut s = s.trim();
    loop {
        let mut progressed = false;
        for attr in [
            "noundef", "nonnull", "nocapture", "readonly", "writeonly", "sret", "byval", "byref",
            "inreg", "returned", "swiftself", "swifterror", "immarg", "nofpclass",
        ] {
            if let Some(tail) = s.strip_prefix(attr)
                && let Some(tail2) = tail.strip_prefix([' ', '\t', '('])
            {
                if tail.starts_with('(') {
                    // `byval(i32)` — skip to the matching paren.
                    if let Some(end) = tail.find(')') {
                        s = tail[end + 1..].trim();
                        progressed = true;
                        break;
                    }
                } else {
                    let _ = tail2;
                    s = tail.trim();
                    progressed = true;
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
    }
    s.to_string()
}

fn parse_terminator(insn: &Insn, name_to_idx: &FxHashMap<&str, usize>) -> Terminator {
    let mut t = Terminator {
        opcode: insn.opcode.clone(),
        succs: Vec::new(),
        cond: None,
        cond_ty: ValTy::default(),
        cases: Vec::new(),
        ret: None,
        ret_ty: ValTy::default(),
        text: insn.text.clone(),
    };
    let text = insn.text.trim();
    // Strip `result =` if present (invokes have results).
    let body = split_result(text).1.to_string();
    let body = body
        .strip_prefix(&insn.opcode)
        .map(str::trim)
        .unwrap_or(body.as_str());
    match insn.opcode.as_str() {
        "ret" => {
            if body.trim() == "void" {
                return t;
            }
            let (ty, op) = parse_typed_operand(&body);
            t.ret_ty = ty;
            t.ret = Some(op);
        }
        "br" => {
            let parts = split_operands(&body);
            if parts.len() == 1 {
                // Unconditional: `br label %dst`.
                if let (_, Operand::Label(l)) = parse_typed_operand(&parts[0]) {
                    t.succs.push(resolve(&l, name_to_idx));
                }
            } else if parts.len() >= 3 {
                let (ty, cond) = parse_typed_operand(&parts[0]);
                t.cond_ty = ty;
                t.cond = Some(cond);
                for p in &parts[1..] {
                    if let (_, Operand::Label(l)) = parse_typed_operand(p) {
                        t.succs.push(resolve(&l, name_to_idx));
                    }
                }
            }
        }
        "switch" => {
            // `switch i32 %v, label %dflt [ i32 0, label %a ... ]`.
            if let Some(br) = body.find('[') {
                let (head, cases) = (&body[..br], &body[br..]);
                let parts = split_operands(head);
                if parts.len() >= 2 {
                    let (ty, op) = parse_typed_operand(&parts[0]);
                    t.cond_ty = ty;
                    t.cond = Some(op);
                    if let (_, Operand::Label(l)) = parse_typed_operand(&parts[1]) {
                        t.succs.push(resolve(&l, name_to_idx));
                    }
                }
                // Cases: `i32 0, label %a` pairs.
                let inner = cases.trim().trim_start_matches('[').trim_end_matches(']');
                let items = split_operands(inner);
                let mut i = 0;
                while i + 1 < items.len() {
                    let val = items[i].trim().to_string();
                    if let (_, Operand::Label(l)) = parse_typed_operand(&items[i + 1]) {
                        let idx = resolve(&l, name_to_idx);
                        t.cases.push((val, idx));
                        t.succs.push(idx);
                    }
                    i += 2;
                }
            }
        }
        "unreachable" | "resume" | "cleanupret" => {}
        _ => {}
    }
    t
}

fn resolve(label: &str, map: &FxHashMap<&str, usize>) -> usize {
    let l = label.trim().trim_start_matches('%').trim_matches('"');
    map.get(l).copied().unwrap_or(usize::MAX)
}
