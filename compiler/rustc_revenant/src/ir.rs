//! Rust-side model of the module dump produced by
//! `rustc_llvm`'s `RevenantWrapper.cpp` (`LLVMRustRevenantDumpModule`).
//!
//! The dump is a line format: records separated by `\n`, fields by `\x1f`.
//! Escaping on the C++ side maps `\\`, `\n`, `\x1f`, ` `, `(`, `)` so that
//! s-expression type nodes and record fields stay unambiguous.

use std::collections::BTreeMap;

/// An LLVM IR type as serialized by `DumpType`.
#[derive(Debug, Clone)]
pub enum Ty {
    Void,
    Int(u32),
    Half,
    BFloat,
    Float,
    Double,
    X86Fp80,
    Fp128,
    Ptr(u32),
    Array(u64, Box<Ty>),
    Vector(u32, Box<Ty>),
    Struct(Option<String>, Vec<Ty>),
    Fn { vararg: bool, ret: Box<Ty>, params: Vec<Ty> },
    Label,
    /// Fallback: printed IR text of the type.
    Raw(String),
}

/// A DWARF-derived type as serialized by `DumpDIType`.
#[derive(Debug, Clone)]
pub enum DiTy {
    None,
    Basic { name: String, size_bits: u64, encoding: u32 },
    Ptr(Box<DiTy>),
    Typedef { name: String, to: Box<DiTy> },
    /// Other DIDerivedType kinds (const, reference, memberptr, ...).
    Derived { tag: u32, name: String, to: Box<DiTy> },
    Array { count: Option<i64>, elt: Box<DiTy> },
    Composite { tag: u32, name: String, size_bits: u64, members: Vec<DiMember> },
    /// `ret` is element 0 of `types` (DITypeRefArray convention); may be None.
    Subroutine { types: Vec<DiTy> },
}

#[derive(Debug, Clone)]
pub struct DiMember {
    pub name: String,
    pub offset_bits: u64,
    pub ty: DiTy,
}

/// Structuring annotation from `!revenant.region`.
#[derive(Debug, Clone)]
pub struct Region {
    pub kind: String,
    pub indices: Vec<i64>,
}

#[derive(Debug, Clone)]
pub struct Insn {
    pub opcode: String,
    /// SSA result name (without `%`), empty when the instruction has none.
    pub result: String,
    /// `!revenant.va` provenance, if present.
    pub va: Option<u64>,
    /// `!revenant.region` structuring annotation on terminators, if present.
    pub region: Option<Region>,
    /// Full printed form of the instruction (e.g. `%x = add i32 %a, 1`).
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Block {
    pub index: usize,
    pub name: String,
    pub insns: Vec<Insn>,
}

/// A named `alloca` (a recovered local) after SROA.
#[derive(Debug, Clone)]
pub struct Local {
    pub name: String,
    pub ty: Ty,
    /// Debug-info name/type of the variable declared on this slot, if known.
    pub di_name: Option<String>,
    pub di_ty: DiTy,
}

/// A `dbg` record whose address is an argument rather than an alloca.
#[derive(Debug, Clone)]
pub struct ParamDbg {
    /// Dump name of the value the variable describes (the arg's name).
    pub addr: String,
    pub name: String,
    pub ty: DiTy,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub index: usize,
    pub ty: Ty,
    /// Name from the IR, or debug-info name merged from `dbg` records.
    pub name: Option<String>,
    pub di_name: Option<String>,
    pub di_ty: DiTy,
}

#[derive(Debug, Clone)]
pub struct Func {
    pub name: String,
    pub ret: Ty,
    pub va: Option<u64>,
    pub is_decl: bool,
    pub vararg: bool,
    /// Name from the `DISubprogram`, if present.
    pub di_name: Option<String>,
    /// The subroutine DIType, if present (element 0 = return type).
    pub di_sig: DiTy,
    pub params: Vec<Param>,
    pub blocks: Vec<Block>,
    pub locals: Vec<Local>,
    /// A shard dump's place of the function in the whole module's function
    /// list, compared lexicographically; empty in a whole-module dump.
    pub order: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct Global {
    pub name: String,
    pub ty: Ty,
    pub is_const: bool,
    pub is_decl: bool,
    /// A thread-local global: each thread sees its own copy.
    pub thread_local: bool,
    /// Printed form of the initializer (`foo(i32 42, [3 x i8] c"...")`), empty
    /// when the global is a declaration.
    pub init: String,
    /// A shard dump's place of the global in the whole module's global
    /// list, compared lexicographically; empty in a whole-module dump.
    pub order: Vec<u64>,
}

/// One nonzero word of an i64 array global (the image blob).
#[derive(Debug, Clone)]
pub enum Word {
    /// A plain value.
    Int(u64),
    /// The address of a symbol plus a byte offset; filled in at startup.
    Addr(String, i64),
}

#[derive(Debug, Default)]
pub struct Module {
    /// `revenant.lang` module flag: `c`, `cpp`, `rust`, or empty.
    pub lang: String,
    pub globals: Vec<Global>,
    pub funcs: Vec<Func>,
    /// Nonzero words of each i64 array global, by global name.
    pub words: BTreeMap<String, Vec<(u64, Word)>>,
    /// Alias name -> (symbol, byte offset).
    pub aliases: BTreeMap<String, (String, i64)>,
}

// --- dump parsing ---------------------------------------------------------

fn unesc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('\\') => out.push('\\'),
            Some('n') => out.push('\n'),
            Some('u') => out.push('\x1f'),
            Some('s') => out.push(' '),
            Some('l') => out.push('('),
            Some('r') => out.push(')'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

struct Sexp<'a> {
    s: &'a [u8],
    pos: usize,
}

impl<'a> Sexp<'a> {
    fn new(s: &'a str) -> Self {
        Sexp { s: s.as_bytes(), pos: 0 }
    }

    fn ws(&mut self) {
        while self.pos < self.s.len() && self.s[self.pos] == b' ' {
            self.pos += 1;
        }
    }
    /// Read one token: chars until whitespace or a paren, with `\x` escapes.
    fn atom(&mut self) -> Result<String, String> {
        self.ws();
        let mut out = String::new();
        loop {
            let Some(&b) = self.s.get(self.pos) else { break };
            match b {
                b' ' | b'(' | b')' => break,
                b'\\' => {
                    let Some(&e) = self.s.get(self.pos + 1) else {
                        return Err("dangling escape".into());
                    };
                    out.push(match e {
                        b'n' => '\n',
                        b'u' => '\x1f',
                        b's' => ' ',
                        b'l' => '(',
                        b'r' => ')',
                        b'\\' => '\\',
                        other => other as char,
                    });
                    self.pos += 2;
                }
                _ => {
                    // Find the char boundary; atoms are usually ASCII but keep
                    // UTF-8 intact.
                    let rest = std::str::from_utf8(&self.s[self.pos..])
                        .map_err(|e| e.to_string())?;
                    let c = rest.chars().next().unwrap();
                    out.push(c);
                    self.pos += c.len_utf8();
                }
            }
        }
        if out.is_empty() {
            return Err(format!("expected atom at {}", self.pos));
        }
        Ok(out)
    }

    fn open(&mut self) -> Result<(), String> {
        self.ws();
        if self.pos < self.s.len() && self.s[self.pos] == b'(' {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '(' at {}", self.pos))
        }
    }

    fn close(&mut self) -> Result<(), String> {
        self.ws();
        if self.pos < self.s.len() && self.s[self.pos] == b')' {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected ')' at {}", self.pos))
        }
    }

    fn peek_close(&mut self) -> bool {
        self.ws();
        self.pos < self.s.len() && self.s[self.pos] == b')'
    }

    fn num<T: std::str::FromStr>(&mut self) -> Result<T, String> {
        self.atom()?.parse().map_err(|_| "bad number".to_string())
    }

    fn done(&mut self) -> Result<(), String> {
        self.ws();
        if self.pos == self.s.len() { Ok(()) } else { Err("trailing input".into()) }
    }
}

fn parse_ty(s: &str) -> Result<Ty, String> {
    let mut p = Sexp::new(s);
    let ty = parse_ty_node(&mut p)?;
    p.done()?;
    Ok(ty)
}

fn parse_ty_node(p: &mut Sexp<'_>) -> Result<Ty, String> {
    p.open()?;
    let head = p.atom()?;
    let ty = match head.as_str() {
        "void" => Ty::Void,
        "int" => Ty::Int(p.num()?),
        "half" => Ty::Half,
        "bfloat" => Ty::BFloat,
        "float" => Ty::Float,
        "double" => Ty::Double,
        "x86fp80" => Ty::X86Fp80,
        "fp128" => Ty::Fp128,
        "ptr" => Ty::Ptr(p.num()?),
        "array" => Ty::Array(p.num()?, Box::new(parse_ty_node(p)?)),
        "vector" => Ty::Vector(p.num()?, Box::new(parse_ty_node(p)?)),
        "struct" => {
            let name = p.atom()?;
            let name = if name == "-" { None } else { Some(name) };
            let mut elts = Vec::new();
            while !p.peek_close() {
                elts.push(parse_ty_node(p)?);
            }
            Ty::Struct(name, elts)
        }
        "fn" => {
            let va = p.atom()? == "vararg";
            let ret = Box::new(parse_ty_node(p)?);
            let mut params = Vec::new();
            while !p.peek_close() {
                params.push(parse_ty_node(p)?);
            }
            Ty::Fn { vararg: va, ret, params }
        }
        "label" => Ty::Label,
        "token" | "metadata" => Ty::Raw(head),
        "raw" => Ty::Raw(p.atom()?),
        _ => return Err(format!("unknown type node {head:?}")),
    };
    p.close()?;
    Ok(ty)
}

fn parse_dity(s: &str) -> Result<DiTy, String> {
    let mut p = Sexp::new(s);
    let ty = parse_dity_node(&mut p)?;
    p.done()?;
    Ok(ty)
}

fn parse_dity_node(p: &mut Sexp<'_>) -> Result<DiTy, String> {
    p.open()?;
    let head = p.atom()?;
    let ty = match head.as_str() {
        "none" => DiTy::None,
        "basic" => {
            DiTy::Basic { name: p.atom()?, size_bits: p.num()?, encoding: p.num()? }
        }
        "ptr" => DiTy::Ptr(Box::new(parse_dity_node(p)?)),
        "typedef" => DiTy::Typedef {
            name: p.atom()?,
            to: Box::new(parse_dity_node(p)?),
        },
        "derived" => DiTy::Derived {
            tag: p.num()?,
            name: p.atom()?,
            to: Box::new(parse_dity_node(p)?),
        },
        "array" => {
            let c = p.atom()?;
            DiTy::Array {
                count: if c == "-" { None } else { c.parse().ok() },
                elt: Box::new(parse_dity_node(p)?),
            }
        }
        "composite" => {
            let tag = p.num()?;
            let name = p.atom()?;
            let size_bits = p.num()?;
            let mut members = Vec::new();
            while !p.peek_close() {
                p.open()?;
                if p.atom()? != "member" {
                    return Err("expected member".into());
                }
                members.push(DiMember {
                    name: p.atom()?,
                    offset_bits: p.num()?,
                    ty: parse_dity_node(p)?,
                });
                p.close()?;
            }
            DiTy::Composite { tag, name, size_bits, members }
        }
        "subroutine" => {
            let mut types = Vec::new();
            while !p.peek_close() {
                types.push(parse_dity_node(p)?);
            }
            DiTy::Subroutine { types }
        }
        _ => return Err(format!("unknown ditype node {head:?}")),
    };
    p.close()?;
    Ok(ty)
}

fn parse_va(s: &str) -> Option<u64> {
    s.strip_prefix("0x").and_then(|h| u64::from_str_radix(h, 16).ok())
}

fn parse_region(s: &str) -> Option<Region> {
    let (kind, rest) = s.split_once(':')?;
    let indices =
        rest.split(',').map(|i| i.parse().unwrap_or(0)).collect();
    Some(Region { kind: kind.to_string(), indices })
}

/// A dot-separated list of hex numbers; empty when absent.
fn parse_order(s: &str) -> Result<Vec<u64>, String> {
    s.split('.')
        .filter(|k| !k.is_empty())
        .map(|k| u64::from_str_radix(k, 16).map_err(|_| format!("bad order {s:?}")))
        .collect()
}

/// Parse the byte dump into a [`Module`].
///
/// Every record of a function follows its `fn` line, so the text after the
/// first `fn` splits at `fn` lines into runs that parse on their own; the
/// runs parse in parallel and their functions join in dump order.
pub fn parse_dump(dump: &[u8]) -> Result<Module, String> {
    let text = std::str::from_utf8(dump).map_err(|e| e.to_string())?;
    let first_fn = if text.starts_with("fn\x1f") {
        Some(0)
    } else {
        text.find("\nfn\x1f").map(|i| i + 1)
    };
    let (head, body) = text.split_at(first_fn.unwrap_or(text.len()));
    let mut module = Module::default();
    parse_records(head, &mut module, 0)?;
    let fn_starts: Vec<usize> = std::iter::once(0)
        .chain(body.match_indices("\nfn\x1f").map(|(i, _)| i + 1))
        .take_while(|_| !body.is_empty())
        .collect();
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let target = body.len() / workers + 1;
    // Runs as (first function index, text), cut at the first `fn` line past
    // each multiple of `target` bytes.
    let mut runs: Vec<(usize, &str)> = Vec::new();
    let mut start = 0usize;
    for (k, &at) in fn_starts.iter().enumerate() {
        if at > 0 && at - fn_starts[start] >= target {
            runs.push((start, &body[fn_starts[start]..at]));
            start = k;
        }
    }
    if !fn_starts.is_empty() {
        runs.push((start, &body[fn_starts[start]..]));
    }
    let parsed: Vec<Result<Module, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = runs
            .iter()
            .map(|&(base, run)| {
                scope.spawn(move || {
                    let mut part = Module::default();
                    parse_records(run, &mut part, base).map(|()| part)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for part in parsed {
        let part = part?;
        module.funcs.extend(part.funcs);
        module.globals.extend(part.globals);
        for (name, words) in part.words {
            module.words.entry(name).or_default().extend(words);
        }
        module.aliases.extend(part.aliases);
    }
    Ok(module)
}

/// Parse `text`'s records into `module`, whose first function is the dump's
/// `base`-th: `fn` indices in the records count from the dump's first.
fn parse_records(text: &str, module: &mut Module, base: usize) -> Result<(), String> {
    // fn idx -> (addr name -> (var name, dity)) pending merges.
    let mut dbg_by_fn: BTreeMap<usize, Vec<(String, String, DiTy)>> = BTreeMap::new();
    let fn_idx = |s: &str| -> Option<usize> { s.parse::<usize>().ok()?.checked_sub(base) };

    for (lineno, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\x1f').collect();
        let at = |i: usize| -> &str { fields.get(i).copied().unwrap_or("") };
        let err = |m: &str| format!("dump line {}: {}", lineno + 1, m);
        match fields[0] {
            "module" => module.lang = unesc(at(1)),
            "global" => {
                module.globals.push(Global {
                    name: unesc(at(1)),
                    ty: parse_ty(at(2)).map_err(|e| err(&e))?,
                    is_const: at(3) == "const",
                    is_decl: at(4) == "extern",
                    init: unesc(at(5)),
                    thread_local: at(6) == "tls",
                    order: parse_order(at(7)).map_err(|e| err(&e))?,
                });
            }
            "fn" => {
                module.funcs.push(Func {
                    name: unesc(at(1)),
                    ret: parse_ty(at(2)).map_err(|e| err(&e))?,
                    va: parse_va(at(3)),
                    is_decl: at(4) == "extern",
                    vararg: at(5) == "1",
                    di_name: {
                        let n = unesc(at(6));
                        if n.is_empty() { None } else { Some(n) }
                    },
                    di_sig: parse_dity(at(7)).map_err(|e| err(&e))?,
                    params: Vec::new(),
                    blocks: Vec::new(),
                    locals: Vec::new(),
                    order: parse_order(at(8)).map_err(|e| err(&e))?,
                });
            }
            "param" => {
                let fi = fn_idx(at(1)).ok_or_else(|| err("bad fn idx"))?;
                module.funcs[fi].params.push(Param {
                    index: at(2).parse().map_err(|_| err("bad arg idx"))?,
                    ty: parse_ty(at(3)).map_err(|e| err(&e))?,
                    name: {
                        let n = unesc(at(4));
                        if n.is_empty() { None } else { Some(n) }
                    },
                    di_name: None,
                    di_ty: DiTy::None,
                });
            }
            "block" => {
                let fi = fn_idx(at(1)).ok_or_else(|| err("bad fn idx"))?;
                module.funcs[fi].blocks.push(Block {
                    index: at(2).parse().map_err(|_| err("bad block idx"))?,
                    name: unesc(at(3)),
                    insns: Vec::new(),
                });
            }
            "insn" => {
                let fi = fn_idx(at(1)).ok_or_else(|| err("bad fn idx"))?;
                let bi: usize = at(2).parse().map_err(|_| err("bad block idx"))?;
                module.funcs[fi].blocks[bi].insns.push(Insn {
                    opcode: unesc(at(3)),
                    result: unesc(at(4)),
                    va: parse_va(at(5)),
                    region: {
                        let r = at(6);
                        if r == "-" { None } else { parse_region(r) }
                    },
                    text: unesc(at(7)),
                });
            }
            "local" => {
                let fi = fn_idx(at(1)).ok_or_else(|| err("bad fn idx"))?;
                module.funcs[fi].locals.push(Local {
                    name: unesc(at(2)),
                    ty: parse_ty(at(3)).map_err(|e| err(&e))?,
                    di_name: None,
                    di_ty: DiTy::None,
                });
            }
            "dbg" => {
                let fi = fn_idx(at(1)).ok_or_else(|| err("bad fn idx"))?;
                dbg_by_fn.entry(fi).or_default().push((
                    unesc(at(2)),
                    unesc(at(3)),
                    parse_dity(at(4)).map_err(|e| err(&e))?,
                ));
            }
            "word" => {
                let index: u64 = at(2).parse().map_err(|_| err("bad word index"))?;
                let word = match at(3) {
                    "i" => Word::Int(at(4).parse().map_err(|_| err("bad word value"))?),
                    "p" => Word::Addr(
                        unesc(at(4)),
                        at(5).parse().map_err(|_| err("bad word offset"))?,
                    ),
                    other => return Err(err(&format!("unknown word kind {other:?}"))),
                };
                module.words.entry(unesc(at(1))).or_default().push((index, word));
            }
            "alias" => {
                module.aliases.insert(
                    unesc(at(1)),
                    (unesc(at(2)), at(3).parse().map_err(|_| err("bad alias offset"))?),
                );
            }
            "end" => {}
            other => return Err(err(&format!("unknown record {other:?}"))),
        }
    }

    // Merge `dbg` records into params (addr is the arg name) and locals
    // (addr is the alloca name).
    for (fi, dbgs) in dbg_by_fn {
        let Some(f) = module.funcs.get_mut(fi) else { continue };
        for (addr, name, ty) in dbgs {
            if let Some(l) = f.locals.iter_mut().find(|l| l.name == addr) {
                l.di_name = Some(name);
                l.di_ty = ty;
            } else if let Some(p) =
                f.params.iter_mut().find(|p| p.name.as_deref() == Some(addr.as_str()))
            {
                p.di_name = Some(name);
                p.di_ty = ty;
            }
        }
    }
    Ok(())
}
