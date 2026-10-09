//! Type input model.
//!
//! The C++ wrapper (`RevenantWrapper.cpp`) dumps each LLVM type and each DI
//! type as an s-expression; this module parses those two mini-languages into
//! the [`IrType`] / [`DiType`] enums the types builder consumes. The exact
//! forms live next to the dumper so the two stay in sync.

/// An LLVM IR type as dumped by `DumpType`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IrType {
    Void,
    Int(u32),
    Float(FloatKind),
    /// Opaque pointer; the address space rides along so a GC/statepoint
    /// pointer never silently becomes a plain data pointer.
    Ptr(u32),
    Array(u64, Box<IrType>),
    Vector(u64, Box<IrType>),
    /// Named or anonymous struct, element types in order.
    Struct(Option<String>, Vec<IrType>),
    Func { vararg: bool, ret: Box<IrType>, params: Vec<IrType> },
    Label,
    /// Wrapper fallback (`(raw <printed>)`): kept so the builder can fall
    /// back to a named or pointer type instead of failing the whole fn.
    Raw(String),
}

/// Float kinds the dumper can produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatKind {
    Half,
    BFloat,
    F32,
    F64,
    X86Fp80,
    Fp128,
}

impl FloatKind {
    /// Rust float width in bits, if Rust has one.
    pub fn bits(self) -> Option<u32> {
        match self {
            FloatKind::Half | FloatKind::BFloat => None,
            FloatKind::F32 => Some(32),
            FloatKind::F64 => Some(64),
            // Rust has no 80/128-bit float primitive.
            FloatKind::X86Fp80 | FloatKind::Fp128 => None,
        }
    }
}

/// A DI type as dumped by `DumpDIType`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiType {
    None,
    Basic { name: String, size_bits: u64, encoding: u32 },
    Ptr(Box<DiType>),
    Typedef { name: String, to: Box<DiType> },
    /// const/volatile/reference/member-pointer wrapper: tag + inner type.
    Derived { tag: u32, name: String, to: Box<DiType> },
    Array { count: Option<u64>, elt: Box<DiType> },
    /// Struct/union/enum/class: DWARF tag, optional name, size, members.
    Composite { tag: u32, name: String, size_bits: u64, members: Vec<DiMember> },
    Subroutine { ret: Box<DiType>, params: Vec<DiType> },
}

/// One `DW_TAG_member` of a composite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiMember {
    pub name: String,
    pub offset_bits: u64,
    pub ty: DiType,
}

/// DWARF type encodings (`DW_ATE_*`, dwarf.h).
pub mod encoding {
    pub const ADDRESS: u32 = 0x01;
    pub const BOOLEAN: u32 = 0x02;
    pub const FLOAT: u32 = 0x04;
    pub const SIGNED: u32 = 0x05;
    pub const SIGNED_CHAR: u32 = 0x06;
    pub const UNSIGNED: u32 = 0x07;
    pub const UNSIGNED_CHAR: u32 = 0x08;
    pub const UTF: u32 = 0x10;
}

/// DWARF tags the composite handling cares about (dwarf.h).
pub mod tag {
    pub const ARRAY_TYPE: u32 = 0x01;
    pub const CLASS_TYPE: u32 = 0x02;
    pub const ENUMERATION_TYPE: u32 = 0x04;
    pub const POINTER_TYPE: u32 = 0x0F;
    pub const REFERENCE_TYPE: u32 = 0x10;
    pub const STRING_TYPE: u32 = 0x12;
    pub const STRUCTURE_TYPE: u32 = 0x13;
    pub const SUBROUTINE_TYPE: u32 = 0x15;
    pub const UNION_TYPE: u32 = 0x17;
    pub const RVALUE_REFERENCE_TYPE: u32 = 0x42;
}

/// Parse one `<typesexpr>` s-expression.
pub fn parse_ir_type(s: &str) -> Result<IrType, String> {
    let mut p = SexParser::new(s);
    let t = parse_ir(&mut p)?;
    p.end()?;
    Ok(t)
}

/// Parse one `<ditypesexpr>` s-expression.
pub fn parse_di_type(s: &str) -> Result<DiType, String> {
    let mut p = SexParser::new(s);
    let t = parse_di(&mut p)?;
    p.end()?;
    Ok(t)
}

struct SexParser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> SexParser<'a> {
    fn new(input: &'a str) -> Self {
        SexParser { input, pos: 0 }
    }

    fn end(&mut self) -> Result<(), String> {
        self.ws();
        if self.pos == self.input.len() {
            Ok(())
        } else {
            Err(format!("trailing input at {}", self.pos))
        }
    }

    fn ws(&mut self) {
        while self.pos < self.input.len() && self.input.as_bytes()[self.pos] == b' ' {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.peek() == Some(c) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at {}", c as char, self.pos))
        }
    }

    fn word(&mut self) -> Result<&'a str, String> {
        self.ws();
        let start = self.pos;
        loop {
            match self.peek() {
                Some(c) if c != b' ' && c != b'(' && c != b')' => self.pos += 1,
                _ => break,
            }
        }
        if start == self.pos {
            return Err(format!("expected token at {}", self.pos));
        }
        Ok(&self.input[start..self.pos])
    }
}

/// Unescape one `esc()`-escaped token (inverse of the C++ `Esc`).
pub fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.bytes();
    while let Some(c) = it.next() {
        if c != b'\\' {
            out.push(c as char);
            continue;
        }
        match it.next() {
            Some(b'\\') => out.push('\\'),
            Some(b'n') => out.push('\n'),
            Some(b'u') => out.push('\u{1f}'),
            Some(b's') => out.push(' '),
            Some(b'l') => out.push('('),
            Some(b'r') => out.push(')'),
            Some(o) => {
                out.push('\\');
                out.push(o as char);
            }
            None => out.push('\\'),
        }
    }
    out
}

fn num(word: &str) -> Result<u64, String> {
    word.parse::<u64>().map_err(|_| format!("bad number `{word}`"))
}

fn parse_ir(p: &mut SexParser<'_>) -> Result<IrType, String> {
    p.eat(b'(')?;
    let head = p.word()?;
    let t = match head {
        "void" => {
            p.eat(b')')?;
            IrType::Void
        }
        "int" => {
            let w = num(p.word()?)? as u32;
            p.eat(b')')?;
            IrType::Int(w)
        }
        "half" => {
            p.eat(b')')?;
            IrType::Float(FloatKind::Half)
        }
        "bfloat" => {
            p.eat(b')')?;
            IrType::Float(FloatKind::BFloat)
        }
        "float" => {
            p.eat(b')')?;
            IrType::Float(FloatKind::F32)
        }
        "double" => {
            p.eat(b')')?;
            IrType::Float(FloatKind::F64)
        }
        "x86fp80" => {
            p.eat(b')')?;
            IrType::Float(FloatKind::X86Fp80)
        }
        "fp128" => {
            p.eat(b')')?;
            IrType::Float(FloatKind::Fp128)
        }
        "ptr" => {
            let space = num(p.word()?)? as u32;
            p.eat(b')')?;
            IrType::Ptr(space)
        }
        "array" => {
            let n = num(p.word()?)?;
            let elt = parse_ir(p)?;
            p.eat(b')')?;
            IrType::Array(n, Box::new(elt))
        }
        "vector" => {
            let n = num(p.word()?)?;
            let elt = parse_ir(p)?;
            p.eat(b')')?;
            IrType::Vector(n, Box::new(elt))
        }
        "struct" => {
            let name = p.word()?;
            let name = if name == "-" { None } else { Some(unescape(name)) };
            let mut elts = Vec::new();
            loop {
                p.ws();
                if p.peek() == Some(b')') {
                    p.pos += 1;
                    break;
                }
                elts.push(parse_ir(p)?);
            }
            IrType::Struct(name, elts)
        }
        "fn" => {
            let vararg = match p.word()? {
                "vararg" => true,
                "fixed" => false,
                w => return Err(format!("bad fn flavor `{w}`")),
            };
            let ret = parse_ir(p)?;
            let mut params = Vec::new();
            loop {
                p.ws();
                if p.peek() == Some(b')') {
                    p.pos += 1;
                    break;
                }
                params.push(parse_ir(p)?);
            }
            IrType::Func { vararg, ret: Box::new(ret), params }
        }
        "label" => {
            p.eat(b')')?;
            IrType::Label
        }
        "raw" => {
            let s = unescape(p.word()?);
            p.eat(b')')?;
            IrType::Raw(s)
        }
        w => return Err(format!("unknown typesexpr head `{w}`")),
    };
    Ok(t)
}

fn parse_di(p: &mut SexParser<'_>) -> Result<DiType, String> {
    p.eat(b'(')?;
    let head = p.word()?;
    let t = match head {
        "none" => {
            p.eat(b')')?;
            DiType::None
        }
        "basic" => {
            let name = unescape(p.word()?);
            let size = num(p.word()?)?;
            let enc = num(p.word()?)? as u32;
            p.eat(b')')?;
            DiType::Basic { name, size_bits: size, encoding: enc }
        }
        "ptr" => {
            let to = parse_di(p)?;
            p.eat(b')')?;
            DiType::Ptr(Box::new(to))
        }
        "typedef" => {
            let name = unescape(p.word()?);
            let to = parse_di(p)?;
            p.eat(b')')?;
            DiType::Typedef { name, to: Box::new(to) }
        }
        "derived" => {
            let tag = num(p.word()?)? as u32;
            let name = unescape(p.word()?);
            let to = parse_di(p)?;
            p.eat(b')')?;
            DiType::Derived { tag, name, to: Box::new(to) }
        }
        "array" => {
            let count = p.word()?;
            let count = if count == "-" { None } else { Some(num(count)?) };
            let elt = parse_di(p)?;
            p.eat(b')')?;
            DiType::Array { count, elt: Box::new(elt) }
        }
        "composite" => {
            let tag = num(p.word()?)? as u32;
            let name = unescape(p.word()?);
            let size = num(p.word()?)?;
            let mut members = Vec::new();
            loop {
                p.ws();
                if p.peek() == Some(b')') {
                    p.pos += 1;
                    break;
                }
                p.eat(b'(')?;
                if p.word()? != "member" {
                    return Err(format!("expected member at {}", p.pos));
                }
                let name = unescape(p.word()?);
                let off = num(p.word()?)?;
                let ty = parse_di(p)?;
                p.eat(b')')?;
                members.push(DiMember { name, offset_bits: off, ty });
            }
            DiType::Composite { tag, name, size_bits: size, members }
        }
        "subroutine" => {
            let ret = parse_di(p)?;
            let mut params = Vec::new();
            loop {
                p.ws();
                if p.peek() == Some(b')') {
                    p.pos += 1;
                    break;
                }
                params.push(parse_di(p)?);
            }
            DiType::Subroutine { ret: Box::new(ret), params }
        }
        w => return Err(format!("unknown ditypesexpr head `{w}`")),
    };
    Ok(t)
}
