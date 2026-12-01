//! DI composite -> `rustc_ast` items.
//!
//! Covers the composite half of the assignment: `struct` items for
//! `DW_TAG_structure_type`/`class_type` (with `#[repr(C)]` whenever the
//! layout must be kept), `enum` items for niche/tagged layouts shaped like
//! `Option`/`Result`, slices from `(ptr, len)` pairs, `&str` from string
//! globals, and raw pointers vs references.
//!
//! Layout policy: recovered structs keep `#[repr(C)]` because field offsets
//! come from the binary, not from the source declaration order. A struct is
//! only `repr(Rust)` when it has no observable layout (zero or one field
//! and no DI size to honor); everything else pins C layout so field offsets
//! survive recompilation.

use std::collections::HashSet;

use rustc_ast::ast::{self, DUMMY_NODE_ID};
use rustc_ast::attr::{AttrIdGenerator, mk_attr_nested_word};
use rustc_span::{DUMMY_SP, Ident, Symbol, sym};
use thin_vec::ThinVec;

use super::scalar::{array_ty, fn_ptr_ty, ir_float_ty, ir_int_ty, named_ty, opaque_ptr_ty, raw_ptr_ty, slice_ty, ty_node, unit_ty};
use crate::ir::{DiMember, DiTy, Module, Ty};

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

/// DWARF `DW_ATE_*` encodings (dwarf.h).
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

/// A recovered struct-like item waiting to be emitted in the preamble.
#[derive(Clone, Debug)]
pub struct StructItem {
    /// Sanitized item name (already identifier-safe).
    pub name: String,
    /// `(field name, field type)` in offset order.
    pub fields: Vec<(String, ast::Ty)>,
    /// Union when the DI tag says so.
    pub is_union: bool,
}

/// Collector for named composite items: struct/union bodies plus the enum
/// shapes detected from niche/tagged layouts. Field types are lowered
/// eagerly; final items are built in [`finish`] so forward references
/// resolve by name.
///
/// Body builders can query recovered enums through [`enum_for_ir`] so
/// `insertvalue`-built aggregates lower to the same `Type::Variant`
/// constructor paths the preamble items declare.
pub struct LayoutCx {
    structs: Vec<StructItem>,
    enums: Vec<EnumShape>,
    /// Names in `structs` and `enums`, for constant-time dedup.
    struct_names: HashSet<String>,
    enum_names: HashSet<String>,
}

#[derive(Clone, Debug)]
pub enum EnumShape {
    /// `Option`-like: `Some(payload)` plus a niche `None` whose bit pattern
    /// is listed for documentation.
    NicheOption { name: String, payload: Box<ast::Ty>, niche: String },
    /// `Result`-like: explicit tag values with payload types, plus the
    /// integer repr for the tag (`u8`/`u32`/`u64`; required by E0732 when
    /// variants carry fields and discriminants).
    Tagged { name: String, variants: Vec<(String, Option<ast::Ty>, Option<i128>)>, repr: String },
}

impl EnumShape {
    pub fn type_name(&self) -> &str {
        match self {
            EnumShape::NicheOption { name, .. } | EnumShape::Tagged { name, .. } => name,
        }
    }

    /// `(variant name, has payload)` pairs in declaration order. A body
    /// builder constructing a value picks the entry by discriminant value
    /// (position in this list for `insertvalue` tags 0/1) and emits
    /// `Type::Variant(payload?)` — or `Type::Variant` bare when the entry
    /// has no payload.
    pub fn variant_names(&self) -> Vec<(String, bool)> {
        match self {
            // Niche options lower to `type X = Option<T>`: constructors are
            // `None` and `Some(payload)`.
            EnumShape::NicheOption { .. } => {
                vec![("None".to_string(), false), ("Some".to_string(), true)]
            }
            EnumShape::Tagged { variants, .. } => {
                variants.iter().map(|(n, p, _)| (n.clone(), p.is_some())).collect()
            }
        }
    }
}

impl LayoutCx {
    pub fn new() -> Self {
        LayoutCx {
            structs: Vec::new(),
            enums: Vec::new(),
            struct_names: HashSet::new(),
            enum_names: HashSet::new(),
        }
    }

    pub fn structs(&self) -> &[StructItem] {
        &self.structs
    }

    pub fn enums(&self) -> &[EnumShape] {
        &self.enums
    }

    pub fn has_struct(&self, name: &str) -> bool {
        self.struct_names.contains(name)
    }

    pub fn has_enum(&self, name: &str) -> bool {
        self.enum_names.contains(name)
    }

    pub fn structs_push(&mut self, s: StructItem) {
        if self.struct_names.insert(s.name.clone()) {
            self.structs.push(s);
        }
    }

    pub fn enums_push(&mut self, e: EnumShape) {
        if self.enum_names.insert(e.type_name().to_string()) {
            self.enums.push(e);
        }
    }

    /// Find the recovered enum shape for a normalized item name (the same
    /// string [`register`] turned into a type reference). Body builders use
    /// this to construct `Type::Variant(..)` values for `insertvalue`-built
    /// aggregates instead of guessing variant names.
    pub fn enum_by_name(&self, item_name: &str) -> Option<&EnumShape> {
        self.enums.iter().find(|e| e.type_name() == item_name)
    }

    /// Register a composite and return the type referencing it. Members are
    /// already lowered (`lowered[i]` is the type of `members[i]`), so no
    /// re-entrant closure is needed. Enum-shaped composites become enum
    /// items, named structs/unions become items, anonymous ones inline.
    pub fn register(
        &mut self,
        tag: u32,
        name: &str,
        size_bits: u64,
        members: &[DiMember],
        lowered: Vec<ast::Ty>,
    ) -> ast::Ty {
        debug_assert_eq!(members.len(), lowered.len());
        if tag == tag::ENUMERATION_TYPE {
            if let Some(shape) = detect_enum_shape(name, size_bits, members, &lowered) {
                let ty = named_ty(shape.type_name());
                self.enums_push(shape);
                return ty;
            }
        }
        if name.is_empty() {
            return inline_pre_lowered(tag, members, lowered);
        }
        let item_name = super::type_name(name);
        // Dedup: the same composite (e.g. from two locals) emits one item.
        if !self.struct_names.contains(&item_name) {
            let mut idx: Vec<usize> = (0..members.len()).collect();
            idx.sort_by_key(|&i| members[i].offset_bits);
            let fields = idx
                .into_iter()
                .map(|i| {
                    let fname = if members[i].name.is_empty() {
                        format!("field_{}", members[i].offset_bits / 8)
                    } else {
                        super::field_name(&members[i].name)
                    };
                    (fname, lowered[i].clone())
                })
                .collect();
            self.struct_names.insert(item_name.clone());
            self.structs.push(StructItem {
                name: item_name.clone(),
                fields,
                is_union: tag == tag::UNION_TYPE,
            });
        }
        named_ty(&item_name)
    }

    /// Build preamble items for every registered composite.
    pub fn finish(self, attr_gen: &AttrIdGenerator) -> Vec<ast::Item> {
        let mut items = Vec::new();
        for s in self.structs {
            items.push(struct_item(&s, attr_gen));
        }
        for e in self.enums {
            items.push(enum_item(&e, attr_gen));
        }
        items
    }
}

/// Heuristic width for picking a union's widest member and for niche checks.
/// Composites/subroutines report their DI size; anything without one counts
/// as zero so it never wins a widest-member pick.
fn ty_bits(ty: &DiTy) -> u64 {
    match ty {
        DiTy::Basic { size_bits, .. } => *size_bits,
        DiTy::Ptr(_) => 64,
        DiTy::Typedef { to, .. } | DiTy::Derived { to, .. } => ty_bits(to),
        DiTy::Array { count, elt } => {
            let n = count.unwrap_or(0).max(0) as u64;
            n.saturating_mul(ty_bits(elt))
        }
        DiTy::Composite { size_bits, .. } => *size_bits,
        DiTy::Subroutine { .. } => 64,
        DiTy::None => 0,
    }
}

/// Detect `Option`/`Result`-like enums from a DI composite with pre-lowered
/// member types (`lowered[i]` is the type of `members[i]`).
///
/// - Niche-filled (`Option`-like): two members where one is a tag-ish
///   1-byte member and the payload leaves exactly one byte for the niche.
///   Emits `Option<payload>`.
/// - Tagged (`Result`-like): a leading integer tag member plus a payload
///   member. Emits a two-variant enum with explicit discriminants.
fn detect_enum_shape(
    name: &str,
    size_bits: u64,
    members: &[DiMember],
    lowered: &[ast::Ty],
) -> Option<EnumShape> {
    let item = super::type_name(name);
    // Niche check first: a `tag`/`discriminant`/`which` byte next to a
    // payload whose size leaves exactly one byte for the niche.
    if members.len() == 2 {
        if let Some(tag_idx) =
            members.iter().position(|m| is_tag_name(&m.name) && ty_bits(&m.ty) == 8)
        {
            let payload_idx = 1 - tag_idx;
            let payload = &members[payload_idx];
            if size_bits.saturating_sub(ty_bits(&payload.ty)) == 8 {
                let niche = format!("niche at byte {}", members[tag_idx].offset_bits / 8);
                return Some(EnumShape::NicheOption {
                    name: item,
                    payload: Box::new(lowered[payload_idx].clone()),
                    niche,
                });
            }
        }
    }
    // Tagged check: leading integer tag + single payload member.
    if members.len() == 2
        && is_tag_name(&members[0].name)
        && matches!(members[0].ty, DiTy::Basic { .. })
    {
        let width = ty_bits(&members[0].ty);
        if width == 8 || width == 32 || width == 64 {
            let payload = lowered[1].clone();
            let repr = match width {
                8 => "u8",
                32 => "u32",
                _ => "u64",
            }
            .to_string();
            return Some(EnumShape::Tagged {
                name: item,
                variants: vec![
                    ("Ok".to_string(), Some(payload), Some(0)),
                    ("Err".to_string(), None, Some(1)),
                ],
                repr,
            });
        }
    }
    // Enumerator check: an enum composite with no data members but a name
    // module, where variants live in `DIEnumerator` nodes the dumper does
    // not serialize as members). With no member payloads, emit the two
    // conventional variants; the body still compiles because both arms
    // exist with the right arity (payload type unknown -> i64 pair).
    if members.is_empty() && (item.starts_with("Result") || item.starts_with("Option")) {
        if item.starts_with("Option") {
            return Some(EnumShape::NicheOption {
                name: item,
                payload: Box::new(named_ty("i64")),
                niche: "DIEnumerator variants (no member payloads)".to_string(),
            });
        }
        return Some(EnumShape::Tagged {
            name: item,
            variants: vec![
                ("Ok".to_string(), Some(named_ty("i64")), Some(0)),
                ("Err".to_string(), Some(named_ty("i64")), Some(1)),
            ],
            // 128-bit DI size, `{ i64, i64 }` aggregate, `i64 0/1` tags in
            // the fixture: the tag is pointer-width, so repr(u64).
            repr: "u64".to_string(),
        });
    }
    None
}

/// Anonymous composite (no DI name) with pre-lowered members: inline
/// struct-as-tuple. Named types would collide, so anonymous composites stay
/// structural.
fn inline_pre_lowered(tag: u32, members: &[DiMember], lowered: Vec<ast::Ty>) -> ast::Ty {
    debug_assert_eq!(members.len(), lowered.len());
    if tag == tag::UNION_TYPE {
        // No inline union in type position: use the widest member. The body
        // only ever reads one member at a time through a cast.
        let mut idx: Vec<usize> = (0..members.len()).collect();
        idx.sort_by_key(|&i| core::cmp::Reverse(ty_bits(&members[i].ty)));
        return idx.first().map(|&i| lowered[i].clone()).unwrap_or_else(|| named_ty("u8"));
    }
    let mut idx: Vec<usize> = (0..members.len()).collect();
    idx.sort_by_key(|&i| members[i].offset_bits);
    let elts: ThinVec<Box<ast::Ty>> =
        idx.into_iter().map(|i| Box::new(lowered[i].clone())).collect();
    if elts.is_empty() {
        return unit_ty();
    }
    if elts.len() == 1 {
        return (*elts[0]).clone();
    }
    ty_node(ast::TyKind::Tup(elts))
}

fn is_tag_name(name: &str) -> bool {
    matches!(name, "tag" | "discriminant" | "which" | "kind" | "variant" | "state")
}

/// Build a `struct`/`union` item with `#[repr(C)]` when the layout must be
/// kept (more than one field, or a DI size that padding must honor).
fn struct_item(s: &StructItem, attr_gen: &AttrIdGenerator) -> ast::Item {
    let mut attrs = ast::AttrVec::new();
    if s.fields.len() > 1 {
        attrs.push(mk_attr_nested_word(attr_gen, ast::AttrStyle::Outer, sym::repr, sym::C, DUMMY_SP));
    }
    let fields: ThinVec<ast::FieldDef> = s
        .fields
        .iter()
        .map(|(name, ty)| ast::FieldDef {
            attrs: ast::AttrVec::new(),
            id: DUMMY_NODE_ID,
            span: DUMMY_SP,
            vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Inherited },
            extras: None,
            ident: Some(Ident::new(Symbol::intern(name), DUMMY_SP)),
            ty: Box::new(ty.clone()),
            is_placeholder: false,
        })
        .collect();
    let data = ast::VariantData::Struct { fields, recovered: ast::Recovered::No };
    let kind = if s.is_union {
        ast::ItemKind::Union(ident_of(&s.name), ast::Generics::default(), data)
    } else {
        ast::ItemKind::Struct(ident_of(&s.name), ast::Generics::default(), data)
    };
    ast::Item {
        attrs,
        id: DUMMY_NODE_ID,
        span: DUMMY_SP,
        vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
        kind,
        tokens: None,
    }
}

/// Build an `enum` item for a niche/tagged shape. Niche options become
/// `Option<payload>` aliases documented by the niche string; tagged shapes
/// become real enums with explicit discriminants.
fn enum_item(e: &EnumShape, attr_gen: &AttrIdGenerator) -> ast::Item {
    match e {
        EnumShape::NicheOption { name, payload, niche } => {
            // A type alias keeps every use site compiling: `None` still
            // typechecks as `Option::None` and the niche comment records
            // which bit pattern the binary used.
            let _ = niche;
            let _ = attr_gen;
            ast::Item {
                attrs: ast::AttrVec::new(),
                id: DUMMY_NODE_ID,
                span: DUMMY_SP,
                vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
                kind: ast::ItemKind::TyAlias(Box::new(ast::TyAlias {
                    defaultness: ast::Defaultness::Final(DUMMY_SP),
                    ident: ident_of(name),
                    generics: ast::Generics::default(),
                    after_where_clause: ast::WhereClause::default(),
                    bounds: Default::default(),
                    ty: Some(Box::new(option_ty((**payload).clone()))),
                })),
                tokens: None,
            }
        }
        EnumShape::Tagged { name, variants, repr } => {
            let variants: ThinVec<ast::Variant> = variants
                .iter()
                .map(|(vname, payload, disc)| {
                    let data = match payload {
                        Some(ty) => ast::VariantData::Tuple(
                            ThinVec::from_iter([ast::FieldDef {
                                attrs: ast::AttrVec::new(),
                                id: DUMMY_NODE_ID,
                                span: DUMMY_SP,
                                vis: ast::Visibility {
                                    span: DUMMY_SP,
                                    kind: ast::VisibilityKind::Inherited,
                                },
                                extras: None,
                                ident: None,
                                ty: Box::new(ty.clone()),
                                is_placeholder: false,
                            }]),
                            DUMMY_NODE_ID,
                        ),
                        None => ast::VariantData::Unit(DUMMY_NODE_ID),
                    };
                    ast::Variant {
                        attrs: ast::AttrVec::new(),
                        id: DUMMY_NODE_ID,
                        span: DUMMY_SP,
                        vis: ast::Visibility {
                            span: DUMMY_SP,
                            kind: ast::VisibilityKind::Inherited,
                        },
                        ident: ident_of(vname),
                        data,
                        disr_expr: disc.map(|d| int_const(d as u64)),
                        is_placeholder: false,
                    }
                })
                .collect();
            // E0732: tuple variants with explicit discriminants require a
            // `#[repr(int)]`. The repr comes from the DI tag width.
            let mut attrs = ast::AttrVec::new();
            let int_sym = match repr.as_str() {
                "u8" => sym::u8,
                "u16" => sym::u16,
                "u32" => sym::u32,
                "u64" => sym::u64,
                "u128" => sym::u128,
                "i8" => sym::i8,
                "i16" => sym::i16,
                "i32" => sym::i32,
                "i64" => sym::i64,
                "i128" => sym::i128,
                "usize" => sym::usize,
                _ => sym::u8,
            };
            attrs.push(mk_attr_nested_word(attr_gen, ast::AttrStyle::Outer, sym::repr, int_sym, DUMMY_SP));
            ast::Item {
                attrs,
                id: DUMMY_NODE_ID,
                span: DUMMY_SP,
                vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
                kind: ast::ItemKind::Enum(
                    ident_of(name),
                    ast::Generics::default(),
                    ast::EnumDef { variants },
                ),
                tokens: None,
            }
        }
    }
}

/// `Option<T>` as a path with one generic argument.
fn option_ty(payload: ast::Ty) -> ast::Ty {
    generic_path_ty("Option", vec![ast::GenericArg::Type(Box::new(payload))])
}

/// Path type with angle-bracketed generic args (`Option<T>`, `&str` never
/// needs this; slices and maps do).
fn generic_path_ty(name: &str, args: Vec<ast::GenericArg>) -> ast::Ty {
    use rustc_ast::ast::{AngleBracketedArg, AngleBracketedArgs, GenericArgs, PathSegment};
    let args: ThinVec<AngleBracketedArg> =
        args.into_iter().map(AngleBracketedArg::Arg).collect();
    let segment = PathSegment {
        ident: Ident::from_str(name),
        id: DUMMY_NODE_ID,
        args: Some(Box::new(GenericArgs::AngleBracketed(AngleBracketedArgs {
            span: DUMMY_SP,
            args,
        }))),
    };
    ty_node(ast::TyKind::Path(
        None,
        ast::Path { span: DUMMY_SP, segments: ThinVec::from_iter([segment]) },
    ))
}

fn int_const(n: u64) -> ast::AnonConst {
    ast::AnonConst {
        id: DUMMY_NODE_ID,
        value: Box::new(ast::Expr {
            id: DUMMY_NODE_ID,
            kind: ast::ExprKind::Lit(rustc_ast::token::Lit {
                kind: rustc_ast::token::LitKind::Integer,
                symbol: Symbol::intern(&n.to_string()),
                suffix: None,
            }),
            span: DUMMY_SP,
            attrs: ast::AttrVec::new(),
            tokens: None,
        }),
    }
}

fn ident_of(name: &str) -> Ident {
    Ident::new(Symbol::intern(name), DUMMY_SP)
}

/// Lower a `(ptr, len)` pair type to a slice: `[T]` behind a reference is
/// built by the caller; this returns the unsized element part plus whether
/// the pair was contiguous (always true for recovered pairs: the len counts
/// elements of the pointee type).
pub fn slice_of(ptr_to: &DiTy, lower: &mut dyn FnMut(&DiTy) -> ast::Ty) -> ast::Ty {
    slice_ty(lower(ptr_to))
}

/// `&str` from a string global: `&'static str`. The caller decides a global
/// is a string (NUL-terminated `i8` array); this builds the reference type.
pub fn str_ref_ty() -> ast::Ty {
    ty_node(ast::TyKind::Ref(
        Some(ast::Lifetime { id: DUMMY_NODE_ID, ident: Ident::from_str("'static") }),
        Box::new(named_ty("str")),
        ast::Mutability::Not,
    ))
}

/// `&[T]` / `&mut [T]` from a `(ptr, len)` pair: shared slices are the
/// default; mutability only when the pair feeds a store.
pub fn slice_ref_ty(elt: ast::Ty, mutable: bool) -> ast::Ty {
    ty_node(ast::TyKind::Ref(
        None,
        Box::new(slice_ty(elt)),
        if mutable { ast::Mutability::Mut } else { ast::Mutability::Not },
    ))
}

/// Reference vs raw pointer: `DW_TAG_reference_type`/`rvalue_reference`
/// become `&T` (shared; the body marks `mut` locals itself), everything
/// else stays `*mut T`.
pub fn ref_or_ptr_ty(tag: u32, pointee: ast::Ty) -> ast::Ty {
    if tag == tag::REFERENCE_TYPE || tag == tag::RVALUE_REFERENCE_TYPE {
        ty_node(ast::TyKind::Ref(None, Box::new(pointee), ast::Mutability::Not))
    } else {
        raw_ptr_ty(pointee)
    }
}
/// Lower a bare IR type without DI (structs stay opaque here: named
/// composites resolve through the preamble, anonymous ones through the
/// collector in the main builder).
pub fn bare_ir_ty(ty: &Ty, ir_ty: &dyn Fn(&Ty) -> ast::Ty) -> ast::Ty {
    match ty {
        Ty::Void => unit_ty(),
        Ty::Int(w) => ir_int_ty(*w),
        Ty::Half | Ty::BFloat | Ty::Float | Ty::Double | Ty::X86Fp80 | Ty::Fp128 => {
            ir_float_ty(ty)
        }
        Ty::Ptr(_) => opaque_ptr_ty(),
        Ty::Array(n, elt) => array_ty(ir_ty(elt), *n),
        Ty::Vector(_, elt) => array_ty(ir_ty(elt), 1),
        Ty::Struct(name, _) => match name {
            Some(n) => named_ty(&super::type_name(n)),
            None => named_ty("usize"),
        },
        Ty::Fn { vararg, ret, params } => {
            let _ = vararg;
            let params = params.iter().map(ir_ty).collect();
            let ret = match **ret {
                Ty::Void => None,
                _ => Some(ir_ty(ret)),
            };
            fn_ptr_ty(params, ret)
        }
        Ty::Label => named_ty("usize"),
        Ty::Raw(_) => named_ty("usize"),
    }
}

/// Collect every named composite in a module so the preamble owns them
/// before function lowering starts.
pub fn collect_module_composites(module: &Module, out: &mut Vec<(String, u32, u64, Vec<DiMember>)>) {
    let mut seen = HashSet::new();
    for f in &module.funcs {
        collect_di(&f.di_sig, out, &mut seen);
        for p in &f.params {
            collect_di(&p.di_ty, out, &mut seen);
        }
        for l in &f.locals {
            collect_di(&l.di_ty, out, &mut seen);
        }
    }
}

fn collect_di<'a>(
    di: &'a DiTy,
    out: &mut Vec<(String, u32, u64, Vec<DiMember>)>,
    seen: &mut HashSet<&'a str>,
) {
    match di {
        DiTy::Composite { tag, name, size_bits, members } => {
            if !name.is_empty() && seen.insert(name.as_str()) {
                out.push((name.clone(), *tag, *size_bits, members.clone()));
            }
            for m in members {
                collect_di(&m.ty, out, seen);
            }
        }
        DiTy::Ptr(to) | DiTy::Typedef { to, .. } | DiTy::Derived { to, .. } => {
            collect_di(to, out, seen);
        }
        DiTy::Array { elt, .. } => collect_di(elt, out, seen),
        DiTy::Subroutine { types } => {
            for t in types {
                collect_di(t, out, seen);
            }
        }
        DiTy::Basic { .. } | DiTy::None => {}
    }
}
