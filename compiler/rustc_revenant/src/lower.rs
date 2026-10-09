//! IR -> `rustc_ast` lowering driven by the `types`/`body` builders.

use rustc_ast::ast::{self, AttrVec, DUMMY_NODE_ID};
use rustc_span::{DUMMY_SP, Ident, Symbol, sym};
use thin_vec::ThinVec;

use crate::ir::{DiTy, Func, Module, Ty};
use crate::traits::{BodyBuilder, TypeBuilder};

/// Make `name` a legal Rust identifier: replace bad chars with `_`, prefix a
/// leading digit, disambiguate keywords by a trailing underscore.
pub(crate) fn sanitize_ident(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if s.is_empty() {
        s.push('_');
    }
    if s.starts_with(|c: char| c.is_ascii_digit()) {
        s.insert(0, '_');
    }
    if is_keyword(&s) {
        s.push('_');
    }
    s
}

fn is_keyword(s: &str) -> bool {
    matches!(
        s,
        "as" | "break" | "const" | "continue" | "crate" | "else" | "enum" | "extern" | "false"
            | "fn" | "for" | "if" | "impl" | "in" | "let" | "loop" | "match" | "mod" | "move"
            | "mut" | "pub" | "ref" | "return" | "self" | "Self" | "static" | "struct" | "super"
            | "trait" | "true" | "type" | "unsafe" | "use" | "where" | "while" | "async" | "await"
            | "dyn" | "abstract" | "become" | "box" | "do" | "final" | "macro" | "override"
            | "priv" | "typeof" | "unsized" | "virtual" | "yield" | "try" | "gen" | "_"
    )
}

fn ident(name: &str) -> Ident {
    Ident::new(Symbol::intern(&sanitize_ident(name)), DUMMY_SP)
}

fn ident_pat(name: &str) -> Box<ast::Pat> {
    Box::new(ast::Pat {
        id: DUMMY_NODE_ID,
        kind: ast::PatKind::Ident(
            ast::BindingMode(ast::ByRef::No, ast::Mutability::Not),
            ident(name),
            None,
        ),
        span: DUMMY_SP,
    })
}

/// The debug-info subroutine signature split into ret + params.
struct FuncDiSig<'a> {
    ret: Option<&'a DiTy>,
    params: Vec<&'a DiTy>,
}

fn di_sig(f: &Func) -> FuncDiSig<'_> {
    if let DiTy::Subroutine { types } = &f.di_sig {
        FuncDiSig { ret: types.first(), params: types.iter().skip(1).collect() }
    } else {
        FuncDiSig { ret: None, params: Vec::new() }
    }
}

fn fn_sig(func: &Func, types: &mut dyn TypeBuilder, di: &FuncDiSig<'_>) -> ast::FnSig {
    let inputs: ThinVec<ast::Param> = func
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            // Canonical `argN` names: the body builder maps both the
            // positional `%N` reference and the IR name to the same ident,
            // so bodies resolve params instead of emitting bare `aN`.
            let name = format!("arg{i}");
            let local_di = func
                .locals
                .iter()
                .find(|l| {
                    l.di_name.as_deref().is_some_and(|local_name| {
                        p.di_name.as_deref() == Some(local_name)
                            || p.name.as_deref() == Some(local_name)
                    })
                })
                .map(|l| &l.di_ty);
            let param_di = di
                .params
                .get(i)
                .copied()
                .filter(|ty| !matches!(**ty, DiTy::None))
                .or(local_di)
                .unwrap_or(&DiTy::None);
            ast::Param {
                attrs: AttrVec::new(),
                ty: Box::new(types.ty(&p.ty, param_di)),
                pat: ident_pat(&name),
                id: DUMMY_NODE_ID,
                span: DUMMY_SP,
                is_placeholder: false,
            }
        })
        .collect();
    let di_ret = di.ret.unwrap_or(&DiTy::None);
    let output = if matches!(func.ret, Ty::Void) && matches!(di_ret, DiTy::None) {
        ast::FnRetTy::Default(DUMMY_SP)
    } else {
        ast::FnRetTy::Ty(Box::new(types.ty(&func.ret, di_ret)))
    };
    ast::FnSig {
        header: ast::FnHeader {
            constness: ast::Const::No,
            coroutine_marker: None,
            safety: ast::Safety::Default,
            ext: ast::Extern::None,
        },
        decl: Box::new(ast::FnDecl { inputs, output }),
        span: DUMMY_SP,
    }
}

/// Lower a module to an `ast::Crate`.
pub(crate) fn lower_module(
    module: &Module,
    types: &mut impl TypeBuilder,
    bodies: &mut impl BodyBuilder,
) -> ast::Crate {
    let mut items: Vec<ast::Item> = types.preamble_items(module);
    for f in &module.funcs {
        items.push(lower_func(f, types, bodies));
    }
    ast::Crate {
        attrs: AttrVec::new(),
        items: items.into_iter().map(Box::new).collect(),
        spans: ast::ModSpans::default(),
        id: ast::CRATE_NODE_ID,
        is_placeholder: false,
    }
}

fn lower_func(f: &Func, types: &mut impl TypeBuilder, bodies: &mut impl BodyBuilder) -> ast::Item {
    let di = di_sig(f);
    let name = f.di_name.as_deref().unwrap_or(&f.name);
    let sig = fn_sig(f, types, &di);
    let body = if f.is_decl { None } else { Some(Box::new(bodies.body(f, types))) };
    let function = Box::new(ast::Fn {
        defaultness: ast::Defaultness::Final(DUMMY_SP),
        ident: ident(name),
        generics: ast::Generics::default(),
        sig,
        contract: None,
        define_opaque: None,
        body,
        eii_impl: None,
    });
    let kind = if f.is_decl {
        let foreign = ast::ForeignItem {
            attrs: AttrVec::new(),
            id: DUMMY_NODE_ID,
            span: DUMMY_SP,
            vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
            kind: ast::ForeignItemKind::Fn(function),
            tokens: None,
        };
        ast::ItemKind::ForeignMod(ast::ForeignMod {
            extern_span: DUMMY_SP,
            safety: ast::Safety::Unsafe(DUMMY_SP),
            abi: Some(ast::StrLit {
                symbol: sym::C,
                suffix: None,
                symbol_unescaped: sym::C,
                style: ast::StrStyle::Cooked,
                span: DUMMY_SP,
            }),
            items: ThinVec::from_iter([Box::new(foreign)]),
        })
    } else {
        ast::ItemKind::Fn(function)
    };
    ast::Item {
        attrs: AttrVec::new(),
        id: DUMMY_NODE_ID,
        span: DUMMY_SP,
        vis: ast::Visibility { span: DUMMY_SP, kind: ast::VisibilityKind::Public },
        kind,
        tokens: None,
    }
}
