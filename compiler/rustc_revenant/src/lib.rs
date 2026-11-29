//! Revenant Rust frontend: `-Z revenant-decompile=<file.ll>`.
//!
//! Parses a contract `.ll` module (see `llvm-port.md`, "Frontend IR contract")
//! with the LLVM that rustc links, lowers each recovered function/global to
//! `rustc_ast` items, and prints them with `rustc_ast_pretty`.
//!
//! Layout:
//! - [`llvm`]: FFI into `rustc_llvm` for `LLVMRustRevenantDumpModule`.
//! - [`ir`]: the Rust-side model of the dump produced by `RevenantWrapper.cpp`.
//! - [`traits`]: builder interfaces implemented per area (`types/`, `body/`).
//! - [`lower`]: IR -> `ast::Crate` lowering driven by the builders.
//! - [`driver`]: entry point called from `rustc_driver_impl`.
//!
// Temporary lint allowances while the frontend builders settle.
#![allow(dead_code, unused)]
#![allow(rustc::default_hash_types, rustc::potential_query_instability)]

pub mod body;
pub mod driver;
pub mod image;
pub mod ir;
pub mod llvm;
mod lower;
pub mod traits;
pub mod types;
