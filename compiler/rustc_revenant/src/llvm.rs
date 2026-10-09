//! FFI into `rustc_llvm` for the Revenant module dump implemented in
//! `llvm-wrapper/RevenantWrapper.cpp`.

use std::cell::Cell;
use std::ffi::{CStr, CString};
use std::path::Path;

use rustc_llvm::RustString;

// The C ABI can return either discriminant, though Rust only constructs neither.
#[allow(dead_code)]
#[repr(C)]
#[derive(Copy, Clone, PartialEq)]
enum LLVMRustResult {
    Success,
    Failure,
}

unsafe extern "C" {
    /// Parse `path` as LLVM IR with rustc's LLVM and serialize the module to
    /// `out` in the Revenant dump format documented in `RevenantWrapper.cpp`.
    /// On failure, `LLVMRustGetLastError` holds the message.
    fn LLVMRustRevenantDumpModule(path: *const libc::c_char, out: &RustString)
    -> LLVMRustResult;

    fn LLVMRustGetLastError() -> *const libc::c_char;
}

fn last_error() -> String {
    unsafe {
        let p = LLVMRustGetLastError();
        if p.is_null() {
            "unknown LLVM error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// Parse `path` and return the serialized module dump.
pub fn dump_module(path: &Path) -> Result<Vec<u8>, String> {
    let cpath = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| "path contains an interior NUL".to_string())?;
    let failed = Cell::new(false);
    let out = RustString::build_byte_buffer(|out| unsafe {
        if LLVMRustRevenantDumpModule(cpath.as_ptr(), out) == LLVMRustResult::Failure {
            failed.set(true);
        }
    });
    if failed.get() {
        return Err(last_error());
    }
    Ok(out)
}
