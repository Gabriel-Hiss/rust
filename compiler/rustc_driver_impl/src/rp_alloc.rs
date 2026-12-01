//! Windows: Rust allocations go to rpmalloc (built by rustc_llvm's build
//! script from LLVM's copy).
//!
//! The default `System` allocator calls the process heap. Lowering a
//! decompiled module on all cores spent about a third of its time in it.
//! rpmalloc serves each thread from its own caches. A thread joins rpmalloc
//! on its first allocation or free; rpmalloc releases it at thread exit.

use std::alloc::{GlobalAlloc, Layout};
use std::ffi::c_void;
use std::sync::Once;

unsafe extern "C" {
    fn rpmalloc_initialize() -> i32;
    fn rpmalloc_is_thread_initialized() -> i32;
    fn rpmalloc_thread_initialize();
    fn rpmalloc(size: usize) -> *mut c_void;
    fn rpcalloc(num: usize, size: usize) -> *mut c_void;
    fn rpaligned_alloc(alignment: usize, size: usize) -> *mut c_void;
    fn rpaligned_calloc(alignment: usize, num: usize, size: usize) -> *mut c_void;
    fn rprealloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn rpaligned_realloc(
        ptr: *mut c_void,
        alignment: usize,
        size: usize,
        oldsize: usize,
        flags: u32,
    ) -> *mut c_void;
    fn rpfree(ptr: *mut c_void);
}

/// rpmalloc's plain calls return 16-aligned blocks.
const NATURAL_ALIGN: usize = 16;

static INIT: Once = Once::new();

#[inline]
fn join_thread() {
    unsafe {
        if rpmalloc_is_thread_initialized() == 0 {
            // Initializing rpmalloc also joins the calling thread.
            INIT.call_once(|| {
                rpmalloc_initialize();
            });
            rpmalloc_thread_initialize();
        }
    }
}

pub(crate) struct RpMalloc;

unsafe impl GlobalAlloc for RpMalloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        join_thread();
        unsafe {
            if layout.align() <= NATURAL_ALIGN {
                rpmalloc(layout.size()) as *mut u8
            } else {
                rpaligned_alloc(layout.align(), layout.size()) as *mut u8
            }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        join_thread();
        unsafe {
            if layout.align() <= NATURAL_ALIGN {
                rpcalloc(1, layout.size()) as *mut u8
            } else {
                rpaligned_calloc(layout.align(), 1, layout.size()) as *mut u8
            }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        join_thread();
        unsafe { rpfree(ptr as *mut c_void) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        join_thread();
        unsafe {
            if layout.align() <= NATURAL_ALIGN {
                rprealloc(ptr as *mut c_void, new_size) as *mut u8
            } else {
                rpaligned_realloc(ptr as *mut c_void, layout.align(), new_size, layout.size(), 0)
                    as *mut u8
            }
        }
    }
}
