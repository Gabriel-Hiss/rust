//! Regression test for <https://github.com/rust-lang/rust/issues/162656>
//!
//! Test that omitting the turbofish when passing a lifetime to an expression
//! emits a targeted suggestion rather than a cascading syntax error.

#![allow(dead_code)]

//@ run-rustfix

struct Struct<'a> {
    string: &'a str,
}

fn struct_with_reserved_lifetime() {
    let _ = Struct<'_> {
        //~^ ERROR labels cannot use keyword names
        string: "",
    };
}

fn struct_with_named_lifetime<'a>() {
    let _ = Struct<'a> {
        //~^ ERROR expected `while`, `for`, `loop` or `{` after a label
        string: "",
    };
}

fn struct_with_multichar_lifetime<'abc>() {
    let _ = Struct<'abc> {
        //~^ ERROR expected `while`, `for`, `loop` or `{` after a label
        string: "",
    };
}

struct TupleStruct<'a>(&'a str);

fn tuple_struct_with_reserved_lifetime() {
    let _ = TupleStruct<'_>("");
    //~^ ERROR labels cannot use keyword names
}

fn main() {}
