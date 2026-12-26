//! # formulac
//!
//! `formulac` is a Rust library for parsing and evaluating mathematical
//! expressions with support for **complex numbers** and **extensible user-defined functions**.
//!
//! ## Overview
//! - Parse and evaluate expressions containing real and imaginary numbers.
//! - Use built-in operators, constants, and mathematical functions.
//! - Register your own constants and functions.
//! - Differentiate symbolically with `diff(f, x)` or [`Builder::compile_with_derivative`].
//! - Compile expressions into reusable [`CompiledFormula`]s for repeated evaluation without re-parsing.
//! - Inspect the parsed expression tree with [`Builder::parse`] and [`Expr`].
//!
//! Internally, a formula is split into lexemes, parsed into an abstract syntax
//! tree with the shunting-yard algorithm, simplified, and compiled into a
//! sequence of stack (Reverse Polish Notation) instructions for fast repeated
//! evaluation.
//!
//! ## Feature Highlights
//! - **Generic number type**: any type implementing [`core::ComplexNum`];
//!   `num_complex::Complex<f64>` and `Complex<f32>` work out of the box.
//!   formulac does not compute anything itself: every operation calls a method of the type.
//! - **User-defined functions and constants**
//! - **Variables and arguments**
//! - **Operator precedence** and parentheses handling
//! - **Efficient compiled formulas** avoiding repeated parsing
//! - **Thread-friendly evaluation**: share one [`CompiledFormula`], give each thread its own [`Scratch`]
//!
//! ## Example
//! ```rust
//! use num_complex::Complex;
//! use formulac::Builder;
//!
//! let expr = Builder::new("sin(z) + a * cos(z)", ["z"])
//!     .with_constants([("a", Complex::new(3.0, 2.0))])
//!     .compile()
//!     .expect("Failed to compile formula");
//!
//! let result = expr.eval(&[Complex::new(1.0, 2.0)]);
//! println!("Result = {}", result);
//! ```
//!
//! ## Example: Retrieving All Names
//! ```rust
//! use formulac::constants::BUILTIN_CONSTANT_NAMES;
//! use formulac::operators::OperatorKind;
//! use formulac::functions::FunctionKind;
//!
//! // Constants
//! println!("Constants: {:?}", BUILTIN_CONSTANT_NAMES);
//!
//! // Unary / Binary operators
//! let operator_names = OperatorKind::symbols();
//! println!("Operators: {:?}", operator_names);
//!
//! // Functions
//! let function_names = FunctionKind::symbols();
//! println!("Functions: {:?}", function_names);
//! ```
//!
//! ## When to Use
//! Use `formulac` when you need:
//! - Fast repeated evaluation of mathematical formulas
//! - Complex number support in expressions
//! - Runtime extensibility via custom functions or constants
//!
//! ## License
//! Licensed under either **MIT** or **Apache-2.0** at your option.

#![warn(missing_docs)]

mod astnode;
pub mod builder;
pub mod constants;
pub mod core;
pub mod functions;
pub mod err;
pub mod expr;
pub mod lexer;
pub mod operators;
mod token;

pub use builder::{
    Builder,
    CompiledFormula,
    CompiledFormulas,
    Scratch,
};
pub use expr::{
    Expr,
    ExprKind,
    ExprRef,
};
pub use functions::{
    UserFn,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
