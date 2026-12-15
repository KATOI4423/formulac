//! # formulac
//!
//! `formulac` is a Rust library for parsing and evaluating mathematical
//! expressions with support for **complex numbers** and **extensible user-defined functions**.
//!
//! ## Overview
//! - Parse and evaluate expressions containing real and imaginary numbers.
//! - Use built-in operators, constants, and mathematical functions.
//! - Register your own constants and functions.
//! - Compile expressions into reusable [`CompiledFormula`]s for repeated evaluation without re-parsing.
//!
//! Internally, expressions are first tokenized into lexeme,
//! then converted to an AST using the Shunting-Yard algorithm,
//! and finally compiled into Reverse Polish Notation (RPN) stack operations
//! for fast repeated execution.
//!
//! ## Feature Highlights
//! - **Complex number support** using [`num_complex::Complex<f64>`]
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
//! use formulac::constants::Constants;
//! use formulac::operators::OperatorKind;
//! use formulac::functions::FunctionKind;
//! use num_complex::Complex;
//!
//! // Constants
//! let constant_names = Constants::<Complex<f64>>::symbols();
//! println!("Constants: {:?}", constant_names);
//!
//! // Unary / Binary operators
//! let unary_names = OperatorKind::symbols();
//! println!("Operators: {:?}", unary_names);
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
