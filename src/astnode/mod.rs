//! # astnode
//!
//! Defines the [`AstNode`] enum and organizes the AST pipeline into submodules.
//!
//! ## Submodules
//! - [`core`]: [`AstNode`] enum definition and node construction helpers
//! - [`parser`]: Shunting-Yard parsing from [`crate::lexer::Lexeme`]s into an [`AstNode`] tree
//! - [`simplify`]: Constant folding and algebraic simplification
//! - [`diff`]: Symbolic differentiation
//! - [`horner`]: Rewriting polynomials into Horner form before compilation
//! - [`duplicates`]: Finding repeated subexpressions (used by tests)
//! - [`compile`]: Compilation into a flat postfix [`Instruction`](compile::Instruction) sequence

pub(crate) mod compile;
pub(crate) mod core;
pub(crate) mod diff;
pub(crate) mod duplicates;
pub(crate) mod horner;
pub(crate) mod parser;
pub(crate) mod simplify;

pub(crate) type AstNode<T> = core::AstNode<T>;
