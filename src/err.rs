//! Error types used throughout the library.
//!
//! This module defines errors that can occur during formula parsing,
//! differentiation, and user-defined function initialization.
//!
//! - [`ParseError`] represents errors encountered while processing formulas.
//! - [`InitializeError`] represents errors encountered when initializing
//!   user-defined functions.

use thiserror::Error;

use crate::lexer::Span;

/// Errors that can occur while parsing or differentiating a formula.
///
/// The messages (`Display`) are written for the person who wrote the formula,
/// and the spans are byte offsets into the formula string.
#[non_exhaustive]
#[derive(Debug, Error, Clone, PartialEq, Eq, Hash)]
pub enum ParseError {
    /// The formula contains text that is not a number, name, operator or parenthesis.
    #[error("unknown token '{str}' at {span}")]
    UnknownToken {
        /// The unrecognized source text.
        str: String,
        /// The source span containing the unrecognized text.
        span: Span,
    },

    /// formulac reached a state that should be impossible. This is a bug in formulac.
    #[error("internal error at {span}: {reason} (this is a bug in formulac)")]
    InternalError {
        /// A description of the internal failure.
        reason: String,
        /// The source span associated with the failure.
        span: Span,
    },

    /// The formula is empty or contains only whitespace.
    #[error("the formula is empty")]
    EmptyFormula,

    /// The formula is not well formed, for example `(x`, `x y` or `x,`.
    #[error("invalid formula at {span}: {reason}")]
    InvalidFormula {
        /// A description of why the formula is invalid.
        reason: String,
        /// The source span where the invalid construct was detected.
        span: Span,
    },

    /// A function is called with the wrong number of arguments.
    #[error("'{func}' takes {expected} argument(s), but {found} were given at {span}")]
    WrongArgumentCount {
        /// The name of the function.
        func: String,
        /// The number of arguments the function takes.
        expected: usize,
        /// The number of arguments in the call.
        found: usize,
        /// The source span of the function name.
        span: Span,
    },

    /// A binary operator has no right operand, as in `x +`.
    #[error("missing right operand of '{operator}' at {span}")]
    MissingRightOperator {
        /// The binary operator missing its right operand.
        operator: String,
        /// The source span of the operator.
        span: Span,
    },

    /// A binary operator has no left operand.
    #[error("missing left operand of '{operator}' at {span}")]
    MissingLeftOperator {
        /// The binary operator missing its left operand.
        operator: String,
        /// The source span of the operator.
        span: Span,
    },

    /// A user-defined function is differentiated with respect to an argument
    /// for which no derivative is registered.
    #[error("no derivative of '{func}' is registered for its argument {idx} at {span}")]
    DerivativeUndefined {
        /// The function whose derivative is unavailable.
        func: String,
        /// The zero-based argument index for which the derivative is requested.
        idx: usize,
        /// The source span associated with the function.
        span: Span,
    },

    /// `diff(...)` is used incorrectly, or the expression cannot be differentiated.
    #[error("invalid derivative at {span}: {reason}")]
    InvalidDerivative {
        /// The source span associated with the invalid derivative expression.
        span: Span,
        /// A description of why the derivative request is invalid.
        reason: String,
    },

    /// The order of `diff(f, x, n)` is not an integer from 1 to 127.
    #[error("the order of a derivative must be an integer from 1 to 127, but it is {order} at {span}")]
    InvalidDerivativeOrder {
        /// The source span of the order.
        span: Span,
        /// The source text of the order.
        order: String,
    },

    /// [`Builder::compile_with_derivative`](crate::Builder::compile_with_derivative)
    /// was given a name that is not an argument of the formula.
    #[error("'{name}' is not an argument of the formula")]
    UnknownArgument {
        /// The name that was given.
        name: String,
    },

    /// [`Expr::differentiate`](crate::Expr::differentiate) was given an argument
    /// index that is not less than the number of arguments.
    #[error("argument index {index} is out of range for a formula with {arity} argument(s)")]
    ArgumentIndexOutOfRange {
        /// The index that was given.
        index: usize,
        /// The number of arguments of the formula.
        arity: usize,
    },

    /// A name given to the builder could never be used in the formula, such as
    /// an argument named `i` or a user-defined function named `sin`.
    #[error("the name '{name}' cannot be used: {reason}")]
    NameConflict {
        /// The name.
        name: String,
        /// Why the name cannot be used.
        reason: String,
    },

    /// The formula is nested deeper than the limit set with
    /// [`Builder::with_max_depth`](crate::Builder::with_max_depth).
    ///
    /// Every operator, function call and `diff` adds a level, so a sum of
    /// many terms (`x + x + ... + x`) is as deep as it has terms.
    #[error("the formula is nested more than {max_depth} levels deep at {span}")]
    TooDeep {
        /// The limit.
        max_depth: usize,
        /// The source span of the operator, function or `diff` that went past the limit.
        span: Span,
    },
}

impl ParseError {
    /// Returns the location of the error in the formula, if it has one.
    ///
    /// Errors that are not about a part of the formula ([`ParseError::EmptyFormula`],
    /// [`ParseError::UnknownArgument`], [`ParseError::ArgumentIndexOutOfRange`],
    /// [`ParseError::NameConflict`]) return `None`.
    pub fn span(&self) -> Option<Span> {
        match self {
            Self::UnknownToken { span, .. }
            | Self::InternalError { span, .. }
            | Self::InvalidFormula { span, .. }
            | Self::WrongArgumentCount { span, .. }
            | Self::MissingRightOperator { span, .. }
            | Self::MissingLeftOperator { span, .. }
            | Self::DerivativeUndefined { span, .. }
            | Self::InvalidDerivative { span, .. }
            | Self::InvalidDerivativeOrder { span, .. }
            | Self::TooDeep { span, .. }
            => Some(*span),
            Self::EmptyFormula
            | Self::UnknownArgument { .. }
            | Self::ArgumentIndexOutOfRange { .. }
            | Self::NameConflict { .. }
            => None,
        }
    }
}

/// Errors that can occur while initializing a user-defined function.
#[non_exhaustive]
#[derive(Debug, Error, Clone, PartialEq, Eq, Hash)]
pub enum InitializeError
{
    #[error("expected {expected} derivative(s), one per argument, but {number} were given")]
    /// The number of supplied derivative functions does not match the
    /// function's arity.
    DerivativesNumberMismatched {
        /// The number of derivatives required by the function.
        expected: usize,
        /// The number of derivatives that was supplied.
        number: usize,
    },

    /// A derivative function does not take as many arguments as the function.
    #[error("derivative {index} takes {found} arguments, but the function takes {expected}")]
    DerivativeArityMismatched {
        /// The zero-based index of the derivative in the supplied list.
        index: usize,
        /// The number of arguments of the function.
        expected: usize,
        /// The number of arguments of the derivative.
        found: usize,
    },
}
