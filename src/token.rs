//! # token.rs
//!
//! This module defines the `Token` type produced by the lexer-to-parser bridge.
//! Tokens are classified from `Lexeme`s and consumed by the AST builder.

use std::collections::HashMap;
use std::str::FromStr;

use num_traits::{
    One,
    Zero,
};

use crate::constants::Constants;
use crate::core::{
    ComplexNum,
};
use crate::err::ParseError;
use crate::functions::{
    FunctionKind,
    UserFn,
};
use crate::lexer::{
    Lexeme,
    IMAGINARY_UNIT,
    Span,
};
use crate::operators::{
    OperatorKind,
    BinaryOperatorKind,
    DIFFERENTIAL_OPERATOR_STR,
    UnaryOperatorKind,
};

pub(crate) type UserFnTable<T> = HashMap<String, UserFn<T>>;

/// Represents a parsed token in a mathematical expression.
///
/// Tokens are produced from `Lexeme`s and consumed by the AST builder.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Token<T: ComplexNum> {
    /// Resolved numeric value (literal, constant, or imaginary).
    Number {
        value: T,
        span: Span,
    },

    /// Function argument by position index.
    Argument {
        index: usize,
        span: Span,
    },

    /// Ambiguous operator (resolved into unary or binary during parsing).
    Operator {
        kind: OperatorKind,
        span: Span,
    },

    /// Resolved unary operator.
    UnaryOperator {
        kind: UnaryOperatorKind,
        span: Span,
    },

    /// Resolved binary operator.
    BinaryOperator {
        kind: BinaryOperatorKind,
        span: Span,
    },

    /// Differential operator `diff`.
    DiffOperator {
        span: Span,
    },

    /// Built-in function (e.g., `sin`, `cos`).
    Function {
        kind: FunctionKind,
        span: Span,
    },

    /// User-defined function.
    UserFunction {
        func: UserFn<T>,
        span: Span,
    },

    /// Left parenthesis `(`.
    LParen {
        span: Span,
    },

    /// Right parenthesis `)`.
    RParen {
        span: Span,
    },

    /// Comma `,` used as argument separator.
    Comma {
        span: Span,
    },
}

/// Returns whether `s` is lexed as a numeric literal (it starts with a digit or `.`).
///
/// Only such text is handed to `T::Real::from_str`. The parsers of numeric
/// types also accept words such as `inf`, `NaN` or `infinity`; without this
/// check those words would become numbers and hide arguments, constants and
/// functions with the same name, depending on the type `T`.
fn is_numeric_literal(s: &str) -> bool {
    matches!(s.as_bytes().first(), Some(b'0'..=b'9' | b'.'))
}

impl<T: ComplexNum> Token<T> {
    /// Attempts to parse a numeric literal as a real number.
    fn parse_real(s: &str) -> Option<T>
    {
        if !is_numeric_literal(s) {
            return None;
        }
        s.parse::<T::Real>().ok().map(|v| T::from(v))
    }

    /// Attempts to parse a string as an imaginary number (e.g. `"3i"`, `"i"`).
    fn parse_imaginary(s: &str) -> Option<T>
    {
        let num_part = s.strip_suffix(IMAGINARY_UNIT)?;
        if num_part.is_empty() {
            return Some(T::from_parts(T::Real::zero(), T::Real::one()));
        }
        if !is_numeric_literal(num_part) {
            return None;
        }
        num_part.parse::<T::Real>().ok().map(|v| T::from_parts(T::Real::zero(), v))
    }

    /// Classifies a `Lexeme` into a `Token`.
    ///
    /// Resolution order:
    /// 1. Numeric literal
    /// 2. Differential operator
    /// 3. Function argument
    /// 4. Constant (user-defined first, then built-in)
    /// 5. Operator symbol (unary/binary disambiguation deferred to parser)
    /// 6. Built-in function
    /// 7. User-defined function
    /// 8. Parentheses and comma
    ///
    /// Arguments come before constants, so a name given to [`crate::Builder::new`]
    /// refers to the argument even if a constant has the same name. Names that a
    /// rule before theirs would always take (an argument named `i`, a user-defined
    /// function named `sin`, ...) are rejected by the builder before parsing.
    pub(crate) fn try_from(
        lexeme: &Lexeme,
        args: &[&str],
        constants: &Constants<T>,
        users: &UserFnTable<T>,
    ) -> Result<Self, ParseError>
    {
        let text = lexeme.text();
        let span = lexeme.span();

        // 1. Numeric literal
        // Imaginary literals first, so `from_str` never receives the text `3i`
        // (a lenient parser could read it as `3`).
        if let Some(value) = Self::parse_imaginary(text)
            .or_else(|| Self::parse_real(text))
        {
            return Ok(Token::Number { value, span });
        }

        // 2. Differential operator
        if text == DIFFERENTIAL_OPERATOR_STR {
            return Ok(Token::DiffOperator { span });
        }

        // 3. Function argument
        if let Some(index) = args.iter().position(|&a| a == text) {
            return Ok(Token::Argument { index, span });
        }

        // 4. Constant
        if let Some(value) = constants.get(text) {
            return Ok(Token::Number { value, span });
        }

        // 5. Operator (unary/binary disambiguation deferred to AstNode parser)
        if let Ok(kind) = OperatorKind::from_str(text)
        {
            return Ok(Token::Operator { kind, span });
        }

        // 6. Built-in function
        if let Ok(kind) = FunctionKind::from_str(text) {
            return Ok(Token::Function { kind, span });
        }

        // 7. User-defined function
        if let Some(func) = users.get(text) {
            return Ok(Token::UserFunction { func: func.clone(), span });
        }

        // 8. Structural tokens
        match text {
            "(" => Ok(Token::LParen { span }),
            ")" => Ok(Token::RParen { span }),
            "," => Ok(Token::Comma { span }),
            _   => Err(ParseError::UnknownToken { str: lexeme.text().to_string(), span }),
        }
    }

    pub(crate) fn span(&self) -> Span
    {
        match self {
            Self::Number { span, .. }
            | Self::Argument { span, .. }
            | Self::Operator { span, .. }
            | Self::UnaryOperator { span, .. }
            | Self::BinaryOperator { span, .. }
            | Self::Function { span, .. }
            | Self::UserFunction { span, .. }
            | Self::DiffOperator { span }
            | Self::LParen { span }
            | Self::RParen { span }
            | Self::Comma { span }
            => *span,
        }
    }
}

#[cfg(test)]
mod token_tests {
    use super::*;
    use num_complex::Complex;

    #[test]
    fn test_number_token() {
        let lex = Lexeme::new("3.14", 0..4);
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];
        let token = Token::try_from(&lex, &args, &constants, &users).unwrap();
        match token {
            Token::Number { value, span: _ } => assert_eq!(value, Complex::new(3.14, 0.0)),
            _ => panic!("Expected Number token"),
        }
    }

    #[test]
    fn test_imaginary_number() {
        let lex = Lexeme::new("2i", 0..2);
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];
        let token = Token::try_from(&lex, &args, &constants, &users).unwrap();
        match token {
            Token::Number { value, span: _ } => assert_eq!(value, Complex::new(0.0, 2.0)),
            _ => panic!("Expected Number token"),
        }

        let lex = Lexeme::new("i", 0..2);
        let token = Token::try_from(&lex, &args, &constants, &users).unwrap();
        match token {
            Token::Number { value, span: _ } => assert_eq!(value, Complex::new(0.0, 1.0)),
            _ => panic!("Expected Number token"),
        }
    }

    #[test]
    fn test_constant_token() {
        let lex = Lexeme::new("PI", 0..2);
        let constants = Constants::<Complex<f64>>::default();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];
        let token = Token::try_from(&lex, &args, &constants, &users).unwrap();
        match token {
            Token::Number { value, span: _ } => assert_eq!(value, Complex::new(std::f64::consts::PI, 0.0)),
            _ => panic!("Expected Number token"),
        }
    }

    #[test]
    fn test_argument_token() {
        let lex = Lexeme::new("arg0", 0..4);
        let constants = Constants::<Complex<f64>>::new();
        let args = ["arg0"];
        let users = UserFnTable::new();
        let token = Token::try_from(&lex, &args, &constants, &users).unwrap();
        match token {
            Token::Argument { index, span: _ } => assert_eq!(index, 0),
            _ => panic!("Expected Argument token"),
        }
    }

    #[test]
    fn test_operator_token() {
        let lex = Lexeme::new("+", 0..1);
        let constants = Constants::<Complex<f64>>::new();
        let args: [&str; 0] = [];
        let users = UserFnTable::new();
        let token = Token::try_from(&lex, &args, &constants, &users).unwrap();
        match token {
            Token::Operator { kind: _, span: _ } => {}, // OK
            _ => panic!("Expected Operator token"),
        }
    }

    #[test]
    fn test_function_token() {
        let lex = Lexeme::new("sin", 0..3);
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];
        let token = Token::try_from(&lex, &args, &constants, &users).unwrap();
        match token {
            Token::Function { kind, span: _} => assert_eq!(kind, FunctionKind::Sin),
            _ => panic!("Expected Function token"),
        }
    }

    #[test]
    fn test_parentheses_and_comma() {
        let lex_l = Lexeme::new("(", 0..1);
        let lex_r = Lexeme::new(")", 0..1);
        let lex_c = Lexeme::new(",", 0..1);
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];

        assert!(matches!(Token::try_from(&lex_l, &args, &constants, &users).unwrap(), Token::LParen { span: _ }));
        assert!(matches!(Token::try_from(&lex_r, &args, &constants, &users).unwrap(), Token::RParen { span: _ }));
        assert!(matches!(Token::try_from(&lex_c, &args, &constants, &users).unwrap(), Token::Comma { span: _ }));
    }

    #[test]
    fn test_words_accepted_by_from_str_are_not_numbers() {
        // `f64::from_str` accepts these words, but they are not numeric literals.
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];
        for word in ["inf", "Inf", "infinity", "nan", "NaN", "infi", "nani", "NaNi"] {
            let lex = Lexeme::new(word, 0..word.len());
            assert!(
                matches!(Token::try_from(&lex, &args, &constants, &users), Err(ParseError::UnknownToken { .. })),
                "{word} must not be a number",
            );
        }
    }

    #[test]
    fn test_words_accepted_by_from_str_can_be_arguments() {
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args = ["inf", "nan"];
        for (index, word) in args.iter().enumerate() {
            let lex = Lexeme::new(word, 0..word.len());
            match Token::try_from(&lex, &args, &constants, &users).unwrap() {
                Token::Argument { index: i, .. } => assert_eq!(i, index),
                other => panic!("{word}: expected Argument, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_numeric_literal_forms() {
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];
        for (text, expected) in [
            ("2", Complex::new(2.0, 0.0)),
            (".5", Complex::new(0.5, 0.0)),
            ("1e-3", Complex::new(1.0e-3, 0.0)),
            ("i", Complex::new(0.0, 1.0)),
            ("2i", Complex::new(0.0, 2.0)),
            (".5i", Complex::new(0.0, 0.5)),
            ("1e-3i", Complex::new(0.0, 1.0e-3)),
        ] {
            let lex = Lexeme::new(text, 0..text.len());
            match Token::try_from(&lex, &args, &constants, &users).unwrap() {
                Token::Number { value, .. } => assert_eq!(value, expected, "{text}"),
                other => panic!("{text}: expected Number, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_argument_shadows_constants() {
        let users = UserFnTable::new();
        let constants = Constants::<Complex<f64>>::from([("x", Complex::new(5.0, 0.0))]);
        for (name, args) in [("x", ["x"]), ("E", ["E"]), ("PI", ["PI"])] {
            let lex = Lexeme::new(name, 0..name.len());
            assert!(
                matches!(Token::try_from(&lex, &args, &constants, &users).unwrap(), Token::Argument { index: 0, .. }),
                "{name} must refer to the argument",
            );
        }
    }

    #[test]
    fn test_unknown_string() {
        let lex = Lexeme::new("unknown", 0..7);
        let constants = Constants::<Complex<f64>>::new();
        let users = UserFnTable::new();
        let args: [&str; 0] = [];
        let res = Token::try_from(&lex, &args, &constants, &users);
        assert!(res.is_err());
    }
}
