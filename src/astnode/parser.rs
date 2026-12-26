//! # astnode/parser.rs
//!
//! Converts a slice of [`Lexeme`]s into an [`AstNode`] tree using the
//! Shunting-Yard algorithm.
//!
//! ## Responsibilities
//! - Tokenizing lexemes and classifying operators as unary or binary
//! - Managing the operator stack (precedence, associativity)
//! - Resolving function calls, user-defined functions, and `diff` expressions
//! - Returning a single root [`AstNode`] or a [`ParseError`]
//!
//! Symbolic differentiation invoked by `diff(...)` is delegated to
//! [`AstNode::differentiate`], which is implemented separately.

use std::rc::Rc;

use num_traits::{
    Zero,
};

use crate::astnode::AstNode;
#[cfg(test)]
use crate::builder::DEFAULT_MAX_DEPTH;
use crate::constants::Constants;
use crate::core::{
    ComplexNum,
    Real,
};
use crate::err::ParseError;
use crate::lexer::{
    Lexeme,
    Span,
};
use crate::operators::{
    BinaryOperatorKind,
    OperatorKind,
    UnaryOperatorKind,
};
use crate::token::{
    Token,
    UserFnTable,
};

/// The output stack of the parser: the trees built so far, with their depths.
///
/// Every tree is checked against the depth limit when it is built, so a formula
/// that is too deep is rejected before a tree deeper than the limit exists:
/// the recursive passes after parsing (and dropping the tree) need a stack in
/// proportion to the depth.
struct Output<T: ComplexNum> {
    nodes: Vec<(AstNode<T>, usize)>,
    max_depth: usize,
}

impl<T: ComplexNum> Output<T> {
    fn new(max_depth: usize) -> Self {
        Self { nodes: Vec::new(), max_depth }
    }

    fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Pushes a tree of the given depth; `span` is reported if it is too deep.
    fn push(&mut self, node: AstNode<T>, depth: usize, span: Span) -> Result<(), ParseError> {
        if depth > self.max_depth {
            return Err(ParseError::TooDeep { max_depth: self.max_depth, span });
        }
        self.nodes.push((node, depth));
        Ok(())
    }

    fn pop(&mut self) -> Option<(AstNode<T>, usize)> {
        self.nodes.pop()
    }

    /// Removes the last `n` trees (the caller checks there are `n`) and returns
    /// them in order, with the greatest of their depths.
    fn pop_n(&mut self, n: usize) -> (Vec<Rc<AstNode<T>>>, usize) {
        let start = self.nodes.len() - n;
        let mut max = 0;
        let nodes = self.nodes.drain(start..).map(|(node, depth)| {
            max = max.max(depth);
            Rc::new(node)
        }).collect();
        (nodes, max)
    }
}

#[cfg(test)]
impl<T: ComplexNum> From<Vec<AstNode<T>>> for Output<T> {
    fn from(nodes: Vec<AstNode<T>>) -> Self {
        Self {
            nodes: nodes.into_iter().map(|node| { let depth = node.depth(); (node, depth) }).collect(),
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

// Parenthesis state of the parser: one per open `(`
struct ParenState {
    comma_count: usize,
    is_call: bool,
}

impl<T: ComplexNum> AstNode<T> {
    /// Parses a slice of `Lexeme`s into an AST using a shunting-yard algorithm,
    /// with the default depth limit.
    #[cfg(test)]
    pub(crate) fn from(
        lexemes:   &[Lexeme],
        args:      &[&str],
        constants: &Constants<T>,
        users:     &UserFnTable<T>,
    ) -> Result<Self, ParseError>
    {
        Self::parse(lexemes, args, constants, users, DEFAULT_MAX_DEPTH)
    }

    /// Parses a slice of `Lexeme`s into an AST using a shunting-yard algorithm.
    ///
    /// Fails with [`ParseError::TooDeep`] if a tree, including a derivative taken
    /// with `diff`, would be deeper than `max_depth` (see [`AstNode::depth`]).
    pub(crate) fn parse(
        lexemes:   &[Lexeme],
        args:      &[&str],
        constants: &Constants<T>,
        users:     &UserFnTable<T>,
        max_depth: usize,
    ) -> Result<Self, ParseError>
    {
        let (mut output, mut ops)
            = Self::process_tokens(lexemes, args, constants, users, max_depth)?;
        Self::finalize_parsing(&mut output, &mut ops)
    }

    // ── shunting-yard helpers ────────────────────────────────────────────────

    fn process_tokens(
        lexemes: &[Lexeme],
        args: &[&str],
        constants: &Constants<T>,
        users: &UserFnTable<T>,
        max_depth: usize,
    ) -> Result<(Output<T>, Vec<Token<T>>), ParseError>
    {
        let mut output = Output::new(max_depth);
        let mut ops:    Vec<Token<T>> = Vec::new();

        // Tracks whether the previous token produced a value,
        // used to distinguish unary from binary operators.
        let mut prev_is_value = false;

        let mut paren_states = Vec::new();

        // A function, user function or `diff` whose `(` has not been seen yet.
        // The token right after the name must be `(`; otherwise the name would
        // stay on the op stack and later swallow whatever values happen to be
        // on the output stack (e.g. `sin z + 1` taken as `sin(z + 1)`).
        let mut pending_call: Option<Token<T>> = None;

        for lexeme in lexemes {
            let token = Token::try_from(lexeme, args, constants, users)?;
            if let Some(call) = pending_call.take()
                && !matches!(token, Token::LParen { .. })
            {
                return Err(Self::expected_lparen_error(&call));
            }
            match token {
                Token::Number { value, span } => {
                    Self::reject_juxtaposition(prev_is_value, span)?;
                    output.push(Self::Number { value, span }, 1, span)?;
                    prev_is_value = true;
                }
                Token::Argument { index, span } => {
                    Self::reject_juxtaposition(prev_is_value, span)?;
                    output.push(Self::Argument { index, span }, 1, span)?;
                    prev_is_value = true;
                }
                Token::Operator { kind, span } => {
                    if prev_is_value {
                        Self::push_binary_op(&mut output, &mut ops, kind, span)?;
                    } else {
                        Self::push_unary_op(&mut ops, kind, span)?;
                    }
                    prev_is_value = false;
                }
                // Functions and diff are pushed onto the op stack;
                // they are resolved when their closing ')' is encountered.
                // The next token must be '(' (checked at the top of the loop).
                Token::DiffOperator { .. } | Token::Function { .. } | Token::UserFunction { .. } => {
                    Self::reject_juxtaposition(prev_is_value, lexeme.span())?;
                    pending_call = Some(token.clone());
                    ops.push(token);
                    prev_is_value = false;
                }
                // '(' resets prev_is_value so the next token
                // (e.g. `-` in `(-x)`) is treated as unary.
                Token::LParen { .. } => {
                    Self::reject_juxtaposition(prev_is_value, lexeme.span())?;
                    let is_call = matches!(ops.last(), Some(Token::DiffOperator { .. } | Token::Function { .. } | Token::UserFunction { .. }));
                    ops.push(token);
                    paren_states.push(ParenState { comma_count: 0, is_call });
                    prev_is_value = false;
                }
                Token::RParen { .. } => {
                    let state = paren_states.pop().ok_or(ParseError::InvalidFormula {
                        reason: "mismatched ')'".into(), span: lexeme.span(),
                    })?;

                    if state.comma_count > 0 && !prev_is_value {
                        return Err(ParseError::InvalidFormula {
                            reason: "missing argument before ')'".into(), span: lexeme.span(),
                        });
                    }
                    // `(-)`, `sin(2 +)`: an operator right before ')' has no operand.
                    if !prev_is_value && Self::operator_precedence_of_top(&ops).is_some() {
                        return Err(ParseError::InvalidFormula {
                            reason: "missing operand before ')'".into(), span: lexeme.span(),
                        });
                    }

                    let arg_count = state.comma_count + if prev_is_value { 1 } else { 0 };
                    if !state.is_call && arg_count != 1 {
                        return Err(ParseError::InvalidFormula {
                            reason: "expected exactly one expression inside '(...)'".into(), span: lexeme.span(),
                        });
                    }
                    Self::flush_until_lparen(&mut output, &mut ops, lexeme, arg_count)?;
                    prev_is_value = true;
                }
                Token::Comma { .. } => {
                    if !prev_is_value {
                        return Err(ParseError::InvalidFormula {
                            reason: "missing argument before ','".into(),
                            span: lexeme.span(),
                        });
                    }

                    Self::flush_until_lparen_keep(&mut output, &mut ops, lexeme)?;

                    let state = paren_states.last_mut().ok_or(ParseError::InvalidFormula {
                        reason: "mismatched ','".into(), span: lexeme.span()
                    })?;

                    state.comma_count += 1;
                    prev_is_value = false;
                }
                _ => return Err(ParseError::InvalidFormula {
                    reason: format!("unexpected token from '{}'", lexeme.text()),
                    span: lexeme.span(),
                }),
            }
        }

        // A function name at the very end (e.g. `2 * sin`) gets the specific
        // message rather than "missing operand".
        if let Some(call) = pending_call {
            return Err(Self::expected_lparen_error(&call));
        }

        if !prev_is_value && !lexemes.is_empty() {
            return Err(ParseError::InvalidFormula {
                reason: "missing operand at end of formula".into(),
                span: lexemes.last().unwrap().span(),
            });
        }
        Ok((output, ops))
    }

    /// Rejects a value, function, `diff` or `(` that directly follows a value.
    ///
    /// Two values side by side mean a missing operator or `,`, such as
    /// `diff(f, x n)` or `x 3`. Detecting it here, instead of relying on the
    /// node count left at the end, keeps the extra value from being absorbed
    /// by an empty `()` or a trailing binary operator (e.g. `diff(f, x 3, ())`).
    fn reject_juxtaposition(prev_is_value: bool, span: Span) -> Result<(), ParseError> {
        if prev_is_value {
            return Err(ParseError::InvalidFormula {
                reason: "missing operator or ',' between values".into(), span,
            });
        }
        Ok(())
    }

    /// Builds the error for a function, user function or `diff` that is not
    /// directly followed by `(` (e.g. `sin z`, `f`, `diff z`).
    ///
    /// The span points at the function name.
    fn expected_lparen_error(token: &Token<T>) -> ParseError {
        match token {
            Token::Function { kind, span } => ParseError::InvalidFormula {
                reason: format!("expected '(' after function '{}'", kind),
                span: *span,
            },
            Token::UserFunction { func, span } => ParseError::InvalidFormula {
                reason: format!("expected '(' after function '{}'", func.name()),
                span: *span,
            },
            Token::DiffOperator { span } => ParseError::InvalidDerivative {
                span: *span,
                reason: "expected '(' after diff".into(),
            },
            other => ParseError::InternalError {
                reason: format!("not a function token: {:?}", other),
                span: other.span(),
            },
        }
    }

    /// Pushes a unary operator onto the op stack.
    fn push_unary_op(ops: &mut Vec<Token<T>>, kind: OperatorKind, span: Span) -> Result<(), ParseError> {
        let kind = UnaryOperatorKind::try_from(kind)
            .map_err(|_| ParseError::InvalidFormula {
                reason: format!("unknown unary operator '{}'", kind),
                span,
            })?;
        ops.push(Token::UnaryOperator { kind, span });
        Ok(())
    }

    /// Returns the precedence of an operator token on the operator stack.
    ///
    /// `None` for tokens that are not operators (parentheses, function calls, ...);
    /// they stop the popping loop in [`Self::push_binary_op`].
    fn operator_precedence(token: &Token<T>) -> Option<u8> {
        match token {
            Token::UnaryOperator { kind, .. } => Some(kind.precedence()),
            Token::BinaryOperator { kind, .. } => Some(kind.precedence()),
            _ => None,
        }
    }

    fn operator_precedence_of_top(ops: &[Token<T>]) -> Option<u8> {
        ops.last().and_then(Self::operator_precedence)
    }

    /// Pops higher-precedence binary operators from the stack, then pushes the new one.
    fn push_binary_op(
        output: &mut Output<T>,
        ops:    &mut Vec<Token<T>>,
        kind:   OperatorKind,
        span:   Span,
    ) -> Result<(), ParseError>
    {
        let oper = BinaryOperatorKind::try_from(kind)
            .map_err(|_| ParseError::InvalidFormula {
                reason: format!("unknown binary operator '{}'", kind),
                span,
            })?;

        // Shunting-yard precedence rule.
        while let Some(top_prec) = ops.last().and_then(Self::operator_precedence)
        {
            let should_pop = if oper.is_left_assoc() {
                top_prec >= oper.precedence()
            } else {
                top_prec > oper.precedence()
            };
            if !should_pop { break; }
            let token = ops.pop().unwrap();
            Self::apply_token(output, token)?;
        }
        ops.push(Token::BinaryOperator { kind: oper, span });
        Ok(())
    }

    /// Drains the entire op stack at end-of-input.
    fn flush_all(
        output: &mut Output<T>,
        ops:    &mut Vec<Token<T>>,
    ) -> Result<(), ParseError>
    {
        while let Some(token) = ops.pop() {
            match token {
                Token::LParen { span } | Token::RParen { span } => {
                    return Err(ParseError::InvalidFormula {
                        reason: "mismatched parentheses".into(),
                        span
                    });
                }
                t => Self::apply_token(output, t)?,
            }
        }
        Ok(())
    }

    /// Pops and applies operators until a `(` is found, then resolves any
    /// pending function/diff call sitting just below the `(`.
    fn flush_until_lparen(
        output: &mut Output<T>,
        ops:    &mut Vec<Token<T>>,
        lex:    &Lexeme,
        arg_count: usize,
    ) -> Result<(), ParseError>
    {
        loop {
            match ops.pop() {
                Some(Token::LParen { .. }) => break,
                Some(t) => Self::apply_token(output, t)?,
                None => return Err(ParseError::InvalidFormula {
                    reason: "mismatched ')'".into(),
                    span: lex.span()
                }),
            }
        }
        // Check for a function/diff call sitting just below the '('.
        if let Some(top) = ops.pop() {
            match top {
                Token::Function { kind, span } => {
                    if arg_count != kind.arity() {
                        return Err(ParseError::WrongArgumentCount {
                            func: kind.to_string(), expected: kind.arity(), found: arg_count, span,
                        });
                    }
                    Self::apply_fn(output, kind.arity(), span, |args| Self::FunctionCall { kind, args, span })?;
                },
                Token::UserFunction { func, span } => {
                    if arg_count != func.arity() {
                        return Err(ParseError::WrongArgumentCount {
                            func: func.name().to_string(), expected: func.arity(), found: arg_count, span,
                        });
                    }
                    Self::apply_fn(output, func.arity(), span, |args| Self::UserFunctionCall { func, args, span })?;
                },
                Token::DiffOperator { span } => Self::apply_diff(output, span, arg_count)?,
                other => ops.push(other), // not a call; put it back
            }
        }
        Ok(())
    }

    /// Like `flush_until_lparen`, but leaves the `(` on the stack (used for `,`).
    fn flush_until_lparen_keep(
        output: &mut Output<T>,
        ops:    &mut Vec<Token<T>>,
        lex:    &Lexeme,
    ) -> Result<(), ParseError>
    {
        loop {
            match ops.last() {
                Some(Token::LParen { .. }) => return Ok(()),
                Some(_) => {
                    let t = ops.pop().unwrap();
                    Self::apply_token(output, t)?;
                }
                None => return Err(ParseError::InvalidFormula {
                    reason: "mismatched ','".into(),
                    span: lex.span(),
                }),
            }
        }
    }

    // ── token application ────────────────────────────────────────────────────

    /// Dispatches a single token to the appropriate `apply_*` function.
    fn apply_token(output: &mut Output<T>, token: Token<T>) -> Result<(), ParseError>
    {
        let span = token.span();
        match token {
            Token::UnaryOperator { kind, span }  => Self::apply_unary(output, kind, span),
            Token::BinaryOperator { kind, span } => Self::apply_binary(output, kind, span),
            // Function calls and `diff` are resolved only by their closing ')'
            // in `flush_until_lparen`, where the argument count is known.
            // This arm is unreachable: `process_tokens` rejects a name not
            // followed by '(', and the '(' above a function token stops every
            // flush before the function is popped. Reaching here is a parser
            // bug, so report it as such instead of applying the function to
            // whatever happens to be on the output stack.
            t @ (Token::Function { .. } | Token::UserFunction { .. } | Token::DiffOperator { .. })
                => Err(ParseError::InternalError {
                    reason: format!("function token reached apply_token without its '(': {:?}", t),
                    span,
                }),
            // Only operators, functions and '(' are pushed onto the op stack,
            // and every flush handles '(' itself.
            other => Err(ParseError::InternalError {
                reason: format!("unexpected token in operator stack: {:?}", other),
                span,
            }),
        }
    }

    fn apply_unary(output: &mut Output<T>, op: UnaryOperatorKind, span: Span) -> Result<(), ParseError> {
        let (expr, depth) = output.pop().ok_or(ParseError::InvalidFormula {
            reason: format!("missing operand of unary '{}'", op),
            span
        })?;
        output.push(Self::UnaryOperator { kind: op, expr: Rc::new(expr), span }, depth + 1, span)
    }

    fn apply_binary(output: &mut Output<T>, op: BinaryOperatorKind, span: Span) -> Result<(), ParseError> {
        let (right, right_depth) = output.pop().ok_or(ParseError::MissingRightOperator { operator: op.to_string(), span })?;
        let (left, left_depth)   = output.pop().ok_or(ParseError::MissingLeftOperator  { operator: op.to_string(), span })?;
        let depth = left_depth.max(right_depth) + 1;
        output.push(Self::BinaryOperator { kind: op, left: Rc::new(left), right: Rc::new(right), span }, depth, span)
    }

    /// Generic function-application helper shared by built-in and user-defined functions.
    ///
    /// Pops `arity` nodes from `output` in order and calls `make_node` to build the AST node.
    fn apply_fn<F>(
        output:    &mut Output<T>,
        arity:     usize,
        span: Span,
        make_node: F,
    ) -> Result<(), ParseError>
    where
        F: FnOnce(Vec<Rc<Self>>) -> Self,
    {
        // The caller has checked the argument count of the call.
        if output.len() < arity {
            return Err(ParseError::InternalError {
                reason: format!("{} argument(s) expected on the output stack, found {}", arity, output.len()),
                span,
            });
        }
        let (args, depth) = output.pop_n(arity);
        output.push(make_node(args), depth + 1, span)
    }

    /// Pops the arguments of `diff(...)` from `output`.
    ///
    /// `arg_count` is the number of comma-separated arguments in the call.
    /// Only `diff(f, x)` (order 1) and `diff(f, x, n)` are accepted; checking
    /// `arg_count` keeps a missing comma such as `diff(f, x n)` from being
    /// taken as `diff(f, x, n)`.
    fn parse_diff_args(output: &mut Output<T>, span: Span, arg_count: usize) -> Result<(AstNode<T>, usize, usize), ParseError>
    {
        let order = match arg_count {
            // diff(f, x) — default order 1
            2 => 1,
            // diff(f, x, n) — explicit order
            3 => {
                let (node, _) = output.pop().ok_or(ParseError::InvalidDerivative {
                    span,
                    reason: "missing order".into(),
                })?;
                // `-1` is a literal with a sign, so it is reported as an order out of range.
                let Some(z) = node.signed_literal() else {
                    return Err(ParseError::InvalidDerivative {
                        span: node.extent(),
                        reason: "the order must be an integer literal, such as 2".into(),
                    });
                };
                // The builder fills in `order` with the source text of the span.
                let invalid_order = || ParseError::InvalidDerivativeOrder { span: node.extent(), order: String::new() };
                if !z.im().is_zero() || !z.re().is_i32_compatible() {
                    return Err(invalid_order());
                }
                let order = z.re().to_i32();
                if order > i8::MAX as i32 || order < 1 {
                    return Err(invalid_order());
                }
                order
            },
            n => return Err(ParseError::InvalidDerivative {
                span,
                reason: format!("diff takes 2 or 3 arguments (diff(f, x) or diff(f, x, n)), but {n} were given"),
            }),
        };

        let var_idx = match output.pop() {
            Some((Self::Argument { index, .. }, _)) => index,
            Some((other, _)) => return Err(ParseError::InvalidDerivative {
                span: other.extent(),
                reason: "the variable must be an argument name, such as x in diff(f, x)".into(),
            }),
            None => return Err(ParseError::InvalidDerivative {
                span,
                reason: "missing variable".into(),
            }),
        };

        let (expr, _) = output.pop().ok_or(ParseError::InvalidDerivative {
            span,
            reason: "missing expression to differentiate".into(),
        })?;

        Ok((expr, var_idx, order as usize))
    }

    fn apply_diff(output: &mut Output<T>, span: Span, arg_count: usize) -> Result<(), ParseError>
    {
        let (mut expr, var, order) = Self::parse_diff_args(output, span, arg_count)?;

        // A derivative can be deeper than the expression; check each one before
        // it is differentiated again.
        let mut depth = 0;
        for _ in 0..order {
            expr = expr.differentiate(var)?.simplify();
            depth = expr.depth();
            if depth > output.max_depth {
                return Err(ParseError::TooDeep { max_depth: output.max_depth, span });
            }
        }
        output.push(expr, depth, span)
    }

    fn finalize_parsing(output: &mut Output<T>, ops: &mut Vec<Token<T>>) -> Result<Self, ParseError>
    {
        // Drain the remaining operator stack.
        Self::flush_all(output, ops)?;

        match output.len() {
            1 => Ok(output.pop().unwrap().0),
            0 => Err(ParseError::EmptyFormula),
            // Two values side by side are rejected while the tokens are processed.
            _ => Err(ParseError::InternalError {
                reason: format!("{} expressions remain after parsing", output.len()),
                span: output.nodes[1].0.extent(),
            }),
        }
    }
}

#[cfg(test)]
mod astnode_tests {
    use std::collections::HashMap;

    use super::*;
    use crate::lexer;
    use crate::functions::{
        FunctionKind,
        UserFn,
    };
    use crate::astnode::core::assert_astnode_eq;
    use num_complex::Complex;

    type UserFnTable<T> = HashMap<String, UserFn<T>>;

    fn c(v: f64) -> Complex<f64> { Complex { re: v, im: 0.0 } }

    #[test]
    fn single_number_astnode() {
        let lexemes = lexer::from("42");
        let ast = AstNode::from(&lexemes, &[], &Constants::new(), &UserFnTable::new()).unwrap();
        assert_astnode_eq!(ast, AstNode::Number { value: c(42.0), span: Span::from(0..2) })
    }

    #[test]
    fn unary_operator_negative_astnode() {
        let lexemes = lexer::from("- 3");
        let ast = AstNode::from(&lexemes, &[], &Constants::new(), &UserFnTable::new()).unwrap();
        assert_astnode_eq!(ast, AstNode::UnaryOperator {
            kind: UnaryOperatorKind::Negative,
            expr: Rc::new(AstNode::Number { value: c(3.0), span: Span::from(2..3) }),
            span: Span::from(0..1),
        });
    }

    #[test]
    fn binary_operator_precedence_astnode() {
        let lexemes = lexer::from("2 + 3 * 4");
        let ast = AstNode::from(&lexemes, &[], &Constants::new(), &UserFnTable::new()).unwrap();
        // expected: (2 + (3 * 4))
        assert_astnode_eq!(ast, AstNode::BinaryOperator {
            kind: BinaryOperatorKind::Add,
            left: Rc::new(AstNode::Number { value: c(2.0), span: Span::from(0..1) }),
            right: Rc::new(AstNode::BinaryOperator {
                kind: BinaryOperatorKind::Mul,
                left: Rc::new(AstNode::Number { value: c(3.0), span: Span::from(4..5) }),
                right: Rc::new(AstNode::Number { value: c(4.0), span: Span::from(8..9) }),
                span: Span::from(6..7)
            }),
            span: Span::from(2..3)
        });
    }

    #[test]
    fn parentheses_override_precedence_astnode() {
        let lexemes = lexer::from("( 2 + 3 ) * 4");
        let ast = AstNode::from(&lexemes, &[], &Constants::new(), &UserFnTable::new()).unwrap();
        // expected: ((2 + 3) * 4)
        match ast {
            AstNode::BinaryOperator { kind, left, right, .. } => {
                assert_eq!(kind, BinaryOperatorKind::Mul);
                assert_eq!(*right, AstNode::Number { value: c(4.0), span: Span::from(12..13) });
                match *left {
                    AstNode::BinaryOperator { kind, .. } => assert_eq!(kind, BinaryOperatorKind::Add),
                    _ => panic!("Expected Add inside parentheses"),
                }
            }
            _ => panic!("Expected Mul node"),
        }
    }

    #[test]
    fn function_single_arg_astnode() {
        let lexemes = lexer::from("sin ( 0 )");
        let ast = AstNode::from(&lexemes, &[], &Constants::new(), &UserFnTable::new()).unwrap();
        assert_astnode_eq!(ast, AstNode::FunctionCall {
            kind: FunctionKind::Sin,
            args: vec![Rc::new(AstNode::Number { value: c(0.0), span: Span::from(6..7) })],
            span: Span::from(0..3),
        });
    }

    #[test]
    fn function_multiple_args_astnode() {
        let lexemes = lexer::from("pow ( 2 , 3 )");
        let ast = AstNode::from(&lexemes, &[], &Constants::new(), &UserFnTable::new()).unwrap();
        assert_astnode_eq!(ast, AstNode::FunctionCall {
            kind: FunctionKind::Pow,
            args: vec![
                Rc::new(AstNode::Number { value: c(2.0), span: Span::from(6..7) }),
                Rc::new(AstNode::Number { value: c(3.0), span: Span::from(10..11) }),
            ],
            span: Span::from(0..3),
        });

        let lexemes = lexer::from("pow ( sin(x) , 3 )");
        let ast = AstNode::from(&lexemes, &["x"], &Constants::new(), &UserFnTable::new()).unwrap();
        assert_astnode_eq!(ast, AstNode::FunctionCall {
            kind: FunctionKind::Pow,
            args: vec![
                Rc::new(AstNode::FunctionCall {
                    kind: FunctionKind::Sin,
                    args: vec![Rc::new(AstNode::Argument { index: 0, span: Span::from(10..11) })],
                    span: Span::from(6..9),
                }),
                Rc::new(AstNode::Number { value: c(3.0), span: Span::from(15..16) }),
            ],
            span: Span::from(0..3),
        });
    }

    #[test]
    fn imaginary_number_astnode() {
        let lexemes = lexer::from("5i");
        let ast = AstNode::from(&lexemes, &[], &Constants::new(), &UserFnTable::new()).unwrap();
        assert_eq!(ast, AstNode::Number { value: Complex::new(0.0, 5.0), span: Span::from(0..2) });
    }

    #[test]
    fn unknown_token_astnode_error() {
        let lexemes = lexer::from("@");
        let res = AstNode::from(&lexemes, &[], &Constants::<Complex<f64>>::new(), &UserFnTable::new());
        assert!(res.is_err());
    }

    #[test]
    fn function_argument_count_tests() {
        let valid = [
            "sin(z)",
            "pow(z, 3)",
            "pow(sin(z), 3)",
            "pow((z + 1), 3)",
            "powi(z, 3)",
        ];

        let invalid = [
            "sin(z, 2)",
            "pow(z)",
            "pow(z 3)",
            "powi(z 3)",
            "pow()",
            "pow(z,)",
            "pow(, z)",
            "sin(1, 2) * pow(3)",
        ];

        for formula in valid {
            let lexemes = lexer::from(formula);
            let result = AstNode::from(
                &lexemes,
                &["z"],
                &Constants::<Complex<f64>>::new(),
                &UserFnTable::new(),
            );
            assert!(result.is_ok(), "{formula}: {:?}", result.err());
        }

        for formula in invalid {
            let lexemes = lexer::from(formula);
            let result = AstNode::from(
                &lexemes,
                &["z"],
                &Constants::<Complex<f64>>::new(),
                &UserFnTable::new(),
            );
            assert!(result.is_err(), "{formula} should fail");
        }
    }

    #[test]
    fn diff_argument_count_tests() {
        // Only diff(f, x) and diff(f, x, n) are valid.
        let valid = [
            "diff(z^2, z)",
            "diff(z^2, z, 2)",
            "diff(sin(z), z, 3)",
            "diff(pow(z, 3), z)",
            "1 + diff(z^2, z) * 2",
            "diff(diff(z^3, z), z, 2)",
        ];

        let invalid = [
            // missing comma
            "diff(z^2, z 2)",
            "diff(z^2 z, 2)",
            "diff(z^2 z)",
            "diff(z^2 3, z)",
            "1 + diff(z^2, z 2)",
            "diff(z^2, z 2) * 3",
            "diff(sin(z), z 2)",
            "diff(diff(z^3, z 2), z)",
            "diff(diff(z^3, z), z 2)",
            // wrong number of arguments
            "diff()",
            "diff(z^2)",
            "diff(z^2, z, 2, 3)",
            "diff(z^2, z,)",
            "diff(, z)",
            // wrong kind of argument
            "diff(z^2, 2)",
            "diff(z^2, z, z)",
            "diff(z^2, 2, z)",
            // not followed by '('
            "diff z",
            "z diff z",
        ];

        for formula in valid {
            let lexemes = lexer::from(formula);
            let result = AstNode::from(
                &lexemes,
                &["z"],
                &Constants::<Complex<f64>>::new(),
                &UserFnTable::new(),
            );
            assert!(result.is_ok(), "{formula}: {:?}", result.err());
        }

        for formula in invalid {
            let lexemes = lexer::from(formula);
            let result = AstNode::from(
                &lexemes,
                &["z"],
                &Constants::<Complex<f64>>::new(),
                &UserFnTable::new(),
            );
            assert!(result.is_err(), "{formula} should fail");
        }
    }

    #[test]
    fn diff_missing_comma_error() {
        // `diff(z^2, z 2)` must not be taken as `diff(z^2, z, 2)`.
        // The error points at the value that follows another value without ','.
        let lexemes = lexer::from("diff(z^2, z 2)");
        let result = AstNode::from(&lexemes, &["z"], &Constants::<Complex<f64>>::new(), &UserFnTable::new());
        assert!(
            matches!(result, Err(ParseError::InvalidFormula { span, .. }) if span == Span::from(12..13)),
            "{:?}", result,
        );
    }

    #[test]
    fn missing_comma_or_operator_is_not_compensated() {
        // An extra value from a missing ',' or operator must not be absorbed by
        // an empty '()' or by a trailing binary operator.
        let invalid = [
            "diff(z^2, z 3, ())",
            "diff(z^2 3, z) *",
            "sin(z 2) *",
            "z 3 +",
            "2 ()",
            "()",
            "(z, 2)",
            "z *",
        ];
        for formula in invalid {
            let lexemes = lexer::from(formula);
            let result = AstNode::from(&lexemes, &["z"], &Constants::<Complex<f64>>::new(), &UserFnTable::new());
            assert!(result.is_err(), "{formula} should fail: {:?}", result);
        }
    }

    /// User functions for the call tests: `f` takes one argument, `g` none.
    fn test_users() -> UserFnTable<Complex<f64>> {
        let mut users = UserFnTable::new();
        users.insert("f".to_string(), UserFn::new("f", |[x]: [Complex<f64>; 1]| x * x));
        users.insert("g".to_string(), UserFn::new("g", |[]: [Complex<f64>; 0]| Complex::ONE));
        users
    }

    #[test]
    fn function_without_parentheses_is_error() {
        // A function name must be followed directly by '('. Otherwise the
        // function used to swallow the rest of the expression
        // (`sin z + 1` was evaluated as `sin(z + 1)`).
        let valid = [
            "sin(z)",
            "sin (z)",
            "-sin(z)",
            "sin(-z)",
            "sin(sin(z))",
            "2 * sin(z) + 1",
            "pow(sin(z), 2)",
            "f(z)",
            "f(sin(z))",
            "g()",
            "f(g())",
            "diff(sin(z), z)",
        ];

        // Each of these must be rejected by the "expected '(' after ..." check,
        // not by some other error.
        let invalid_function = [
            "sin z",
            "sin z + 1",
            "exp z * 2",
            "-sin z",
            "2 * sin z",
            "sin -z",
            "sin + 1",
            "sin 1",
            "sin PI",
            "sin 2i",
            "sin sin z",
            "sin(sin z)",
            "pow(sin z, 2)",
            "pow z",
            "pow z, 2",
            "sin",
            "sin +",
            "2 * sin",
            "sin * z",
            "f z",
            "f + 1",
            "f",
            "g",
            "g + 1",
            "f(g)",
        ];
        let invalid_diff = [
            "diff z",
            "diff sin(z), z",
        ];

        let users = test_users();
        let parse = |formula: &str| {
            let lexemes = lexer::from(formula);
            AstNode::from(&lexemes, &["z"], &Constants::<Complex<f64>>::new(), &users)
        };

        for formula in valid {
            let result = parse(formula);
            assert!(result.is_ok(), "{formula}: {:?}", result.err());
        }

        for formula in invalid_function {
            let result = parse(formula);
            assert!(
                matches!(&result, Err(ParseError::InvalidFormula { reason, .. }) if reason.contains("expected '('")),
                "{formula}: {:?}", result,
            );
        }

        for formula in invalid_diff {
            let result = parse(formula);
            assert!(
                matches!(&result, Err(ParseError::InvalidDerivative { reason, .. }) if reason.contains("expected '('")),
                "{formula}: {:?}", result,
            );
        }
    }

    #[test]
    fn function_without_parentheses_error_span() {
        // The error points at the function name, not at the following token.
        let users = test_users();
        let parse = |formula: &str| {
            let lexemes = lexer::from(formula);
            AstNode::from(&lexemes, &["z"], &Constants::<Complex<f64>>::new(), &users)
        };

        let result = parse("sin z");
        assert!(
            matches!(&result, Err(ParseError::InvalidFormula { span, .. }) if *span == Span::from(0..3)),
            "{:?}", result,
        );

        let result = parse("2 * f z");
        assert!(
            matches!(&result, Err(ParseError::InvalidFormula { span, .. }) if *span == Span::from(4..5)),
            "{:?}", result,
        );

        let result = parse("diff z");
        assert!(
            matches!(&result, Err(ParseError::InvalidDerivative { span, .. }) if *span == Span::from(0..4)),
            "{:?}", result,
        );

        // At end of input
        let result = parse("sin");
        assert!(
            matches!(&result, Err(ParseError::InvalidFormula { span, .. }) if *span == Span::from(0..3)),
            "{:?}", result,
        );
    }

    #[test]
    fn test_diff_arg_count() {
        let span = Span::from(0..1);
        let var = AstNode::Argument { index: 0, span };
        let ast: AstNode<Complex<f64>> = AstNode::FunctionCall {
            kind: FunctionKind::Sin,
            args: vec![Rc::new(var.clone())],
            span,
        };
        let order = AstNode::Number { value: c(2.0), span };

        // diff(f, x): order defaults to 1
        let mut output: Output<_> = Output::from(vec![ast.clone(), var.clone()]);
        let (_, idx, n) = AstNode::parse_diff_args(&mut output, span, 2).unwrap();
        assert_eq!((idx, n), (0, 1));
        assert_eq!(output.len(), 0);

        // diff(f, x, n)
        let mut output: Output<_> = Output::from(vec![ast.clone(), var.clone(), order.clone()]);
        let (_, idx, n) = AstNode::parse_diff_args(&mut output, span, 3).unwrap();
        assert_eq!((idx, n), (0, 2));
        assert_eq!(output.len(), 0);

        // Three values but two arguments (missing comma): the order is not accepted.
        let mut output: Output<_> = Output::from(vec![ast.clone(), var.clone(), order.clone()]);
        assert!(AstNode::parse_diff_args(&mut output, span, 2).is_err());

        // Argument counts other than 2 and 3 are rejected.
        for arg_count in [0, 1, 4] {
            let mut output: Output<_> = Output::from(vec![ast.clone(), var.clone(), order.clone(), order.clone()]);
            assert!(AstNode::parse_diff_args(&mut output, span, arg_count).is_err(), "arg_count = {arg_count}");
        }
    }

    #[test]
    fn test_diff_order_range() {
        let span = Span::from(0..1);
        let var = AstNode::Argument { index: 0, span };
        let ast: AstNode<Complex<f64>> = AstNode::FunctionCall {
            kind: FunctionKind::Sin,
            args: vec![Rc::new(var.clone())],
            span,
        };

        for n in [1, i8::MAX as usize] {
            let mut output: Output<_> = Output::from(vec![
                ast.clone(),
                var.clone(),
                AstNode::Number { value: c(n as f64), span },
            ]);
            assert!(AstNode::parse_diff_args(&mut output, span, 3).is_ok(), "diff({n}) is Err");
        }
        for n in [0, i8::MAX as usize + 1] {
            let mut output: Output<_> = Output::from(vec![
                ast.clone(),
                var.clone(),
                AstNode::Number { value: c(n as f64), span },
            ]);
            assert!(AstNode::parse_diff_args(&mut output, span, 3).is_err(), "diff({n}) is NOT Err");
        }
    }

    #[test]
    fn diff_astnode() {
        let span = Span::from(0..1);

        let cases = [
            // index, expected
            (
                1,
                AstNode::Number { value: c(3.0), span } * AstNode::Argument { index: 0, span }.powi(2),
            ),
            (
                2,
                AstNode::Number { value: c(6.0), span } * AstNode::Argument { index: 0, span },
            ),
            (
                3,
                AstNode::Number { value: c(6.0), span },
            ),
            (
                4,
                AstNode::Number { value: c(0.0), span },
            ),
        ];

        for (index, expected) in cases {
            let formula = format!("diff(z^3, z, {index})");
            let lexemes = lexer::from(&formula);
            let ast = AstNode::from(
                &lexemes,
                &["z"],
                &Constants::new(),
                &UserFnTable::new(),
            ).unwrap().simplify();

            assert!(ast.structurally_eq(&expected));
        }
    }

    #[test]
    fn diff_max_order_astnode() {
        // 0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17
        // d  i  f  f  (  e  x  p  (  z  )  ,  z  ,  1  2  7  )
        let exp = AstNode::FunctionCall {
            kind: FunctionKind::Exp,
            args: vec![Rc::new(AstNode::Argument { index: 0, span: Span::from(9..10) })],
            span: Span::from(5..8),
        };
        let z = AstNode::Argument { index: 0, span: Span::from(12..13) };
        let order = AstNode::Number { value: c(i8::MAX as f64), span: Span::from(14..17) };

        let mut stack = Output::from(vec![exp.clone(), z.clone(), order]);
        AstNode::apply_diff(&mut stack, Span::from(0..4), 3).unwrap();
        let (result, _) = stack.pop().unwrap();

        assert!(result.structurally_eq(&exp));
        // result.span() is the same as the argument's.
        assert_ne!(result.span(), exp.span());
        assert_eq!(result.span(), Span::from(9..10));
    }
}
