//! # astnode/core.rs
//!
//! Defines the [`AstNode`] enum and provides helper methods for constructing
//! and inspecting AST nodes.
//!
//! This module is the foundation of the AST layer. Other submodules
//! (parsing, simplification, differentiation, compilation) operate on
//! the types defined here.

use num_traits::{
    Zero,
};
use std::cmp::Ordering;
use std::rc::Rc;

use crate::core::{
    ComplexNum,
    Real,
};
use crate::functions::{
    FunctionKind,
    UserFn,
};
use crate::lexer::Span;
use crate::operators::{
    BinaryOperatorKind,
    UnaryOperatorKind,
};

/// Abstract Syntax Tree node representing a mathematical expression.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AstNode<T: ComplexNum> {
    /// Numeric literal.
    Number {
        value: T,
        span: Span, // the location of value
    },

    /// Function argument by index.
    Argument {
        index: usize,
        span: Span, // the location of index
    },

    /// Unary operator applied to an expression.
    UnaryOperator {
        kind: UnaryOperatorKind,
        expr: Rc<AstNode<T>>,
        span: Span, // the location of operator
    },

    /// Binary operator applied to left and right expressions.
    BinaryOperator {
        kind: BinaryOperatorKind,
        left: Rc<AstNode<T>>,
        right: Rc<AstNode<T>>,
        span: Span, // the location of operator
    },

    /// Derivative node: `diff(expr, var, order)`.
    Derivative {
        expr: Rc<AstNode<T>>,
        var: usize,
        order: usize,
        span: Span, // the location of `diff`
    },

    /// Built-in function call.
    FunctionCall {
        kind: FunctionKind,
        args: Vec<Rc<AstNode<T>>>,
        span: Span, // the location of function
    },

    /// User-defined function call.
    UserFunctionCall {
        func: UserFn<T>,
        args: Vec<Rc<AstNode<T>>>,
        span: Span, // the location of function
    },
}

// ─── AstNode builder helpers ─────────────────────────────────────────────────
impl<T: ComplexNum> AstNode<T> {
    pub(crate) fn span(&self) -> Span
    {
        match self {
            Self::Argument { span, .. }
            | Self::BinaryOperator { span, .. }
            | Self::Derivative { span, .. }
            | Self::FunctionCall { span, .. }
            | Self::Number { span, .. }
            | Self::UnaryOperator { span, .. }
            | Self::UserFunctionCall { span, .. }
            => *span
        }
    }

    pub(crate) fn unwrap_rc(rc: Rc<Self>) -> Self {
        Rc::try_unwrap(rc).unwrap_or_else(|rc| (*rc).clone())
    }

    pub(crate) fn is_i32_compatible(z: &T) -> bool {
        z.im().is_zero() && z.re().is_i32_compatible()
    }

    pub(crate) fn zero(span: Span) -> Self { Self::Number { value: T::zero(), span } }
    pub(crate) fn one(span: Span)  -> Self { Self::Number { value: T::one(), span } }

    pub(crate) fn is_neg_one(&self) -> bool {
        matches!(self, Self::Number { value, .. } if value.im().is_zero() && value.re() == T::Real::from_i32(-1))
    }

    pub(crate) fn add(self, rhs: Self) -> Self {
        let span = self.span();
        Self::BinaryOperator { kind: BinaryOperatorKind::Add, left: Rc::new(self), right: Rc::new(rhs), span }
    }

    pub(crate) fn sub(self, rhs: Self) -> Self {
        let span = self.span();
        Self::BinaryOperator { kind: BinaryOperatorKind::Sub, left: Rc::new(self), right: Rc::new(rhs), span }
    }

    pub(crate) fn mul(self, rhs: Self) -> Self {
        let span = self.span();
        Self::BinaryOperator { kind: BinaryOperatorKind::Mul, left: Rc::new(self), right: Rc::new(rhs), span }
    }

    pub(crate) fn div(self, rhs: Self) -> Self {
        let span = self.span();
        Self::BinaryOperator { kind: BinaryOperatorKind::Div, left: Rc::new(self), right: Rc::new(rhs), span }
    }

    pub(crate) fn negative(self) -> Self {
        let span = self.span();
        Self::UnaryOperator { kind: UnaryOperatorKind::Negative, expr: Rc::new(self), span }
    }

    pub(crate) fn sin(self)  -> Self {
        let span = self.span();
        Self::FunctionCall { kind: FunctionKind::Sin,  args: vec![Rc::new(self)], span }
    }

    pub(crate) fn cos(self)  -> Self {
        let span = self.span();
        Self::FunctionCall { kind: FunctionKind::Cos,  args: vec![Rc::new(self)], span }
    }

    pub(crate) fn sinh(self) -> Self {
        let span = self.span();
        Self::FunctionCall { kind: FunctionKind::Sinh, args: vec![Rc::new(self)], span }
    }

    pub(crate) fn cosh(self) -> Self {
        let span = self.span();
        Self::FunctionCall { kind: FunctionKind::Cosh, args: vec![Rc::new(self)], span }
    }

    pub(crate) fn exp(self)  -> Self {
        let span = self.span();
        Self::FunctionCall { kind: FunctionKind::Exp,  args: vec![Rc::new(self)], span }
    }

    pub(crate) fn sqrt(self) -> Self {
        let span = self.span();
        Self::FunctionCall { kind: FunctionKind::Sqrt, args: vec![Rc::new(self)], span }
    }

    pub(crate) fn pow(self, exp: Self) -> Self
    {
        let span = self.span();
        Self::FunctionCall { kind: FunctionKind::Pow, args: vec![Rc::new(self), Rc::new(exp)], span }
    }

    pub(crate) fn powi(self, n: i32) -> Self
    {
        let span = self.span();
        Self::FunctionCall {
            kind: FunctionKind::Powi,
            args: vec![
                Rc::new(self),
                Rc::new(Self::Number { value: T::from(T::Real::from_i32(n)), span }),
            ],
            span,
        }
    }

    /// Returns the span from the leftmost to the rightmost token of the tree.
    ///
    /// The span of a node covers only its operator or name (`+` in `x + 1`);
    /// this covers the operands too (`x + 1`), but not a closing parenthesis.
    pub(crate) fn extent(&self) -> Span {
        let own = self.span();
        let children: Vec<&Self> = match self {
            Self::Number { .. } | Self::Argument { .. } => Vec::new(),
            Self::UnaryOperator { expr, .. } | Self::Derivative { expr, .. } => vec![expr],
            Self::BinaryOperator { left, right, .. } => vec![left, right],
            Self::FunctionCall { args, .. } | Self::UserFunctionCall { args, .. }
                => args.iter().map(|a| a.as_ref()).collect(),
        };
        children.into_iter().map(Self::extent).fold(own, |acc, s| {
            Span::from(acc.start().min(s.start())..acc.end().max(s.end()))
        })
    }

    /// Returns the number of nodes on the longest path from this node to a leaf
    /// (1 for a number or an argument).
    pub(crate) fn depth(&self) -> usize {
        1 + match self {
            Self::Number { .. } | Self::Argument { .. } => 0,
            Self::UnaryOperator { expr, .. } | Self::Derivative { expr, .. } => expr.depth(),
            Self::BinaryOperator { left, right, .. } => left.depth().max(right.depth()),
            Self::FunctionCall { args, .. } | Self::UserFunctionCall { args, .. }
                => args.iter().map(|a| a.depth()).max().unwrap_or(0),
        }
    }

    /// Returns the value of a numeric literal and the signs in front of it
    /// (`4`, `-4`, `+-4`), or `None` for any other tree.
    ///
    /// A minus sign in front of a literal subtracts it from zero: `-4` is
    /// `0 - 4 = -4+0i`, not the IEEE negation `-4-0i`. Functions with a branch
    /// cut on the negative real axis then give their principal value
    /// (`sqrt(-4) = 2i`), and a negative number written by `Display` parses
    /// back to the same value.
    pub(crate) fn signed_literal(&self) -> Option<T> {
        match self {
            Self::Number { value, .. } => Some(value.clone()),
            Self::UnaryOperator { kind: UnaryOperatorKind::Positive, expr, .. }
                => expr.signed_literal(),
            Self::UnaryOperator { kind: UnaryOperatorKind::Negative, expr, .. }
                => expr.signed_literal().map(|v| T::zero() - v),
            _ => None,
        }
    }

    /// Compares two trees by structure only, ignoring every `span`.
    ///
    /// `PartialEq` on [`AstNode`] also compares spans, so two occurrences of the
    /// same subexpression at different positions are never equal under it.
    /// User functions are equal only if they call the same closure, whatever their names.
    pub(crate) fn structurally_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Number { value: a, .. }, Self::Number { value: b, .. }) => a == b,
            (Self::Argument { index: a, .. }, Self::Argument { index: b, .. }) => a == b,
            (Self::UnaryOperator { kind: ak, expr: ae, .. }, Self::UnaryOperator { kind: bk, expr: be, .. })
                => ak == bk && ae.structurally_eq(be),
            (Self::BinaryOperator { kind: ak, left: al, right: ar, .. }, Self::BinaryOperator { kind: bk, left: bl, right: br, .. })
                => ak == bk && al.structurally_eq(bl) && ar.structurally_eq(br),
            (Self::FunctionCall { kind: ak, args: aa, .. }, Self::FunctionCall { kind: bk, args: ba, .. })
                => ak == bk && Self::args_structurally_eq(aa, ba),
            (Self::UserFunctionCall { func: af, args: aa, .. }, Self::UserFunctionCall { func: bf, args: ba, .. })
                => af.same_fn(bf) && Self::args_structurally_eq(aa, ba),
            (Self::Derivative { expr: ae, var: av, order: ao, .. }, Self::Derivative { expr: be, var: bv, order: bo, .. })
                => av == bv && ao == bo && ae.structurally_eq(be),
            _ => false,
        }
    }

    fn args_structurally_eq(a: &[Rc<Self>], b: &[Rc<Self>]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.structurally_eq(y))
    }

    fn rank(&self) ->u8 {
        match self {
            Self::Number { .. } => 0,
            Self::Argument { .. } => 1,
            Self::UnaryOperator { .. } => 2,
            Self::BinaryOperator { .. } => 3,
            Self::FunctionCall { .. } => 4,
            Self::UserFunctionCall { .. } => 5,
            Self::Derivative { .. } => 6,
        }
    }

    /// NaN is the largest value and equal to other NaNs, so this is a total order.
    #[allow(clippy::eq_op)]
    fn cmp_real(a: &T::Real, b: &T::Real) -> Ordering {
        a.partial_cmp(b).unwrap_or_else(|| {
            let (an, bn) = (a != a, b != b);
            an.cmp(&bn)
        })
    }

    /// Total order on trees by structure only, ignoring every `span`.
    ///
    /// Consistent with [`Self::structurally_eq`]: two trees compare `Equal`
    /// exactly when `structurally_eq` returns `true` (NaN literals aside, which
    /// are never `structurally_eq` but compare `Equal` to each other here).
    /// Used to put the factors of a product into a canonical order.
    pub(crate) fn structural_cmp(&self, other: &Self) -> Ordering {
        self.structural_cmp_by(other, &|a, b| Self::cmp_number(a, b))
    }

    /// Like [`Self::structural_cmp`], but numbers that are equal only as values,
    /// such as `0` and `-0`, are different: a tree that compares `Equal` can take
    /// the place of the other without changing any result. NaN literals are
    /// still equal to each other.
    ///
    /// `T` has no way to tell the sign of a zero, so equal numbers are told apart
    /// by their `Debug` text.
    pub(crate) fn exact_cmp(&self, other: &Self) -> Ordering {
        self.structural_cmp_by(other, &Self::exact_number_cmp)
    }

    /// Orders numbers as [`Self::exact_cmp`] does.
    pub(crate) fn exact_number_cmp(a: &T, b: &T) -> Ordering {
        Self::cmp_number(a, b).then_with(|| format!("{a:?}").cmp(&format!("{b:?}")))
    }

    fn cmp_number(a: &T, b: &T) -> Ordering {
        Self::cmp_real(&a.re(), &b.re()).then_with(|| Self::cmp_real(&a.im(), &b.im()))
    }

    fn structural_cmp_by(&self, other: &Self, cmp_number: &impl Fn(&T, &T) -> Ordering) -> Ordering {
        match (self, other) {
            (Self::Number { value: a, .. }, Self::Number { value: b, .. })
                => cmp_number(a, b),
            (Self::Argument { index: a, .. }, Self::Argument { index: b, .. })
                => a.cmp(b),
            (Self::UnaryOperator { kind: ak, expr: ae, .. }, Self::UnaryOperator { kind: bk, expr: be, .. })
                => (*ak as usize).cmp(&(*bk as usize)).then_with(|| ae.structural_cmp_by(be, cmp_number)),
            (Self::BinaryOperator { kind: ak, left: al, right: ar, .. }, Self::BinaryOperator { kind: bk, left: bl, right: br, .. })
                => (*ak as usize).cmp(&(*bk as usize))
                    .then_with(|| al.structural_cmp_by(bl, cmp_number))
                    .then_with(|| ar.structural_cmp_by(br, cmp_number)),
            (Self::FunctionCall { kind: ak, args: aa, .. }, Self::FunctionCall { kind: bk, args: ba, .. })
                => (*ak as usize).cmp(&(*bk as usize)).then_with(|| Self::args_structural_cmp(aa, ba, cmp_number)),
            (Self::UserFunctionCall { func: af, args: aa, .. }, Self::UserFunctionCall { func: bf, args: ba, .. })
                => af.fn_cmp(bf).then_with(|| Self::args_structural_cmp(aa, ba, cmp_number)),
            (Self::Derivative { expr: ae, var: av, order: ao, .. }, Self::Derivative { expr: be, var: bv, order: bo, .. })
                => av.cmp(bv).then_with(|| ao.cmp(bo)).then_with(|| ae.structural_cmp_by(be, cmp_number)),
            _ => self.rank().cmp(&other.rank()),
        }
    }

    fn args_structural_cmp(lhs: &[Rc<Self>], rhs: &[Rc<Self>], cmp_number: &impl Fn(&T, &T) -> Ordering) -> Ordering {
        lhs.len().cmp(&rhs.len()).then_with(|| {
            lhs.iter().zip(rhs)
                .map(|(l, r)| l.structural_cmp_by(r, cmp_number))
                .find(|o| o.is_ne())
                .unwrap_or(Ordering::Equal)
        })
    }

    /// Returns `true` if the tree refers to argument `var` anywhere.
    pub(crate) fn contains_arg(&self, var: usize) -> bool {
        match self {
            Self::Number { .. } => false,
            Self::Argument { index, .. } => *index == var,
            Self::UnaryOperator { expr, .. } | Self::Derivative { expr, .. }
                => expr.contains_arg(var),
            Self::BinaryOperator { left, right, .. }
                => left.contains_arg(var) || right.contains_arg(var),
            Self::FunctionCall { args, .. } | Self::UserFunctionCall { args, .. }
                => args.iter().any(|a| a.contains_arg(var)),
        }
    }
}

impl<T: ComplexNum> std::ops::Add for AstNode<T> { type Output = Self; fn add(self, rhs: Self) -> Self { self.add(rhs) } }
impl<T: ComplexNum> std::ops::Sub for AstNode<T> { type Output = Self; fn sub(self, rhs: Self) -> Self { self.sub(rhs) } }
impl<T: ComplexNum> std::ops::Mul for AstNode<T> { type Output = Self; fn mul(self, rhs: Self) -> Self { self.mul(rhs) } }
impl<T: ComplexNum> std::ops::Div for AstNode<T> { type Output = Self; fn div(self, rhs: Self) -> Self { self.div(rhs) } }
impl<T: ComplexNum> std::ops::BitXor for AstNode<T> { type Output = Self; fn bitxor(self, rhs: Self) -> Self { self.pow(rhs) } }
impl<T: ComplexNum> std::ops::Neg for AstNode<T> { type Output = Self; fn neg(self) -> Self { self.negative() } }

#[allow(unused)]
macro_rules! assert_astnode_eq {
    ($left:expr, $right:expr) => {{
        fn inner(left: &AstNode<num_complex::Complex<f64>>, right: &AstNode<num_complex::Complex<f64>>) {
            let epsilon = 1.0e-12;
            match (left, right) {
                (AstNode::Number { value: lv, span: ls }, AstNode::Number { value: rv, span: rs }) => {
                    assert!((lv.re - rv.re).abs() < epsilon);
                    assert!((lv.im - rv.im).abs() < epsilon);
                    assert_eq!(ls, rs);
                }
                (AstNode::Argument { index: li, span: ls }, AstNode::Argument { index: ri, span: rs }) => {
                    assert_eq!(li, ri);
                    assert_eq!(ls, rs);
                }
                (AstNode::UnaryOperator { kind: lk, expr: le, span: ls }, AstNode::UnaryOperator { kind: rk, expr: re, span: rs }) => {
                    assert_eq!(lk, rk);
                    inner(le, re);
                    assert_eq!(ls, rs);
                }
                (AstNode::BinaryOperator { kind: lk, left: ll, right: lr, span: ls },
                AstNode::BinaryOperator { kind: rk, left: rl, right: rr, span: rs }) => {
                    assert_eq!(lk, rk);
                    inner(ll, rl);
                    inner(lr, rr);
                    assert_eq!(ls, rs);
                }
                (AstNode::FunctionCall { kind: lk, args: la, span: ls },
                AstNode::FunctionCall { kind: rk, args: ra, span: rs }) => {
                    assert_eq!(lk, rk);
                    assert_eq!(la.len(), ra.len());
                    for (a, b) in la.iter().zip(ra.iter()) {
                        inner(a, b);
                    }
                    assert_eq!(ls, rs);
                }
                (l, r) => panic!("AST nodes differ: left = {:?}, right = {:?}", l, r),
            }
        }
        inner(&$left, &$right);
    }};
}
/// Used only in tests
#[allow(unused)]
pub(crate) use assert_astnode_eq;

#[cfg(test)]
mod structurally_eq_tests {
    use super::*;
    use num_complex::Complex;

    fn x(span: Span) -> AstNode<Complex<f64>> { AstNode::Argument { index: 0, span } }

    #[test]
    fn ignores_spans() {
        let a = x(Span::from(0..1)).sin();
        let b = x(Span::from(7..8)).sin();
        assert_ne!(a, b); // PartialEq includes spans
        assert!(a.structurally_eq(&b));
    }

    #[test]
    fn distinguishes_structure() {
        let s = Span::from(0..1);
        assert!(!x(s).sin().structurally_eq(&x(s).cos()));
        assert!(!x(s).structurally_eq(&AstNode::Argument { index: 1, span: s }));
        assert!(!x(s).powi(2).structurally_eq(&x(s).powi(3)));
        assert!(!(x(s) + x(s)).structurally_eq(&(x(s) * x(s))));
    }

    #[test]
    fn structural_cmp_ignores_spans_and_is_antisymmetric() {
        let a = x(Span::from(0..1)).sin();
        let b = x(Span::from(7..8)).sin();
        assert_eq!(a.structural_cmp(&b), std::cmp::Ordering::Equal);

        let s = Span::from(0..1);
        let (p, q) = (x(s), x(s).sin());
        assert_eq!(p.structural_cmp(&q), q.structural_cmp(&p).reverse());
        assert_ne!(p.structural_cmp(&q), std::cmp::Ordering::Equal);
        assert_ne!(x(s).powi(2).structural_cmp(&x(s).powi(3)), std::cmp::Ordering::Equal);
    }
}
