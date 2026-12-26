//! Read-only access to the expression tree of a parsed formula.
//!
//! [`Builder::parse`](crate::Builder::parse) returns an [`Expr`], an owned
//! expression tree. Its nodes are inspected through [`ExprRef`], a cheap,
//! copyable reference to one node, and [`ExprKind`], which tells what the node is.
//!
//! The internal AST layout is not exposed, so the parser and simplifier can
//! evolve without breaking code that walks the tree.
//!
//! # Example: listing the top-level terms of a sum
//! ```rust
//! use formulac::Builder;
//! use formulac::expr::{ExprKind, ExprRef};
//! use formulac::operators::BinaryOperatorKind;
//! use num_complex::Complex;
//!
//! fn collect_terms<'a>(e: ExprRef<'a, Complex<f64>, 1>, out: &mut Vec<ExprRef<'a, Complex<f64>, 1>>) {
//!     match e.kind() {
//!         ExprKind::BinaryOperator { kind: BinaryOperatorKind::Add, left, right } => {
//!             collect_terms(left, out);
//!             collect_terms(right, out);
//!         }
//!         _ => out.push(e),
//!     }
//! }
//!
//! let expr = Builder::<Complex<f64>, 1>::new("z^2 + sin(z) + 3", ["z"]).parse().unwrap();
//! let mut terms = Vec::new();
//! collect_terms(expr.view(), &mut terms);
//! assert_eq!(terms.len(), 3);
//! ```

use std::fmt;
use std::rc::Rc;

use num_traits::Zero;

use crate::astnode::AstNode;
use crate::builder::{
    CompiledFormula,
    CompiledFormulas,
};
use crate::core::{
    ComplexNum,
};
use crate::err::ParseError;
use crate::functions::{
    FunctionKind,
    UserFn,
};
use crate::operators::{
    BinaryOperatorKind,
    UnaryOperatorKind,
};

/// An owned expression tree produced by [`Builder::parse`](crate::Builder::parse).
///
/// `N` is the number of arguments of the formula, as in [`Builder`](crate::Builder).
/// The argument names given to the builder are kept with the tree.
///
/// Cloning is cheap: subtrees are shared. An `Expr` is not `Send` or `Sync`;
/// use it on the thread that created it.
#[derive(Debug, Clone)]
pub struct Expr<T: ComplexNum, const N: usize> {
    root: AstNode<T>,
    args: Rc<[String; N]>,
}

impl<T: ComplexNum, const N: usize> Expr<T, N> {
    pub(crate) fn new(root: AstNode<T>, args: [String; N]) -> Self {
        Self { root, args: Rc::new(args) }
    }

    /// Returns a reference to the root node.
    pub fn view(&self) -> ExprRef<'_, T, N> {
        ExprRef { node: &self.root, args: &self.args }
    }

    /// Returns what the root node is. Shorthand for `self.view().kind()`.
    pub fn kind(&self) -> ExprKind<'_, T, N> {
        self.view().kind()
    }

    /// Returns the argument names, in the order given to [`Builder::new`](crate::Builder::new).
    pub fn arg_names(&self) -> &[String; N] {
        &self.args
    }

    /// Returns the index of the argument called `name`, or `None` if there is none.
    ///
    /// The index is the one reported by [`ExprKind::Argument`].
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use formulac::expr::ExprKind;
    /// use num_complex::Complex;
    ///
    /// let expr = Builder::<Complex<f64>, 2>::new("y", ["x", "y"]).parse().unwrap();
    /// let y = expr.arg_index("y").unwrap();
    /// assert!(matches!(expr.kind(), ExprKind::Argument { index, .. } if index == y));
    /// assert_eq!(expr.arg_index("z"), None);
    /// ```
    pub fn arg_index(&self, name: &str) -> Option<usize> {
        self.view().arg_index(name)
    }

    /// Returns `true` if both trees have the same structure.
    /// Shorthand for `self.view().structurally_eq(other.view())`.
    pub fn structurally_eq(&self, other: &Self) -> bool {
        self.view().structurally_eq(other.view())
    }

    /// Returns `true` if the formula uses the argument at `index`.
    /// Shorthand for `self.view().contains_arg(index)`.
    pub fn contains_arg(&self, index: usize) -> bool {
        self.view().contains_arg(index)
    }

    /// Simplifies the tree in the same way as [`Builder::compile`](crate::Builder::compile).
    ///
    /// Constant subexpressions are folded, sums and products are flattened,
    /// like terms are combined, `x - y` becomes `x + (-1)*y` and `x / y`
    /// becomes `x * y^-1`. Integer powers become [`FunctionKind::Powi`].
    ///
    /// The simplified tree computes the same value as the original one, but
    /// its exact shape is an implementation detail: it may change in a future
    /// version as the simplifier improves. Code that inspects it should not
    /// depend on, for example, the order of terms.
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use formulac::expr::ExprKind;
    /// use formulac::functions::FunctionKind;
    /// use num_complex::Complex;
    ///
    /// let expr = Builder::<Complex<f64>, 1>::new("1 / z", ["z"]).parse().unwrap().simplify();
    ///
    /// // z^-1
    /// let ExprKind::FunctionCall { kind: FunctionKind::Powi, args } = expr.kind() else {
    ///     panic!("expected an integer power");
    /// };
    /// assert!(matches!(args[1].kind(), ExprKind::Number { value } if value.re == -1.0));
    /// ```
    pub fn simplify(self) -> Self
    {
        Self { root: self.root.simplify(), args: self.args }
    }

    /// Compiles the tree into a [`CompiledFormula`].
    ///
    /// The tree is compiled as it is; it is not simplified first. Thus
    /// `builder.parse()?.simplify().compile()` gives the same formula as
    /// [`Builder::compile`](crate::Builder::compile), while
    /// `builder.parse()?.compile()` skips simplification.
    ///
    /// Any subtree can be compiled too, through [`ExprRef::to_expr`]. The
    /// result takes the same `N` arguments as the whole formula.
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use formulac::expr::ExprKind;
    /// use num_complex::Complex;
    ///
    /// let expr = Builder::<Complex<f64>, 1>::new("sin(z) + z^2", ["z"]).parse().unwrap();
    /// let ExprKind::BinaryOperator { left, right, .. } = expr.kind() else { unreachable!() };
    ///
    /// // Compile each term on its own.
    /// let sin_z = left.to_expr().compile();
    /// let z_sq  = right.to_expr().compile();
    ///
    /// let z = Complex::new(0.5, 0.0);
    /// assert_eq!(sin_z.eval(&[z]), z.sin());
    /// assert_eq!(z_sq.eval(&[z]), z * z);
    /// ```
    pub fn compile(&self) -> CompiledFormula<T, N> {
        CompiledFormula::from_program(self.root.clone().compile())
    }

    /// Compiles several trees into one program, which gives their values in
    /// one evaluation, in the order of `exprs`.
    ///
    /// A subexpression that occurs in more than one tree is evaluated once.
    /// The trees are compiled as they are, as by [`compile`](Self::compile).
    ///
    /// # Example
    /// ```rust
    /// use formulac::{Builder, Expr};
    /// use num_complex::Complex;
    ///
    /// let f = Builder::<Complex<f64>, 1>::new("exp(z) * z", ["z"]).parse().unwrap().simplify();
    /// let df = f.differentiate(0).unwrap().simplify();
    /// let ddf = df.differentiate(0).unwrap().simplify();
    ///
    /// // exp(z) is evaluated once for all three.
    /// let all = Expr::compile_all([&f, &df, &ddf]);
    /// let z = Complex::new(0.5, 0.0);
    /// let [v, dv, ddv] = all.eval(&[z]);
    /// assert_eq!(v, f.compile().eval(&[z]));
    /// assert_eq!(dv, df.compile().eval(&[z]));
    /// assert_eq!(ddv, ddf.compile().eval(&[z]));
    /// ```
    pub fn compile_all<const M: usize>(exprs: [&Self; M]) -> CompiledFormulas<T, N, M> {
        let roots = exprs.iter().map(|expr| expr.root.clone()).collect();
        CompiledFormulas::from_program(AstNode::compile_all(roots))
    }

    /// Differentiates the tree with respect to the argument at `index`.
    ///
    /// This is the symbolic differentiation that `diff(...)` in a formula and
    /// [`Builder::compile_with_derivative`](crate::Builder::compile_with_derivative)
    /// use. The result is not simplified; call [`Expr::simplify`] on it when
    /// needed. Thus `builder.parse()?.simplify().differentiate(i)?.simplify().compile()`
    /// gives the same derivative as `compile_with_derivative`.
    ///
    /// Use [`Expr::arg_index`] to get `index` from an argument name.
    ///
    /// # Errors
    ///
    /// - [`ParseError::ArgumentIndexOutOfRange`] if `index` is not less than `N`.
    /// - The errors that `diff(...)` reports for the same tree, for example
    ///   when it contains a function that cannot be differentiated (`abs`,
    ///   `conj`) or a user-defined function without the needed derivative.
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use num_complex::Complex;
    ///
    /// let expr = Builder::<Complex<f64>, 2>::new("x^3 + x*y", ["x", "y"]).parse().unwrap();
    /// let x = expr.arg_index("x").unwrap();
    /// let dx = expr.differentiate(x).unwrap().simplify();
    ///
    /// let (a, b) = (Complex::new(2.0, 0.0), Complex::new(5.0, 0.0));
    /// assert_eq!(dx.compile().eval(&[a, b]), 3.0 * a * a + b);
    /// ```
    pub fn differentiate(&self, index: usize) -> Result<Self, ParseError> {
        if index >= N {
            return Err(ParseError::ArgumentIndexOutOfRange { index, arity: N });
        }
        let root = self.root.clone().differentiate(index)?;
        Ok(Self { root, args: Rc::clone(&self.args) })
    }
}

/// A reference to one node of an [`Expr`].
///
/// It is `Copy`, so it can be passed around freely while walking the tree.
#[derive(Debug, Clone, Copy)]
pub struct ExprRef<'a, T: ComplexNum, const N: usize> {
    node: &'a AstNode<T>,
    args: &'a Rc<[String; N]>,
}

impl<'a, T: ComplexNum, const N: usize> ExprRef<'a, T, N> {
    fn child(&self, node: &'a AstNode<T>) -> Self {
        Self { node, args: self.args }
    }

    fn children(&self, nodes: &'a [Rc<AstNode<T>>]) -> Vec<Self> {
        nodes.iter().map(|n| self.child(n)).collect()
    }

    /// Returns the argument names of the whole formula. See [`Expr::arg_names`].
    pub fn arg_names(&self) -> &'a [String; N] {
        self.args
    }

    /// Returns the index of the argument called `name`. See [`Expr::arg_index`].
    pub fn arg_index(&self, name: &str) -> Option<usize> {
        self.args.iter().position(|arg| arg == name)
    }

    /// Returns what this node is, with references to its children.
    pub fn kind(&self) -> ExprKind<'a, T, N> {
        match self.node {
            AstNode::Number { value, .. } => ExprKind::Number { value },
            AstNode::Argument { index, .. } => ExprKind::Argument {
                index: *index,
                name: self.args[*index].as_str(),
            },
            AstNode::UnaryOperator { kind, expr, .. } => ExprKind::UnaryOperator {
                kind: *kind,
                expr: self.child(expr),
            },
            AstNode::BinaryOperator { kind, left, right, .. } => ExprKind::BinaryOperator {
                kind: *kind,
                left: self.child(left),
                right: self.child(right),
            },
            AstNode::FunctionCall { kind, args, .. } => ExprKind::FunctionCall {
                kind: *kind,
                args: self.children(args),
            },
            AstNode::UserFunctionCall { func, args, .. } => ExprKind::UserFunctionCall {
                func,
                args: self.children(args),
            },
            // The parser resolves `diff(...)` immediately, so an `Expr` never holds one.
            AstNode::Derivative { .. } => unreachable!("Derivative nodes are resolved during parsing"),
        }
    }

    /// Returns `true` if both subtrees have the same structure: the same node
    /// kinds, operators, functions and numbers, in the same places.
    ///
    /// Only the tree is compared, not where it was written in the formula,
    /// so the two `x*y` in `sin(x*y) + x*y` are equal. Arguments are compared
    /// by index, numbers by value and user-defined functions by name.
    ///
    /// No algebra is done: `x + y` and `y + x` are different trees.
    /// Simplifying both trees first (see [`Expr::simplify`]) makes more of
    /// the trees that compute the same value compare equal, but not all of them.
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use formulac::expr::ExprKind;
    /// use num_complex::Complex;
    ///
    /// let expr = Builder::<Complex<f64>, 2>::new("sin(x*y) + x*y", ["x", "y"]).parse().unwrap();
    /// let ExprKind::BinaryOperator { left, right, .. } = expr.kind() else { unreachable!() };
    /// let ExprKind::FunctionCall { args, .. } = left.kind() else { unreachable!() };
    ///
    /// assert!(args[0].structurally_eq(right));
    /// assert!(!left.structurally_eq(right));
    /// ```
    pub fn structurally_eq(&self, other: ExprRef<'_, T, N>) -> bool {
        self.node.structurally_eq(other.node)
    }

    /// Returns `true` if this subtree uses the argument at `index`.
    ///
    /// A subtree that uses no argument at all is a constant. An `index` that
    /// is not less than `N` is used nowhere, so the result is `false`.
    /// Use [`ExprRef::arg_index`] to get `index` from an argument name.
    ///
    /// The tree is checked as it is: `x - x` uses `x` until it is simplified.
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use formulac::expr::ExprKind;
    /// use num_complex::Complex;
    ///
    /// let expr = Builder::<Complex<f64>, 2>::new("x*y + sin(y)", ["x", "y"]).parse().unwrap();
    /// let x = expr.arg_index("x").unwrap();
    /// let ExprKind::BinaryOperator { left, right, .. } = expr.kind() else { unreachable!() };
    ///
    /// assert!(left.contains_arg(x));
    /// assert!(!right.contains_arg(x));
    /// ```
    pub fn contains_arg(&self, index: usize) -> bool {
        self.node.contains_arg(index)
    }

    /// Copies the subtree rooted at this node into a new [`Expr`].
    ///
    /// The copy is cheap: the nodes below are shared, not duplicated.
    pub fn to_expr(&self) -> Expr<T, N> {
        Expr { root: self.node.clone(), args: Rc::clone(self.args) }
    }
}

// ─── Display ──────────────────────────────────────────────────────────────────

/// Binding strength of a printed node, used to decide where parentheses are needed.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
enum Prec {
    /// `a + b`, `a - b`, and complex literals such as `1+2i`.
    Add,
    /// `a * b`, `a / b`.
    Mul,
    /// `a ^ b`, `-a`, and negative literals.
    Pow,
    /// Literals, arguments and function calls.
    Atom,
}

impl<'a, T: ComplexNum, const N: usize> ExprRef<'a, T, N> {
    /// Returns how tightly this node binds, and whether it starts with a sign
    /// (a unary operator or a negative literal).
    fn prec(&self) -> (Prec, bool) {
        match self.node {
            AstNode::Number { value, .. } => {
                let negative = |v: &T::Real| *v < T::Real::zero();
                if value.im().is_zero() {
                    (if negative(&value.re()) { Prec::Pow } else { Prec::Atom }, negative(&value.re()))
                } else if value.re().is_zero() {
                    (if negative(&value.im()) { Prec::Pow } else { Prec::Atom }, negative(&value.im()))
                } else {
                    (Prec::Add, false)
                }
            }
            AstNode::Argument { .. }
            | AstNode::FunctionCall { .. }
            | AstNode::UserFunctionCall { .. }
            | AstNode::Derivative { .. } => (Prec::Atom, false),
            AstNode::UnaryOperator { .. } => (Prec::Pow, true),
            AstNode::BinaryOperator { kind, .. } => match kind {
                BinaryOperatorKind::Add | BinaryOperatorKind::Sub => (Prec::Add, false),
                BinaryOperatorKind::Mul | BinaryOperatorKind::Div => (Prec::Mul, false),
                BinaryOperatorKind::Pow => (Prec::Pow, false),
            },
        }
    }

    /// Formats the expression using the specified number formatter.
    ///
    /// The formatter is applied to each real component of numeric literals,
    /// while the expression structure and operator precedence determine the
    /// overall output.
    fn fmt_with<F>(&self, f: &mut fmt::Formatter<'_>, number_fmt: &F) -> fmt::Result
    where
        F: Fn(&T::Real, &mut fmt::Formatter<'_>) -> fmt::Result,
    {
        match self.kind() {
            ExprKind::Number { value }
                => Self::fmt_number(value, f, number_fmt),
            ExprKind::Argument { name, .. }
                => write!(f, "{name}"),
            ExprKind::UnaryOperator { kind, expr } => {
                let (p, signed) = expr.prec();
                write!(f, "{kind}")?;
                expr.fmt_paren_with(f, p < Prec::Pow || signed, number_fmt)
            },
            ExprKind::BinaryOperator { kind, left, right }
                => self.fmt_binary_operator(kind, left, right, f, number_fmt),
            ExprKind::FunctionCall { kind, args }
                => self.fmt_args_with(f, &kind.to_string(), &args, number_fmt),
            ExprKind::UserFunctionCall { func, args }
                => self.fmt_args_with(f, func.name(), &args, number_fmt),
        }
    }

    /// Formats a complex number using the specified real-number formatter.
    ///
    /// Real numbers are written without an imaginary component, pure imaginary
    /// numbers are written with an `i` suffix, and other complex numbers are
    /// written as a sum or difference of their real and imaginary components.
    pub(crate) fn fmt_number<F>(value: &T, f: &mut fmt::Formatter<'_>, number_fmt: &F) -> fmt::Result
    where
        F: Fn(&T::Real, &mut fmt::Formatter<'_>) -> fmt::Result,
    {
        let re = value.re();
        let im = value.im();

        if im.is_zero() {
            number_fmt(&re, f)
        } else if re.is_zero() {
            number_fmt(&im, f)?;
            write!(f, "i")
        } else if im < T::Real::zero() {
            number_fmt(&re, f)?;
            // Preserve the sign of `im` when formatting:
            // (re: 1, im: -2) => "1" + "-2" + "i" => "1-2i"
            number_fmt(&im, f)?;
            write!(f, "i")
        } else {
            number_fmt(&re, f)?;
            write!(f, "+")?;
            number_fmt(&im, f)?;
            write!(f, "i")
        }
    }

    /// Formats a binary operator and its operands.
    ///
    /// Parentheses are inserted according to operator precedence, associativity,
    /// and operand signs to preserve the expression structure when parsed again.
    fn fmt_binary_operator<F>(
        &self,
        kind: BinaryOperatorKind,
        left: Self,
        right: Self,
        f: &mut fmt::Formatter<'_>,
        number_fmt: &F,
    ) -> fmt::Result
    where
        F: Fn(&T::Real, &mut fmt::Formatter<'_>) -> fmt::Result,
    {
        let (lp, l_signed) = left.prec();
        let (rp, r_signed) = right.prec();
        let own = self.prec().0;

        let (l_paren, r_paren) = if kind == BinaryOperatorKind::Pow {
            (lp <= own || l_signed, rp < own || r_signed)
        } else {
            (lp < own, rp <= own || r_signed)
        };
        left.fmt_paren_with(f, l_paren, number_fmt)?;

        match kind {
            BinaryOperatorKind::Add | BinaryOperatorKind::Sub => write!(f, " {kind} ")?,
            _ => write!(f, "{kind}")?,
        }
        right.fmt_paren_with(f, r_paren, number_fmt)
    }

    /// Formats the expression, optionally enclosing it in parentheses.
    ///
    /// The expression is formatted using the specified number formatter.
    fn fmt_paren_with<F>(&self, f: &mut fmt::Formatter<'_>, paren: bool, number_fmt: &F) -> fmt::Result
    where
        F: Fn(&T::Real, &mut fmt::Formatter<'_>) -> fmt::Result,
    {
        if paren {
            write!(f, "(")?;
            self.fmt_with(f, number_fmt)?;
            write!(f, ")")
        } else {
            self.fmt_with(f, number_fmt)
        }
    }

    /// Formats a function call and its arguments.
    ///
    /// Arguments are separated by commas and formatted using the specified
    /// number formatter.
    fn fmt_args_with<F>(
        &self,
        f: &mut fmt::Formatter<'_>,
        name: &str,
        args: &[ExprRef<'a, T, N>],
        number_fmt: &F,
    ) -> fmt::Result
    where
        F: Fn(&T::Real, &mut fmt::Formatter<'_>) -> fmt::Result,
    {
        write!(f, "{name}(")?;
        for (i, arg) in args.iter().enumerate() {
            if i > 0 { write!(f, ", ")?; }
            arg.fmt_with(f, number_fmt)?;
        }
        write!(f, ")")
    }
}

/// Writes the expression as a formula string.
///
/// The output uses the argument names, and parsing it again computes the same
/// value as long as every number is finite and no part of a number is a
/// negative zero (`-4-0i` is written as `-4`, which parses back as `-4+0i`). A tree from
/// [`Builder::parse`](crate::Builder::parse) whose numbers are all written
/// in the formula (no negative or complex named constants) parses back into
/// the same tree.
///
/// Only the parentheses needed for that are written, plus a pair around a
/// signed operand on the right (`x*(-y)`, `x^(-1)`) for readability.
/// Negative and complex numbers are written as `-3` and `1+2i`. Built-in
/// functions are written by name, so an integer power from
/// [`Expr::simplify`] appears as `powi(x, 2)`.
///
/// # Example
/// ```rust
/// use formulac::Builder;
/// use num_complex::Complex;
///
/// let expr = Builder::<Complex<f64>, 1>::new("2 - -z  *(z+1)", ["z"]).parse().unwrap();
/// assert_eq!(expr.to_string(), "2 - -z*(z + 1)");
/// ```
impl<T: ComplexNum, const N: usize> fmt::Display for ExprRef<'_, T, N>
where
    T::Real : fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with(f, &|value, f| write!(f, "{value}"))
    }
}

/// Formats the expression using scientific notation.
///
/// Numeric literals are formatted using lowercase exponential notation.
impl<T: ComplexNum, const N: usize> fmt::LowerExp for ExprRef<'_, T, N>
where
    T::Real : fmt::LowerExp,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with(f, &|value, f| {
            match f.precision() {
                Some(p) => write!(f, "{value:.p$e}"),
                None => write!(f, "{value:e}")
            }
        })
    }
}

/// Formats the expression using scientific notation.
///
/// Numeric literals are formatted using uppercase exponential notation.
impl<T: ComplexNum, const N: usize> fmt::UpperExp for ExprRef<'_, T, N>
where
    T::Real : fmt::UpperExp,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with(f, &|value, f| {
            match f.precision() {
                Some(p) => write!(f, "{value:.p$E}"),
                None => write!(f, "{value:E}")
            }
        })
    }
}

/// Writes the expression as a formula string. See the implementation for [`ExprRef`].
impl<T: ComplexNum, const N: usize> fmt::Display for Expr<T, N>
where
    T::Real : fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view().fmt(f)
    }
}

/// Formats the expression using lowercase exponential notation.
///
/// See [`ExprRef`]'s [`fmt::LowerExp`] implementation for details.
impl<T: ComplexNum, const N: usize> fmt::LowerExp for Expr<T, N>
where
    T::Real : fmt::LowerExp,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view().fmt(f)
    }
}

/// Formats the expression using uppercase exponential notation.
///
/// See [`ExprRef`]'s [`fmt::UpperExp`] implementation for details.
impl<T: ComplexNum, const N: usize> fmt::UpperExp for Expr<T, N>
where
    T::Real : fmt::UpperExp,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view().fmt(f)
    }
}

/// What a node of an expression tree is.
///
/// Returned by [`ExprRef::kind`] and [`Expr::kind`]. Child nodes are given as
/// [`ExprRef`]s. Named constants such as `PI` appear as [`ExprKind::Number`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ExprKind<'a, T: ComplexNum, const N: usize> {
    /// A numeric literal or a named constant.
    Number {
        /// The value.
        value: &'a T,
    },

    /// An argument of the formula.
    Argument {
        /// Position of the argument in the names given to [`Builder::new`](crate::Builder::new).
        index: usize,
        /// Name of the argument.
        name: &'a str,
    },

    /// A unary operator such as `-x`.
    UnaryOperator {
        /// The operator.
        kind: UnaryOperatorKind,
        /// The operand.
        expr: ExprRef<'a, T, N>,
    },

    /// A binary operator such as `x + y`.
    BinaryOperator {
        /// The operator.
        kind: BinaryOperatorKind,
        /// The left operand.
        left: ExprRef<'a, T, N>,
        /// The right operand.
        right: ExprRef<'a, T, N>,
    },

    /// A call to a built-in function such as `sin(x)`.
    FunctionCall {
        /// The function.
        kind: FunctionKind,
        /// The arguments, in order.
        args: Vec<ExprRef<'a, T, N>>,
    },

    /// A call to a user-defined function.
    UserFunctionCall {
        /// The function.
        func: &'a UserFn<T>,
        /// The arguments, in order.
        args: Vec<ExprRef<'a, T, N>>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Builder;
    use num_complex::Complex;

    fn parse(formula: &str) -> Expr<Complex<f64>, 2> {
        Builder::new(formula, ["x", "y"]).parse().unwrap()
    }

    fn c(re: f64, im: f64) -> Complex<f64> {
        Complex { re, im }
    }

    #[test]
    fn number() {
        let e = parse("2.5");
        assert!(matches!(e.kind(), ExprKind::Number { value } if *value == c(2.5, 0.0)));
    }

    #[test]
    fn named_constant_is_number() {
        let e = parse("PI");
        assert!(matches!(e.kind(), ExprKind::Number { value } if *value == c(std::f64::consts::PI, 0.0)));
    }

    #[test]
    fn argument_has_index_and_name() {
        let e = parse("y");
        assert!(matches!(e.kind(), ExprKind::Argument { index: 1, name: "y" }));
    }

    #[test]
    fn argument_lookup_by_name() {
        let e = parse("x + y");
        assert_eq!(e.arg_names(), &["x".to_string(), "y".to_string()]);
        assert_eq!(e.arg_index("x"), Some(0));
        assert_eq!(e.arg_index("y"), Some(1));
        assert_eq!(e.arg_index("z"), None);

        // A subtree knows the names of the whole formula.
        let ExprKind::BinaryOperator { right, .. } = e.kind() else { panic!("expected Add") };
        assert_eq!(right.arg_index("x"), Some(0));
        assert!(matches!(right.kind(), ExprKind::Argument { index: 1, name: "y" }));
    }

    #[test]
    fn unary_minus_after_binary_minus() {
        // `2 - -x` is `2 - (-x)`
        let e = parse("2 - -x");
        let ExprKind::BinaryOperator { kind: BinaryOperatorKind::Sub, left, right } = e.kind() else {
            panic!("expected Sub");
        };
        assert!(matches!(left.kind(), ExprKind::Number { value } if value.re == 2.0));
        let ExprKind::UnaryOperator { kind: UnaryOperatorKind::Negative, expr } = right.kind() else {
            panic!("expected Negative");
        };
        assert!(matches!(expr.kind(), ExprKind::Argument { index: 0, .. }));
    }

    #[test]
    fn parse_keeps_raw_structure() {
        // Not simplified: the constant power and the division are kept as written.
        let e = parse("2^3 / x");
        let ExprKind::BinaryOperator { kind: BinaryOperatorKind::Div, left, .. } = e.kind() else {
            panic!("expected Div");
        };
        assert!(matches!(left.kind(), ExprKind::BinaryOperator { kind: BinaryOperatorKind::Pow, .. }));
    }

    #[test]
    fn function_call_args_in_order() {
        let e = parse("pow(x, y)");
        let ExprKind::FunctionCall { kind: FunctionKind::Pow, args } = e.kind() else {
            panic!("expected pow");
        };
        assert_eq!(args.len(), 2);
        assert!(matches!(args[0].kind(), ExprKind::Argument { name: "x", .. }));
        assert!(matches!(args[1].kind(), ExprKind::Argument { name: "y", .. }));
    }

    #[test]
    fn user_function_call() {
        let double = UserFn::<Complex<f64>>::new("double", |[v]| v * 2.0);
        let e = Builder::new("double(x)", ["x"])
            .with_user_functions([double])
            .parse()
            .unwrap();
        let ExprKind::UserFunctionCall { func, args } = e.kind() else {
            panic!("expected user function");
        };
        assert_eq!(func.name(), "double");
        assert_eq!(args.len(), 1);
    }

    #[test]
    fn diff_is_resolved() {
        // diff(x^2, x) is differentiated during parsing; no derivative node remains.
        let e = parse("diff(x^2, x)");
        fn walk(e: ExprRef<'_, Complex<f64>, 2>) {
            match e.kind() {
                ExprKind::UnaryOperator { expr, .. } => walk(expr),
                ExprKind::BinaryOperator { left, right, .. } => { walk(left); walk(right); }
                ExprKind::FunctionCall { args, .. } | ExprKind::UserFunctionCall { args, .. } => args.into_iter().for_each(walk),
                _ => (),
            }
        }
        walk(e.view()); // must not panic
    }

    #[test]
    fn to_expr_copies_subtree() {
        let e = parse("sin(x) + y");
        let ExprKind::BinaryOperator { left, .. } = e.kind() else { panic!("expected Add") };
        let sub = left.to_expr();
        assert!(matches!(sub.kind(), ExprKind::FunctionCall { kind: FunctionKind::Sin, .. }));
    }

    #[test]
    fn simplify_matches_compile_pipeline() {
        for formula in ["2 - -x", "3*x^2 + 2*x - 5", "x / y", "sin(x)^2 + cos(x)^2", "(x + y)^2"] {
            let builder = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"]);
            let simplified = builder.parse().unwrap().simplify();
            assert!(simplified.root.structurally_eq(&builder.build_astnode().unwrap()), "{formula}");
        }
    }

    #[test]
    fn simplify_rewrites_division_and_folds_constants() {
        // 6 / x => 6 * x^-1
        let e = parse("6 / x").simplify();
        let ExprKind::BinaryOperator { kind: BinaryOperatorKind::Mul, left, right } = e.kind() else {
            panic!("expected Mul");
        };
        assert!(matches!(left.kind(), ExprKind::Number { value } if value.re == 6.0));
        assert!(matches!(right.kind(), ExprKind::FunctionCall { kind: FunctionKind::Powi, .. }));
    }

    fn assert_close(a: Complex<f64>, b: Complex<f64>, formula: &str) {
        assert!((a - b).norm() <= 1e-12 * (1.0 + b.norm()), "{formula}: {a} != {b}");
    }

    #[test]
    fn compile_raw_and_simplified_trees() {
        let points = [[c(0.3, -1.2), c(2.0, 0.5)], [c(-1.5, 0.0), c(0.7, 0.7)]];
        for formula in ["2 - -x", "3*x^2 + 2*x - 5", "x / y", "sin(x) - cos(x)", "-x^2 * y", "(x + y)^3"] {
            let builder = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"]);
            let expected = builder.compile().unwrap();
            let raw = builder.parse().unwrap().compile();
            let simplified = builder.parse().unwrap().simplify().compile();
            for p in &points {
                assert_close(raw.eval(p), expected.eval(p), formula);
                assert_eq!(simplified.eval(p), expected.eval(p), "{formula}");
            }
        }
    }

    #[test]
    fn compile_subtrees_sum_to_whole() {
        let expr = parse("x^2 - 3*y + sin(x*y)").simplify();
        fn terms<'a>(e: ExprRef<'a, Complex<f64>, 2>, out: &mut Vec<ExprRef<'a, Complex<f64>, 2>>) {
            match e.kind() {
                ExprKind::BinaryOperator { kind: BinaryOperatorKind::Add, left, right } => {
                    terms(left, out);
                    terms(right, out);
                }
                _ => out.push(e),
            }
        }
        let mut parts = Vec::new();
        terms(expr.view(), &mut parts);
        assert_eq!(parts.len(), 3);

        let p = [c(1.1, 0.2), c(-0.4, 0.9)];
        let sum: Complex<f64> = parts.iter().map(|t| t.to_expr().compile().eval(&p)).sum();
        assert_close(sum, expr.compile().eval(&p), "sum of terms");
    }

    #[test]
    fn display_examples() {
        let cases = [
            ("x+y*2", "x + y*2"),
            ("(x+y)*2", "(x + y)*2"),
            ("x-(y-1)", "x - (y - 1)"),
            ("x/(y*2)", "x/(y*2)"),
            ("-x^2", "-x^2"),
            ("(-x)^2", "(-x)^2"),
            ("x^y^2", "x^y^2"),
            ("(x^y)^2", "(x^y)^2"),
            ("x^-1", "x^(-1)"),
            ("x*-y", "x*(-y)"),
            ("-(-x)", "-(-x)"),
            ("-(x*y)", "-(x*y)"),
            ("2i*x", "2i*x"),
            ("sin(x)^2 + pow(x, y)", "sin(x)^2 + pow(x, y)"),
        ];
        for (input, expected) in cases {
            assert_eq!(parse(input).to_string(), expected, "{input}");
        }
    }

    #[test]
    fn display_numbers() {
        let cases = [
            (c(-3.0, 0.0), "-3*x", "-3e0*x", "-3E0*x"),
            (c(0.0, -2.0), "-2i*x", "-2e0i*x", "-2E0i*x"),
            (c(1.5, 2.0), "(1.5+2i)*x", "(1.5e0+2e0i)*x", "(1.5E0+2E0i)*x"),
            (c(1.0, -2.0), "(1-2i)*x", "(1e0-2e0i)*x", "(1E0-2E0i)*x"),
        ];

        for (value, display, lower_exp, upper_exp) in cases {
            let expr = Builder::<Complex<f64>, 1>::new("a*x", ["x"])
                .with_constants([("a", value)])
                .parse()
                .unwrap();

            assert_eq!(format!("{expr}"), display);
            assert_eq!(format!("{expr:e}"), lower_exp);
            assert_eq!(format!("{expr:E}"), upper_exp);
        }
    }

    #[test]
    fn display_simplified_tree() {
        assert_eq!(parse("1 - x^2").simplify().to_string(), "-1*powi(x, 2) + 1");
    }

    #[test]
    fn display_user_function() {
        let double = UserFn::<Complex<f64>>::new("double", |[v]| v * 2.0);
        let e = Builder::new("double(x + 1)", ["x"]).with_user_functions([double]).parse().unwrap();
        assert_eq!(e.to_string(), "double(x + 1)");
    }

    #[test]
    fn display_round_trips_to_same_tree() {
        let formulas = [
            "x + y - 3", "x - (y - 3)", "x*y/2", "x/(y/2)", "-x^2*y", "(-x)^y", "x^y^2", "(x^y)^2",
            "x^-y", "2 - -x", "--x", "+x", "-(x + y)", "sin(x - y)^-2", "pow(x, 2)*exp(-y)",
            "3.25e-3*x + 1e20", "2i*x + (1+2i)", "PI*x - E",
        ];
        for formula in formulas {
            let expr = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"]).parse().unwrap();
            let printed = expr.to_string();
            let reparsed = Builder::<Complex<f64>, 2>::new(&printed, ["x", "y"]).parse().unwrap();
            assert!(reparsed.root.structurally_eq(&expr.root), "{formula} -> {printed}");
        }
    }

    #[test]
    fn display_round_trips_to_same_value() {
        let formulas = [
            "x + y - 3", "x/(y/2)", "-x^2*y", "x^-y", "2 - -x", "-(x + y)", "sin(x - y)^-2",
            "2i*x + (1+2i)", "a*x + b", "(a + x)^b", "x - a*y", "y^a",
        ];
        let constants = [("a", c(-2.0, 0.0)), ("b", c(1.0, -0.5))];
        let p = [c(0.7, -0.3), c(-1.2, 0.4)];
        for formula in formulas {
            let builder = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"]).with_constants(constants);
            for expr in [builder.parse().unwrap(), builder.parse().unwrap().simplify()] {
                let printed = expr.to_string();
                let reparsed = Builder::<Complex<f64>, 2>::new(&printed, ["x", "y"])
                    .parse()
                    .unwrap_or_else(|e| panic!("{formula} -> {printed}: {e:?}"));
                assert_close(reparsed.compile().eval(&p), expr.compile().eval(&p), &printed);
            }
        }
    }

    #[test]
    fn differentiate_matches_compile_with_derivative() {
        let points = [[c(0.3, -1.2), c(2.0, 0.5)], [c(-1.5, 0.2), c(0.7, 0.7)]];
        for formula in ["x^3 + x*y", "sin(x*y) / x", "exp(-x^2) * y", "sqrt(x + y)", "pow(x, y)"] {
            let builder = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"]);
            for (index, name) in ["x", "y"].into_iter().enumerate() {
                let (_, expected) = builder.compile_with_derivative(name).unwrap();
                let simplified = builder.parse().unwrap().simplify().differentiate(index).unwrap().simplify().compile();
                let raw = builder.parse().unwrap().differentiate(index).unwrap().compile();
                for p in &points {
                    assert_eq!(simplified.eval(p), expected.eval(p), "{formula} by {name}");
                    assert_close(raw.eval(p), expected.eval(p), formula);
                }
            }
        }
    }

    #[test]
    fn differentiate_keeps_argument_names() {
        let d = parse("x*y").differentiate(1).unwrap();
        assert_eq!(d.arg_names(), &["x".to_string(), "y".to_string()]);
    }

    #[test]
    fn differentiate_errors() {
        assert_eq!(parse("x").differentiate(2).unwrap_err(), ParseError::ArgumentIndexOutOfRange { index: 2, arity: 2 });
        assert!(parse("abs(x)").differentiate(0).is_err());
    }

    #[test]
    fn structurally_eq_compares_trees() {
        let a = parse("sin(x*y) + 2");
        let b = parse("sin( x * y )+2");
        assert!(a.structurally_eq(&b));
        assert!(!a.structurally_eq(&parse("sin(y*x) + 2")));
        assert!(!a.structurally_eq(&parse("sin(x*y) + 3")));
        assert!(!parse("x").structurally_eq(&parse("y")));

        // Subtrees at different positions of the same formula.
        let e = parse("(x - 1)^2 + 3*(x - 1)");
        let ExprKind::BinaryOperator { left, right, .. } = e.kind() else { panic!("expected Add") };
        let ExprKind::BinaryOperator { left: base, .. } = left.kind() else { panic!("expected Pow") };
        let ExprKind::BinaryOperator { right: factor, .. } = right.kind() else { panic!("expected Mul") };
        assert!(base.structurally_eq(factor));
        assert!(!left.structurally_eq(right));
    }

    #[test]
    fn structurally_eq_after_simplify() {
        assert!(!parse("x - y").structurally_eq(&parse("x + -1*y")));
        assert!(parse("x - y").simplify().structurally_eq(&parse("x + -1*y").simplify()));
    }

    #[test]
    fn contains_arg_checks_subtrees() {
        let e = parse("x*y + sin(y) + 2");
        assert!(e.contains_arg(0));
        assert!(e.contains_arg(1));
        assert!(!e.contains_arg(2));

        let ExprKind::BinaryOperator { left, right: constant, .. } = e.kind() else { panic!("expected Add") };
        let ExprKind::BinaryOperator { left: xy, right: sin_y, .. } = left.kind() else { panic!("expected Add") };
        assert!(xy.contains_arg(0) && xy.contains_arg(1));
        assert!(!sin_y.contains_arg(0) && sin_y.contains_arg(1));
        assert!(!constant.contains_arg(0) && !constant.contains_arg(1));
    }

    #[test]
    fn contains_arg_follows_simplification() {
        let e = parse("y + x - x");
        assert!(e.contains_arg(0));
        assert!(!e.simplify().contains_arg(0));
    }

    #[test]
    fn parse_error_is_reported() {
        assert!(Builder::<Complex<f64>, 1>::new("x +", ["x"]).parse().is_err());
        assert!(Builder::<Complex<f64>, 1>::new("unknown(x)", ["x"]).parse().is_err());
    }
}
