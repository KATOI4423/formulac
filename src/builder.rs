//! [`Builder`] parses a formula and compiles it into a [`CompiledFormula`],
//! which is evaluated with a reusable [`Scratch`] buffer.

use std::str::FromStr;
use std::sync::Arc;

use crate::astnode::AstNode;
use crate::astnode::compile::{
    Instruction,
    Program,
};
use crate::core::{
    ComplexNum,
};
use crate::constants::{
    BUILTIN_CONSTANT_NAMES,
    Constants,
};
use crate::err::ParseError;
use crate::expr::Expr;
use crate::functions::{
    FunctionKind,
    UserFn,
};
use crate::lexer;
use crate::operators;
use crate::token::{
    UserFnTable,
};

/// The default limit on how deeply a formula can be nested; see [`Builder::with_max_depth`].
pub const DEFAULT_MAX_DEPTH: usize = 128;

#[derive(Debug, Clone)]
/// Configures and compiles a mathematical expression.
///
/// A `Builder` stores the expression text, the names of its arguments,
/// user-provided constants, and user-defined functions. The configuration is
/// read by [`Builder::compile`] or one of the derivative compilation
/// methods to produce a reusable [`CompiledFormula`], and the builder can be
/// compiled again or changed afterwards.
///
/// `N` is the number of arguments accepted by the resulting compiled formula.
/// Argument values are supplied to [`CompiledFormula::eval`] in the same order
/// as the `arg_names` passed to [`Builder::new`].
///
/// # Type Parameters
///
/// * `T` - The value type of the formula, such as `num_complex::Complex<f64>`;
///   see [`ComplexNum`].
/// * `N` - The number of named arguments in the formula.
pub struct Builder<T: ComplexNum, const N: usize>
{
    formula: String,
    args: [String; N],
    constants: Constants<T>,
    usrs: UserFnTable<T>,
    max_depth: usize,
}

impl<T: ComplexNum, const N: usize> Builder<T, N>
{
    /// Creates a new `Builder` instance with the given formula and argument names.
    ///
    /// This is the starting point for building a compiled mathematical expression.
    /// You can chain methods like `with_constants` and `with_user_functions`
    /// to configure the builder before calling `compile`.
    ///
    /// # Parameters
    /// - `formula`: the mathematical expression to compile.
    /// - `arg_names`: the argument names. Their order is the order of the values
    ///   passed to [`CompiledFormula::eval`].
    ///
    /// # Returns
    /// A new `Builder` instance with default constants and user-defined functions.
    ///
    /// # Examples
    /// ```rust
    /// use formulac::builder::Builder;
    /// use num_complex::Complex;
    ///
    /// let builder = Builder::new("x + 1", ["x"]);
    /// let func = builder.compile()
    ///     .expect("Failed to compile 'x + 1'");
    /// println!("{} + 1 = {}", 3, func.eval(&[Complex::new(3.0, 0.0)]));
    /// ```
    pub fn new(formula: &str, arg_names: [&str; N]) -> Self
    {
        Self {
            formula: formula.to_string(),
            args: arg_names.map(|arg| arg.to_string()),
            constants: Constants::default(),
            usrs: UserFnTable::new(),
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }

    /// Adds named constants, which the formula can refer to by name.
    ///
    /// A constant named like a built-in constant (such as `E`) replaces it, and
    /// calling this again adds to the constants given earlier, replacing those
    /// of the same name. An argument hides a constant of the same name.
    ///
    /// # Parameters
    /// - `constants`: pairs of a name and a value.
    ///
    /// # Returns
    /// The `Builder` instance with the updated constants, allowing method chaining.
    ///
    /// # Examples
    /// ```rust
    /// use formulac::builder::Builder;
    /// use num_complex::Complex;
    ///
    /// let builder = Builder::<num_complex::Complex<f64>, _>::new("a + x", ["x"])
    ///     .with_constants([
    ///         ("a", Complex::new(1.0, 0.0)),
    ///         ("b", Complex::new(-1.0, 2.5))
    ///     ]);
    /// ```
    pub fn with_constants<I, S, V>(mut self, constants: I) -> Self
    where
        I: IntoIterator<Item = (S, V)>,
        String: From<S>,
        T: From<V>,
    {
        for (key, value) in constants {
            self.constants.insert(key, value);
        }
        self
    }

    /// Adds user-defined functions, which the formula can call by name.
    ///
    /// Calling this again adds to the functions given earlier; a function with
    /// the same name as an earlier one replaces it. A function named like an
    /// argument, a constant or a built-in function could never be called, so
    /// [`parse`](Self::parse) and [`compile`](Self::compile) reject it with
    /// [`ParseError::NameConflict`].
    ///
    /// # Parameters
    /// - `user_functions`: the functions to add.
    ///
    /// # Returns
    /// The `Builder` instance with the updated user-defined functions, allowing method chaining.
    ///
    /// # Examples
    /// ```rust
    /// use formulac::builder::Builder;
    /// use formulac::functions::UserFn;
    /// use num_complex::Complex;
    ///
    /// let func = UserFn::<Complex<f64>>::new("double", |[x]| x * Complex::new(2.0, 0.0));
    ///
    /// let builder = Builder::<Complex<f64>, _>::new("double(x)", ["x"])
    ///     .with_user_functions([func]);
    /// ```
    pub fn with_user_functions<I>(mut self, user_functions: I) -> Self
    where
        I: IntoIterator<Item = UserFn<T>>,
    {
        for func in user_functions.into_iter() {
            self.usrs.insert(func.name().into(), func);
        }
        self
    }

    /// Sets how deeply the formula can be nested. The default is [`DEFAULT_MAX_DEPTH`].
    ///
    /// Parsing, simplifying, differentiating and compiling are recursive, so a
    /// formula nested too deeply would overflow the thread's stack, which aborts
    /// the process. A formula deeper than the limit is rejected with
    /// [`ParseError::TooDeep`] instead.
    ///
    /// The depth is the number of nodes on the longest path from the top of the
    /// formula to a number or an argument: `x` is 1 level deep, `sin(x)` 2 and
    /// `x + y * z` 3. A chain of the same operator nests too, so `x + x + x`
    /// is 3 levels deep. A derivative taken with `diff` in the formula takes the
    /// place of `diff(...)` and counts with its own depth, which can be greater
    /// than that of the expression; each order of a derivative is checked.
    ///
    /// The default leaves room for compiling with a derivative on a 2 MiB thread
    /// stack (the default for spawned threads), also in a debug build. Raise it
    /// only when the formula runs on a thread with a larger stack: differentiating
    /// can take about 10 KiB of stack per level in a debug build, less in a release
    /// build, depending on `T`.
    ///
    /// # Example
    /// ```rust
    /// use formulac::{Builder, err::ParseError};
    /// use num_complex::Complex;
    ///
    /// let formula = vec!["x"; 200].join(" + ");
    /// let builder = Builder::<Complex<f64>, 1>::new(&formula, ["x"]);
    /// assert!(matches!(builder.compile(), Err(ParseError::TooDeep { .. })));
    /// assert!(builder.with_max_depth(200).compile().is_ok());
    /// ```
    pub fn with_max_depth(mut self, max_depth: usize) -> Self
    {
        self.max_depth = max_depth;
        self
    }

    /// Returns the names of the constants the formula can use: the built-in
    /// constants, then those given to [`with_constants`](Self::with_constants)
    /// in name order (a name that replaces a built-in constant is listed once).
    ///
    /// The imaginary unit `i` is a numeric literal, not a constant, so it is not
    /// listed (see [`IMAGINARY_UNIT`](crate::lexer::IMAGINARY_UNIT)).
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use num_complex::Complex;
    ///
    /// let builder = Builder::<Complex<f64>, 1>::new("a * z", ["z"])
    ///     .with_constants([("a", Complex::new(2.0, 0.0))]);
    /// let names: Vec<&str> = builder.constant_names().collect();
    /// assert!(names.contains(&"PI"));
    /// assert_eq!(names.last(), Some(&"a"));
    /// ```
    pub fn constant_names(&self) -> impl Iterator<Item = &str>
    {
        let mut user: Vec<&str> = self.constants.keys()
            .filter(|name| !BUILTIN_CONSTANT_NAMES.contains(name))
            .collect();
        user.sort_unstable();
        BUILTIN_CONSTANT_NAMES.iter().copied().chain(user)
    }

    /// Returns the names of the functions the formula can call: the built-in
    /// functions, then those given to [`with_user_functions`](Self::with_user_functions)
    /// in name order.
    ///
    /// `diff` is an operator, not a function, so it is not listed (see
    /// [`DIFFERENTIAL_OPERATOR_STR`](crate::operators::DIFFERENTIAL_OPERATOR_STR)).
    ///
    /// # Example
    /// ```rust
    /// use formulac::{Builder, UserFn};
    /// use num_complex::Complex;
    ///
    /// let double = UserFn::<Complex<f64>>::new("double", |[x]| x + x);
    /// let builder = Builder::<Complex<f64>, 1>::new("double(z)", ["z"])
    ///     .with_user_functions([double]);
    /// let names: Vec<&str> = builder.function_names().collect();
    /// assert!(names.contains(&"sin"));
    /// assert_eq!(names.last(), Some(&"double"));
    /// ```
    pub fn function_names(&self) -> impl Iterator<Item = &str>
    {
        let mut user: Vec<&str> = self.usrs.keys().map(String::as_str).collect();
        user.sort_unstable();
        FunctionKind::symbols().iter().copied().chain(user)
    }

    fn build_tokens(&self) -> Result<Program<T>, ParseError>
    {
        let tokens = self.build_astnode()?
            .compile();
        Ok(tokens)
    }

    fn parse_astnode(&self) -> Result<AstNode<T>, ParseError>
    {
        self.check_names()?;
        let lexemes = lexer::from(&self.formula);
        let args: Vec<&str> = self.args.iter().map(|arg| arg.as_str()).collect();
        AstNode::parse(&lexemes, &args, &self.constants, &self.usrs, self.max_depth)
            .map_err(|e| match e {
                // The parser knows only the span of the order; take its text from the formula.
                ParseError::InvalidDerivativeOrder { span, .. } => ParseError::InvalidDerivativeOrder {
                    span,
                    order: self.formula.get(span.start()..span.end()).unwrap_or_default().to_string(),
                },
                e => e,
            })
    }

    /// Rejects names that could never be used in the formula.
    ///
    /// A name is looked up as a numeric literal (including `i`), `diff`, an
    /// argument, a constant, a built-in function and then a user-defined
    /// function, so a name that an earlier rule always takes is unusable. An
    /// argument may still hide a constant, and a constant given to
    /// [`with_constants`](Self::with_constants) may replace a built-in one.
    fn check_names(&self) -> Result<(), ParseError>
    {
        fn reserved(name: &str) -> Option<&'static str> {
            if name.chars().eq([lexer::IMAGINARY_UNIT]) {
                Some("'i' is the imaginary unit")
            } else if name == operators::DIFFERENTIAL_OPERATOR_STR {
                Some("'diff' is the differential operator")
            } else {
                None
            }
        }
        let conflict = |name: &str, reason: String| Err(ParseError::NameConflict { name: name.to_string(), reason });

        for (i, arg) in self.args.iter().enumerate() {
            if self.args[..i].contains(arg) {
                return conflict(arg, "it is given as an argument name more than once".into());
            }
            if let Some(why) = reserved(arg) {
                return conflict(arg, format!("{why}, so it cannot be an argument name"));
            }
        }

        let mut constants: Vec<&str> = self.constants.keys().collect();
        constants.sort_unstable();
        for name in constants {
            if let Some(why) = reserved(name) {
                return conflict(name, format!("{why}, so it cannot be a constant name"));
            }
        }

        let mut functions: Vec<&str> = self.usrs.keys().map(String::as_str).collect();
        functions.sort_unstable();
        for name in functions {
            let why = reserved(name).map(str::to_string)
                .or_else(|| self.args.iter().any(|a| a == name).then(|| "an argument has the same name".into()))
                .or_else(|| self.constants.get(name).is_some().then(|| "a constant has the same name".into()))
                .or_else(|| FunctionKind::from_str(name).is_ok().then(|| "a built-in function has the same name".into()));
            if let Some(why) = why {
                return conflict(name, format!("the user-defined function would never be called: {why}"));
            }
        }
        Ok(())
    }

    pub(crate) fn build_astnode(&self) -> Result<AstNode<T>, ParseError>
    {
        Ok(self.parse_astnode()?.simplify())
    }

    /// Parses the formula into an expression tree, without simplifying it.
    ///
    /// The tree follows the formula as written: operator precedence and
    /// parentheses are resolved, named constants are replaced by their values,
    /// and `diff(...)` is differentiated. No other rewriting is done, so
    /// `x - y` stays a subtraction and `2^3` stays a power.
    ///
    /// Inspect the result with [`Expr::kind`] and [`ExprRef::kind`](crate::expr::ExprRef::kind).
    ///
    /// # Errors
    /// Returns a [`ParseError`] if the formula is invalid, in the same cases as
    /// [`compile`](Self::compile).
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use formulac::expr::ExprKind;
    /// use formulac::operators::{BinaryOperatorKind, UnaryOperatorKind};
    /// use num_complex::Complex;
    ///
    /// let expr = Builder::<Complex<f64>, 1>::new("2 - -z", ["z"]).parse().unwrap();
    ///
    /// // 2 - (-z)
    /// let ExprKind::BinaryOperator { kind: BinaryOperatorKind::Sub, right, .. } = expr.kind() else {
    ///     panic!("expected a subtraction");
    /// };
    /// assert!(matches!(
    ///     right.kind(),
    ///     ExprKind::UnaryOperator { kind: UnaryOperatorKind::Negative, .. }
    /// ));
    /// ```
    pub fn parse(&self) -> Result<Expr<T, N>, ParseError>
    {
        Ok(Expr::new(self.parse_astnode()?, self.args.clone()))
    }

    /// Compiles a mathematical expression into an executable structure.
    ///
    /// This function parses a formula string into an abstract syntax tree (AST),
    /// simplifies it, and then compiles it into a list of stack operations
    /// (in Reverse Polish Notation). The result is returned as a structure that
    /// can be called multiple times with different argument values without
    /// re-parsing the formula with `eval()`.
    ///
    /// # Errors
    /// Returns a [`ParseError`] if the formula cannot be parsed, if a name given to
    /// the builder could never be used ([`ParseError::NameConflict`]), or if a
    /// `diff(...)` in the formula cannot be differentiated.
    ///
    /// # Panics
    /// If a user-defined function panics when it is called with constant
    /// arguments while simplifying (see [`UserFn`]).
    ///
    /// # Example
    /// ```rust
    /// use num_complex::Complex;
    /// use formulac::builder::Builder;
    ///
    /// let expr = Builder::new("sin(z) + a * cos(z)", ["z"])
    ///     .with_constants([("a", Complex::new(3.0, 2.0))])
    ///     .compile()
    ///     .expect("Failed to compile formula");
    ///
    /// let result = expr.eval(&[Complex::new(1.0, 2.0)]);
    /// println!("Result = {}", result);
    /// ```
    ///
    /// # Notes
    /// - This function does not evaluate immediately; instead, it produces
    ///   a reusable compiled structure for efficient repeated evaluation.
    pub fn compile(&self) -> Result<CompiledFormula<T, N>, ParseError>
    {
        let program = self.build_tokens()?;

        Ok(CompiledFormula::from_program(program))
    }

    fn get_argument_index(&self, variable: impl AsRef<str>) -> Option<usize>
    {
        self.args.iter().enumerate()
            .find(|(_, str)| *str == variable.as_ref())
            .map(|(i, _)| i)
    }

    /// Compiles the expression and its symbolic derivative with respect to a named argument.
    ///
    /// This returns a tuple containing:
    /// 1. the compiled original expression, and
    /// 2. the compiled derivative with respect to `variable`.
    ///
    /// The derivative is generated by differentiating the AST before compilation,
    /// so both structures are produced from the same parsed expression.
    ///
    /// # Parameters
    ///
    /// - `variable`: the argument name to differentiate by.
    ///
    /// # Returns
    ///
    /// Returns `Ok((expression, derivative))` on success.
    ///
    /// # Errors
    ///
    /// Returns [`ParseError::UnknownArgument`] if `variable` is not an argument
    /// name, and otherwise any error of [`compile`](Self::compile) or of the
    /// differentiation (such as [`ParseError::DerivativeUndefined`]).
    ///
    /// # Example
    ///
    /// ```rust
    /// use formulac::builder::Builder;
    /// use num_complex::Complex;
    ///
    /// let (f, df) = Builder::new("sin(x) + y", ["x", "y"])
    ///     .compile_with_derivative("x")
    ///     .unwrap();
    ///
    /// let x = Complex::new(1.0, -1.0);
    /// let y = Complex::new(2.0, 0.0);
    ///
    /// assert_eq!(f.eval(&[x, y]), x.sin() + y);
    /// assert_eq!(df.eval(&[x, y]), x.cos());
    /// ```
    pub fn compile_with_derivative(&self, variable: impl AsRef<str>)
    -> Result<
        (CompiledFormula<T, N>, CompiledFormula<T, N>),
        ParseError,
    >
    {
        let variable = variable.as_ref();
        let idx = self.get_argument_index(variable)
            .ok_or_else(|| ParseError::UnknownArgument { name: variable.to_string() })?;

        let astnode = self.build_astnode()?;
        let program = astnode.clone().compile();
        let derive_program = astnode.differentiate(idx)?.simplify().compile();

        Ok((CompiledFormula::from_program(program), CompiledFormula::from_program(derive_program)))
    }

    /// Compiles the expression and its derivative into one program, which gives
    /// both values in one evaluation: `[f, df]`.
    ///
    /// The values are the same as those of the two formulas returned by
    /// [`compile_with_derivative`](Self::compile_with_derivative). A subexpression
    /// that occurs in both, such as `exp(z)` in `exp(z) - z` and its derivative
    /// `exp(z) - 1`, is evaluated once, and so are `sin(u)` in one and `cos(u)`
    /// in the other (together with [`ComplexNum::sin_cos`]). This suits Newton's
    /// method, which needs both values at every step.
    ///
    /// # Errors
    ///
    /// The same as [`compile_with_derivative`](Self::compile_with_derivative).
    ///
    /// # Example
    ///
    /// ```rust
    /// use formulac::Builder;
    /// use num_complex::Complex;
    ///
    /// let newton = Builder::<Complex<f64>, 1>::new("sin(z) - z / 2", ["z"])
    ///     .compile_with_derivative_fused("z")
    ///     .unwrap();
    /// let mut scratch = newton.new_scratch();
    ///
    /// let mut z = Complex::new(2.0, 0.5);
    /// for _ in 0..20 {
    ///     let [f, df] = newton.eval_with_scratch(&[z], &mut scratch);
    ///     z = z - f / df;
    /// }
    /// assert!((z.sin() - z / 2.0).norm() < 1e-12);
    /// ```
    pub fn compile_with_derivative_fused(&self, variable: impl AsRef<str>)
    -> Result<CompiledFormulas<T, N, 2>, ParseError>
    {
        let variable = variable.as_ref();
        let idx = self.get_argument_index(variable)
            .ok_or_else(|| ParseError::UnknownArgument { name: variable.to_string() })?;

        let astnode = self.build_astnode()?;
        let derivative = astnode.clone().differentiate(idx)?.simplify();
        Ok(CompiledFormulas::from_program(AstNode::compile_all(vec![astnode, derivative])))
    }

    /// Compiles the original expression together with all partial derivatives.
    ///
    /// The returned tuple contains:
    /// 1. the compiled original expression, and
    /// 2. a vector of compiled partial derivatives in the same order as `arg_names`.
    ///
    /// # Returns
    ///
    /// Returns `Ok((expression, partials))` on success.
    ///
    /// # Errors
    ///
    /// Returns `ParseError` if parsing, simplification, compilation,
    /// or differentiation fails for any argument.
    ///
    /// # Example
    ///
    /// ```rust
    /// use formulac::builder::Builder;
    /// use num_complex::Complex;
    ///
    /// let (f, partials) = Builder::new("x * y + z", ["x", "y", "z"])
    ///     .compile_with_all_partials()
    ///     .unwrap();
    ///
    /// let x = Complex::new(1.0, -1.0);
    /// let y = Complex::new(2.0, 0.0);
    /// let z = Complex::new(3.0, 2.0);
    ///
    /// let df_dx = &partials[0]; // ∂/∂x
    /// let df_dy = &partials[1]; // ∂/∂y
    /// let df_dz = &partials[2]; // ∂/∂z
    ///
    /// assert_eq!(f.eval(&[x, y, z]), x * y + z);
    /// assert_eq!(df_dx.eval(&[x, y, z]), y);
    /// assert_eq!(df_dy.eval(&[x, y, z]), x);
    /// assert_eq!(df_dz.eval(&[x, y, z]), Complex::new(1.0, 0.0));
    /// ```
    pub fn compile_with_all_partials(
        &self,
    ) -> Result<(
        CompiledFormula<T, N>,
        Vec<CompiledFormula<T, N>>,
    ), ParseError>
    {
        let astnode = self.build_astnode()?;
        let original_program = astnode.clone().compile();

        let partials = (0..N)
            .map(|idx| {
                let derived_program = astnode.clone().differentiate(idx)?.simplify().compile();
                Ok(CompiledFormula::from_program(derived_program))
            })
            .collect::<Result<Vec<_>, ParseError>>()?;

        Ok((CompiledFormula::from_program(original_program), partials))
    }
}

/// Reusable working buffer for [`CompiledFormula::eval_with_scratch`].
///
/// Evaluating a formula uses a stack of intermediate values, and keeps the value
/// of a subexpression that occurs more than once for its later occurrences.
/// Passing a `Scratch` lets repeated evaluations reuse these buffers instead of
/// allocating new ones on every call.
///
/// # Usage
/// - Use **one `Scratch` per thread.** It is mutable state and is taken as `&mut`,
///   so one instance cannot be used from two threads at once. It is [`Send`] when
///   `T: Send`, so moving it to another thread is fine.
/// - Its contents are discarded at the start of every evaluation. No reset is
///   needed, and one `Scratch` may be used with different formulas (it grows on
///   demand).
///
/// Create one with [`CompiledFormula::new_scratch`], which sizes it for that formula,
/// or with [`Scratch::new`] before any formula is known (for example one per worker
/// thread); it then grows on the first evaluation.
#[derive(Debug, Clone)]
pub struct Scratch<T: ComplexNum> {
    stack: Vec<T>,
    /// Values of repeated subexpressions, kept for their later occurrences.
    slots: Vec<T>,
}

impl<T: ComplexNum> Scratch<T> {
    /// Creates an empty scratch buffer. It does not allocate until it is used.
    pub fn new() -> Self {
        Self { stack: Vec::new(), slots: Vec::new() }
    }

    /// Creates a scratch buffer with room for `capacity` intermediate values.
    ///
    /// A buffer that is too small is safe: it grows on demand during evaluation.
    /// Prefer [`CompiledFormula::new_scratch`] to get the right size automatically.
    pub fn with_capacity(capacity: usize) -> Self {
        Self { stack: Vec::with_capacity(capacity), slots: Vec::new() }
    }

    fn for_program(program: &Program<T>) -> Self {
        Self {
            stack: Vec::with_capacity(program.stack_size()),
            slots: Vec::with_capacity(program.slot_count()),
        }
    }

    /// Runs `program`, leaving its results on the stack.
    fn run<const N: usize>(&mut self, program: &Program<T>, args: &[T; N]) {
        // Clear first: after a panic in a user function the stack may still hold values.
        self.stack.clear();
        self.slots.clear();
        self.stack.reserve(program.stack_size());
        self.slots.reserve(program.slot_count());

        let stack = &mut self.stack;
        for instruction in program.code() {
            match instruction {
                Instruction::Constant(value) => stack.push(value.clone()),
                Instruction::Argument(index) => stack.push(args[*index].clone()),
                Instruction::UnaryOperator(kind) => {
                    let expr = stack.pop().unwrap();
                    stack.push(kind.apply(expr));
                },
                Instruction::BinaryOperator(kind) => {
                    let r = stack.pop().unwrap();
                    let l = stack.pop().unwrap();
                    stack.push(kind.apply(l, r));
                },
                Instruction::Function(kind) => {
                    kind.apply_stack(stack);
                },
                Instruction::SinCos { cos_first } => {
                    let x = stack.pop().unwrap();
                    let (sin, cos) = x.sin_cos();
                    if *cos_first {
                        stack.push(cos);
                        stack.push(sin);
                    } else {
                        stack.push(sin);
                        stack.push(cos);
                    }
                },
                Instruction::Swap => {
                    let n = stack.len();
                    stack.swap(n - 1, n - 2);
                },
                Instruction::PowiConst(n) => {
                    let x = stack.pop().unwrap();
                    stack.push(x.powi(*n));
                },
                Instruction::UserFunction(func) => {
                    func.apply_stack(stack);
                },
                // Slots are written in order, so the slot is the next one.
                Instruction::Store(slot) => {
                    debug_assert_eq!(*slot, self.slots.len());
                    self.slots.push(stack.last().unwrap().clone());
                },
                Instruction::Stash(slot) => {
                    debug_assert_eq!(*slot, self.slots.len());
                    self.slots.push(stack.pop().unwrap());
                },
                Instruction::Load(slot) => stack.push(self.slots[*slot].clone()),
            }
        }
    }
}

impl<T: ComplexNum> Default for Scratch<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// A compiled formula, ready for repeated evaluation.
///
/// Created by [`Builder::compile`], [`Builder::compile_with_derivative`] and
/// [`Builder::compile_with_all_partials`]. `N` is the number of arguments given to
/// [`Builder::new`].
///
/// # Evaluation
/// - [`eval`](Self::eval): the simplest form; allocates a working stack per call.
/// - [`eval_with_scratch`](Self::eval_with_scratch): reuses a [`Scratch`], so no
///   stack is allocated per call. Preferred for repeated or multi-threaded use.
///
/// # Sharing and threads
/// A `CompiledFormula` is immutable. Cloning is cheap: clones share the same
/// compiled program through an [`Arc`]. It is `Send + Sync` when `T` is, so one
/// instance can be shared by reference between threads. The only mutable state is
/// the [`Scratch`], of which each thread should own one.
///
/// # Examples
/// ```rust
/// use formulac::Builder;
/// use num_complex::Complex;
///
/// let f = Builder::<Complex<f64>, 1>::new("x * x + 1", ["x"]).compile().unwrap();
///
/// std::thread::scope(|s| {
///     for t in 0..4 {
///         let f = &f;
///         s.spawn(move || {
///             let mut scratch = f.new_scratch(); // one per thread
///             let x = Complex::new(t as f64, 0.0);
///             assert_eq!(f.eval_with_scratch(&[x], &mut scratch), f.eval(&[x]));
///         });
///     }
/// });
/// ```
#[derive(Debug, Clone)]
pub struct CompiledFormula<T: ComplexNum, const N: usize> {
    program: Arc<Program<T>>,
}

impl<T: ComplexNum, const N: usize> CompiledFormula<T, N> {
    pub(crate) fn from_program(program: Program<T>) -> Self {
        Self {
            program: Arc::new(program),
        }
    }

    /// Creates a [`Scratch`] sized for this formula.
    ///
    /// It has room for this formula's maximum stack depth, so the first call to
    /// [`eval_with_scratch`](Self::eval_with_scratch) does not allocate.
    /// Create one per thread.
    pub fn new_scratch(&self) -> Scratch<T> {
        Scratch::for_program(&self.program)
    }

    /// Returns the largest number of values on the stack during an evaluation.
    pub fn stack_size(&self) -> usize {
        self.program.stack_size()
    }

    /// Returns the instructions of the compiled program, to print.
    ///
    /// This shows what an evaluation does; see [`Disassembly`] for the format,
    /// which is not part of the stable API.
    ///
    /// # Example
    /// ```rust
    /// use formulac::Builder;
    /// use num_complex::Complex;
    ///
    /// // x*y occurs twice: it is computed once and kept in a slot.
    /// let f = Builder::<Complex<f64>, 2>::new("sin(x*y) + exp(x*y)", ["x", "y"]).compile().unwrap();
    /// println!("{}", f.disassemble());
    /// assert!(f.disassemble().to_string().contains("load #0"));
    /// ```
    pub fn disassemble(&self) -> Disassembly<'_, T> {
        Disassembly { program: &self.program }
    }

    /// Evaluates the formula for the given arguments.
    ///
    /// A working stack is allocated on every call. When the same formula is evaluated
    /// many times, prefer [`eval_with_scratch`](Self::eval_with_scratch).
    ///
    /// # Parameters
    /// - `args`: argument values, in the order given to [`Builder::new`](crate::builder::Builder::new).
    ///
    /// # Returns
    /// The computed value. No error is returned: domain errors such as division by zero
    /// follow the semantics of `T` (`NaN` / `inf` for `f64`).
    ///
    /// # Panics
    /// Only if a user-defined function or a method of `T` panics; the panic is
    /// propagated unchanged.
    ///
    /// # Examples
    /// ```rust
    /// use formulac::Builder;
    /// use num_complex::Complex;
    ///
    /// let f = Builder::<Complex<f64>, 1>::new("x * x + 1", ["x"]).compile().unwrap();
    /// assert_eq!(f.eval(&[Complex::new(3.0, 0.0)]), Complex::new(10.0, 0.0));
    /// ```
    pub fn eval(&self, args: &[T; N]) -> T {
        self.eval_with_scratch(args, &mut Scratch::for_program(&self.program))
    }

    /// Evaluates the formula, reusing `scratch` as the working stack.
    ///
    /// The result is the same as [`eval`](Self::eval), but no stack is allocated per call
    /// once `scratch` is large enough. This is the preferred form for repeated or
    /// multi-threaded evaluation.
    ///
    /// # Parameters
    /// - `args`: argument values (see [`eval`](Self::eval)).
    /// - `scratch`: working buffer. Its previous contents are discarded at the start of
    ///   every call, so it needs no reset and may be reused across different formulas
    ///   (it grows if necessary). Its contents after the call are unspecified.
    ///
    /// # Threading
    /// A `CompiledFormula` can be shared between threads freely; a [`Scratch`] is mutable
    /// state, so use **one per thread**. `&mut` makes concurrent use of a single
    /// `Scratch` impossible at compile time.
    ///
    /// # Returns
    /// The computed value (see [`eval`](Self::eval) for error semantics).
    ///
    /// # Panics
    /// Only if a user-defined function or a method of `T` panics. The `scratch`
    /// stays usable afterwards.
    ///
    /// # Examples
    /// ```rust
    /// use formulac::Builder;
    /// use num_complex::Complex;
    ///
    /// let f = Builder::<Complex<f64>, 1>::new("x * x + 1", ["x"]).compile().unwrap();
    /// let mut scratch = f.new_scratch();
    /// for i in 0..3 {
    ///     let x = Complex::new(i as f64, 0.0);
    ///     assert_eq!(f.eval_with_scratch(&[x], &mut scratch), f.eval(&[x]));
    /// }
    /// ```
    pub fn eval_with_scratch(&self, args: &[T; N], scratch: &mut Scratch<T>) -> T {
        scratch.run(&self.program, args);
        scratch.stack.pop().unwrap_or_else(|| unreachable!("empty stack at end"))
    }
}

/// `M` formulas of the same `N` arguments compiled into one program, which
/// gives their `M` values in one evaluation.
///
/// A subexpression that occurs in more than one of the formulas is evaluated
/// once. Create one with [`Builder::compile_with_derivative_fused`] or
/// [`Expr::compile_all`]. It is evaluated like a [`CompiledFormula`], and can be
/// shared between threads in the same way.
#[derive(Debug, Clone)]
pub struct CompiledFormulas<T: ComplexNum, const N: usize, const M: usize> {
    program: Arc<Program<T>>,
}

impl<T: ComplexNum, const N: usize, const M: usize> CompiledFormulas<T, N, M> {
    /// `program` must leave `M` values on the stack.
    pub(crate) fn from_program(program: Program<T>) -> Self {
        Self {
            program: Arc::new(program),
        }
    }

    /// Creates a [`Scratch`] sized for these formulas, so that the first call to
    /// [`eval_with_scratch`](Self::eval_with_scratch) does not allocate.
    /// Create one per thread.
    pub fn new_scratch(&self) -> Scratch<T> {
        Scratch::for_program(&self.program)
    }

    /// Evaluates the formulas for the given arguments, and returns their values
    /// in order.
    ///
    /// A working stack is allocated on every call; see
    /// [`CompiledFormula::eval`] for the error semantics and panics.
    pub fn eval(&self, args: &[T; N]) -> [T; M] {
        self.eval_with_scratch(args, &mut Scratch::for_program(&self.program))
    }

    /// Evaluates the formulas, reusing `scratch` as the working stack; see
    /// [`CompiledFormula::eval_with_scratch`].
    pub fn eval_with_scratch(&self, args: &[T; N], scratch: &mut Scratch<T>) -> [T; M] {
        scratch.run(&self.program, args);
        let mut results: [Option<T>; M] = std::array::from_fn(|_| None);
        for result in results.iter_mut().rev() {
            *result = scratch.stack.pop();
        }
        results.map(|result| result.unwrap_or_else(|| unreachable!("too few results")))
    }

    /// Returns the largest number of values on the stack during an evaluation.
    pub fn stack_size(&self) -> usize {
        self.program.stack_size()
    }

    /// Returns the instructions of the program, to print; the values of the
    /// formulas are left on the stack in order. See
    /// [`CompiledFormula::disassemble`].
    pub fn disassemble(&self) -> Disassembly<'_, T> {
        Disassembly { program: &self.program }
    }
}

/// The instructions of a compiled formula, printed one per line by its
/// [`Display`](std::fmt::Display) implementation.
///
/// Returned by [`CompiledFormula::disassemble`] and [`CompiledFormulas::disassemble`].
/// It shows what an evaluation does, for example whether two `sin` and `cos`
/// calls became one `sin_cos`. The instructions and their text are not part of
/// the stable API: they change between versions as the compiler does.
///
/// Each line is the position and one instruction of a stack machine:
///
/// | Text             | What it does                                                        |
/// |------------------|---------------------------------------------------------------------|
/// | `const 2`        | pushes a number                                                     |
/// | `arg 0`          | pushes the argument at this position                                |
/// | `unary -`        | pops a value and pushes the result of the operator                  |
/// | `binary +`       | pops the right, then the left operand, and pushes the result         |
/// | `call sin`       | pops the arguments of a function, the last on top, and pushes its value |
/// | `powi 3`         | pops a value and pushes it to the power of a constant integer       |
/// | `sin_cos`        | pops a value and pushes its sine, then its cosine (`cos_sin`: the other way) |
/// | `swap`           | swaps the two values on top                                         |
/// | `store #0`       | keeps a copy of the value on top in a slot, for later               |
/// | `stash #0`       | pops a value into a slot                                            |
/// | `load #0`        | pushes the value of a slot                                          |
///
/// The values left on the stack at the end are the results.
///
/// # Example
/// ```rust
/// use formulac::Builder;
/// use num_complex::Complex;
///
/// let f = Builder::<Complex<f64>, 1>::new("2 * sin(z) + cos(z)", ["z"]).compile().unwrap();
/// // [cos z, sin z] -> [cos z, 2 sin z] -> [2 sin z, cos z] -> [2 sin z + cos z]
/// assert_eq!(f.disassemble().to_string(), "\
/// 0: arg 0
/// 1: cos_sin
/// 2: const 2
/// 3: binary *
/// 4: swap
/// 5: binary +
/// ");
/// ```
pub struct Disassembly<'a, T: ComplexNum> {
    program: &'a Program<T>,
}

impl<T: ComplexNum> std::fmt::Display for Disassembly<'_, T>
where
    T::Real: std::fmt::Display,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let code = self.program.code();
        let width = code.len().saturating_sub(1).to_string().len();
        for (position, instruction) in code.iter().enumerate() {
            write!(f, "{position:>width$}: ")?;
            match instruction {
                Instruction::Constant(value) => {
                    write!(f, "const ")?;
                    crate::expr::ExprRef::<T, 0>::fmt_number(value, f, &|v, f| write!(f, "{v}"))?;
                }
                Instruction::Argument(index) => write!(f, "arg {index}")?,
                Instruction::UnaryOperator(kind) => write!(f, "unary {kind}")?,
                Instruction::BinaryOperator(kind) => write!(f, "binary {kind}")?,
                Instruction::Function(kind) => write!(f, "call {kind}")?,
                Instruction::SinCos { cos_first: false } => write!(f, "sin_cos")?,
                Instruction::SinCos { cos_first: true } => write!(f, "cos_sin")?,
                Instruction::Swap => write!(f, "swap")?,
                Instruction::PowiConst(n) => write!(f, "powi {n}")?,
                Instruction::UserFunction(func) => write!(f, "call {}", func.name())?,
                Instruction::Store(slot) => write!(f, "store #{slot}")?,
                Instruction::Stash(slot) => write!(f, "stash #{slot}")?,
                Instruction::Load(slot) => write!(f, "load #{slot}")?,
            }
            writeln!(f)?;
        }
        Ok(())
    }
}


#[cfg(test)]
mod compile_test {
    use crate::functions::UserFn;
    use crate::operators::BinaryOperatorKind;

    use super::*;
    use approx::assert_abs_diff_eq;
    use num_complex::Complex;

    fn c(re: f64, im: f64) -> Complex<f64> {
        Complex::new(re, im)
    }

    #[test]
    fn test_constant_number() {
        let f = Builder::<Complex<f64>, _>::new("42", [])
            .compile().unwrap();
        let result = f.eval(&[]);
        assert_eq!(result, Complex::new(42.0, 0.0));
    }

    #[test]
    fn test_constant_str() {
        let f = Builder::<Complex<f64>, _>::new("PI", [])
            .compile().unwrap();
        let result = f.eval(&[]);
        assert_eq!(result, Complex::from(std::f64::consts::PI));
    }

    #[test]
    fn test_name_resolution_order() {
        let two = Complex::new(2.0, 0.0);
        // An argument hides a built-in constant of the same name.
        let f = Builder::new("E + 1", ["E"]).compile().unwrap();
        assert_eq!(f.eval(&[two]), Complex::new(3.0, 0.0));

        // An argument hides a user constant of the same name.
        let f = Builder::new("x", ["x"]).with_constants([("x", Complex::new(5.0, 0.0))]).compile().unwrap();
        assert_eq!(f.eval(&[two]), two);

        // A user constant replaces a built-in constant of the same name.
        let f = Builder::<Complex<f64>, 0>::new("E", []).with_constants([("E", Complex::new(5.0, 0.0))]).compile().unwrap();
        assert_eq!(f.eval(&[]), Complex::new(5.0, 0.0));
    }

    #[test]
    fn names_list_built_in_and_user_names() {
        let builder = Builder::<Complex<f64>, 1>::new("z", ["z"])
            .with_constants([("b", c(1.0, 0.0)), ("E", c(2.0, 0.0)), ("a", c(3.0, 0.0))])
            .with_user_functions([UserFn::new("g", |[x]| x), UserFn::new("f", |[x]| x)]);

        let constants: Vec<&str> = builder.constant_names().collect();
        let builtin = crate::constants::BUILTIN_CONSTANT_NAMES;
        assert_eq!(&constants[..builtin.len()], builtin);
        assert_eq!(&constants[builtin.len()..], ["a", "b"]); // "E" is listed once

        let functions: Vec<&str> = builder.function_names().collect();
        let builtin = crate::functions::FunctionKind::symbols();
        assert_eq!(&functions[..builtin.len()], builtin);
        assert_eq!(&functions[builtin.len()..], ["f", "g"]);
    }

    #[test]
    fn test_argument() {
        let f = Builder::new("x", ["x"])
            .compile().unwrap();
        let result = f.eval(&[Complex::new(3.0, 0.0)]);
        assert_eq!(result, Complex::new(3.0, 0.0));
    }

    #[test]
    fn unicode_argument_and_constant_names_work() {
        let f = Builder::new("π * ω", ["ω"])
            .with_constants([("π", std::f64::consts::PI)])
            .compile().unwrap();
        let result = f.eval(&[c(0.5, 0.0)]);
        assert_eq!(result, Complex::new(std::f64::consts::FRAC_PI_2, 0.0));
    }

    #[test]
    fn test_addition() {
        let f = Builder::new("x + y", ["x", "y"])
            .compile().unwrap();
        let x = Complex::new(2.0, 1.0);
        let y = Complex::new(3.0, 5.0);
        let result = f.eval(&[x, y]);
        assert_abs_diff_eq!(result.re, (x + y).re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, (x + y).im, epsilon=1.0e-12);
    }

    #[test]
    fn test_nested_expression() {
        let f = Builder::new("sin(x + 1)", ["x"])
            .compile().unwrap();
        let result = f.eval(&[Complex::new(0.0, 1.0)]);
        let expected = Complex::new(1.0, 1.0).sin();
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    #[test]
    fn test_function_requires_parentheses() {
        // Without '(' the function used to swallow the rest of the expression.
        assert!(Builder::<Complex<f64>, 1>::new("sin z + 1", ["z"]).compile().is_err());

        let f = Builder::<Complex<f64>, 1>::new("sin(z) + 1", ["z"])
            .compile().unwrap();
        let z = Complex::new(1.0, 0.0);
        let result = f.eval(&[z]);
        let expected = z.sin() + 1.0;
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    #[test]
    fn test_binary_operator_precedence() {
        let f = Builder::<Complex<f64>, _>::new("2 + 3 * 4", [])
            .compile().unwrap();
        let result = f.eval(&[]);
        let expected = Complex::from(2.0 + 3.0 * 4.0);
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    #[test]
    fn test_function_with_two_args() {
        let f = Builder::new("pow(a, b)", ["a", "b"])
            .compile().unwrap();
        let a = Complex::new(2.0, 1.0);
        let b = Complex::new(-2.0, 3.0);
        let result = f.eval(&[a, b]);
        let expected = a.powc(b);
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    #[test]
    fn test_differentiate_without_order() {
        let f = Builder::new("diff(x^2, x)", ["x"])
            .compile().unwrap();
        let x = Complex::new(2.0, 1.0);
        let result = f.eval(&[x]);
        let expected: Complex<f64> = 2.0 * x;
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    #[test]
    fn test_differentiate_with_order() {
        let f = Builder::new("diff(x^3, x, 2)", ["x"])
            .compile().unwrap();
        let x = Complex::new(2.0, 1.0);
        let result = f.eval(&[x]);
        let expected: Complex<f64> = 6.0 * x;
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    #[test]
    fn test_differentiate_with_userfn() {
        // Define df(x) = 2*x
        let deriv = UserFn::new("df", |[x]| Complex::new(2.0, 0.0) * x);

        // Define f(x) = x^2
        let func = UserFn::new("f", |[x]| x * x)
            .with_derivative(vec![deriv]).unwrap();

        let expr = Builder::new("diff(f(x), x)", ["x"])
            .with_user_functions([func])
            .compile().unwrap();

        let result = expr.eval(&[Complex::new(3.0, 0.0)]); // evaluates f'(3) = 6
        assert_abs_diff_eq!(result.re, 6.0, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, 0.0, epsilon=1.0e-12);
    }

    #[test]
    fn test_differentiate_with_partial_derivative() {
        // Define a partial derivative w.r.t x: ∂g/∂x = 2*x*y
        let dg_dx = UserFn::new("dgdx", |[x, y]| Complex::new(2.0, 0.0) * x * y);
        // Define a partial derivative w.r.t y: ∂g/∂y = x^2 + 3*y^2
        let dg_dy = UserFn::new("dgdy", |[x, y]| x * x + Complex::new(3.0, 0.0) * y * y);

        // Define g(x, y) = x^2 * y + y^3
        let func = UserFn::new("g", |[x, y]| x * x * y + y * y * y)
            .with_derivative(vec![dg_dx, dg_dy]).unwrap();

        let x = Complex::new(2.0, 0.0);
        let y = Complex::new(3.0, 0.0);

        let expr_dx = Builder::new("diff(g(x, y), x)", ["x", "y"])
            .with_user_functions([func.clone()])
            .compile()
            .unwrap();
        let result_dx = expr_dx.eval(&[x, y]);
        let expect_dx: Complex<f64> = 2.0 * x * y;
        assert_abs_diff_eq!(result_dx.re, expect_dx.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result_dx.im, expect_dx.im, epsilon=1.0e-12);

        let expr_dy = Builder::new("diff(g(x, y), y)", ["x", "y"])
            .with_user_functions([func.clone()])
            .compile().unwrap();
        let result_dy = expr_dy.eval(&[Complex::new(2.0, 0.0), Complex::new(3.0, 0.0)]);
        let expect_dy = x * x + 3.0 * y * y;
        assert_abs_diff_eq!(result_dy.re, expect_dy.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result_dy.im, expect_dy.im, epsilon=1.0e-12);
    }

    #[test]
    fn user_functions_with_the_same_name_are_not_merged() {
        // Derivatives are not registered by name, so two of them may share one.
        let sq = UserFn::new("sq", |[x]| x * x)
            .with_derivative([UserFn::new("d", |[x]| c(2.0, 0.0) * x)]).unwrap();
        let cube = UserFn::new("cube", |[x]| x * x * x)
            .with_derivative([UserFn::new("d", |[x]| c(3.0, 0.0) * x * x)]).unwrap();
        let x = c(2.0, 0.0);

        let (_, df) = Builder::new("sq(x) + cube(x)", ["x"])
            .with_user_functions([sq.clone(), cube.clone()])
            .compile_with_derivative("x").unwrap();
        assert_eq!(df.eval(&[x]), c(16.0, 0.0));

        let f = Builder::new("diff(sq(x), x) - diff(cube(x), x)", ["x"])
            .with_user_functions([sq.clone(), cube.clone()])
            .compile().unwrap();
        assert_eq!(f.eval(&[x]), c(-8.0, 0.0));

        let f = Builder::new("diff(sq(x), x) * diff(cube(x), x)", ["x"])
            .with_user_functions([sq, cube])
            .compile().unwrap();
        assert_eq!(f.eval(&[x]), c(48.0, 0.0));
    }

    #[test]
    fn differentiate_ignores_parts_without_the_variable() {
        // abs, conj and a user function without derivatives cannot be differentiated,
        // but their derivative with respect to an argument they do not use is 0.
        let g = UserFn::new("g", |[y]: [Complex<f64>; 1]| y * y);
        let (x, y) = (c(2.0, 1.0), c(-3.0, 4.0));
        for (formula, expected) in [
            ("diff(abs(y) * x, x)", c(5.0, 0.0)),
            ("diff(x + conj(y), x)", c(1.0, 0.0)),
            ("diff(g(y) * x, x)", y * y),
            ("diff(x + g(y), x)", c(1.0, 0.0)),
            ("diff(abs(2) * x, x)", c(2.0, 0.0)),
        ] {
            let f = Builder::new(formula, ["x", "y"])
                .with_user_functions([g.clone()])
                .compile().unwrap_or_else(|e| panic!("{formula}: {e}"));
            assert_eq!(f.eval(&[x, y]), expected, "{formula}");
        }

        let (_, df) = Builder::new("abs(y) * x", ["x", "y"])
            .compile_with_derivative("x").unwrap();
        assert_eq!(df.eval(&[x, y]), c(5.0, 0.0));

        // Still an error when the variable is used.
        assert!(Builder::<Complex<f64>, 2>::new("diff(abs(x) * y, x)", ["x", "y"]).compile().is_err());
        assert!(Builder::new("diff(g(x), x)", ["x", "y"]).with_user_functions([g]).compile().is_err());
    }

    #[test]
    fn differentiate_powi_uses_the_truncated_exponent() {
        // powi(z, n) evaluates z^trunc(n), so its derivative is trunc(n) * z^(trunc(n)-1).
        let z = c(1.5, 0.5);
        for formula in ["powi(z, 2.5)", "powi(z, 2 + 3i)"] {
            let builder = Builder::new(formula, ["z"]);
            let raw = builder.parse().unwrap().differentiate(0).unwrap();
            assert_eq!(raw.compile().eval(&[z]), 2.0 * z, "{formula}");
            assert_eq!(raw.simplify().compile().eval(&[z]), 2.0 * z, "{formula}");
            let (_, df) = builder.compile_with_derivative("z").unwrap();
            assert_eq!(df.eval(&[z]), 2.0 * z, "{formula}");
        }

        // n - 1 is out of the i32 range for n = i32::MIN.
        let raw = Builder::new("powi(z, -2147483648)", ["z"]).parse().unwrap().differentiate(0).unwrap();
        assert_eq!(raw.compile().eval(&[c(-1.0, 0.0)]), c(2147483648.0, 0.0));
    }

    #[test]
    fn compile_with_all_partials_edge_cases() {
        // No arguments: no partial derivatives.
        let (f, partials) = Builder::<Complex<f64>, 0>::new("2 + 3", []).compile_with_all_partials().unwrap();
        assert_eq!(f.eval(&[]), c(5.0, 0.0));
        assert!(partials.is_empty());

        // An argument that cannot be differentiated makes the whole call fail,
        // but arguments that `abs` does not use are fine on their own.
        assert!(Builder::<Complex<f64>, 2>::new("abs(x) + y", ["x", "y"]).compile_with_all_partials().is_err());
        let (_, df) = Builder::<Complex<f64>, 2>::new("abs(x) + y", ["x", "y"]).compile_with_derivative("y").unwrap();
        assert_eq!(df.eval(&[c(1.0, 0.0), c(2.0, 0.0)]), c(1.0, 0.0));
    }

    #[test]
    fn test_differentiate_undefined() {
        let func = UserFn::<Complex<f64>>::new("f", |[x]| x);
        assert!(Builder::new("diff(f(x), x)", ["x"]).with_user_functions([func]).compile().is_err());
    }

    #[test]
    fn test_structure_lifetime() {
        let a = Complex::new(1.0, 2.0);
        let x = Complex::new(2.0, -1.0);
        let f = {
            let constants = [("a", a)];
            Builder::new("f(x + a)",  ["x"])
                .with_constants(constants)
                .with_user_functions([
                    UserFn::new("f", |[x]: [Complex<f64>; _]| x.conj()),
                ])
                .compile().unwrap()
        };

        let result = f.eval(&[x]);
        let expected = (x + a).conj();
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    #[test]
    fn test_different_args_num() {
        let x = Complex::new(1.0, -1.0);
        let y = Complex::new(2.0, 0.0);

        let func = Builder::new("f(x) + g(x, y)", ["x", "y"])
            .with_user_functions([
                UserFn::new("f", |[x]| x),
                UserFn::new("g", |[x, y]| x + y),
            ])
            .compile()
            .unwrap();

        let result = func.eval(&[x, y]);
        let expected = (x) + (x + y);
        assert_abs_diff_eq!(result.re, expected.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result.im, expected.im, epsilon=1.0e-12);
    }

    fn assert_send_sync<X: Send + Sync>() {}

    #[test]
    fn compiled_formula_and_scratch_are_thread_safe() {
        assert_send_sync::<CompiledFormula<Complex<f64>, 1>>();
        assert_send_sync::<Scratch<Complex<f64>>>();
    }

    #[test]
    fn stack_size_is_the_depth_reached_by_evaluation() {
        for f in ["x", "x + y", "x+y*x-y/(x+1)", "pow(x, y + sin(x*y))",
                  "sin(cos(sin(x)))", "sin(x) + cos(x)", "cos(x) - sin(x)",
                  "sin(x)*y + cos(x)*y", "sin(x*y) - y*cos(x*y)",
                  "diff(x^3 + sin(x*y), x)", "(x+y)*(x-y)*(x+1)*(y+2)",
                  "x^3", "x^3 + y^2 * x", "powi(x, y)", "powi(x + y, 3) * powi(x, y)",
                  "x/y", "x * y / (x + 1)", "1/x", "x*(y*(x*(y*(x + 1))))",
                  "sin(x*y) + exp(x*y) * cos(x*y)", "exp(sin(x)) + exp(cos(x))",
        ] {
            let formula = Builder::<Complex<f64>, 2>::new(f, ["x", "y"]).compile().unwrap();
            let mut scratch = formula.new_scratch();
            let (capacity, slots) = (scratch.stack.capacity(), scratch.slots.capacity());
            assert!(capacity >= formula.program.stack_size(), "formula: {f}");

            // `new_scratch` promises that the evaluation does not grow the buffer,
            // which also checks that `stack_size` is not smaller than the depth reached.
            formula.eval_with_scratch(&[c(0.5, 0.25), c(-1.5, 2.0)], &mut scratch);
            assert_eq!(scratch.stack.capacity(), capacity, "formula: {f}");
            assert_eq!(scratch.slots.capacity(), slots, "formula: {f}");
        }
    }

    #[test]
    fn sharing_does_not_change_results() {
        let f = UserFn::new("f", |[x]: [Complex<f64>; 1]| x * x + Complex::ONE);
        let mut cases: Vec<String> = [
            "sin(x*y) + exp(x*y) * cos(x*y)", "exp(sin(x)) + exp(cos(x))", "f(x) * exp(f(x)) - f(x)",
            "sin(x)*cos(x) + sin(x)^2", "sqrt(x - 1) * sqrt(x - 1) + ln(x - 1)",
            "x^3 + y^2 * x + x^3 * y", "sin(y + x)/cos(y + x) - tan(x + y)",
        ].iter().map(|s| s.to_string()).collect();
        for order in 1..=8 {
            cases.push(format!("diff(z^3/(z^2+1), x, {order})").replace('z', "x"));
            cases.push(format!("diff(exp(x)*sin(x)*x^3 + y, x, {order})"));
        }
        let points = [[c(0.5, 0.25), c(-1.5, 2.0)], [c(-2.0, 0.0), c(0.0, -0.5)], [c(3.0, -1.0), c(1.0, 1.0)]];
        for formula in &cases {
            let ast = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"])
                .with_user_functions([f.clone()])
                .build_astnode()
                .unwrap();
            let shared = CompiledFormula::<_, 2>::from_program(ast.clone().compile());
            let unshared = CompiledFormula::<_, 2>::from_program(ast.compile_unshared());
            for p in &points {
                let (a, b) = (shared.eval(p), unshared.eval(p));
                let tolerance = 1.0e-12 * b.norm().max(1.0);
                assert!((a - b).norm() <= tolerance, "{formula} at {p:?}: {a} != {b}");
            }
        }
    }

    #[test]
    fn fused_derivative_matches_separate_formulas() {
        let g = UserFn::new("g", |[z]: [Complex<f64>; 1]| z * z.exp())
            .with_derivative([UserFn::new("dg", |[z]: [Complex<f64>; 1]| (z + 1.0) * z.exp())])
            .unwrap();
        let mut scratch = Scratch::new();
        for formula in ["z^3 - 1", "z^5 - 3*z + 1", "sin(z) - z", "exp(z) - z", "g(z) - 1", "a*z + w", "abs(w) * z"] {
            let builder = Builder::<Complex<f64>, 2>::new(formula, ["z", "w"])
                .with_constants([("a", c(2.0, -1.0))])
                .with_user_functions([g.clone()]);
            let (f, df) = builder.compile_with_derivative("z").unwrap();
            let fused = builder.compile_with_derivative_fused("z").unwrap();
            for args in [[c(0.7, 0.4), c(-1.0, 2.0)], [c(-2.0, 0.0), c(0.5, 0.5)]] {
                let expected = [f.eval(&args), df.eval(&args)];
                assert_eq!(fused.eval(&args), expected, "{formula}");
                // The scratch is shared with other formulas and reused.
                assert_eq!(f.eval_with_scratch(&args, &mut scratch), expected[0], "{formula}");
                assert_eq!(fused.eval_with_scratch(&args, &mut scratch), expected, "{formula}");
            }
        }
    }

    #[test]
    fn fused_derivative_shares_work_and_scratch_size() {
        // sin(z) in f and cos(z) in f' are computed together.
        let fused = Builder::<Complex<f64>, 1>::new("sin(z) - z", ["z"]).compile_with_derivative_fused("z").unwrap();
        let code = fused.program.code();
        assert_eq!(code.iter().filter(|i| matches!(i, Instruction::SinCos { .. })).count(), 1);
        assert!(!code.iter().any(|i| matches!(i, Instruction::Function(_))));

        let mut scratch = fused.new_scratch();
        let (stack, slots) = (scratch.stack.capacity(), scratch.slots.capacity());
        fused.eval_with_scratch(&[c(0.5, 0.25)], &mut scratch);
        assert_eq!((scratch.stack.capacity(), scratch.slots.capacity()), (stack, slots));
    }

    #[test]
    fn fused_derivative_errors() {
        let builder = Builder::<Complex<f64>, 1>::new("abs(z)", ["z"]);
        assert!(matches!(builder.compile_with_derivative_fused("w"), Err(ParseError::UnknownArgument { .. })));
        for formula in ["abs(z)", "z +", "conj(z) * z"] {
            let builder = Builder::<Complex<f64>, 1>::new(formula, ["z"]);
            let separate = builder.compile_with_derivative("z").map(|_| ()).unwrap_err();
            assert_eq!(builder.compile_with_derivative_fused("z").map(|_| ()).unwrap_err(), separate, "{formula}");
        }
    }

    #[test]
    fn disassembly_shows_every_instruction() {
        let g = UserFn::new("g", |[x, y]: [Complex<f64>; 2]| x * y);
        let f = Builder::<Complex<f64>, 1>::new("g(z, (1+2i)*z) + z^3 - sin(z)", ["z"])
            .with_user_functions([g])
            .compile()
            .unwrap();
        let text = f.disassemble().to_string();
        for line in ["arg 0", "const 1+2i", "call g", "powi 3", "call sin", "binary *"] {
            assert!(text.lines().any(|l| l.ends_with(line)), "{line} not in\n{text}");
        }
        // Positions are aligned when there are 10 or more instructions.
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines.len() >= 10, "{text}");
        assert!(lines[0].starts_with(" 0: ") && lines[10].starts_with("10: "), "{text}");
        assert_eq!(f.stack_size(), f.program.stack_size());

        let fused = Builder::<Complex<f64>, 1>::new("sin(z) - z", ["z"]).compile_with_derivative_fused("z").unwrap();
        let text = fused.disassemble().to_string();
        for line in ["sin_cos", "stash #0", "load #0"] {
            assert!(text.lines().any(|l| l.ends_with(line)), "{line} not in\n{text}");
        }
        assert!(fused.stack_size() >= 2);

        let shared = Builder::<Complex<f64>, 2>::new("sin(x*y) + exp(x*y)", ["x", "y"]).compile().unwrap();
        assert!(shared.disassemble().to_string().contains("store #0\n"));
    }

    #[test]
    fn compile_all_of_no_trees_gives_no_values() {
        let none = Expr::<Complex<f64>, 1>::compile_all([]);
        assert_eq!(none.eval(&[c(1.0, 0.0)]), []);
        let z = Builder::<Complex<f64>, 1>::new("z", ["z"]).parse().unwrap();
        assert_eq!(Expr::compile_all([&z, &z]).eval(&[c(1.0, 2.0)]), [c(1.0, 2.0), c(1.0, 2.0)]);
    }

    #[test]
    fn compiled_formulas_are_thread_safe() {
        assert_send_sync::<CompiledFormulas<Complex<f64>, 1, 2>>();
    }

    #[test]
    fn repeated_subexpressions_are_kept_in_slots() {
        let program = Builder::<Complex<f64>, 2>::new("sin(x*y) + exp(x*y)", ["x", "y"]).build_tokens().unwrap();
        let count = |wanted: fn(&Instruction<Complex<f64>>) -> bool| program.code().iter().filter(|i| wanted(i)).count();
        assert_eq!(count(|i| *i == Instruction::BinaryOperator(BinaryOperatorKind::Mul)), 1);
        assert_eq!(count(|i| matches!(i, Instruction::Store(..))), 1);
        assert_eq!(count(|i| matches!(i, Instruction::Load(..))), 1);

        // `sin(x) + cos(x)` computes `x` once without any slot.
        let program = Builder::<Complex<f64>, 1>::new("sin(x) + cos(x)", ["x"]).build_tokens().unwrap();
        assert_eq!(program.slot_count(), 0);
    }

    #[test]
    fn powi_const_eval_matches() {
        let f = Builder::new("x^3 + powi(x, -2)", ["x"]).compile().unwrap();
        let x = Complex::new(1.2, -0.7);
        let ret = f.eval(&[x]);
        let expected = x * x * x + (x * x).inv();
        assert_abs_diff_eq!(ret.re, expected.re);
        assert_abs_diff_eq!(ret.im, expected.im);
    }

    #[test]
    fn sin_cos_fusion_matches_separate_evaluation() {
        for formula in ["sin(x) + cos(x)", "cos(x) - sin(x)", "sin(x) * cos(x)", "cos(x) / sin(x)"] {
            let f = Builder::<Complex<f64>, 1>::new(formula, ["x"]).compile().unwrap();
            let x = Complex::new(0.7, -0.3);
            let result = f.eval(&[x]);
            let expected = match formula {
                "sin(x) + cos(x)" => x.sin() + x.cos(),
                "cos(x) - sin(x)" => x.cos() - x.sin(),
                "sin(x) * cos(x)" => x.sin() * x.cos(),
                _ => x.cos() / x.sin(),
            };
            assert_abs_diff_eq!(result.re, expected.re, epsilon = 1.0e-12);
            assert_abs_diff_eq!(result.im, expected.im, epsilon = 1.0e-12);
        }
    }

    fn count_sin_cos<T: ComplexNum>(p: &Program<T>) -> usize {
        p.code().iter().filter(|i| matches!(i, Instruction::SinCos { .. })).count()
    }

    fn trig_consts() -> [(&'static str, Complex<f64>); 4] {
        [
            ("A", Complex::new(5.25, -0.22)),
            ("B", Complex::new(-0.03, 4.03)),
            ("w", Complex::new(0.25, 0.333)),
            ("phy", Complex::new(-2.0, 3.5)),
        ]
    }

    #[test]
    fn sin_cos_fusion_fires_through_builder() {
        for (formula, fused) in [
            ("sin(x) + cos(x)", 1),
            ("A*sin(w*x + phy) + B*cos(w*x + phy)", 1),
            ("sin(x)*A + cos(x)", 1),
            ("sin(x) - cos(x)", 1),
            ("cos(x) - sin(x)", 1),
            ("sin(x) + cos(x + 1)", 0),
            ("sin(f(x)) + cos(f(x))", 1),
            // Apart, too.
            ("sin(x) * x + exp(cos(x))", 1),
        ] {
            let program = Builder::<Complex<f64>, 1>::new(formula, ["x"])
                .with_constants(trig_consts())
                .with_user_functions([UserFn::new("f", |[x]| x + Complex::ONE)])
                .build_tokens()
                .unwrap();
            assert_eq!(count_sin_cos(&program), fused, "formula: {formula}");
        }
    }

    #[test]
    fn sin_cos_fusion_with_coefficients_matches() {
        let consts = trig_consts();
        let (a, b, w, phy) = (consts[0].1, consts[1].1, consts[2].1, consts[3].1);
        let x = Complex::new(0.7, -0.3);
        let u = w * x + phy;
        for (formula, expected) in [
            ("A*sin(w*x + phy) + B*cos(w*x + phy)", a * u.sin() + b * u.cos()),
            ("B*cos(w*x + phy) + A*sin(w*x + phy)", b * u.cos() + a * u.sin()),
            ("A*sin(w*x + phy) - B*cos(w*x + phy)", a * u.sin() - b * u.cos()),
            ("sin(w*x + phy)*A + cos(w*x + phy)", u.sin() * a + u.cos()),
            ("cos(w*x + phy) - sin(w*x + phy)", u.cos() - u.sin()),
            ("A*sin(w*x + phy) / (B*cos(w*x + phy))", (a * u.sin()) / (b * u.cos())),
            ("cos(w*x + phy) - x*sin(w*x + phy)", u.cos() - x * u.sin()),
        ] {
            let f = Builder::<Complex<f64>, 1>::new(formula, ["x"])
                .with_constants(consts)
                .compile()
                .unwrap();
            let r = f.eval(&[x]);
            assert_abs_diff_eq!(r.re, expected.re, epsilon = 1.0e-10);
            assert_abs_diff_eq!(r.im, expected.im, epsilon = 1.0e-10);
        }
    }

    #[test]
    fn user_function_calls_with_the_same_arguments_are_evaluated_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let f = UserFn::new("f", |[x]: [Complex<f64>; 1]| {
            CALLS.fetch_add(1, Ordering::Relaxed);
            x + Complex::ONE
        });
        let x = Complex::new(0.5, 0.25);
        for (formula, calls, expected) in [
            ("sin(f(x)) + cos(f(x))", 1, (x + 1.0).sin() + (x + 1.0).cos()),
            ("f(x) * exp(f(x))", 1, (x + 1.0) * (x + 1.0).exp()),
            ("f(x) + f(x + 1)", 2, (x + 1.0) + (x + 2.0)),
        ] {
            let compiled = Builder::<Complex<f64>, 1>::new(formula, ["x"])
                .with_user_functions([f.clone()])
                .compile()
                .unwrap();
            CALLS.store(0, Ordering::Relaxed);
            let value = compiled.eval(&[x]);
            assert_eq!(CALLS.load(Ordering::Relaxed), calls, "formula: {formula}");
            assert_abs_diff_eq!(value.re, expected.re, epsilon = 1.0e-12);
            assert_abs_diff_eq!(value.im, expected.im, epsilon = 1.0e-12);
        }
    }

    #[test]
    fn scratch_reuse_and_undersized_scratch() {
        let f = Builder::new("sin(x) * y + x", ["x", "y"]).compile().unwrap();
        let g = Builder::new("x + 1", ["x", "y"]).compile().unwrap();
        let a = [Complex::new(0.3, 0.4), Complex::new(-1.0, 2.0)];

        let mut s = Scratch::new();
        let expected = f.eval(&a);
        for _ in 0..10 {
            assert_eq!(f.eval_with_scratch(&a, &mut s), expected);
            assert_eq!(g.eval_with_scratch(&a, &mut s), g.eval(&a));
        }
    }

    #[test]
    fn shared_formula_with_per_thread_scratch() {
        let f = Builder::new("sin(x) + cos(x)*cos(x) + x*x", ["x"]).compile().unwrap();
        let xs: Vec<_> = (0..64).map(|i| Complex::new(i as f64 * 0.1, 0.5)).collect();
        let expected: Vec<_> = xs.iter().map(|&x| f.eval(&[x])).collect();

        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let mut scratch = Scratch::new();
                    for (x, e) in xs.iter().zip(&expected) {
                        assert_eq!(f.eval_with_scratch(&[*x], &mut scratch), *e);
                    }
                });
            }
        });
    }

    #[test]
    fn scratch_is_usable_after_user_fn_panic() {
        let boom = UserFn::<Complex<f64>>::new("boom", |[x]| { if x.re > 100.0 { panic!("boom") } x });
        let f = Builder::new("x + boom(x)", ["x"]).with_user_functions([boom]).compile().unwrap();
        let mut s = Scratch::new();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f.eval_with_scratch(&[Complex::new(1000.0, 0.0)], &mut s)
        }));
        assert!(r.is_err());
        assert_eq!(f.eval_with_scratch(&[Complex::new(1.0, 0.0)], &mut s), Complex::new(2.0, 0.0));
    }

    #[test]
    fn sub_is_lowered_without_multiplication_by_minus_one() {
        let x = Complex::new(0.7, 0.1);
        let y = Complex::new(1.3, -0.4);
        let cases: [(&str, usize, Complex<f64>); 4] = [
            ("x - y", 1, x - y),
            ("1 - x", 1, Complex::new(1.0, 0.0) - x),
            ("x - y * x", 1, x - y * x),
            ("x - y - x * y", 2, x - y - x * y),
        ];
        for (formula, subs, expected) in cases {
            let p = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"]).build_tokens().unwrap();
            let count = p.code().iter()
                .filter(|i| matches!(i, Instruction::BinaryOperator(BinaryOperatorKind::Sub)))
                .count();
            assert_eq!(count, subs, "formula: {formula}");
            // No `* -1` must remain.
            assert!(!p.code().iter().any(|i| matches!(i, Instruction::Constant(c) if *c == Complex::new(-1.0, 0.0))));
            let f = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"]).compile().unwrap();
            let r = f.eval(&[x, y]);
            assert_abs_diff_eq!(r.re, expected.re, epsilon = 1.0e-12);
            assert_abs_diff_eq!(r.im, expected.im, epsilon = 1.0e-12);
        }
    }

    /// Compares a compiled 2-argument formula against a closed-form reference.
    fn assert_matches(formula: &str, reference: impl Fn(Complex<f64>, Complex<f64>) -> Complex<f64>) {
        let consts: Vec<(String, Complex<f64>)> = (0..=10)
            .map(|k| (format!("a{k}"), Complex::new(1.0 + 0.3 * k as f64, 0.5 - 0.1 * k as f64)))
            .collect();
        let f = Builder::<Complex<f64>, 2>::new(formula, ["x", "y"])
            .with_constants(consts)
            .compile()
            .unwrap();
        for (x, y) in [
            (Complex::new(0.7, 0.1), Complex::new(-0.3, 0.9)),
            (Complex::new(-1.2, 0.8), Complex::new(0.5, -0.5)),
            (Complex::new(0.3, -0.6), Complex::new(1.0, 0.0)),
        ] {
            let r = f.eval(&[x, y]);
            let e = reference(x, y);
            assert_abs_diff_eq!(r.re, e.re, epsilon = 1.0e-9);
            assert_abs_diff_eq!(r.im, e.im, epsilon = 1.0e-9);
        }
    }

    #[test]
    fn negative_literals_are_subtracted_from_zero() {
        // `-4` is `0 - 4` = -4+0i, so functions with a branch cut on the negative
        // real axis give their principal value.
        let i = c(0.0, 1.0);
        let pi = std::f64::consts::PI;
        for (formula, expected) in [
            ("sqrt(-4)", c(0.0, 2.0)),
            ("ln(-1)", c(0.0, pi)),
            ("(-1)^0.5", i),
            ("--4", c(4.0, 0.0)),
            ("-(-(4))", c(4.0, 0.0)),
            ("sqrt(-PI)", c(0.0, pi.sqrt())),
        ] {
            let builder = Builder::<Complex<f64>, 0>::new(formula, []);
            for (path, value) in [
                ("compile", builder.compile().unwrap().eval(&[])),
                ("parse", builder.parse().unwrap().compile().eval(&[])),
            ] {
                assert!((value - expected).norm() < 1e-15, "{formula} ({path}): {value}");
                assert!(value.im.is_sign_positive() == expected.im.is_sign_positive(), "{formula} ({path}): {value}");
            }
        }

        // A minus sign in front of anything else negates both parts.
        let neg = Builder::<Complex<f64>, 1>::new("-z", ["z"]).compile().unwrap();
        assert!(neg.eval(&[c(4.0, 0.0)]).im.is_sign_negative());
    }

    #[test]
    fn display_of_negative_constants_round_trips() {
        let y = c(0.3, 0.0);
        for formula in ["pow(0 - 2.5, 1i + y)", "sqrt(0 - 4) * y", "ln(y * (0 - 2))"] {
            let expr = Builder::<Complex<f64>, 1>::new(formula, ["y"]).parse().unwrap().simplify();
            let printed = expr.to_string();
            let reparsed = Builder::<Complex<f64>, 1>::new(&printed, ["y"]).compile().unwrap();
            assert_eq!(reparsed.eval(&[y]), expr.compile().eval(&[y]), "{formula} -> {printed}");
        }
    }

    #[test]
    fn unary_minus_binds_tighter_than_add_and_mul() {
        let one = Complex::new(1.0, 0.0);
        assert_matches("-x + y", |x, y| -x + y);
        assert_matches("-x * y + 1", move |x, y| -x * y + one);
        assert_matches("x - -y", |x, y| x - -y);
        assert_matches("-x^2 + y", |x, y| -(x * x) + y);      // -x^2 is -(x^2)
        assert_matches("x^-1 + y", |x, y| x.powi(-1) + y);
        assert_matches("2^-x * y", |x, y| Complex::new(2.0, 0.0).powc(-x) * y);
    }

    fn a(k: usize) -> Complex<f64> {
        Complex::new(1.0 + 0.3 * k as f64, 0.5 - 0.1 * k as f64)
    }

    #[test]
    fn horner_dense_polynomial_uses_n_multiplications() {
        let consts: Vec<(String, Complex<f64>)> =
            (0..=5).map(|k| (format!("a{k}"), a(k))).collect();
        let p = Builder::<Complex<f64>, 1>::new("a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4 + a5*x^5", ["x"])
            .with_constants(consts)
            .build_tokens()
            .unwrap();
        let muls = p.code().iter()
            .filter(|i| matches!(i, Instruction::BinaryOperator(BinaryOperatorKind::Mul)))
            .count();
        assert_eq!(muls, 5);
        assert!(!p.code().iter().any(|i| matches!(i, Instruction::PowiConst(_))));
    }

    #[test]
    fn horner_dense_and_sparse_values() {
        assert_matches("a0 + a1*x + a2*x^2 + a3*x^3", |x, _| a(0) + a(1)*x + a(2)*x*x + a(3)*x*x*x);
        assert_matches("a0 + a2*x^2 + a5*x^5 + a10*x^10",
            |x, _| a(0) + a(2)*x.powi(2) + a(5)*x.powi(5) + a(10)*x.powi(10));
        assert_matches("a1*x + a3*x^3", |x, _| a(1)*x + a(3)*x.powi(3));       // no constant term
    }

    #[test]
    fn horner_coefficients_one_and_minus_one() {
        assert_matches("x^3 + x^2 + x + 1", |x, _| x.powi(3) + x.powi(2) + x + Complex::new(1.0, 0.0));
        assert_matches("1 - x + x^2 - x^3", |x, _| Complex::new(1.0, 0.0) - x + x.powi(2) - x.powi(3));
        assert_matches("-x^3 + a1*x", |x, _| -x.powi(3) + a(1)*x);
    }

    #[test]
    fn horner_leaves_non_polynomial_terms() {
        assert_matches("x^2 + x + sin(x)", |x, _| x.powi(2) + x + x.sin());
        assert_matches("x^-1 + x + x^2", |x, _| x.powi(-1) + x + x.powi(2));   // negative exponent
        assert_matches("x^2.5 + x + x^2", |x, _| x.powc(Complex::new(2.5, 0.0)) + x + x.powi(2));
    }

    #[test]
    fn horner_multi_variable_and_symbolic_coefficients() {
        assert_matches("x^2*y + x*y^2 + 1", |x, y| x*x*y + x*y*y + Complex::new(1.0, 0.0));
        assert_matches("y*x^2 + a1*x + a0", |x, y| y*x*x + a(1)*x + a(0));
        assert_matches("x^2*y + x^2*a1 + x", |x, y| x*x*y + x*x*a(1) + x);     // same degree, merged
    }

    #[test]
    fn horner_nested_and_derivative() {
        assert_matches("sin(x^2 + a1*x + a0)", |x, _| (x*x + a(1)*x + a(0)).sin());
        assert_matches("diff(x^10 + x^5 + x^2, x)",
            |x, _| Complex::new(10.0, 0.0)*x.powi(9) + Complex::new(5.0, 0.0)*x.powi(4) + Complex::new(2.0, 0.0)*x);
    }

    #[test]
    fn horner_keeps_stack_size_consistent() {
        for f in ["x^3 + y^2 * x", "a0 + a2*x^2 + a5*x^5", "1 - x + x^2 - x^3"] {
            let formula = Builder::<Complex<f64>, 2>::new(f, ["x", "y"])
                .with_constants((0..=5).map(|k| (format!("a{k}"), a(k))))
                .compile().unwrap();
            let mut scratch = formula.new_scratch();
            let capacity = scratch.stack.capacity();
            formula.eval_with_scratch(&[c(0.5, 0.25), c(-1.5, 2.0)], &mut scratch);
            assert_eq!(scratch.stack.capacity(), capacity, "formula: {f}");
        }
    }

    #[test]
    fn horner_at_zero() {
        let f = Builder::new("a0 + a2 * x^2 + a5 * x^5", ["x"])
            .with_constants((0..=5).map(|k| (format!("a{k}"), a(k))))
            .compile().unwrap();
        assert_eq!(f.eval(&[Complex::new(0.0, 0.0)]), a(0));
    }

    #[test]
    fn like_terms_with_several_factors_have_same_length_as_merged_form() {
        let len = |f: &str| Builder::<Complex<f64>, 1>::new(f, ["x"]).build_tokens().unwrap().code().len();
        assert_eq!(len("exp(x)*sin(x)*x + 2*exp(x)*sin(x)*x"), len("3*exp(x)*sin(x)*x"));
        assert_eq!(len("x*sin(x) + sin(x)*x"), len("2*x*sin(x)"));
        assert_eq!(len("3*x*sin(x) - 3*x*sin(x)"), len("0"));
    }

    #[test]
    fn simplified_and_raw_compile_agree_for_powi() {
        let cases = [
            "powi(z, 3)", "powi(z+1, -2)", "powi(z, 0)",
            "powi(z, 2.5)",
        ];
        let targets = [
            c(-2.0, 0.0), c(2.0, 0.0), c(0.0, 0.0),
            c(0.0, -1.0), c(0.0, 1.0), c(2.0, -1.0),
            c(5.5, -3.25), c(-10.13, 5.09),
        ];
        const EPS: f64 = 1.0e-12;

        for formula in cases {
            let builder = Builder::new(formula, ["z"]);
            let compiled = builder.compile().unwrap();
            let raw = builder.parse().unwrap().compile();

            for z in targets {
                let c = compiled.eval(&[z]);
                let r = raw.eval(&[z]);
                assert!((c.re - r.re).abs() <= EPS, "z: {z}, c: {c}, r: {r}");
                assert!((c.im - r.im).abs() <= EPS, "z: {z}, c: {c}, r: {r}");
            }
        }
    }

    #[test]
    fn division_by_a_constant_does_not_overflow() {
        // `1e200^-1` overflows in `powi` (|z|^2 = 1e400), but `1 / 1e200` does not.
        let z = c(3.0, 1.0);
        for (formula, divisor) in [
            ("z / 1e200", c(1e200, 0.0)),
            ("z / 2e-200", c(2e-200, 0.0)),
            ("(z + 1) / 1e200", c(1e200, 0.0)),
            ("z / (2 * 1e199)", c(2e199, 0.0)),
        ] {
            let numerator = if formula.starts_with("(z + 1)") { z + 1.0 } else { z };
            let expected = numerator.fdiv(divisor);
            let actual = Builder::new(formula, ["z"]).compile().unwrap().eval(&[z]);
            assert!((actual - expected).norm() <= expected.norm() * 1e-15, "{formula}: {actual:e} != {expected:e}");
        }
    }

    #[test]
    fn div_matches_direct_division_bitwise() {
        let cases = [
            49.0, 1.0, 2.0, 3.0,
            -3.0, -2.0, -1.0,
            3.25, 6.606, std::f64::consts::GOLDEN_RATIO,
        ];
        let expr = Builder::new("x / y", ["x", "y"])
            .compile().unwrap();

        for target in cases {
            let val = c(target, 0.0);
            let actual = expr.eval(&[val, val]);
            let expected = val.fdiv(val);

            assert_eq!(actual.re().to_bits(), expected.re().to_bits(), "target: {target}, actual: {actual}, expected: {expected}");
            assert_eq!(actual.im().to_bits(), expected.im().to_bits(), "target: {target}, actual: {actual}, expected: {expected}");
        }
    }
}

#[cfg(test)]
mod error_test {
    use super::*;
    use crate::lexer::Span;
    use num_complex::Complex;

    type C = Complex<f64>;

    fn err(formula: &str) -> ParseError {
        let g = UserFn::<C>::new("g", |[x, y]| x * y);
        Builder::<C, 1>::new(formula, ["x"]).with_user_functions([g]).compile().unwrap_err()
    }

    fn span(r: std::ops::Range<usize>) -> Span { Span::from(r) }

    #[test]
    fn each_error_has_the_right_variant_and_span() {
        assert_eq!(err(""), ParseError::EmptyFormula);
        assert_eq!(err("   "), ParseError::EmptyFormula);
        assert_eq!(err("1 + @"), ParseError::UnknownToken { str: "@".into(), span: span(4..5) });
        assert_eq!(err("sin()"), ParseError::WrongArgumentCount { func: "sin".into(), expected: 1, found: 0, span: span(0..3) });
        assert_eq!(err("pow(x, x, x)"), ParseError::WrongArgumentCount { func: "pow".into(), expected: 2, found: 3, span: span(0..3) });
        assert_eq!(err("g(x)"), ParseError::WrongArgumentCount { func: "g".into(), expected: 2, found: 1, span: span(0..1) });
        assert_eq!(err("diff(g(x, x), x)"), ParseError::DerivativeUndefined { func: "g".into(), idx: 0, span: span(5..6) });
        assert_eq!(err("diff(x, x, 1.5)"), ParseError::InvalidDerivativeOrder { span: span(11..14), order: "1.5".into() });
        assert_eq!(err("diff(x, x, 128)"), ParseError::InvalidDerivativeOrder { span: span(11..14), order: "128".into() });
        assert_eq!(err("diff(x, x, -1)"), ParseError::InvalidDerivativeOrder { span: span(11..13), order: "-1".into() });
        assert!(matches!(err("diff(x, x, 1+1)"), ParseError::InvalidDerivative { span: s, .. } if s == span(11..14)));
        assert!(matches!(err("diff(x, 2)"), ParseError::InvalidDerivative { span: s, .. } if s == span(8..9)));
        assert!(matches!(err("x +"), ParseError::InvalidFormula { .. }));

        // An operator right before ')' has no operand.
        for formula in ["sin(+)", "sin(2 +)", "(-)"] {
            assert!(matches!(err(formula), ParseError::InvalidFormula { .. }), "{formula}: {:?}", err(formula));
        }
    }

    #[test]
    fn messages_do_not_show_internal_values() {
        for formula in ["", "diff(x, x, 128)", "diff(x, x, -1)", "diff(x, x, 1+1)", "diff(x, 2)", "pow(x, 1, 2)", "sin(+)"] {
            let message = err(formula).to_string();
            for internal in ["Complex", "Number", "Span", "BinaryOperator", "UnaryOperator", "{"] {
                assert!(!message.contains(internal), "{formula}: {message}");
            }
        }
        assert_eq!(err("pow(x, 1, 2)").to_string(), "'pow' takes 2 argument(s), but 3 were given at 0..3");
        assert_eq!(
            err("diff(x, x, 128)").to_string(),
            "the order of a derivative must be an integer from 1 to 127, but it is 128 at 11..14",
        );
    }

    #[test]
    fn formulas_deeper_than_the_limit_are_rejected() {
        let sum = |n: usize| vec!["x"; n].join("+");
        let too_deep = |formula: &str, max_depth: usize| Builder::<C, 1>::new(formula, ["x"])
            .with_max_depth(max_depth).compile();

        // A chain of n terms is n levels deep.
        assert!(too_deep(&sum(DEFAULT_MAX_DEPTH), DEFAULT_MAX_DEPTH).is_ok());
        let formula = sum(DEFAULT_MAX_DEPTH + 1);
        let e = too_deep(&formula, DEFAULT_MAX_DEPTH).unwrap_err();
        assert!(matches!(e, ParseError::TooDeep { max_depth: DEFAULT_MAX_DEPTH, .. }), "{e:?}");
        // The span is the operator that went past the limit: the last one.
        assert_eq!(e.span().unwrap().start(), formula.rfind('+').unwrap());

        assert!(too_deep("sin(sin(x))", 3).is_ok());
        assert!(matches!(too_deep("sin(sin(x))", 2), Err(ParseError::TooDeep { .. })));
        assert!(matches!(too_deep("-x", 1), Err(ParseError::TooDeep { .. })));
        assert!(matches!(too_deep("x", 0), Err(ParseError::TooDeep { .. })));

        // Parentheses do not add a level.
        let parens = format!("{}x{}", "(".repeat(1000), ")".repeat(1000));
        assert!(too_deep(&parens, 1).is_ok());

        // A formula far deeper than the limit fails without overflowing the stack.
        let nested = format!("{}x{}", "sin(".repeat(100_000), ")".repeat(100_000));
        assert!(matches!(too_deep(&nested, DEFAULT_MAX_DEPTH), Err(ParseError::TooDeep { .. })));
    }

    #[test]
    fn derivatives_deeper_than_the_limit_are_rejected() {
        // The derivatives of z^3/(z^2+1) get deeper with each order:
        // the 9th is 129 levels deep, past the default limit.
        let compile = |order: usize| Builder::<C, 1>::new(&format!("diff(z^3/(z^2+1), z, {order})"), ["z"]).compile();
        assert!(compile(8).is_ok());
        let e = compile(11).unwrap_err();
        assert!(matches!(e, ParseError::TooDeep { .. }), "{e:?}");
        assert_eq!(e.span().unwrap().range(), 0..4); // `diff`

        // The derivative of sin(z), cos(z), is 2 levels deep; diff(...) is replaced by it.
        let builder = Builder::<C, 1>::new("diff(sin(z), z)", ["z"]);
        let compile = |max_depth| builder.clone().with_max_depth(max_depth).compile();
        assert!(compile(2).is_ok());
        assert!(matches!(compile(1), Err(ParseError::TooDeep { .. })));
        // The derivative of z*z*z*z (4 levels) is 4*powi(z, 3) (3 levels).
        assert!(Builder::<C, 1>::new("diff(z*z*z*z, z) + 1", ["z"]).with_max_depth(4).compile().is_ok());
    }

    #[test]
    fn span_points_into_the_formula() {
        for (formula, text) in [("1 + @", "@"), ("sin()", "sin"), ("diff(x, x, 200)", "200"), ("x +", "+")] {
            let span = err(formula).span().unwrap_or_else(|| panic!("{formula}: no span"));
            assert_eq!(&formula[span.range()], text, "{formula}");
        }
        assert_eq!(err("").span(), None);
        assert_eq!(Builder::<C, 2>::new("x", ["x", "x"]).compile().unwrap_err().span(), None);
    }

    #[test]
    fn compile_with_derivative_reports_an_unknown_argument() {
        assert_eq!(
            Builder::<C, 1>::new("x", ["x"]).compile_with_derivative("q").unwrap_err(),
            ParseError::UnknownArgument { name: "q".into() },
        );
    }

    #[test]
    fn names_that_can_never_be_used_are_rejected() {
        fn conflict<const N: usize>(builder: Builder<C, N>) -> String {
            match builder.parse() {
                Err(ParseError::NameConflict { name, .. }) => name,
                other => panic!("expected NameConflict, got {other:?}"),
            }
        }
        let f = |name: &str| UserFn::<C>::new(name, |[x]| x);

        assert_eq!(conflict(Builder::new("x", ["x", "x"])), "x");
        assert_eq!(conflict(Builder::new("1", ["i"])), "i");
        assert_eq!(conflict(Builder::new("1", ["diff"])), "diff");
        assert_eq!(conflict(Builder::<C, 0>::new("1", []).with_constants([("i", C::new(2.0, 0.0))])), "i");
        assert_eq!(conflict(Builder::<C, 0>::new("1", []).with_user_functions([f("sin")])), "sin");
        assert_eq!(conflict(Builder::<C, 0>::new("1", []).with_user_functions([f("PI")])), "PI");
        assert_eq!(conflict(Builder::<C, 1>::new("1", ["h"]).with_user_functions([f("h")])), "h");
        assert_eq!(
            conflict(Builder::<C, 0>::new("1", []).with_constants([("h", C::new(2.0, 0.0))]).with_user_functions([f("h")])),
            "h",
        );
        // The error is reported by compile too.
        assert!(matches!(Builder::<C, 1>::new("i", ["i"]).compile(), Err(ParseError::NameConflict { .. })));
    }

    #[test]
    fn names_that_hide_others_on_purpose_are_accepted() {
        // An argument hides a constant, and a user constant replaces a built-in one.
        assert!(Builder::<C, 1>::new("E", ["E"]).compile().is_ok());
        assert!(Builder::<C, 1>::new("x", ["x"]).with_constants([("x", C::new(2.0, 0.0))]).compile().is_ok());
        assert!(Builder::<C, 0>::new("E", []).with_constants([("E", C::new(2.0, 0.0))]).compile().is_ok());
    }
}

#[cfg(test)]
mod issue_test {
    use super::*;
    use approx::assert_abs_diff_eq;
    use num_complex::Complex;

    #[test]
    /// It appears as if parenthesis are not effecting function call precedence in the way
    /// that the example code would have me believe. I.e f(x) + y is being parsed as f(x +y)
    /// # This issue was reported at v0.5.0, and resolved in v0.5.1
    fn test_issue_1() {
        let z = Complex::new(1.0, 3.0);

        let expr_1 = Builder::new("sin(z) + z", ["z"])
            .compile().expect("failed to compile formula");
        let result_1 = expr_1.eval(&[z]);
        let expect_1 = z.sin() + z;

        assert_abs_diff_eq!(result_1.re, expect_1.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result_1.im, expect_1.im, epsilon=1.0e-12);

        let expr_2 = Builder::new("sin(z + z)", ["z"])
            .compile().expect("failed to compile formula");
        let result_2 = expr_2.eval(&[z]);
        let expect_2 = (z+z).sin();
        assert_abs_diff_eq!(result_2.re, expect_2.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result_2.im, expect_2.im, epsilon=1.0e-12);

        let expr_3 = Builder::new("(sin(z)) + z", ["z"])
            .compile().expect("failed to compile formula");
        let result_3 = expr_3.eval(&[z]);
        let expect_3 = (z.sin()) + z;
        assert_abs_diff_eq!(result_3.re, expect_3.re, epsilon=1.0e-12);
        assert_abs_diff_eq!(result_3.im, expect_3.im, epsilon=1.0e-12);
    }

    // acosh principal branch test
    #[test]
    fn test_issue_7() {
        let cases = [
            // input, expected derivative (principal branch)
            (
                Complex::new(-2.0, 0.1),
                Complex::new(-0.5745, -0.0383),
            ),
            (
                Complex::new(-0.5, 0.3),
                Complex::new(-0.1807, -1.0433),
            ),
            (
                Complex::new(2.0, 0.1),
                Complex::new(0.5745, -0.0383),
            ),
        ];

        let (_, expr) = Builder::new("acosh(z)", ["z"])
            .compile_with_derivative("z")
            .unwrap();

        for (z, expected) in cases {
            let actual = expr.eval(&[z]);
            assert!(
                (actual - expected).norm() < 1e-4,
                "z = {z}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn test_issue_14() {
        let z = Complex::new(2.0, -1.0);

        // check values
        let cases = [
            ( 1, 3.0 * z * z ),
            ( 2, 6.0 * z ),
            ( 3, Complex::from(6.0)),
            ( 4, Complex::ZERO),
        ];
        for (order, expected) in cases {
            let formula = format!("diff(z^3, z, {order})");
            let expr = Builder::new(&formula, ["z"])
                .compile().unwrap();
            let result = expr.eval(&[z]);
            assert_eq!(result.re, expected.re);
            assert_eq!(result.im, expected.im);
        }

        // check high-order diff
        for (formula, expected) in [
            ("exp(z)", z.exp()),
            ("sin(z)", -z.cos()),
            ("cos(z)", z.sin()),
            ("z^5", Complex::ZERO),
        ] {
            let formula = format!("diff({formula}, z, 127)");
            let expr = Builder::new(&formula, ["z"])
                .compile().unwrap();
            let result = expr.eval(&[z]);
            assert_eq!(result.re, expected.re);
            assert_eq!(result.im, expected.im);
        }

        // check issue's formula
        // The 10th derivative of z^3/(z^2+1) is 230 levels deep, deeper than the default limit.
        for formula in ["exp(z)*sin(z)*z^3", "z^3/(z^2+1)", "diff(exp(z) * sin(z), z, 4)"] {
            for order in 6..=10 {
                let formula = format!("diff({formula}, z, {order})");
                let expr = Builder::new(&formula, ["z"])
                    .with_max_depth(256)
                    .compile().unwrap();
                let result = expr.eval(&[z]);
                assert!(result.is_finite());
            }
        }
    }
}
