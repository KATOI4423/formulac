//! # Which `ComplexNum` methods formulac calls
//!
//! formulac parses, simplifies and compiles formulas, but every numerical
//! result has to come from the `ComplexNum` implementation of the value type.
//! `Counted` wraps `Complex<f64>`, delegates every operation to it and counts
//! the calls, so these tests check formulac's side of that contract:
//!
//! - each built-in function and operator calls the method of the same meaning;
//! - the compiler's rewrites call the intended methods (`sin`/`cos` fusion into
//!   `sin_cos`, `x / y` and `1 / x` as `div`, integer powers as `powi`);
//! - constant subexpressions are evaluated once while compiling, not on every
//!   evaluation;
//! - the result is bitwise identical to evaluating with `Complex<f64>` itself;
//! - a value type that is not `Send` / `Sync` can be compiled and evaluated;
//! - a value type that is not `Copy` is cloned only to read constants and arguments.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::ops::{Add, Mul, Neg, Sub};

use formulac::Builder;
use formulac::core::ComplexNum;
use formulac::functions::FunctionKind;
use num_complex::Complex;
use num_traits::{One, Zero};

type C = Complex<f64>;

thread_local! {
    /// Number of calls per method on this thread (tests run on separate threads).
    static CALLS: RefCell<BTreeMap<&'static str, usize>> = const { RefCell::new(BTreeMap::new()) };
}

thread_local! {
    /// Number of `Counted::clone` calls on this thread.
    static CLONES: Cell<usize> = const { Cell::new(0) };
}

/// Returns the number of clones made so far and resets the counter.
fn take_clones() -> usize {
    CLONES.with(|clones| clones.replace(0))
}

fn record(method: &'static str) {
    CALLS.with(|calls| *calls.borrow_mut().entry(method).or_default() += 1);
}

/// Returns the calls recorded so far and resets the counters.
fn take_calls() -> BTreeMap<&'static str, usize> {
    CALLS.with(|calls| std::mem::take(&mut *calls.borrow_mut()))
}

fn calls(expected: &[(&'static str, usize)]) -> BTreeMap<&'static str, usize> {
    expected.iter().copied().collect()
}

/// `Complex<f64>` that counts the `ComplexNum` methods called on it.
///
/// The raw-pointer marker makes it neither `Send` nor `Sync`, which also checks
/// that formulac compiles formulas for value types that are not thread-safe.
/// It is not `Copy`, and counts its clones, as a stand-in for value types that
/// are expensive to clone (such as arbitrary-precision numbers).
#[derive(Debug, PartialEq)]
struct Counted(C, PhantomData<*const ()>);

impl Clone for Counted {
    fn clone(&self) -> Self {
        CLONES.with(|clones| clones.set(clones.get() + 1));
        Self::wrap(self.0)
    }
}

impl Counted {
    fn wrap(z: C) -> Self { Self(z, PhantomData) }
}

impl Neg for Counted {
    type Output = Self;
    fn neg(self) -> Self { record("neg"); Self::wrap(-self.0) }
}
impl Add for Counted {
    type Output = Self;
    fn add(self, rhs: Self) -> Self { record("add"); Self::wrap(self.0 + rhs.0) }
}
impl Sub for Counted {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self { record("sub"); Self::wrap(self.0 - rhs.0) }
}
impl Mul for Counted {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self { record("mul"); Self::wrap(self.0 * rhs.0) }
}
impl From<f64> for Counted {
    fn from(v: f64) -> Self { Self::wrap(C::from(v)) }
}
impl Zero for Counted {
    fn zero() -> Self { Self::wrap(C::zero()) }
    fn is_zero(&self) -> bool { self.0.is_zero() }
}
impl One for Counted {
    fn one() -> Self { Self::wrap(C::one()) }
}

/// Delegates a method to the `Complex<f64>` implementation and records the call.
macro_rules! delegate {
    ($($name:ident),* $(,)?) => { $(
        fn $name(self) -> Self { record(stringify!($name)); Self::wrap(ComplexNum::$name(self.0)) }
    )* };
}

impl ComplexNum for Counted {
    type Real = f64;

    fn re(&self) -> f64 { self.0.re }
    fn im(&self) -> f64 { self.0.im }
    fn from_parts(re: f64, im: f64) -> Self { Self::wrap(C::new(re, im)) }

    fn div(self, rhs: Self) -> Self { record("div"); Self::wrap(ComplexNum::div(self.0, rhs.0)) }

    fn sin_cos(self) -> (Self, Self) {
        record("sin_cos");
        let (s, c) = ComplexNum::sin_cos(self.0);
        (Self::wrap(s), Self::wrap(c))
    }

    delegate!(
        sin, cos, tan, asin, acos, atan,
        sinh, cosh, tanh, asinh, acosh, atanh,
        exp, ln, log10, sqrt, conj,
    );

    fn abs(self) -> f64 { record("abs"); ComplexNum::abs(self.0) }
    fn powc(self, rhs: Self) -> Self { record("powc"); Self::wrap(ComplexNum::powc(self.0, rhs.0)) }
    fn powi(self, n: i32) -> Self { record("powi"); Self::wrap(ComplexNum::powi(self.0, n)) }
}

const X: C = Complex::new(0.7, -0.3);
const Y: C = Complex::new(-1.2, 0.4);

/// Compiles `formula` for `Counted`, evaluates it once at (X, Y), and returns
/// the calls made by that evaluation only. Also checks that the result is
/// bitwise identical to the same formula evaluated with `Complex<f64>`.
fn eval_calls(formula: &str) -> BTreeMap<&'static str, usize> {
    let counted = Builder::<Counted, 2>::new(formula, ["x", "y"]).compile().unwrap();
    let plain = Builder::<C, 2>::new(formula, ["x", "y"]).compile().unwrap();

    take_calls(); // discard what compiling (constant folding) called
    let result = counted.eval(&[Counted::wrap(X), Counted::wrap(Y)]).0;
    let calls = take_calls();

    let expected = plain.eval(&[X, Y]);
    assert_eq!(
        (result.re.to_bits(), result.im.to_bits()),
        (expected.re.to_bits(), expected.im.to_bits()),
        "{formula}: {result} != {expected}",
    );
    calls
}

#[test]
fn each_builtin_function_calls_its_method_once() {
    let cases = [
        ("sin(x)", "sin"), ("cos(x)", "cos"), ("tan(x)", "tan"),
        ("asin(x)", "asin"), ("acos(x)", "acos"), ("atan(x)", "atan"),
        ("sinh(x)", "sinh"), ("cosh(x)", "cosh"), ("tanh(x)", "tanh"),
        ("asinh(x)", "asinh"), ("acosh(x)", "acosh"), ("atanh(x)", "atanh"),
        ("exp(x)", "exp"), ("ln(x)", "ln"), ("log10(x)", "log10"),
        ("sqrt(x)", "sqrt"), ("abs(x)", "abs"), ("conj(x)", "conj"),
        ("pow(x, y)", "powc"), ("powi(x, y)", "powi"),
    ];

    // Every built-in function is covered: a new one must be added here.
    let mut tested: Vec<&str> = cases.iter().map(|(f, _)| f.split('(').next().unwrap()).collect();
    let mut builtin: Vec<&str> = FunctionKind::symbols().to_vec();
    tested.sort_unstable();
    builtin.sort_unstable();
    assert_eq!(tested, builtin);

    for (formula, method) in cases {
        assert_eq!(eval_calls(formula), calls(&[(method, 1)]), "formula: {formula}");
    }
}

#[test]
fn operators_call_the_matching_method() {
    for (formula, expected) in [
        ("x + y", calls(&[("add", 1)])),
        ("x - y", calls(&[("sub", 1)])),
        ("x * y", calls(&[("mul", 1)])),
        ("x / y", calls(&[("div", 1)])),
        ("-x", calls(&[("neg", 1)])),
        ("x ^ y", calls(&[("powc", 1)])),
    ] {
        assert_eq!(eval_calls(formula), expected, "formula: {formula}");
    }
}

#[test]
fn integer_powers_and_reciprocals() {
    for (formula, expected) in [
        ("x ^ 3", calls(&[("powi", 1)])),
        ("x ^ -2", calls(&[("powi", 1)])),
        // A reciprocal is computed by the type's division, not by powi(x, -1).
        ("1 / x", calls(&[("div", 1)])),
        ("x ^ -1", calls(&[("div", 1)])),
        ("y * x ^ -1", calls(&[("div", 1)])),
    ] {
        assert_eq!(eval_calls(formula), expected, "formula: {formula}");
    }
}

#[test]
fn sin_and_cos_of_the_same_argument_call_sin_cos_once() {
    assert_eq!(eval_calls("sin(x) + cos(x)"), calls(&[("add", 1), ("sin_cos", 1)]));
    assert_eq!(eval_calls("sin(x + y) * cos(x + y)"), calls(&[("add", 1), ("mul", 1), ("sin_cos", 1)]));
    // Different arguments are not fused.
    assert_eq!(eval_calls("sin(x) + cos(y)"), calls(&[("add", 1), ("cos", 1), ("sin", 1)]));
}

#[test]
fn constant_subexpressions_are_evaluated_while_compiling() {
    take_calls();
    let f = Builder::<Counted, 1>::new("x + sin(2) * exp(1)", ["x"]).compile().unwrap();
    let compile_calls = take_calls();
    assert_eq!(compile_calls.get("sin"), Some(&1), "{compile_calls:?}");
    assert_eq!(compile_calls.get("exp"), Some(&1), "{compile_calls:?}");

    f.eval(&[Counted::wrap(X)]);
    assert_eq!(take_calls(), calls(&[("add", 1)]));
}

#[test]
fn evaluation_clones_only_constants_and_arguments() {
    // Each `Constant` and `Argument` instruction clones one value onto the stack;
    // intermediate results are moved, never cloned.
    for (formula, expected) in [
        ("x", 1),
        ("x + y", 2),
        ("x^3 - 1", 2),
        // Horner form: ((4*x + 3)*x + 2)*x + 1 reads 4 constants and x 3 times.
        ("1 + 2*x + 3*x^2 + 4*x^3", 7),
        // sin_cos is overridden, so the fused pair reads x once.
        ("2*sin(x) + 3*cos(x)", 3),
        ("sin(x*y) / y", 3),
    ] {
        let f = Builder::<Counted, 2>::new(formula, ["x", "y"]).compile().unwrap();
        let args = [Counted::wrap(X), Counted::wrap(Y)];
        let mut scratch = f.new_scratch();

        take_clones();
        f.eval(&args);
        assert_eq!(take_clones(), expected, "eval: {formula}");
        f.eval_with_scratch(&args, &mut scratch);
        assert_eq!(take_clones(), expected, "eval_with_scratch: {formula}");
    }
}
