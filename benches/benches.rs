//! benches.rs
//!
//! Benchmarks for formulac, split into these kinds of groups:
//!
//! - `compile/*`  : cost of `Builder::compile()` (Builder construction is excluded)
//! - `eval_s/*`   : cost of `eval_with_scratch` (compile is excluded, the Scratch is reused)
//! - `eval/constant` : cost of `eval`, which also allocates the value stack, to compare
//!   with `eval_s/constant`
//! - `builder/*`  : cost of `Builder::new` + `with_constants` only
//! - `expr/*`     : cost of the expression tree API (`parse`, `simplify`, `Display`,
//!   `Expr::compile`, `Expr::differentiate`)
//!
//! The speed of the built-in functions themselves (sin, exp, ...) is a property of
//! the `ComplexNum` implementation, not of formulac, and is not benchmarked here.
//! `eval_s/overhead/*` measures what formulac adds on top of it.
//!
//! Notes:
//! - `simplify()` folds constants and merges like terms, so every `eval/*` formula
//!   below is written so that it does NOT collapse into a constant at compile time
//!   (constants -> function arguments, distinct sub-expressions instead of `x+x+...`).
//! - Every input goes through `black_box` so the optimizer cannot fold it away.
//!
//! Baseline workflow:
//!   cargo bench --bench benches -- --save-baseline before
//!   cargo bench --bench benches -- --baseline before

use criterion::{
    criterion_group,
    criterion_main,
    BenchmarkId,
    Criterion,
};
use formulac::builder::Builder;
use formulac::core::ComplexNum;
use formulac::UserFn;
use num_complex::Complex;

use std::hint::black_box;

type C = Complex<f64>;

/// The depth limit for the generated formulas, which nest a little over 1000 levels
/// (1000 terms, each a few levels deep). Criterion runs on the main thread, whose
/// stack (8 MiB on Linux) is large enough for them in a release build.
const MAX_DEPTH: usize = 1100;

// ─────────────────────────────────────────────────────────────────────────────
// Formula generators
// ─────────────────────────────────────────────────────────────────────────────

/// `sin(sin(...sin(x)...))` — never folds.
fn nested_sin(n: usize) -> String {
    let mut f = "x".to_string();
    for _ in 0..n {
        f = format!("sin({f})");
    }
    f
}

/// `x+x+...+x` — collapses into `n*x` in simplify (use for compile/simplify cost only).
fn like_terms(n: usize) -> String {
    vec!["x"; n].join("+")
}

/// `sin(x+1.5)+sin(x+2.5)+...` — structurally distinct terms, never merged.
fn distinct_terms(n: usize) -> String {
    (1..=n)
        .map(|k| format!("sin(x+{k}.5)"))
        .collect::<Vec<_>>()
        .join("+")
}

/// `sin(x+1.5)^2*sin(x+2.5)^2*...` — distinct bases (compile only: the product underflows).
fn distinct_pows(n: usize) -> String {
    (1..=n)
        .map(|k| format!("sin(x+{k}.5)^2"))
        .collect::<Vec<_>>()
        .join("*")
}

/// Numeric literal with `n` digits. f64 overflows beyond ~308 digits.
fn long_literal(n: usize) -> String {
    "1234567890".repeat(n / 10 + 1)[..n].to_string()
}

/// `x0 + x1 + ... + x(n-1)`
fn sum_of_args(n: usize) -> String {
    (0..n).map(|i| format!("x{i}")).collect::<Vec<_>>().join(" + ")
}

/// `a0 + a1*x + a2*x^2 + ... + a{deg}*x^{deg}`
fn polynomial(deg: usize) -> String {
    (0..=deg)
        .map(|k| match k {
            0 => "a0".to_string(),
            1 => "a1*x".to_string(),
            _ => format!("a{k}*x^{k}"),
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

// ─────────────────────────────────────────────────────────────────────────────
// Shared case tables
// ─────────────────────────────────────────────────────────────────────────────

/// Constants shared by the practical formulas.
fn practical_consts() -> Vec<(&'static str, C)> {
    vec![
        ("a0", Complex::new(1.0, 2.0)),
        ("a1", Complex::new(-2.0, 3.5)),
        ("a2", Complex::new(5.25, -0.22)),
        ("a3", Complex::new(-0.03, 4.03)),
        ("a4", Complex::new(1.0, 0.0)),
        ("w", Complex::new(0.25, 0.333)),
        ("phy", Complex::new(-2.0, 3.5)),
        ("A", Complex::new(5.25, -0.22)),
        ("B", Complex::new(-0.03, 4.03)),
        ("lam", Complex::new(0.25, 0.333)),
    ]
}

/// Constants a0..=a{n}, kept near magnitude 1 so that x^10 does not overflow.
fn poly_consts(n: usize) -> Vec<(String, C)> {
    (0..=n)
        .map(|k| {
            let k = k as f64;
            (format!("a{}", k as usize), Complex::new(1.0 + 0.3 * k, 0.5 - 0.1 * k))
        })
        .collect()
}

/// (name, formula) with one argument `x`.
const SIMPLE_CASES: &[(&str, &str)] = &[
    ("simple", "x + 1"),
    ("arithmetic", "x*x + 2*x + 1"),
    ("functions", "sin(x) + cos(x) + exp(x)"),
    ("nested_ops", "((x + 1) * (x - 1)) / (x * x + 2)"),
];

const PRACTICAL_CASES: &[(&str, &str)] = &[
    ("polynomial", "a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4"),
    ("wave", "A*sin(w*x + phy) + B*cos(w*x + phy)"),
    ("exp_decay", "A*exp(-lam*x) + B"),
];

const DIFF_CASES: &[(&str, &str)] = &[
    ("x^2", "diff(x^2, x)"),
    ("sin(x)", "diff(sin(x), x)"),
    ("exp(x^2+3*x+1)", "diff(exp(x^2+3*x+1), x)"),
    ("sin(cos(x))", "diff(sin(cos(x)), x)"),
    ("x^10+x^5+x^2", "diff(x^10 + x^5 + x^2, x)"),
];

const DIFF_CASE_SOURCES: &[(&str, &str)] = &[
    ("x^2", "x^2"),
    ("sin(x)", "sin(x)"),
    ("exp(x^2+3*x+1)", "exp(x^2+3*x+1)"),
    ("sin(cos(x))", "sin(cos(x))"),
    ("x^10+x^5+x^2", "x^10 + x^5 + x^2"),
];

const ARITH_CASES: &[(&str, &str)] = &[
    ("sub", "sin(x) - cos(x)"),
    ("one_minus", "1 - sin(x)"),
    ("sub_mul", "sin(x) - cos(x) * exp(x)"),
    ("sub_chain", "sin(x) - cos(x) - exp(x)"),
];

const INVALID_CASES: &[(&str, &str)] = &[
    ("unknown_func", "unknown_func(x)"),
    ("missing_rparen", "1 + (2 * 3"),
    ("double_star", "x ** 2"),
    ("unknown_lexeme", "1 + @"),
];

/// Formulas whose exponent is a compile-time constant.
///
/// `simplify()` rewrites `x^n` into `powi(x, n)`, so these exercise the
/// constant-exponent path. The existing `eval/builtin/powi` bench passes the
/// exponent as an argument and therefore does not cover it.
const POWI_CONST_CASE: &[(&str, &str)] = &[
    ("x^2", "x^2"),
    ("x^3", "x^3"),
    ("x^10", "x^10"),
    ("diff_poly", "diff(x^10 + x^5 + x^2, x)"),
];

/// Like terms with two or more symbolic factors (simplify merges them).
/// `*_ref` is the same value written as one term; the pair should now cost the same.
const LIKE_TERMS_CASES: &[(&str, &str)] = &[
    ("three_factors", "exp(x)*sin(x)*x + 2*exp(x)*sin(x)*x"),
    ("three_factors_ref", "3*exp(x)*sin(x)*x"),
    ("reordered", "x*sin(x) + sin(x)*x"),
    ("reordered_ref", "2*x*sin(x)"),
];

/// Derivatives of products: the product rule produces many like terms.
const DIFF_PRODUCT_CASES: &[(&str, &str)] = &[
    ("x*sin*exp", "diff(x*sin(x)*exp(x), x)"),
    ("x*sin*exp_2nd", "diff(x*sin(x)*exp(x), x, 2)"),
    ("x^2*sin*exp", "diff(x^2*sin(x)*exp(x), x)"),
];

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

/// compile/<group>/<name> for one-argument formulas. Builder construction is outside the loop.
fn compile_cases(c: &mut Criterion, group: &str, cases: &[(&str, &str)], consts: &[(&str, C)]) {
    let mut g = c.benchmark_group(group);
    for (name, formula) in cases {
        let builder = Builder::<Complex<f64>, 1>::new(formula, ["x"]).with_constants(consts.iter().cloned());
        g.bench_function(*name, |b| b.iter(|| black_box(builder.compile())));
    }
    g.finish();
}

/// eval_s/<group>/<name> for one-argument formulas. compile() is outside the loop.
fn eval_cases_scratch(c: &mut Criterion, group: &str, cases: &[(&str, &str)], consts: &[(&str, C)]) {
    let x = Complex::new(0.7, 0.1);
    let mut g = c.benchmark_group(group);
    for (name, formula) in cases {
        let expr = Builder::<Complex<f64>, 1>::new(formula, ["x"])
            .with_constants(consts.iter().cloned())
            .compile()
            .unwrap();
        let mut scratch = expr.new_scratch();
        g.bench_function(*name, |b| b.iter(|| expr.eval_with_scratch(black_box(&[x]), &mut scratch)));
    }
    g.finish();
}

/// (name, formula) pairs for the Horner benchmarks.
fn polynomial_cases() -> Vec<(&'static str, String)> {
    vec![
        ("deg2", polynomial(2)),
        ("deg5", polynomial(5)),
        ("deg10", polynomial(10)),
        // Gaps in the exponents: exercises `powi(x, gap)` in the Horner chain.
        ("sparse", "a0 + a2*x^2 + a5*x^5 + a10*x^10".to_string()),
    ]
}

/// compile/<group>/<n> for generated formulas of growing size.
fn compile_scaling(c: &mut Criterion, group: &str, sizes: &[usize], make: impl Fn(usize) -> String) {
    let mut g = c.benchmark_group(group);
    if sizes.iter().any(|&n| n >= 300) {
        g.sample_size(10);
    }
    for &n in sizes {
        let builder = Builder::<Complex<f64>, 1>::new(&make(n), ["x"]).with_max_depth(MAX_DEPTH);
        g.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| black_box(builder.compile()))
        });
    }
    g.finish();
}

/// eval_s/<group>/<n> for generated formulas of growing size.
fn eval_scaling(c: &mut Criterion, group: &str, sizes: &[usize], make: impl Fn(usize) -> String) {
    let x = Complex::new(0.7, 0.1);
    let mut g = c.benchmark_group(group);
    for &n in sizes {
        let expr = Builder::<Complex<f64>, 1>::new(&make(n), ["x"]).with_max_depth(MAX_DEPTH).compile().unwrap();
        let mut scratch = expr.new_scratch();
        g.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| expr.eval_with_scratch(black_box(&[x]), &mut scratch))
        });
    }
    g.finish();
}

// ─────────────────────────────────────────────────────────────────────────────
// compile/*
// ─────────────────────────────────────────────────────────────────────────────

fn bench_compile_basic(c: &mut Criterion) {
    compile_cases(c, "compile/basic", SIMPLE_CASES, &[]);
    compile_cases(c, "compile/practical", PRACTICAL_CASES, &practical_consts());
    compile_cases(c, "compile/diff", DIFF_CASES, &[]);
    compile_cases(c, "compile/like_terms_multi", LIKE_TERMS_CASES, &[]);
    compile_cases(c, "compile/diff_product", DIFF_PRODUCT_CASES, &[]);
}

fn bench_compile_scaling(c: &mut Criterion) {
    compile_scaling(c, "compile/deep_nesting", &[1, 10, 100, 1000], nested_sin);
    // Collapses to n*x: measures the like-term merge path in simplify() (S1).
    compile_scaling(c, "compile/like_terms", &[1, 10, 100, 1000], like_terms);
    // Distinct terms: measures the O(n^2) search in combine_like_add_terms (S1).
    compile_scaling(c, "compile/distinct_terms", &[10, 100, 1000], distinct_terms);
    // Distinct bases: measures combine_like_pow_terms (S1).
    compile_scaling(c, "compile/distinct_pows", &[10, 100, 300], distinct_pows);
    // f64 overflows around 308 digits, so stop at 300.
    compile_scaling(c, "compile/long_literal", &[1, 10, 100, 300], long_literal);
}

fn bench_compile_many_names(c: &mut Criterion) {
    // 100 constants (all folded away at compile time)
    let const_names: Vec<String> = (0..100).map(|i| format!("c{i}")).collect();
    let consts: Vec<(String, C)> = const_names.iter().map(|n| (n.clone(), Complex::new(1.0, 0.0))).collect();
    let formula = const_names.join(" + ");
    let builder = Builder::<Complex<f64>, 0>::new(&formula, []).with_constants(consts.clone());
    c.bench_function("compile/constants_many/100", |b| b.iter(|| black_box(builder.compile())));

    // 100 arguments (linear lookup in Token::try_from, P1)
    let names: [String; 100] = std::array::from_fn(|i| format!("x{i}"));
    let refs: [&str; 100] = std::array::from_fn(|i| names[i].as_str());
    let builder = Builder::<Complex<f64>, 100>::new(&sum_of_args(100), refs);
    c.bench_function("compile/args_many/100", |b| b.iter(|| black_box(builder.compile())));

    // Builder construction alone (this is what the old "compile with paren" benches measured)
    let formula = "(a+b)*(c-d)/(e+f)";
    let small: Vec<(&str, C)> = ["a", "b", "c", "d", "e", "f"].iter().map(|k| (*k, Complex::new(1.0, 0.0))).collect();
    // The constants are passed by `&str`, so cloning the input is not measured.
    c.bench_function("builder/new_with_constants/6", |b| {
        b.iter(|| black_box(Builder::<Complex<f64>, 0>::new(formula, []).with_constants(small.iter().copied())))
    });
    c.bench_function("builder/new_with_constants/100", |b| {
        b.iter(|| black_box(Builder::<Complex<f64>, 0>::new(formula, [])
            .with_constants(consts.iter().map(|(k, v)| (k.as_str(), *v)))))
    });
}

fn bench_compile_derivative_apis(c: &mut Criterion) {
    let builder = Builder::<Complex<f64>, 2>::new("sin(x)*y + exp(x*y)", ["x", "y"]);
    let mut g = c.benchmark_group("compile/derivative_api");
    g.bench_function("compile_only", |b| b.iter(|| black_box(builder.compile())));
    g.bench_function("compile_with_derivative", |b| {
        b.iter(|| black_box(builder.compile_with_derivative("x")))
    });
    g.bench_function("compile_with_all_partials", |b| {
        b.iter(|| black_box(builder.compile_with_all_partials()))
    });
    g.finish();

    // Simplifying the derivative of nested functions grows faster than linearly.
    compile_scaling_with_derivative(c, "compile/derivative_api/deep_nesting", &[10, 20, 40, 80], nested_sin);
}

/// compile/<group>/<n>: `compile_with_derivative` of generated formulas of growing size.
fn compile_scaling_with_derivative(c: &mut Criterion, group: &str, sizes: &[usize], make: impl Fn(usize) -> String) {
    let mut g = c.benchmark_group(group);
    g.sample_size(10);
    for &n in sizes {
        let builder = Builder::<Complex<f64>, 1>::new(&make(n), ["x"]).with_max_depth(MAX_DEPTH);
        g.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| black_box(builder.compile_with_derivative("x")))
        });
    }
    g.finish();
}

/// Formulas for Newton's method, `z - f(z) / f'(z)`, as a fractal renderer compiles them.
const NEWTON_CASES: &[(&str, &str)] = &[
    ("z^3-1", "z^3 - 1"),
    ("z^5-3z+1", "z^5 - 3*z + 1"),
    ("sin(z)-z", "sin(z) - z"),
    ("userfn", "g(z) - 1"),
];

/// A user-defined function with a derivative, as a renderer would register (e.g. Gamma).
fn newton_user_function() -> UserFn<C> {
    UserFn::new("g", |[z]: [C; 1]| z * z.exp())
        .with_derivative([UserFn::new("dg", |[z]: [C; 1]| (z + Complex::new(1.0, 0.0)) * z.exp())])
        .unwrap()
}

/// compile/newton/<name>: `compile_with_derivative`, which runs on every edit of the formula.
fn bench_compile_newton(c: &mut Criterion) {
    let mut g = c.benchmark_group("compile/newton");
    for (name, formula) in NEWTON_CASES {
        let builder = Builder::<Complex<f64>, 1>::new(formula, ["z"])
            .with_user_functions([newton_user_function()]);
        g.bench_function(*name, |b| b.iter(|| black_box(builder.compile_with_derivative("z"))));
    }
    g.finish();
}

/// compile/polynomial/<name>: Horner adds a pass, so its compile cost must be tracked too.
fn bench_compile_polynomial(c: &mut Criterion) {
    let consts = poly_consts(10);
    let mut g = c.benchmark_group("compile/polynomial");
    for (name, formula) in polynomial_cases() {
        let builder = Builder::<Complex<f64>, 1>::new(&formula, ["x"])
            .with_constants(consts.iter().cloned());
        g.bench_function(name, |b| b.iter(|| black_box(builder.compile())));
    }
    g.finish();
}

fn bench_compile_invalid(c: &mut Criterion) {
    compile_cases(c, "compile/invalid", INVALID_CASES, &[]);
}

// ─────────────────────────────────────────────────────────────────────────────
// eval/*
// ─────────────────────────────────────────────────────────────────────────────

fn bench_eval_basic(c: &mut Criterion) {
    // Fixed overhead of the closure (stack allocation etc.): a single constant.
    let constant = Builder::<Complex<f64>, 0>::new("42", []).compile().unwrap();
    let mut scratch = constant.new_scratch();
    c.bench_function("eval/constant", |b| b.iter(|| constant.eval(black_box(&[]))));
    c.bench_function("eval_s/constant", |b| b.iter(|| constant.eval_with_scratch(black_box(&[]), &mut scratch)));

    eval_cases_scratch(c, "eval_s/basic", SIMPLE_CASES, &[]);
    eval_cases_scratch(c, "eval_s/arith", ARITH_CASES, &[]);
    eval_cases_scratch(c, "eval_s/practical", PRACTICAL_CASES, &practical_consts());
    eval_cases_scratch(c, "eval_s/diff", DIFF_CASES, &[]);
    eval_cases_scratch(c, "eval_s/like_terms_multi", LIKE_TERMS_CASES, &[]);
    eval_cases_scratch(c, "eval_s/diff_product", DIFF_PRODUCT_CASES, &[]);
}

/// Benchmarks evaluation of formulas with constant integer exponents.
///
/// `compile()` is excluded from the measured loop (see `eval_cases_scratch`).
fn bench_eval_powi_const(c: &mut Criterion) {
    eval_cases_scratch(c, "eval_s/powi_const", POWI_CONST_CASE, &[]);
}

fn bench_eval_scaling(c: &mut Criterion) {
    eval_scaling(c, "eval_s/deep_nesting", &[1, 10, 100, 1000], nested_sin);
    eval_scaling(c, "eval_s/distinct_terms", &[1, 10, 100, 1000], distinct_terms);
}

fn bench_eval_args(c: &mut Criterion) {
    // 6 arguments instead of 6 constants, so nothing folds away.
    let args: [C; 6] = std::array::from_fn(|i| Complex::new(1.0 + i as f64 * 0.1, 0.2));
    let names = ["x0", "x1", "x2", "x3", "x4", "x5"];
    let mut g = c.benchmark_group("eval_s/args6");
    for (name, formula) in [
        ("with_paren", "(x0+x1)*(x2-x3)/(x4+x5)"),
        ("without_paren", "x0+x1*x2-x3/x4+x5"),
    ] {
        let expr = Builder::<Complex<f64>, 6>::new(formula, names).compile().unwrap();
        let mut scratch = expr.new_scratch();
        g.bench_function(name, |b| b.iter(|| expr.eval_with_scratch(black_box(&args), &mut scratch)));
    }
    g.finish();

    // 100 arguments
    let names: [String; 100] = std::array::from_fn(|i| format!("x{i}"));
    let refs: [&str; 100] = std::array::from_fn(|i| names[i].as_str());
    let args: [C; 100] = std::array::from_fn(|i| Complex::new(1.0 + i as f64 * 0.01, 0.1));
    let expr = Builder::<Complex<f64>, 100>::new(&sum_of_args(100), refs).compile().unwrap();
    let mut scratch = expr.new_scratch();
    c.bench_function("eval_s/args_many/100", |b| b.iter(|| expr.eval_with_scratch(black_box(&args), &mut scratch)));
}

fn bench_eval_user_function(c: &mut Criterion) {
    let x = Complex::new(0.7, 0.1);
    let mut g = c.benchmark_group("eval_s/user_function");

    let f = UserFn::<Complex<f64>>::new("f", |[x]| x * x + Complex::new(1.0, 0.0));
    let h = UserFn::<Complex<f64>>::new("h", |[a, b]| a * b);
    for (name, formula) in [
        ("unary_x1", "f(x)"),
        ("unary_x3", "f(x) + f(x+1) + f(x+2)"),
        ("binary", "h(x, x+1)"),
    ] {
        let expr = Builder::<Complex<f64>, 1>::new(formula, ["x"])
            .with_user_functions([f.clone(), h.clone()])
            .compile()
            .unwrap();
        let mut scratch = expr.new_scratch();
        g.bench_function(name, |b| b.iter(|| expr.eval_with_scratch(black_box(&[x]), &mut scratch)));
    }
    g.finish();

    // What calling a user-defined function adds on top of the closure itself.
    let mut g = c.benchmark_group("eval_s/overhead/user_function");
    let native = |x: C| x * x + Complex::new(1.0, 0.0);
    g.bench_function("native", |b| b.iter(|| native(black_box(x))));
    let expr = Builder::<Complex<f64>, 1>::new("f(x)", ["x"]).with_user_functions([f]).compile().unwrap();
    let mut scratch = expr.new_scratch();
    g.bench_function("formulac", |b| b.iter(|| expr.eval_with_scratch(black_box(&[x]), &mut scratch)));
    g.finish();
}

/// eval_s/newton_step/<name>: one step `z - f(z) / f'(z)`, evaluating f and f' with
/// one shared Scratch, as a fractal renderer does for each pixel.
fn bench_eval_newton_step(c: &mut Criterion) {
    let z0 = Complex::new(0.7, 0.4);
    let mut g = c.benchmark_group("eval_s/newton_step");
    for (name, formula) in NEWTON_CASES {
        let (f, df) = Builder::<Complex<f64>, 1>::new(formula, ["z"])
            .with_user_functions([newton_user_function()])
            .compile_with_derivative("z")
            .unwrap();
        let mut scratch = f.new_scratch();
        g.bench_function(*name, |b| b.iter(|| {
            let z = black_box(z0);
            let fz = f.eval_with_scratch(&[z], &mut scratch);
            let dfz = df.eval_with_scratch(&[z], &mut scratch);
            z - ComplexNum::div(fz, dfz)
        }));
    }
    g.finish();

    // The same step with f and f' in one program (`compile_with_derivative_fused`).
    let mut g = c.benchmark_group("eval_s/newton_step_fused");
    for (name, formula) in NEWTON_CASES {
        let fused = Builder::<Complex<f64>, 1>::new(formula, ["z"])
            .with_user_functions([newton_user_function()])
            .compile_with_derivative_fused("z")
            .unwrap();
        let mut scratch = fused.new_scratch();
        g.bench_function(*name, |b| b.iter(|| {
            let z = black_box(z0);
            let [fz, dfz] = fused.eval_with_scratch(&[z], &mut scratch);
            z - ComplexNum::div(fz, dfz)
        }));
    }
    g.finish();
}

/// (name, formula, the formula written in Rust)
type OverheadCase = (&'static str, &'static str, fn(C) -> C);

/// eval_s/overhead/<case>/{native,formulac}: a formula written in Rust and evaluated
/// as a compiled formula.
///
/// The numerical work is done by the same `Complex<f64>` operations on both sides,
/// so the difference approximates the cost of formulac itself (instruction dispatch
/// and the value stack). It is a guide, not an exact measure: the compiled program
/// may evaluate an equivalent form (e.g. Horner form, or one `sin_cos` for
/// `sin(x) + cos(x)`, which makes that case faster than the native code).
/// The speed of the individual functions belongs to the value type and is not measured.
fn bench_eval_overhead(c: &mut Criterion) {
    let x = Complex::new(0.7, 0.1);
    let cases: [OverheadCase; 4] = [
        ("conj", "conj(x)", |x| x.conj()),
        // Complex constants on the native side too, as in the compiled formula.
        ("polynomial", "x*x + 2*x + 1", |x| x * x + Complex::new(2.0, 0.0) * x + Complex::new(1.0, 0.0)),
        ("sin_plus_cos", "sin(x) + cos(x)", |x| x.sin() + x.cos()),
        // formulac divides with `ComplexNum::div` (`Complex::fdiv` for Complex<f64>), so the native side does too.
        ("nested", "exp(sin(x) * x) / (x + 1)", |x| ComplexNum::div((x.sin() * x).exp(), x + Complex::new(1.0, 0.0))),
    ];
    for (name, formula, native) in cases {
        let mut g = c.benchmark_group(format!("eval_s/overhead/{name}"));
        g.bench_function("native", |b| b.iter(|| native(black_box(x))));

        let expr = Builder::<Complex<f64>, 1>::new(formula, ["x"]).compile().unwrap();
        let mut scratch = expr.new_scratch();
        g.bench_function("formulac", |b| b.iter(|| expr.eval_with_scratch(black_box(&[x]), &mut scratch)));
        g.finish();
    }
}

fn bench_eval_builtin_powi(c: &mut Criterion) {
    let x = Complex::new(1.0_f64, 0.5);
    let yi = Complex::new(3.0_f64, 0.0);

    // The exponent is an argument, so it is converted with `Real::to_i32` on every call.
    let mut g = c.benchmark_group("eval_s/builtin/powi");

    let expr = Builder::<Complex<f64>, 2>::new(
        "powi(x, y)",
        ["x", "y"],
    )
    .compile()
    .unwrap();

    let mut scratch = expr.new_scratch();
    g.bench_function("parsed", |b| {
        b.iter(|| expr.eval_with_scratch(black_box(&[x, yi]), &mut scratch))
    });

    g.finish();
}

/// eval_s/derivative_api/<name>: evaluates the derivative returned by `compile_with_derivative`.
fn bench_eval_derivative_api(c: &mut Criterion) {
    let x = Complex::new(0.7, 0.1);
    let mut g = c.benchmark_group("eval_s/derivative_api");
    for (name, formula) in DIFF_CASE_SOURCES {
        // Pass the plain formula (without `diff`) so the derivative goes through `compile_with_derivative`.
        let (_, df) = Builder::<Complex<f64>, 1>::new(formula, ["x"])
            .compile_with_derivative("x")
            .unwrap();
        let mut scratch = df.new_scratch();
        g.bench_function(*name, |b| b.iter(|| df.eval_with_scratch(black_box(&[x]), &mut scratch)));
    }
    g.finish();
}

/// eval_s/polynomial/<name>: compile() is outside the loop, Scratch is reused.
fn bench_eval_polynomial(c: &mut Criterion) {
    let x = Complex::new(0.7, 0.1);
    let consts = poly_consts(10);
    let mut g = c.benchmark_group("eval_s/polynomial");
    for (name, formula) in polynomial_cases() {
        let expr = Builder::<Complex<f64>, 1>::new(&formula, ["x"])
            .with_constants(consts.iter().cloned())
            .compile()
            .unwrap();
        let mut scratch = expr.new_scratch();
        g.bench_function(name, |b| {
            b.iter(|| expr.eval_with_scratch(black_box(&[x]), &mut scratch))
        });
    }
    g.finish();
}

// ─────────────────────────────────────────────────────────────────────────────
// expr/*
// ─────────────────────────────────────────────────────────────────────────────

/// Formulas for the expression tree API, as a program that classifies terms uses it.
const EXPR_CASES: &[(&str, &str)] = &[
    ("terms", "3*z^2 - sin(z) + 1/z"),
    ("wave", "2*sin(3*z + 1) + 4*cos(3*z + 1)"),
    ("polynomial", "z^5 - 3*z^4 + 2*z^2 - z + 7"),
];

/// expr/<step>/<name>: each step of the expression tree API on its own.
fn bench_expr(c: &mut Criterion) {
    let mut g = c.benchmark_group("expr/parse");
    for (name, formula) in EXPR_CASES {
        let builder = Builder::<Complex<f64>, 1>::new(formula, ["z"]);
        g.bench_function(*name, |b| b.iter(|| black_box(builder.parse())));
    }
    g.finish();

    let parsed: Vec<_> = EXPR_CASES.iter()
        .map(|(name, formula)| (*name, Builder::<Complex<f64>, 1>::new(formula, ["z"]).parse().unwrap()))
        .collect();

    let mut g = c.benchmark_group("expr/simplify");
    for (name, expr) in &parsed {
        g.bench_function(*name, |b| b.iter(|| black_box(expr.clone().simplify())));
    }
    g.finish();

    let mut g = c.benchmark_group("expr/display");
    for (name, expr) in &parsed {
        g.bench_function(*name, |b| b.iter(|| black_box(expr.to_string())));
    }
    g.finish();

    let mut g = c.benchmark_group("expr/compile");
    for (name, expr) in &parsed {
        g.bench_function(*name, |b| b.iter(|| black_box(expr.compile())));
    }
    g.finish();

    let mut g = c.benchmark_group("expr/differentiate");
    for (name, expr) in &parsed {
        g.bench_function(*name, |b| b.iter(|| black_box(expr.differentiate(0))));
    }
    g.finish();
}

// ─────────────────────────────────────────────────────────────────────────────
// Registration
// ─────────────────────────────────────────────────────────────────────────────

criterion_group!(
    compile_benches,
    bench_compile_basic,
    bench_compile_scaling,
    bench_compile_many_names,
    bench_compile_derivative_apis,
    bench_compile_newton,
    bench_compile_polynomial,
    bench_compile_invalid,
);

criterion_group!(
    eval_benches,
    bench_eval_basic,
    bench_eval_powi_const,
    bench_eval_scaling,
    bench_eval_args,
    bench_eval_user_function,
    bench_eval_newton_step,
    bench_eval_overhead,
    bench_eval_builtin_powi,
    bench_eval_derivative_api,
    bench_eval_polynomial,
);

criterion_group!(
    expr_benches,
    bench_expr,
);

criterion_main!(compile_benches, eval_benches, expr_benches);
