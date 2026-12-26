# formulac

`formulac` is a Rust library for parsing, evaluating, and differentiating mathematical expressions.
It supports complex number types, user-defined functions, and higher-order derivatives. Its generic design allows users to choose the numerical representation and precision appropriate for their applications.
`formulac` focuses on the structure and evaluation of mathematical expressions, while the underlying numerical operations are provided by the complex number type.

## Features

- **Generic complex number types**
  - Works with types implementing the crate-defined `ComplexNum` trait.
  - Supports `num_complex::Complex<f64>` and `num_complex::Complex<f32>` out of the box.
  - Allows custom complex number implementations, including arbitrary-precision types.

- **Separation of responsibilities**
  - `formulac` focuses on parsing, structuring, compiling, and evaluating mathematical expressions.
  - Numerical operations, including mathematical functions such as `sin`, `cos`, and `exp`, are provided through the `ComplexNum` trait.
  - Users can choose the numerical implementation and precision appropriate for their applications.

- **Const-generic API**
  - The number of formula arguments is part of the type (`Builder<T, N>`), so `eval` takes `&[T; N]`.
  - No run-time check of the number of arguments is needed.

- **Reverse Polish Notation (RPN)**
  - Converts infix expressions to RPN using the Shunting-Yard algorithm.

- **Built-in mathematical operators and functions**
  - Supports `+`, `-`, `*`, `/`, `^`, and standard functions like `sin`, `cos`, `exp`, `ln`, and more.
  - See the [API Overview](#core-types--api-overview) for the list of available functions, constants, and operator symbols.

- **Abstract Syntax Tree (AST)**
  - Expressions are parsed into an AST, which is simplified and compiled into an executable structure.
  - `Builder::parse()` exposes the tree as a read-only `Expr`, so you can inspect it, simplify it, print it, or compile any part of it (see [Inspecting the Expression Tree](#inspecting-the-expression-tree)).

- **Reusable compiled formulas**
  - `Builder::compile()` returns a `CompiledFormula<T, N>` that is evaluated with `eval(...)` or `eval_with_scratch(...)`.
  - One formula can be shared across threads; give each thread its own `Scratch` to avoid per-call allocation.

- **User-defined functions**
  - Easily register custom functions via `Builder::with_user_functions`.

- **Symbolic differentiation**
  - Supports the `diff(...)` operator.
  - Higher-order derivatives supported.

- **Safe and dependency-light**
  - No `unsafe`.
  - Minimal dependencies.

---

## Usage

Add `formulac` and `num-complex` (the examples use its `Complex` type) to your project:

```bash
cargo add formulac num-complex@0.4
```

### Basic Example

```rust
use num_complex::Complex;
use formulac::Builder;

fn main() {
    // 1 argument: z for T = Complex<f64>
    let expr = Builder::<Complex<f64>, 1>::new("sin(z) + a * cos(z)", ["z"])
        .with_constants([("a", Complex::new(3.0, 2.0))])
        .compile()
        .unwrap();

    let result = expr.eval(&[Complex::new(1.0, 2.0)]);
    println!("Result = {}", result);
}
```

### Using Custom Complex Number Types

`formulac` is generic over the complex number type `T`.

```rust,ignore
Builder::<Complex<f64>, 1>::new(...)
```

can be used with any type implementing the crate-defined `ComplexNum` trait.

#### Built-in Supported Types

`formulac` provides support for:

- `num_complex::Complex<f64>`
- `num_complex::Complex<f32>`

No additional implementation is required when using these types.

#### Requirements for `T`

`T` must implement the crate-defined `ComplexNum` trait, which defines the numerical operations required by `formulac`.

These operations include:

- Basic complex arithmetic
- Mathematical functions such as `sin`, `cos`, `exp`, and `ln`
- Other operations required for evaluating mathematical expressions

For other complex number implementations, users can implement `ComplexNum` for their own types.

This is particularly useful when working with:

- Arbitrary-precision complex numbers
- Custom numerical representations
- Numerical types with application-specific precision or behavior

This design separates expression processing from numerical implementation. `formulac` uses the operations provided by the `ComplexNum` implementation without managing the underlying numerical representation or guaranteeing its precision.

For full details, see the documentation of [`formulac::core::ComplexNum`](https://docs.rs/formulac/latest/formulac/core/trait.ComplexNum.html) and [`formulac::core::Real`](https://docs.rs/formulac/latest/formulac/core/trait.Real.html).

Because of Rust's orphan rule, `ComplexNum` cannot be implemented for `num_complex::Complex<YourReal>` outside this crate. Wrap your complex type in a newtype instead; `tests/mpfloat_integration.rs` has a complete example built on an arbitrary-precision float.

### Registering a Custom Function

You can register custom functions using `Builder::with_user_functions`.

```rust
use num_complex::Complex;
use formulac::{Builder, UserFn};

fn main() {
    // Define a function f(x) = x^2 + 1
    let func = UserFn::<Complex<f64>>::new(
        "f",
        |[x]| x * x + Complex::new(1.0, 0.0),
    );

    let builder = Builder::<Complex<f64>, 0>::new("f(3)", [])
        .with_user_functions([func]);

    let expr = builder.compile()
        .expect("Failed to compile formula with UserFn");

    assert_eq!(expr.eval(&[]), Complex::new(10.0, 0.0));

    let func2 = UserFn::<Complex<f64>>::new(
        "f", // it conflicts with the above function.
        |[x]| x + Complex::new(2.0, 1.0),
    );

    // If multiple functions with the same name are provided, the later one overrides the former.
    let expr = builder.with_user_functions([func2])
        .compile().unwrap();

    assert_eq!(expr.eval(&[]), Complex::new(5.0, 1.0));
}
```

---

## Differentiation Support

`formulac` can represent **derivative expressions** in the AST.

Built-in mathematical functions (e.g. `sin`, `cos`, `exp`, `ln`, …) already have derivative rules, except `abs` and `conj`, which are not complex-differentiable. **User-defined functions require the user to explicitly register their derivative form**.

If no derivative is provided, `diff(...)` makes `compile()` and `parse()` return `ParseError::DerivativeUndefined`. A part of the formula that does not use the variable has the derivative 0, even if it contains `abs`, `conj` or such a function (`diff(abs(y) * x, x)` is `abs(y)`).

**Note on Differential Order:**

- Only integer-order derivatives are supported; fractional derivatives are not allowed.
- The order must be an integer literal from 1 to `i8::MAX` (127). Any other order makes `compile()` and `parse()` return `ParseError::InvalidDerivativeOrder`.

### Differentiation Example

You can directly write differentiation expressions using the `diff` operator:

```rust
use num_complex::Complex;
use formulac::Builder;

fn main() {
    // Differentiate sin(x) with respect to x
    let formula = "diff(sin(x), x)";
    let expr = Builder::<Complex<f64>, 1>::new(formula, ["x"])
        .compile()
        .expect("Failed to compile formula");

    let result = expr.eval(&[Complex::new(1.0, 0.0)]); // evaluates cos(1)
    println!("Result = {}", result);
}
```

When computing derivatives of order 2 or higher, specify the order:

```rust
use num_complex::Complex;
use formulac::Builder;

fn main() {
    // Differentiate sin(x) with respect to x
    let formula = "diff(sin(x), x, 2)";
    let expr = Builder::<Complex<f64>, 1>::new(formula, ["x"])
        .compile()
        .expect("Failed to compile formula");

    let result = expr.eval(&[Complex::new(1.0, 0.0)]); // evaluates to -sin(1)
    println!("Result = {}", result);
}
```

### Example: User-defined function with derivative

You can define your own functions and provide derivatives for them. The derivative must be registered in the same order as the function arguments.

```rust
use num_complex::Complex;
use formulac::{Builder, UserFn};

fn main() {
    // Define f(x) = x^2, derivative f'(x) = 2x
    let deriv = UserFn::<Complex<f64>>::new(
        "df",
        |[x]| Complex::new(2.0, 0.0) * x,
    );
    let func = UserFn::<Complex<f64>>::new("f", |[x]| x * x)
        .with_derivative([deriv]).unwrap();

    let expr = Builder::<Complex<f64>, 1>::new("diff(f(x), x)", ["x"])
        .with_user_functions([func])
        .compile()
        .expect("Failed to compile formula with UserFn");

    let result = expr.eval(&[Complex::new(3.0, 0.0)]); // evaluates f'(3) = 6
    println!("Result: {}", result);
}
```

### Example: Multi-variable functions (Partial derivatives)

For functions with multiple variables, you can register partial derivatives with respect to each argument. Use the same order as the function arguments.

```rust
use num_complex::Complex;
use formulac::{Builder, UserFn};

fn main() {
    // Define a partial derivative w.r.t x: ∂g/∂x = 2*x*y
    let deriv_x = UserFn::<Complex<f64>>::new(
        "dg_dx",
        |[x, y]| Complex::new(2.0, 0.0) * x * y,
    );

    // Define a partial derivative w.r.t y: ∂g/∂y = x^2 + 3*y^2
    let deriv_y = UserFn::<Complex<f64>>::new(
        "dg_dy",
        |[x, y]| x * x + Complex::new(3.0, 0.0) * y * y,
    );

    // Define g(x, y) = x^2 * y + y^3
    let func = UserFn::<Complex<f64>>::new(
        "g",
        |[x, y]| x * x * y + y * y * y,
    )
    .with_derivative([deriv_x, deriv_y]).unwrap();

    // 2 arguments: x and y
    let args = [Complex::new(2.0, 0.0), Complex::new(3.0, 0.0)];

    let expr_dx = Builder::<Complex<f64>, 2>::new("diff(g(x, y), x)", ["x", "y"])
        .with_user_functions([func.clone()])
        .compile()
        .unwrap();

    let result_dx = expr_dx.eval(&args);
    println!("∂g/∂x at (2, 3) = {}", result_dx); // 12

    let expr_dy = Builder::<Complex<f64>, 2>::new("diff(g(x, y), y)", ["x", "y"])
        .with_user_functions([func])
        .compile()
        .unwrap();

    let result_dy = expr_dy.eval(&args);
    println!("∂g/∂y at (2, 3) = {}", result_dy); // 31
}
```

## Inspecting the Expression Tree

`Builder::parse()` returns the parsed formula as an `Expr`, a read-only expression tree.

Use it when you need to analyze a formula rather than only evaluate it, for example to handle each term of a sum differently.

- `Expr::kind()` / `ExprRef::kind()` tell what a node is (`ExprKind`): a number, an argument, a unary or binary operator, or a function call. Child nodes are returned as `ExprRef`s.
- `Builder::parse()` keeps the formula as written (`x - y` stays a subtraction). `Expr::simplify()` returns the tree that `Builder::compile()` works on (`x - y` becomes `x + (-1)*y`).
- `Expr::compile()` turns a tree into a `CompiledFormula`. Use `ExprRef::to_expr()` to compile a subtree.
- `Expr` and `ExprRef` implement `Display`, which writes the tree back as a formula string.
- Arguments are reported by both index and name; `arg_index(name)` looks up an index.
- `Expr::differentiate(index)` returns the derivative tree, as used by `diff(...)` and `compile_with_derivative()`.
- `structurally_eq()` tells whether two trees or subtrees are the same, and `contains_arg(index)` tells whether a tree uses an argument.

```rust
use formulac::Builder;
use formulac::expr::{ExprKind, ExprRef};
use formulac::operators::BinaryOperatorKind;
use num_complex::Complex;

/// Collects the top-level terms of a sum.
fn terms<'a>(
    e: ExprRef<'a, Complex<f64>, 1>,
    out: &mut Vec<ExprRef<'a, Complex<f64>, 1>>,
) {
    match e.kind() {
        ExprKind::BinaryOperator {
            kind: BinaryOperatorKind::Add,
            left,
            right,
        } => {
            terms(left, out);
            terms(right, out);
        }
        _ => out.push(e),
    }
}

fn main() {
    let expr = Builder::<Complex<f64>, 1>::new("3*z^2 - sin(z) + 1/z", ["z"])
        .parse()
        .unwrap()
        .simplify();

    let mut parts = Vec::new();
    terms(expr.view(), &mut parts);

    let z = Complex::new(2.0, 0.0);
    for part in parts {
        let value = part.to_expr().compile().eval(&[z]);
        println!("{part} = {value}");
    }

    // 3*powi(z, 2) = 12+0i
    // -1*sin(z) = -0.9092974268256817+0i
    // powi(z, -1) = 0.5+-0i
}
```

Notes:

- The exact shape of a simplified tree (term order, how a negation is written, ...) is an implementation detail and may change between versions; only the value it computes is meant to stay the same. Use the tree from `Builder::parse()` when you need the formula as written.
- `Expr` is not `Send` or `Sync`. Compile it into a `CompiledFormula` to share it across threads.
- `ExprKind`, `UnaryOperatorKind` and `BinaryOperatorKind` are `#[non_exhaustive]`; include a wildcard arm when matching them.

## Core Types & API Overview

- **`Builder<T, const N: usize>`**

  Compiles a formula string into a structure `CompiledFormula` that evaluates the expression for given variable values.

  `T` is the complex number type and must implement `ComplexNum`.

- **`CompiledFormula<T, const N: usize>`**

  The compiled, immutable formula returned by `Builder::compile()`.

  `eval(&args)` evaluates it with a freshly allocated working stack; `eval_with_scratch(&args, &mut scratch)` reuses a `Scratch`.

  Arguments are passed by reference and are not cloned by the API boundary. Cloning is cheap (the compiled program is shared via `Arc`).

- **`CompiledFormulas<T, const N: usize, const M: usize>`**

  `M` formulas compiled into one program, whose `eval` returns `[T; M]`. A subexpression they share is evaluated once.

  `Builder::compile_with_derivative_fused(var)` gives a formula with its derivative (`[f, df]`, for Newton's method), and `Expr::compile_all([&a, &b, ...])` any trees.

  Both can print their instructions with `disassemble()`, to see what an evaluation does (the format is not stable).

- **`Scratch<T>`**

  A reusable working buffer for `eval_with_scratch`. Use one per thread; never share it.

- **`UserFn<T>`**

  Represents a user-defined function.

  Accepts a fixed-size array `[T; N]` as arguments, where `T` implements `ComplexNum`.

- **`Expr<T, const N: usize>`, `ExprRef<'a, T, N>`, `ExprKind<'a, T, N>`**

  A read-only view of the expression tree, returned by `Builder::parse()`.

  `Expr` owns the tree, `ExprRef` refers to one node, and `ExprKind` tells what the node is. `Expr` can also be simplified, differentiated, compiled and printed.

### Notes on Design

- `T` is **not required to implement `Copy`**
  - Enables support for complex number types backed by heavy numerical representations (e.g., arbitrary-precision types).

- Values are handled via `Clone`
  - Cost depends on the underlying type.
  - For small types (e.g., `Complex<f64>`), this is negligible.
  - For large types, this trades performance for flexibility.

- A subexpression that occurs more than once is evaluated once
  - Its value is kept (by `Clone`) for the later occurrences, as in `sin(x*y) + exp(x*y)`.
  - `sin(u)` and `cos(u)` with the same `u` are computed together with `ComplexNum::sin_cos`, also when they are apart.
  - User-defined functions are assumed to be pure, so calls with the same arguments are evaluated once too.

- Thread safety follows `T`:
  - The compiled program owns its data (constants, user functions) behind an `Arc`.
  - `CompiledFormula<T, N>` is `Send + Sync` when `T` is, and can then be shared across threads.
  - `T` itself does not have to be `Send` or `Sync`; such a formula is simply used on one thread.
  - The only mutable state is the `Scratch` buffer: give each thread its own.

- Formulas are nested at most 128 levels deep by default:
  - Parsing, simplifying, differentiating and compiling are recursive, and a formula nested too deeply would overflow the thread's stack and abort the process. Such a formula is rejected with `ParseError::TooDeep` instead.
  - Every operator and function call is a level, so a sum of 200 terms is 200 levels deep; parentheses are not. Derivatives taken with `diff` count with their own depth, which grows with the order.
  - The default leaves room for a derivative on a 2 MiB thread stack in a debug build. On a thread with a larger stack, raise it with `Builder::with_max_depth`.

### Available mathematical constants

| String | Value | Description |
| --- | --- | --- |
| `E` | `e` | The base of natural logarithm (≈ 2.71828) |
| `FRAC_1_PI` | `1 / π` | Reciprocal of π |
| `FRAC_1_SQRT_2` | `1 / √2` | Reciprocal of square root of 2 |
| `FRAC_2_PI` | `2 / π` | 2 divided by π |
| `FRAC_2_SQRT_PI` | `2 / √π` | 2 divided by square root of π |
| `FRAC_PI_2` | `π / 2` | Half of π |
| `FRAC_PI_3` | `π / 3` | One-third of π |
| `FRAC_PI_4` | `π / 4` | One-fourth of π |
| `FRAC_PI_6` | `π / 6` | One-sixth of π |
| `FRAC_PI_8` | `π / 8` | One-eighth of π |
| `LN_2` | `ln(2)` | Natural logarithm of 2 |
| `LN_10` | `ln(10)` | Natural logarithm of 10 |
| `LOG2_10` | `log2(10)` | Base-2 logarithm of 10 |
| `LOG2_E` | `log2(e)` | Base-2 logarithm of e |
| `LOG10_2` | `log10(2)` | Base-10 logarithm of 2 |
| `LOG10_E` | `log10(e)` | Base-10 logarithm of e |
| `PI` | `π` | Ratio of circle circumference to diameter |
| `SQRT_2` | `√2` | Square root of 2 |
| `TAU` | `2 * π` | Full circle in radians |

The values are provided by the `Real` implementation of the number type, so they are as precise as the type.

If a name is used for more than one thing, it is resolved in this order:
a numeric literal (including the imaginary unit `i`), `diff`, an argument given to `Builder::new`,
a constant given to `Builder::with_constants`, a built-in constant, a built-in function,
then a user-defined function. For example, `Builder::new("E + 1", ["E"])`
uses the argument `E`, and `with_constants([("E", ...)])` replaces the built-in `E`.
A name that could therefore never be used makes `parse()` and `compile()` return
`ParseError::NameConflict`: an argument given twice, an argument or a constant named `i`
or `diff`, and a user-defined function named like an argument, a constant or a built-in
function (e.g. `sin`).

### Available unary operators

| String | Function | Description |
| --- | --- | --- |
| `+` | `Positive` | Identity operator |
| `-` | `Negative` | Negation operator |

A minus sign in front of a number or a constant is part of that number: `-4` is
`0 - 4`, that is `-4+0i`. Functions with a branch cut on the negative real axis
therefore give their principal value (`sqrt(-4)` is `2i`, `ln(-1)` is `iπ`).
In front of anything else, `-x` negates both parts of `x`, so for `Complex<f64>`
`-z` with `z = 4+0i` gives `-4-0i`.

### Available binary operators

| String | Function | Description |
| --- | --- | --- |
| `+` | `Add` | Addition |
| `-` | `Sub` | Subtraction |
| `*` | `Mul` | Multiplication |
| `/` | `Div` | Division |
| `^` | `Pow` | Power (x^y) |

### Available Functions

| String | Function | Description |
| --- | --- | --- |
| `sin` | `Sin(x)` | Sine function |
| `cos` | `Cos(x)` | Cosine function |
| `tan` | `Tan(x)` | Tangent function |
| `asin` | `Asin(x)` | Arc sine |
| `acos` | `Acos(x)` | Arc cosine |
| `atan` | `Atan(x)` | Arc tangent |
| `sinh` | `Sinh(x)` | Hyperbolic sine |
| `cosh` | `Cosh(x)` | Hyperbolic cosine |
| `tanh` | `Tanh(x)` | Hyperbolic tangent |
| `asinh` | `Asinh(x)` | Hyperbolic arcsine |
| `acosh` | `Acosh(x)` | Hyperbolic arccosine |
| `atanh` | `Atanh(x)` | Hyperbolic arctangent |
| `exp` | `Exp(x)` | Exponential function e^x |
| `ln` | `Ln(x)` | Natural logarithm |
| `log10` | `Log10(x)` | Base-10 logarithm |
| `sqrt` | `Sqrt(x)` | Square root |
| `abs` | `Abs(x)` | Absolute value |
| `conj` | `Conj(x)` | Complex conjugate |
| `pow` | `Pow(x, y)` | x raised to y (complex exponent) |
| `powi` | `Powi(x, n)` | x raised to integer n |

These functions are evaluated using the operations provided by the underlying type's `ComplexNum` implementation. They are not registered through `UserFn`.

### Available differential operator

| String | Function | Description |
| --- | --- | --- |
| `diff(f, x)` | `diff(f, x)` | First-order derivative of `f` with respect to `x` |
| `diff(f, x, n)` | `diff(f, x, n)` | n-th order derivative of `f` with respect to `x` (**[`1`, `i8::MAX`]**) |

---

## Benchmarking

The `formulac` crate provides benchmarks using the Criterion crate to measure both compilation and execution performance.

**Note:**

- Criterion is a dev-dependency, so benchmarks are only available in development builds.
- :warning: Some benchmarks (e.g., 1000 nested operations) may take longer to run.

### Benchmark Source

The benchmarks are located in `benches/benches.rs` and cover:

- Linear expressions (many operands like polynomials)
- Nested expressions (e.g., sin(sin(...)))
- Numeric literals
- Expressions with and without parentheses
- Many constants references (up to 100 constants)
- Differentiate expressions
- Invalid expressions (error cases)
- Practical expressions (polynomials, wave functions, exponential decay)
- Evaluation overhead: the same computation written in Rust and evaluated as a compiled formula (`eval_s/overhead/*`). The speed of the functions themselves (sin, cos, pow, etc.) depends on the `ComplexNum` implementation and is not benchmarked.
- Newton's method as a fractal renderer uses it: `compile_with_derivative` (`compile/newton/*`) and one step `z - f(z)/f'(z)` with a shared `Scratch` (`eval_s/newton_step/*`), and the same step with `compile_with_derivative_fused` (`eval_s/newton_step_fused/*`)
- User-defined function calls, and their overhead over the closure itself (`eval_s/overhead/user_function`)
- The expression tree API: `parse`, `simplify`, `Display`, `Expr::compile` and `Expr::differentiate` (`expr/*`)

Multi-threaded evaluation (1 / 4 / 8 threads, using `Complex<f64>`) is measured in `benches/threads.rs`; run it with `cargo bench --bench threads`.

All benchmarks use `num_complex::Complex<f64>` and measure the performance of expression parsing, compilation, and evaluation. Numerical precision and performance comparisons between different numeric implementations are outside the scope of these benchmarks.

### Run Benchmarks

Run the benchmarks with:

```bash
cargo bench
```

Both `compile` and `exec` times are measured. Criterion generates detailed statistics and plots in `target/criterion`.

### Viewing Results

Open the generated HTML report in a browser to view benchmark results and comparisons:

```bash
xdg-open target/criterion/report/index.html
```

---

## License

Licensed under **MIT OR Apache-2.0** — choose the license that best suits your project.

---

## Contribution & Contact

Contributions, feature requests, and bug reports are welcome!

Please feel free to open issues or submit pull requests via the GitHub repository.
