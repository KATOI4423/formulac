# Changelog

## [0.10.0] - 2026-12-26

This release separates formulac from the numeric type it evaluates with,
tightens the public API, and changes several error variants. See
[Migrating from 0.9](#migrating-from-09) below.

### Breaking changes

- `Builder`, `CompiledFormula`, `UserFn` and `Expr` take the complex number
  type itself as `T` (`Builder<Complex<f64>, N>`), not its real part
  (`Builder<f64, N>`). `T` implements the new `core::ComplexNum` trait, and
  `core::Real` is reduced to what formulac needs to analyse a formula.
  `ComplexNum` is implemented for `Complex<f32>` and `Complex<f64>`.
- `ComplexMath` is replaced by `ComplexNum`.
- `constants::Constants` is no longer public. Use `Builder::with_constants`,
  `Builder::constant_names` or `constants::BUILTIN_CONSTANT_NAMES`.
- The traits `functions::Apply`, `functions::Arity` and `functions::FunctionCall`
  are removed; `FunctionKind::arity` and `UserFn::arity` are inherent methods.
- `FunctionKind` and `OperatorKind` are `#[non_exhaustive]`.
- `ParseError`:
  - `WrongReturn` is now `EmptyFormula` (for an empty formula).
  - `MissingArgs` is now `WrongArgumentCount { func, expected, found, span }`.
  - `OutOfRange` is removed.
  - `InvalidDerivativeOrder` holds the source text of the order.
  - New variants: `UnknownArgument`, `ArgumentIndexOutOfRange`, `NameConflict`
    and `TooDeep`.
  - Messages are lower case and no longer contain internal values.
  - `ParseError` and `InitializeError` are `#[non_exhaustive]` and implement
    `Clone`, `Eq` and `Hash`.
- `InitializeError::DerivativeArityMismatched` is new: `UserFn::with_derivative`
  rejects a derivative whose arity differs from the function.
- Formulas that were accepted by mistake are rejected:
  - a function name without parentheses (`sin z`),
  - `diff` with a missing comma (`diff(f, x 2)`),
  - names that could never be used: an argument named twice, an argument or
    constant named `i` or `diff`, a user-defined function named like an
    argument, a constant or a built-in function (`ParseError::NameConflict`),
  - formulas nested deeper than 128 levels, including derivatives taken with
    `diff` (`ParseError::TooDeep`; raise the limit with `Builder::with_max_depth`).
- A minus sign in front of a literal subtracts it from zero: `-4` is
  `0 - 4 = -4+0i`, not the negation `-4-0i`. Functions with a branch cut on the
  negative real axis give their principal value (`sqrt(-4) = 2i`).
- Names are resolved as arguments first, then user constants, then built-in
  constants.

### Added

- `CompiledFormulas<T, N, M>`: several formulas in one program, whose `eval`
  returns `[T; M]`. `Builder::compile_with_derivative_fused` gives a formula
  with its derivative (for Newton's method), and `Expr::compile_all` any trees.
- A subexpression that occurs more than once is evaluated once, also across the
  formulas of a `CompiledFormulas`, and `sin(u)` and `cos(u)` with the same `u`
  are computed together with `ComplexNum::sin_cos`, also when they are apart.
- `CompiledFormula::disassemble` and `CompiledFormulas::disassemble` print the
  instructions of a program; `stack_size` gives the depth of its value stack.
- `Builder::with_max_depth` and `builder::DEFAULT_MAX_DEPTH`.
- `Builder::constant_names` and `Builder::function_names`.
- `ParseError::span` and `Span::range`.
- `Scratch::new`, `Scratch::with_capacity` and `Default` for `Scratch`.
- Identifiers may contain Unicode letters, such as Greek letters.
- The chain rule for user-defined functions with registered derivatives.
- `LowerExp` and `UpperExp` for `Expr` and `ExprRef`, to print numbers in
  scientific notation.

### Changed

- Compiling a formula no longer requires `T: Send + Sync + 'static`; a
  `CompiledFormula` is `Send + Sync` when `T` is.

### Fixed

- User-defined functions with the same name but different closures are no
  longer merged by simplification.
- Division by a constant no longer overflows for large constants.
- The derivative of a subtree without the variable is zero, and the derivative
  of `powi` with a non-integer constant exponent uses the truncated exponent.
- Integer exponents are folded only when the type holds them exactly.
- A deeply nested formula or a high-order derivative no longer overflows the
  stack and aborts the process.
- Numerical fixes in `sqrt`, `pow` with a zero base, `asin`, `acos`, `atan`,
  `asinh`, `acosh` (derivative), `atanh`, `tan` and `tanh` (#10, #11).
- Folding of integer powers and nested powers with non-integer exponents.

## Migrating from 0.9

1. Use the complex type as `T`:

   ```rust,ignore
   // 0.9
   let f = Builder::<f64, 1>::new("z^2", ["z"]).compile()?;
   let g = UserFn::<f64>::new("g", |[z]| z * z);
   // 0.10
   let f = Builder::<Complex<f64>, 1>::new("z^2", ["z"]).compile()?;
   let g = UserFn::<Complex<f64>>::new("g", |[z]| z * z);
   ```

   Values passed to `with_constants` and `eval` are unchanged (`Complex<f64>`).

2. A custom number type implemented `Real` for its real type. Now implement
   `ComplexNum` for its complex type, and `Real` for the real type with the
   smaller set of methods. Because of the orphan rule, `ComplexNum` cannot be
   implemented for `num_complex::Complex<YourReal>` outside formulac: wrap it
   in a newtype (see `tests/mpfloat_integration.rs`).

3. Replace `Constants::<f64>::with_builtins().keys()` and similar with
   `constants::BUILTIN_CONSTANT_NAMES`, or `Builder::constant_names()` to
   include the constants given to the builder.

4. Call `kind.arity()` directly instead of through the `Arity` trait, and add
   a wildcard arm when matching on `FunctionKind` or `OperatorKind`.

5. Match the renamed error variants (`EmptyFormula`, `WrongArgumentCount`),
   and use `ParseError::span()` instead of matching every variant for its span.

6. If a formula is rejected with `TooDeep`, such as a sum of more than 128
   terms or a high-order derivative, raise the limit with
   `Builder::with_max_depth` and evaluate on a thread with a large enough stack.

[0.10.0]: https://github.com/KATOI4423/formulac/compare/v0.9.1...v0.10.0
