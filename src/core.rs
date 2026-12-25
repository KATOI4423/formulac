//! Core mathematical traits and abstractions.
//!
//! formulac parses, simplifies, differentiates and compiles formulas, but it
//! does not implement any numerical algorithm itself. Every numerical result
//! comes from the type `T` the formula is built for:
//!
//! - [`ComplexNum`] lists the operations a formula can perform (arithmetic and
//!   the built-in functions). Their accuracy, branch cuts and handling of
//!   special values are defined by the implementation.
//! - [`Real`] lists only what formulac needs to analyse a formula: parsing
//!   numeric literals, recognising integer exponents and derivative orders,
//!   ordering literals, and the values of the built-in constants.

use std::fmt::Debug;
use std::ops::{
    Add, Sub, Mul,
    Neg,
};
use std::str::FromStr;

use num_traits::{
    One,
    Zero,
};

/// The real part type of a [`ComplexNum`].
///
/// formulac does not compute with real numbers. This trait only provides what
/// the parser and the simplifier need to analyse a formula:
///
/// - [`FromStr`] parses numeric literals. It receives only text that starts
///   with a digit or `.` (for example `12`, `.5`, `1e-3`), never identifiers
///   and never the imaginary unit (`3i` is passed as `3`). It should reject
///   text it cannot parse completely.
/// - [`PartialEq`], [`PartialOrd`], [`Zero`] and [`One`] classify literals
///   (sign, zero, one) and order them canonically.
/// - [`Real::from_i32`], [`Real::to_i32`] and [`Real::is_i32_compatible`]
///   handle integer exponents (`powi`) and derivative orders.
/// - The constant functions give the values of the built-in constants
///   (`PI`, `E`, ...), so they are as precise as the type.
pub trait Real: PartialEq + PartialOrd
    + FromStr + One + Zero
{
    // Basic
    /// Creates the value equal to `v`.
    ///
    /// The result must convert back to `v` with [`Real::to_i32`] whenever the
    /// type can represent `v` exactly. formulac checks this before it stores an
    /// integer exponent, so a type with a narrow mantissa (such as `f32`) may
    /// round large values.
    fn from_i32(v: i32) -> Self;

    /// Converts the value to an [`i32`].
    ///
    /// The fractional part is truncated toward zero, finite values outside the
    /// `i32` range saturate to [`i32::MIN`] / [`i32::MAX`], and NaN and ±infinity
    /// give `0`.
    /// This is used for the exponent of `powi(x, n)`, whose `n` may be any value.
    fn to_i32(&self) -> i32;

    /// Returns whether the value is an integer in the `i32` range, so that
    /// [`Real::to_i32`] returns it without any change.
    fn is_i32_compatible(&self) -> bool;

    // Constants
    /// Returns Euler's number, *e*.
    fn e() -> Self;

    /// Returns 1 / π.
    fn frac_1_pi() -> Self;

    /// Returns 1 / √2.
    fn frac_1_sqrt_2() -> Self;

    /// Returns 2 / π.
    fn frac_2_pi() -> Self;

    /// Returns 2 / √π.
    fn frac_2_sqrt_pi() -> Self;

    /// Returns π / 2.
    fn frac_pi_2() -> Self;

    /// Returns π / 3.
    fn frac_pi_3() -> Self;

    /// Returns π / 4.
    fn frac_pi_4() -> Self;

    /// Returns π / 6.
    fn frac_pi_6() -> Self;

    /// Returns π / 8.
    fn frac_pi_8() -> Self;

    /// Returns ln(2).
    fn ln_2() -> Self;

    /// Returns ln(10).
    fn ln_10() -> Self;

    /// Returns log₂(10).
    fn log2_10() -> Self;

    /// Returns log₂(e).
    fn log2_e() -> Self;

    /// Returns log₁₀(2).
    fn log10_2() -> Self;

    /// Returns log₁₀(e).
    fn log10_e() -> Self;

    /// Returns π.
    fn pi() -> Self;

    /// Returns √2.
    fn sqrt_2() -> Self;

    /// Returns τ, equal to 2π.
    fn tau() -> Self;
}

/// Macro rules to register `f64`, `f32` with the `Real`.
macro_rules! impl_real {
    ($($t:ident), *) => { $( impl Real for $t {
        fn from_i32(v: i32) -> Self {
            v as Self
        }

        fn to_i32(&self) -> i32 {
            if !self.is_finite() {
                return 0;
            }

            let truncated = self.trunc();
            if truncated > i32::MAX as Self {
                i32::MAX
            } else if truncated < i32::MIN as Self {
                i32::MIN
            } else {
                truncated as i32
            }
        }

        fn is_i32_compatible(&self) -> bool {
            // `i32::MAX as f32` rounds up to 2^31, which is out of range.
            // -(i32::MIN) = 2^31 is exact in both f32 and f64, so compare against it exclusively.
            self.fract() == 0.0 && *self >= i32::MIN as Self && *self < -(i32::MIN as Self)
        }

        // Constants
        fn e() -> Self { std::$t::consts::E }
        fn frac_1_pi() -> Self { std::$t::consts::FRAC_1_PI }
        fn frac_1_sqrt_2() -> Self { std::$t::consts::FRAC_1_SQRT_2 }
        fn frac_2_pi() -> Self { std::$t::consts::FRAC_2_PI }
        fn frac_2_sqrt_pi() -> Self { std::$t::consts::FRAC_2_SQRT_PI }
        fn frac_pi_2() -> Self { std::$t::consts::FRAC_PI_2 }
        fn frac_pi_3() -> Self { std::$t::consts::FRAC_PI_3 }
        fn frac_pi_4() -> Self { std::$t::consts::FRAC_PI_4 }
        fn frac_pi_6() -> Self { std::$t::consts::FRAC_PI_6 }
        fn frac_pi_8() -> Self { std::$t::consts::FRAC_PI_8 }
        fn ln_2() -> Self { std::$t::consts::LN_2 }
        fn ln_10() -> Self { std::$t::consts::LN_10 }
        fn log2_10() -> Self { std::$t::consts::LOG2_10 }
        fn log2_e() -> Self { std::$t::consts::LOG2_E }
        fn log10_2() -> Self { std::$t::consts::LOG10_2 }
        fn log10_e() -> Self { std::$t::consts::LOG10_E }
        fn pi() -> Self { std::$t::consts::PI }
        fn sqrt_2() -> Self { std::$t::consts::SQRT_2 }
        fn tau() -> Self { std::$t::consts::TAU }
    } )* };
}

impl_real!(f32, f64);

/// The value type of a formula: the operations a formula can perform.
///
/// Each built-in function of the formula language calls the method of the
/// same name (`sin(x)` calls [`ComplexNum::sin`], `x / y` calls
/// [`ComplexNum::div`], `x ^ y` calls [`ComplexNum::powc`] or, for an integer
/// exponent, [`ComplexNum::powi`]). formulac never re-implements these
/// operations, so their accuracy, branch cuts and special values (division by
/// zero, NaN, signed zeros) are exactly those of the implementation.
///
/// The implementations for `num_complex::Complex<f32>` and `Complex<f64>` call
/// num-complex, except [`ComplexNum::sin_cos`], which evaluates the same
/// expressions as num-complex once for both results.
///
/// formulac also evaluates the same methods while simplifying, to fold
/// constant subexpressions such as `sin(1)` or `2^0.5` at compile time.
///
/// The simplifier rewrites formulas with the identities of a field, without
/// looking at values: `x * 0 → 0`, `x + 0 → x`, `x * 1 → x`, `x - x → 0`,
/// `x / x → 1`, `0 / x → 0`, `x^0 → 1`, like terms are combined and
/// `x / y` becomes `x * y^-1`. For finite values this matches the arithmetic
/// of the type up to rounding, but for non-finite values and signed zeros the
/// result can differ from calling the methods one by one (`x * 0` gives `0`
/// even for `x = inf`). [`crate::expr::Expr::compile`] on the tree from
/// [`crate::Builder::parse`] skips the simplifier, so it applies none of these
/// identities (the compiler still uses Horner form and lowers `x * y^-1` to `x / y`).
///
/// Implementations must keep these identities, which formulac relies on when
/// it rewrites a formula:
///
/// - `T::from(r)` equals `T::from_parts(r, T::Real::zero())`, and
///   `re()` / `im()` return the parts given to `from_parts`.
/// - `x.sin_cos()` equals `(x.sin(), x.cos())`.
/// - `x.powi(n)` equals `x` multiplied by itself `n` times for `n > 0`,
///   `T::one()` for `n == 0`, and `T::one().div(x.powi(-n))` for `n < 0`
///   (up to rounding).
pub trait ComplexNum: Debug + Clone + PartialEq + Sized
    + Neg<Output = Self>
    + Add<Output = Self> + Sub<Output = Self>
    + Mul<Output = Self> /* + Div<Output = Self> // exclude to use fdiv of Complex<T> */
    + From<Self::Real>
    + One + Zero
{
    /// The type of the real and imaginary parts, returned by [`re`](Self::re),
    /// [`im`](Self::im) and [`abs`](Self::abs).
    type Real: Real;

    // Basic
    /// Returns the real part of the complex number.
    fn re(&self) -> Self::Real;
    /// Returns the imaginary part of the complex number.
    fn im(&self) -> Self::Real;
    /// Creates a complex number from its real and imaginary parts.
    fn from_parts(re: Self::Real, im: Self::Real) -> Self;

    // Arithmetic operator
    /// Divides two complex numbers.
    fn div(self, rhs: Self) -> Self;

    // Trigonometric functions
    /// Returns the complex sine.
    fn sin(self) -> Self;
    /// Returns the complex cosine.
    fn cos(self) -> Self;
    /// Returns the sine and cosine of the value as `(sin, cos)`.
    ///
    /// Used when a formula contains both `sin(u)` and `cos(u)` of the same `u`.
    /// The default calls [`ComplexNum::sin`] and [`ComplexNum::cos`]; override
    /// it when both can share intermediate results.
    fn sin_cos(self) -> (Self, Self) {
        (self.clone().sin(), self.cos())
    }
    /// Returns the complex tangent.
    fn tan(self) -> Self;
    /// Returns the complex inverse sine.
    fn asin(self) -> Self;
    /// Returns the complex inverse cosine.
    fn acos(self) -> Self;
    /// Returns the complex inverse tangent.
    fn atan(self) -> Self;

    // Hyperbolic functions
    /// Returns the complex hyperbolic sine.
    fn sinh(self) -> Self;

    /// Returns the hyperbolic cosine of the value.
    fn cosh(self) -> Self;

    /// Returns the hyperbolic tangent of the value.
    fn tanh(self) -> Self;

    /// Returns the inverse hyperbolic sine of the value.
    fn asinh(self) -> Self;

    /// Returns the inverse hyperbolic cosine of the value.
    fn acosh(self) -> Self;

    /// Returns the inverse hyperbolic tangent of the value.
    fn atanh(self) -> Self;

    // Exponential and Logarithmic
    /// Returns the exponential function of the value.
    fn exp(self) -> Self;

    /// Returns the natural logarithm of the value.
    fn ln(self) -> Self;

    /// Returns the base-10 logarithm of the value.
    fn log10(self) -> Self;

    // Others
    /// Returns the square root of the value.
    fn sqrt(self) -> Self;
    /// Returns the magnitude `|z|`.
    fn abs(self) -> Self::Real;
    /// Returns the complex conjugate.
    fn conj(self) -> Self;

    // Power
    /// Raises the complex value to a complex power.
    fn powc(self, rhs: Self) -> Self;
    /// Raises the complex value to an integer power.
    ///
    /// `n` may be any `i32`, including negative values and [`i32::MIN`].
    fn powi(self, n: i32) -> Self;
}

/// Macro rules to register `num_complex::Complex<f64>`, `num_complex::Complex<f32>` with the `ComplexNum`.
macro_rules! impl_complex {
    ($($t:ty), *) => { $( impl ComplexNum for num_complex::Complex<$t> {
        type Real = $t;

        fn re(&self) -> Self::Real { self.re }
        fn im(&self) -> Self::Real { self.im }
        fn from_parts(re: $t, im: $t) -> Self { Self::new(re, im) }

        fn div(self, rhs: Self) -> Self { <Self>::fdiv(self, rhs) }

        fn sin(self) -> Self { <Self as num_complex::ComplexFloat>::sin(self) }
        fn cos(self) -> Self { <Self as num_complex::ComplexFloat>::cos(self) }
        fn sin_cos(self) -> (Self, Self) {
            // Same expressions as `Complex::sin` / `Complex::cos` in num-complex 0.4,
            // so the results are identical (apart from the sign of a NaN), but
            // sin(re), cos(re), sinh(im), cosh(im) are computed once.
            //   sin(a + bi) = sin(a) cosh(b) + i cos(a) sinh(b)
            //   cos(a + bi) = cos(a) cosh(b) - i sin(a) sinh(b)
            let (sin_re, cos_re) = (self.re.sin(), self.re.cos());
            let (sinh_im, cosh_im) = (self.im.sinh(), self.im.cosh());
            (
                Self::new(sin_re * cosh_im, cos_re * sinh_im),
                Self::new(cos_re * cosh_im, -sin_re * sinh_im),
            )
        }
        fn tan(self) -> Self { <Self as num_complex::ComplexFloat>::tan(self) }
        fn asin(self) -> Self { <Self as num_complex::ComplexFloat>::asin(self) }
        fn acos(self) -> Self { <Self as num_complex::ComplexFloat>::acos(self) }
        fn atan(self) -> Self { <Self as num_complex::ComplexFloat>::atan(self) }

        fn sinh(self) -> Self { <Self as num_complex::ComplexFloat>::sinh(self) }
        fn cosh(self) -> Self { <Self as num_complex::ComplexFloat>::cosh(self) }
        fn tanh(self) -> Self { <Self as num_complex::ComplexFloat>::tanh(self) }
        fn asinh(self) -> Self { <Self as num_complex::ComplexFloat>::asinh(self) }
        fn acosh(self) -> Self { <Self as num_complex::ComplexFloat>::acosh(self) }
        fn atanh(self) -> Self { <Self as num_complex::ComplexFloat>::atanh(self) }

        fn exp(self) -> Self { <Self as num_complex::ComplexFloat>::exp(self) }
        fn ln(self) -> Self { <Self as num_complex::ComplexFloat>::ln(self) }
        fn log10(self) -> Self { <Self as num_complex::ComplexFloat>::log10(self) }

        fn sqrt(self) -> Self { <Self as num_complex::ComplexFloat>::sqrt(self) }
        fn abs(self) -> Self::Real { <Self as num_complex::ComplexFloat>::abs(self) }
        fn conj(self) -> Self { <Self as num_complex::ComplexFloat>::conj(self) }

        fn powc(self, rhs: Self) -> Self { <Self as num_complex::ComplexFloat>::powc(self, rhs) }
        fn powi(self, n: i32) -> Self { <Self as num_complex::ComplexFloat>::powi(self, n) }
    } )* };
}

impl_complex!(f32, f64);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Builder;
    use num_complex::Complex;

    #[test]
    fn is_i32_compatible_boundaries() {
        assert!(2147483647.0f64.is_i32_compatible());
        assert!(!2147483648.0f64.is_i32_compatible());
        assert!((-2147483648.0f64).is_i32_compatible());
        assert!(!(-2147483649.0f64).is_i32_compatible());

        // 2^31 is the f32 neighbour of i32::MAX; it must not be accepted.
        assert!(!2147483648.0f32.is_i32_compatible());
        assert!((-2147483648.0f32).is_i32_compatible());
        assert!(16777216.0f32.is_i32_compatible());

        for v in [0.5f64, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!v.is_i32_compatible(), "{v}");
        }
    }

    #[test]
    fn from_i32_round_trips_through_to_i32() {
        for v in [i32::MIN, -1, 0, 1, 16777217, i32::MAX] {
            assert_eq!(f64::from_i32(v).to_i32(), v);
            assert!(f64::from_i32(v).is_i32_compatible());
        }
        // f32 cannot hold 2^24 + 1; formulac checks the round trip before using it.
        assert_ne!(f32::from_i32(16777217).to_i32(), 16777217);
    }

    #[test]
    fn to_i32_truncates_and_saturates() {
        assert_eq!(2.9f64.to_i32(), 2);
        assert_eq!((-2.9f64).to_i32(), -2);
        assert_eq!(1.0e300f64.to_i32(), i32::MAX);
        assert_eq!((-1.0e300f64).to_i32(), i32::MIN);
        assert_eq!(f64::NAN.to_i32(), 0);
        assert_eq!(f64::INFINITY.to_i32(), 0);
        assert_eq!(f64::NEG_INFINITY.to_i32(), 0);
        assert_eq!(2147483648.0f32.to_i32(), i32::MAX);
    }

    /// Values covering all quadrants, both zeros, large arguments and non-finite values.
    fn special_values() -> Vec<f64> {
        vec![0.0, -0.0, 0.5, -0.5, 1.0, -2.0, 3.0, 20.0, -700.0, 711.0, 1.0e300, -1.0e-300,
             f64::INFINITY, f64::NEG_INFINITY, f64::NAN]
    }

    /// Same bits, or both NaN: the sign of a NaN produced from `inf * 0` may
    /// differ between optimisation levels, which is not a numerical difference.
    fn same64(a: Complex<f64>, b: Complex<f64>) -> bool {
        let same = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        same(a.re, b.re) && same(a.im, b.im)
    }

    fn same32(a: Complex<f32>, b: Complex<f32>) -> bool {
        let same = |x: f32, y: f32| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        same(a.re, b.re) && same(a.im, b.im)
    }

    #[test]
    fn sin_cos_is_identical_to_sin_and_cos() {
        for re in special_values() {
            for im in special_values() {
                let z = Complex::new(re, im);
                let (s, c) = ComplexNum::sin_cos(z);
                assert!(same64(s, ComplexNum::sin(z)), "sin({z}): {s} != {}", ComplexNum::sin(z));
                assert!(same64(c, ComplexNum::cos(z)), "cos({z}): {c} != {}", ComplexNum::cos(z));

                let z = Complex::new(re as f32, im as f32);
                let (s, c) = ComplexNum::sin_cos(z);
                assert!(same32(s, ComplexNum::sin(z)), "sin({z}): {s} != {}", ComplexNum::sin(z));
                assert!(same32(c, ComplexNum::cos(z)), "cos({z}): {c} != {}", ComplexNum::cos(z));
            }
        }
    }

    #[test]
    fn complex_f32_and_f64_are_both_supported() {
        let f32_formula = Builder::<Complex<f32>, 1>::new("x * x + 1", ["x"]).compile().unwrap();
        assert_eq!(f32_formula.eval(&[Complex::new(2.0, 0.0)]), Complex::new(5.0, 0.0));

        let f64_formula = Builder::<Complex<f64>, 1>::new("x * x + 1", ["x"]).compile().unwrap();
        assert_eq!(f64_formula.eval(&[Complex::new(2.0, 0.0)]), Complex::new(5.0, 0.0));
    }
}
