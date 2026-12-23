//! core.re
//!
//! Core mathematical traits and abstractions.
//!
//! This module defines the fundamental traits for real and complex
//! number types, providing a common interface for mathematical
//! operations across different numeric implementations.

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

/// Provides common operations for real number types.
///
/// This trait abstracts over floating-point types and defines
/// basic conversions and compatibility checks.
pub trait Real: PartialEq + PartialOrd
    + Neg<Output = Self>
    + Add<Output = Self> + Sub<Output = Self>
    + Mul<Output = Self>
    + FromStr + One + Zero
{
    // Basic
    /// Creates a value from an [`f64`].
    fn from_f64(v: f64) -> Self;

    /// Converts the value to an [`i32`], using the implementation-defined conversion semantics.
    fn to_i32(&self) -> i32;

    /// Returns whether the value can be represented exactly as an [`i32`].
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

    // Others
    /// Returns the magnitude.
    fn abs(self) -> Self;
}

/// Macro rules to register `f64`, `f32` with the `Real`.
macro_rules! impl_real {
    ($($t:ident), *) => { $( impl Real for $t {
        fn from_f64(v: f64) -> Self {
            v as Self
        }

        /// Convert to i32 **without** without checking.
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

        // Others
        fn abs(self) -> Self { $t::abs(self) }
    } )* };
}

impl_real!(f32, f64);

/// Provides mathematical operations for complex number types.
///
/// This trait abstracts over complex number implementations
/// and defines trigonometric, hyperbolic, exponential,
/// logarithmic, and other common operations.
pub trait ComplexNum: Debug + Clone + PartialEq + Sized
    + Neg<Output = Self>
    + Add<Output = Self> + Sub<Output = Self>
    + Mul<Output = Self> /* + Div<Output = Self> // exclude to use fdiv of Complex<T> */
    + From<Self::Real>
    + One + Zero
{
    /// Floating-point type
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
    fn sin_cos(self) -> (Self, Self);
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
    /// Returns the magnitude as a real complex value.
    fn abs(self) -> Self::Real;
    /// Returns the complex conjugate.
    fn conj(self) -> Self;

    // Power
    /// Raises the complex value to a complex power.
    fn powc(self, rhs: Self) -> Self;
    /// Raises the complex value to an integer power.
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
        fn sin_cos(self) -> (Self, Self) { (
                <Self as num_complex::ComplexFloat>::sin(self),
                <Self as num_complex::ComplexFloat>::cos(self),
        ) }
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
    fn to_i32_truncates_and_saturates() {
        assert_eq!(2.9f64.to_i32(), 2);
        assert_eq!((-2.9f64).to_i32(), -2);
        assert_eq!(1.0e300f64.to_i32(), i32::MAX);
        assert_eq!((-1.0e300f64).to_i32(), i32::MIN);
        assert_eq!(f64::NAN.to_i32(), 0);
        assert_eq!(2147483648.0f32.to_i32(), i32::MAX);
    }

    #[test]
    fn complex_f32_and_f64_are_both_supported() {
        let f32_formula = Builder::<Complex<f32>, 1>::new("x * x + 1", ["x"]).compile().unwrap();
        assert_eq!(f32_formula.eval(&[Complex::new(2.0, 0.0)]), Complex::new(5.0, 0.0));

        let f64_formula = Builder::<Complex<f64>, 1>::new("x * x + 1", ["x"]).compile().unwrap();
        assert_eq!(f64_formula.eval(&[Complex::new(2.0, 0.0)]), Complex::new(5.0, 0.0));
    }
}
