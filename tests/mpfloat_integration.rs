//! # Multi-precision floating-point integration test sample for formulac
//!
//! ## Overview
//!
//! This file provides an **implementation example** and **integration tests** for
//! implementing the `Real` trait of `formulac` with a multi-precision floating-point library.
//!
//! ## Target Library
//!
//! Uses the `rug` crate (GNU MP / GNU MPFR bindings).
//! MPFR provides IEEE 754 compliant arbitrary-precision floating-point arithmetic.
//!
//! # rug requires system installation of C libraries (GMP, MPFR, MPC).
//! # Ubuntu/Debian: sudo apt install libgmp-dev libmpfr-dev libmpc-dev
//! # macOS (Homebrew): brew install gmp mpfr libmpc

use formulac::{
    Builder,
    UserFn,
};
use num_complex::Complex;
use num_traits::{
    One,
    Zero,
};
use rug::Float;
use std::ops::{
    Add, Div, Mul, Neg, Rem, Sub,
};

/// Arbitrary-precision floating-point number wrapper.
///
/// Holds precision (in bits) in the `prec` field,
/// and propagates the same precision in all operations.
#[derive(Debug, Clone)]
pub struct MpFloat {
    inner: Float,
}

impl MpFloat {
    /// Create a new instance with the specified precision (in bits).
    pub fn with_prec(prec: u32, value: f64) -> Self {
        Self { inner: Float::with_val(prec, value) }
    }

    /// Return the current precision (in bits).
    pub fn prec(&self) -> u32 {
        self.inner.prec()
    }

    /// Return a reference to the internal `rug::Float`.
    pub fn inner(&self) -> &Float {
        &self.inner
    }

    /// Default precision (256 bits ≈ 77 significant decimal digits).
    pub const DEFAULT_PREC: u32 = 256;

    /// Create a new instance with the default precision.
    pub fn from_f64(value: f64) -> Self {
        Self::with_prec(Self::DEFAULT_PREC, value)
    }

    /// Return the absolute value.
    pub fn abs(self) -> Self {
        Self { inner: self.inner.abs() }
    }
}

// ─── Basic arithmetic operators ──────────────────────────────────────────────────────

impl Add for MpFloat {
    type Output = Self;
    fn add(mut self, rhs: Self) -> Self {
        self.inner += &rhs.inner;
        self
    }
}
impl Sub for MpFloat {
    type Output = Self;
    fn sub(mut self, rhs: Self) -> Self {
        self.inner -= &rhs.inner;
        self
    }
}
impl Mul for MpFloat {
    type Output = Self;
    fn mul(mut self, rhs: Self) -> Self {
        self.inner *= &rhs.inner;
        self
    }
}
impl Div for MpFloat {
    type Output = Self;
    fn div(mut self, rhs: Self) -> Self {
        self.inner /= &rhs.inner;
        self
    }
}
impl Rem for MpFloat {
    type Output = Self;
    fn rem(self, rhs: Self) -> Self {
        // MPFR does not have direct rem, so calculate fmod equivalent manually
        let q = Float::with_val(self.prec(), &self.inner / &rhs.inner);
        let q_trunc = q.trunc();
        Self { inner: Float::with_val(self.prec(), &self.inner - q_trunc * &rhs.inner) }
    }
}
impl Neg for MpFloat {
    type Output = Self;
    fn neg(self) -> Self {
        Self { inner: self.inner.neg() }
    }
}

// ─── PartialEq / PartialOrd ─────────────────────────────────────────────────

impl PartialEq for MpFloat {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl PartialOrd for MpFloat {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.inner.partial_cmp(&other.inner)
    }
}

// ─── num_traits::Zero / One ──────────────────────────────────────────────────

impl Zero for MpFloat {
    fn zero() -> Self { Self::with_prec(Self::DEFAULT_PREC, 0.0) }
    fn is_zero(&self) -> bool { self.inner.is_zero() }
}

impl One for MpFloat {
    fn one() -> Self { Self::with_prec(Self::DEFAULT_PREC, 1.0) }
}

// ─── std::str::FromStr ────────────────────────────────────────────────────────

impl std::str::FromStr for MpFloat {
    type Err = rug::float::ParseFloatError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let f = Float::parse(s)
            .map(|v| Float::with_val(Self::DEFAULT_PREC, v))?;
        Ok(Self { inner: f })
    }
}

use formulac::core::Real;

impl Real for MpFloat {
    // ── Conversions ────────────────────────────────────────────────────────────────

    fn from_i32(v: i32) -> Self {
        Self { inner: Float::with_val(Self::DEFAULT_PREC, v) }
    }

    fn to_i32(&self) -> i32 {
        // rug::Float → f64 → i32 (precision is sufficient for i32 range)
        let f = self.inner.to_f64();
        if !f.is_finite() { return 0; }
        f.trunc().clamp(i32::MIN as f64, i32::MAX as f64) as i32
    }

    fn is_i32_compatible(&self) -> bool {
        let f = self.inner.to_f64();
        f.is_finite() && f.fract() == 0.0
            && f >= i32::MIN as f64 && f <= i32::MAX as f64
    }

    // ── Mathematical constants ────────────────────────────────────────────────────────────
    //
    // In rug, use Float::with_val to calculate constants with arbitrary precision.
    // Here we use DEFAULT_PREC, but it can be changed as needed.

    fn e()              -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 1.0).exp() } }
    fn pi()             -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi) } }
    fn sqrt_2()         -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 2.0).sqrt() } }
    fn tau()            -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi) * 2u32 } }
    fn ln_2()           -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 2.0).ln() } }
    fn ln_10()          -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 10.0).ln() } }
    fn log2_e()         -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 1.0).exp().log2() } }
    fn log2_10()        -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 10.0).log2() } }
    fn log10_e()        -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 1.0).exp().log10() } }
    fn log10_2()        -> Self { Self { inner: Float::with_val(Self::DEFAULT_PREC, 2.0).log10() } }

    fn frac_1_pi()      -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: Float::with_val(Self::DEFAULT_PREC, 1.0) / pi }
    }
    fn frac_2_pi()      -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: Float::with_val(Self::DEFAULT_PREC, 2.0) / pi }
    }
    fn frac_pi_2()      -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: pi / 2u32 }
    }
    fn frac_pi_3()      -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: pi / 3u32 }
    }
    fn frac_pi_4()      -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: pi / 4u32 }
    }
    fn frac_pi_6()      -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: pi / 6u32 }
    }
    fn frac_pi_8()      -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: pi / 8u32 }
    }
    fn frac_1_sqrt_2()  -> Self {
        let s = Float::with_val(Self::DEFAULT_PREC, 2.0).sqrt();
        Self { inner: Float::with_val(Self::DEFAULT_PREC, 1.0) / s }
    }
    fn frac_2_sqrt_pi() -> Self {
        let pi = Float::with_val(Self::DEFAULT_PREC, rug::float::Constant::Pi);
        Self { inner: Float::with_val(Self::DEFAULT_PREC, 2.0) / pi.sqrt() }
    }
}

use formulac::core::ComplexNum;

/// Complex number wrapper for arbitrary-precision floating-point number
#[derive(Debug, Clone)]
#[derive(PartialEq)]
pub struct MpComplex {
    pub re: MpFloat,
    pub im: MpFloat,
}

impl MpComplex {
    /// Returns the set `(re.sin(), re.cos(), im.sinh(), im.cosh())`
    fn inner_trigonometric(self) -> (MpFloat, MpFloat, MpFloat, MpFloat) {
        let (sin, cos) = self.re.inner.sin_cos(Float::new(MpFloat::DEFAULT_PREC));
        let (sinh, cosh) = self.im.inner.sinh_cosh(Float::new(MpFloat::DEFAULT_PREC));
        (MpFloat { inner: sin }, MpFloat { inner: cos }, MpFloat { inner: sinh }, MpFloat { inner: cosh })
    }

    /// Computes the inverse hyperbolic sine for the first quadrant.
    ///
    /// For moderate inputs, use a cancellation-resistant formula based on
    /// the distances from z to the branch points ±i.
    ///
    /// For large inputs, scale the input by s = max(|x|, |y|) to avoid
    /// overflow in intermediate calculations. The real part is computed
    /// without explicitly constructing A = (|z - i| + |z + i|) / 2,
    /// which may overflow even when the final result is representable.
    fn asinh_inner(self) -> Self {
        let (x, y) = (self.re, self.im);
        let two = MpFloat::from_f64(2.0);

        let scale = if x > y { x.clone() } else { y.clone() };

        if scale > two {
            // Normalize the input to avoid overflow.
            //   X = x / s, Y = y / s, t = 1 / s
            //   where s = max(x, y).
            let xs = x / scale.clone();
            let ys = y / scale.clone();
            let t = MpFloat::one() / scale.clone();

            // Im = arg(z + sqrt(1 + z^2))
            //
            // Dividing the argument of sqrt by s gives:
            //   w = sqrt(t^2 + (X + iY)^2)
            //   Im = atan2(Y + Im(w), X + Re(w))
            let im = {
                let re = (xs.clone() - ys.clone())
                    * (xs.clone() + ys.clone())
                    + t.clone() * t.clone();

                let im = two.clone() * xs.clone() * ys.clone();
                let w = MpComplex { re, im }.sqrt();
                MpFloat { inner: (ys.clone() + w.im).inner.atan2((xs.clone() + w.re).inner()) }
            };

            // Re = acosh(A)
            //
            // Instead of constructing A = s * A_scaled directly,
            // compute:
            //   acosh(A) = ln(A) + ln(1 + sqrt(1 - 1/A^2))
            //
            // This avoids overflow when A exceeds the representable range.
            let re = {
                let p = xs.inner().clone().hypot((t.clone() - ys.clone()).inner());
                let q = xs.inner().clone().hypot((t + ys).inner());

                let a_scaled = MpFloat { inner: p + q } * MpFloat::from_f64(0.5);

                // 1 / A = 1 / (s * A_scaled)
                let inv_a = (MpFloat::one() / scale.clone()) / a_scaled.clone();

                let re = scale.inner.ln()
                    + a_scaled.inner.ln()
                    + (MpFloat::one() - inv_a.clone() * inv_a).inner.sqrt().ln_1p();
                MpFloat { inner: re }
            };

            return Self { re, im };
        }

        // Moderate inputs:
        // Re = acosh(A), computed through m = A - 1 to avoid cancellation
        // when A is close to 1.
        //
        // Im = arg(z + sqrt(1 + z^2))
        let im = {
            let s = Self {
                re: (MpFloat::one() - y.clone()) * (MpFloat::one() + y.clone()) + x.clone() * x.clone(),
                im: two.clone() * x.clone() * y.clone(),
            }.sqrt();

            MpFloat { inner: (y.clone() + s.im).inner.atan2((x.clone() + s.re).inner()) }
        };

        let re = {
            let d = MpFloat::one() - y.clone();
            let e = MpFloat::one() + y;

            let p = MpFloat { inner: x.inner().clone().hypot(d.inner()) };
            let q = MpFloat { inner: x.inner().clone().hypot(e.inner()) };

            if d.inner().is_zero() || d.inner().is_sign_positive() {
                // m = x^2 * k. Keep x outside of sqrt(m * (m + 2)) so that a tiny x
                // does not underflow through x^2.
                let den = p + d;
                let k1 = if den.is_zero() { MpFloat::zero() } else { MpFloat::one() / den };
                let k = (k1 + MpFloat::one() / (q + e)) * MpFloat::from_f64(0.5);
                let m = x.clone() * x.clone() * k.clone();
                let sq = x * MpFloat { inner: (k * (m.clone() + two)).inner.sqrt() };
                MpFloat { inner: (m + sq).inner.ln_1p() }
            } else {
                let m = (p - d + x.clone() * x.clone() / (q + e)) * MpFloat::from_f64(0.5);
                MpFloat { inner: m.inner().clone().add((m.clone() * (m + two)).inner.sqrt()).ln_1p() }
            }
        };

        Self { re, im }
    }

    /// Raises `base` to a positive integer power by squaring, without redundant clones.
    fn powu(mut self, mut exp: u32) -> Self {
        debug_assert!(exp > 0);

        // Skip the low zero bits so that `result` never starts from 1.
        while exp & 1 == 0 {
            self = self.clone() * self;
            exp >>= 1;
        }
        if exp == 1 {
            return self;
        }
        let mut result = self.clone();
        exp >>= 1;
        loop {
            self = self.clone() * self;
            if exp & 1 == 1 {
                if exp == 1 {
                    return result * self; // Last multiplication: no clone needed.
                }
                result = result * self.clone();
            }
            exp >>= 1;
        }

    }
}

impl Neg for MpComplex {
    type Output = Self;
    fn neg(self) -> Self::Output {
        Self { re: -self.re, im: -self.im }
    }
}
impl Add for MpComplex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}
impl Sub for MpComplex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}
impl Mul for MpComplex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        let re = self.re.clone() * rhs.re.clone() - self.im.clone() * rhs.im.clone();
        let im = self.re * rhs.im + self.im * rhs.re;
        Self { re, im }
    }
}
impl From<MpFloat> for MpComplex {
    fn from(value: MpFloat) -> Self {
        Self { re: value, im: MpFloat::zero() }
    }
}
impl One for MpComplex {
    fn one() -> Self {
        Self { re: MpFloat::one(), im: MpFloat::zero() }
    }
    fn is_one(&self) -> bool
    where
        Self: PartialEq,
    {
        self.re.is_one() && self.im.is_zero()
    }
    fn set_one(&mut self) {
        *self = Self::one();
    }
}
impl Zero for MpComplex {
    fn zero() -> Self {
        Self { re: MpFloat::zero(), im: MpFloat::zero() }
    }
    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
    fn set_zero(&mut self) {
        *self = Self::zero();
    }
}

impl ComplexNum for MpComplex {
    type Real = MpFloat;

    // ── Basic ------------------------------------------------------------------------------
    fn re(&self) -> Self::Real { self.re.clone() }
    fn im(&self) -> Self::Real { self.im.clone() }
    fn from_parts(re: Self::Real, im: Self::Real) -> Self { Self { re, im } }

    // ── Arithmetic operator ----------------------------------------------------------------
    fn div(self, rhs: Self) -> Self {
        // (a + bi) / (c + di) = ((ac + bd) + (bc - ad)i) / (c^2 + d^2)
        // MPFR has a huge exponent range, so c^2 + d^2 does not overflow in practice.
        let denom = rhs.re.clone() * rhs.re.clone() + rhs.im.clone() * rhs.im.clone();
        let re = self.re.clone() * rhs.re.clone() + self.im.clone() * rhs.im.clone();
        let im = self.im * rhs.re - self.re * rhs.im;
        Self { re: re / denom.clone(), im: im / denom }
    }

    // ── Trigonometric functions ────────────────────────────────────────────────────────────
    fn sin(self) -> Self {
        // sin(a + bi) = sin(a) cosh(b) + i cos(a) sinh(b)
        let (sin_a, cos_a, sinh_b, cosh_b) = self.inner_trigonometric();
        Self {
            re: sin_a * cosh_b,
            im: cos_a * sinh_b,
        }
    }
    fn cos(self) -> Self {
        // cos(a + bi) = cos(a) cosh(b) - i sin(a) sinh(b)
        let (sin_a, cos_a, sinh_b, cosh_b) = self.inner_trigonometric();
        Self {
            re: cos_a * cosh_b,
            im: -(sin_a * sinh_b),
        }
    }
    fn tan(self) -> Self {
        // tan(z) = -i tanh(iz)
        let tanh = Self { re: -self.im, im: self.re }.tanh();
        Self { re: tanh.im, im: -tanh.re }
    }
    fn asin(self) -> Self {
        // Handle the real axis explicitly to preserve signed zero.
        if self.im.is_zero() {
            let w = Self { re: MpFloat::zero(), im: self.im.clone().abs() }.asinh();
            let re = if self.re.inner().is_sign_negative() { -w.im } else { w.im };
            let im = if self.im.inner().is_sign_negative() { -w.re } else { w.re };
            return Self { re, im }
        }

        // asin(z) = -i asinh(i*z)
        let sinh = Self { re: -self.im, im: self.re}.asinh();
        Self { re: sinh.im, im: -sinh.re }
    }
    fn acos(self) -> Self {
        // Kahan's formula, free of cancellation and of overflow in z^2:
        //   Re = 2 atan2(Re sqrt(1 - z), Re sqrt(1 + z))
        //   Im = asinh(Im(conj(sqrt(1 + z)) * sqrt(1 - z)))
        let on_real_axis = self.im.is_zero();
        let im_negative = self.im.inner().is_sign_negative();

        let s1 = (Self::one() - self.clone()).sqrt();
        let s2 = (Self::one() + self).sqrt();

        let re = MpFloat::from_f64(2.0) * MpFloat { inner: s1.re.inner().clone().atan2(s2.re.inner()) };
        let im = MpFloat { inner: (s2.re * s1.im - s2.im * s1.re).inner.asinh() };

        // `sqrt` ignores the sign of a zero imaginary part, so on the real axis
        // the sign of Im is set here. Im(acos(z)) has the opposite sign of Im(z),
        // which keeps acos(z) = pi/2 - asin(z) on the cuts |x| > 1 (as C99).
        let im = if on_real_axis {
            let mag = im.abs();
            if im_negative { mag } else { -mag }
        } else {
            im
        };
        Self { re, im }

    }
    fn atan(self) -> Self {
        // atan(z) = -i atanh(i*z)
        let w = Self { re: -self.im, im: self.re }.atanh();
        Self { re: w.im, im: -w.re }

    }
    fn sin_cos(self) -> (Self, Self) {
        // sin(a + bi) = sin(a) cosh(b) + i cos(a) sinh(b)
        let (sin_a, cos_a, sinh_b, cosh_b) = self.inner_trigonometric();
        let sin = Self {
            re: sin_a.clone() * cosh_b.clone(),
            im: cos_a.clone() * sinh_b.clone(),
        };
        // cos(a + bi) = cos(a) cosh(b) - i sin(a) sinh(b)
        let cos = Self {
            re: cos_a * cosh_b,
            im: -(sin_a * sinh_b),
        };
        (sin, cos)
    }

    // ── Hyperbolic functions ──────────────────────────────────────────────────────────
    fn sinh(self) -> Self {
        // sinh(z) = (exp(z) - exp(-z)) / 2 = sinh(x) cos(y) + i cosh(x) sin(y)
        let w = Self { re: self.im, im: self.re };
        let (sin_y, cos_y, sinh_x, cosh_x) = Self::inner_trigonometric(w);
        Self {
            re: sinh_x * cos_y,
            im: cosh_x * sin_y,
        }
    }
    fn cosh(self) -> Self {
        // cosh(z) = (exp(z) + exp(-z)) / 2 = cosh(x) cos(y) + i sinh(x) sin(y)
        let w = Self { re: self.im, im: self.re };
        let (sin_y, cos_y, sinh_x, cosh_x) = Self::inner_trigonometric(w);
        Self {
            re: cosh_x * cos_y,
            im: sinh_x * sin_y,
        }
    }
    fn tanh(self) -> Self {
        // tanh(x + iy) = { sinh(2x) + i sin(2y) } / { cosh(2x) + cos(2y) }
        //              ↓ t = exp(-2|x|)
        //              = { sign(x) (1 - t^2) + i 2t sin(2y) } / { 1 + 2t cos(2y) + t^2 }
        //              ↓ d = 1 - t = -exp_m1(-2|x|)
        //              = { sign(x) d * (1 + t) + i 4t sin(y) cos(y) } / { d^2 + 4t cos^2(y) }
        let (x, y) = (self.re, self.im);
        let (sin_y, cos_y) = {
            let (sin, cos) = y.inner().clone().sin_cos(Float::new(MpFloat::DEFAULT_PREC));
            (MpFloat { inner: sin }, MpFloat { inner: cos })
        };

        let mx2 = -MpFloat::from_f64(2.0) * x.clone().abs();
        let t = MpFloat { inner: mx2.inner().clone().exp() };
        let d = MpFloat { inner: -(mx2.inner().clone().exp_m1()) };
        let t4 = MpFloat::from_f64(4.0) * t.clone();
        let denom = d.clone() * d.clone() + t4.clone() * cos_y.clone() * cos_y.clone();
        let re = {
            let re = d * (MpFloat::one() + t);
            if x.inner().is_sign_negative() { -re } else { re }
        };
        Self { re: re / denom.clone(), im: t4 * sin_y * cos_y / denom }
    }
    fn asinh(self) -> Self {
        // asinh(-z) = -asinh(z)
        if self.re.inner().is_sign_negative() {
            return -((-self).asinh());
        }
        // asinh(conj(z)) = conj(asinh(z))
        if self.im.inner().is_sign_negative() {
            return (self.conj().asinh()).conj()
        }

        // Here Re >= 0 && Im >= 0
        self.asinh_inner()
    }
    fn acosh(self) -> Self {
        // acosh(z) = ln(z + sqrt(z-1) * sqrt(z+1))
        (self.clone() + (self.clone() - Self::one()).sqrt() * (self + Self::one()).sqrt()).ln()
    }
    fn atanh(self) -> Self {
        // use `atanh(-z) = -atanh(z)` to avoid `ln_p1(x)` for x ~ -1.
        if self.re.inner().is_sign_negative() {
            return -((-self).atanh());
        }

        // Re(atanh(z)) = 1/4 * ln( 1 + 4x / ( (1-x)^2 + y^2 ) )
        // Im(atanh(z)) = 1/2 * atan2(2y, 1 - x^2 - y^2)
        let (x, y) = (self.re, self.im);

        let re = {
            let x1 = MpFloat::one() - x.clone();

            // Scale the denominator to avoid overflow.
            let scale = {
                let abs_x1 = x1.clone().abs();
                let abs_y = y.clone().abs();

                let s = if abs_x1 > abs_y { abs_x1 } else { abs_y };
                if s.inner().is_sign_positive() { s } else { MpFloat::one() }
            };

            let xs = x1 / scale.clone();
            let ys = y.clone() / scale.clone();
            let denom = xs.clone() * xs + ys.clone() * ys;

            let d = MpFloat::from_f64(4.0) * (x.clone() / scale.clone()) / (scale * denom);

            MpFloat { inner: d.inner.ln_1p() } * MpFloat::from_f64(0.25)
        };

        let im = {
            // atan2 does not change when both arguments are divided by the same
            // positive value. Divide them by s^2 so that neither 2y nor x^2 + y^2
            // overflows for huge inputs. For |z| <= 1, s = 1 and nothing is rounded.
            let scale = {
                let abs_y = y.clone().abs();
                let s = if x > abs_y { x.clone() } else { abs_y };
                if s.inner().is_sign_positive() { s } else { MpFloat::one() }
            };
            let ys = y / scale.clone();

            let a = MpFloat::from_f64(2.0) * ys.clone() / scale.clone();
            // (1 - x)(1 + x) avoids cancellation in 1 - x^2 near |x| = 1.
            let b = ((MpFloat::one() - x.clone()) / scale.clone()) * ((MpFloat::one() + x) / scale)
                - ys.clone() * ys;

            MpFloat { inner: a.inner.atan2(b.inner()) } * MpFloat::from_f64(0.5)
        };

        Self { re, im }
    }

    // ── Exponential and logarithmic functions ──────────────────────────────────────────────────────────
    fn exp(self) -> Self {
        // exp(a + bi) = exp(a) * (cos(b) + i sin(b))
        let exp = self.re.inner.exp();
        let (sin, cos) = self.im.inner.sin_cos(Float::new(MpFloat::DEFAULT_PREC));

        Self {
            re: MpFloat { inner: exp.clone() * cos },
            im: MpFloat { inner: exp * sin },
        }
    }
    fn ln(self) -> Self {
        // ln(z) = ln|z| + i arg(z)
        let r = self.re.inner().clone().hypot(self.im.inner());
        let theta = self.im.inner.atan2(self.re.inner());

        Self {
            re: MpFloat { inner: r.ln() },
            im: MpFloat { inner: theta },
        }
    }
    fn log10(self) -> Self {
        let log10_e = MpFloat::log10_e();
        let ln = self.ln();
        Self { re: ln.re * log10_e.clone(), im: ln.im * log10_e }
    }

    // ── Other functions ──────────────────────────────────────────────────────────────
    fn sqrt(self) -> Self {
        if self.im.is_zero() {
            // On the real axis, keep the sign of the zero imaginary part (as C99 `csqrt`).
            if self.re.inner().is_sign_positive() {
                return Self { re: MpFloat { inner: self.re.inner.sqrt() }, im: self.im };
            }
            let mag = MpFloat { inner: (-self.re).inner.sqrt() };
            let im = if self.im.inner().is_sign_negative() { -mag } else { mag };
            return Self { re: MpFloat::zero(), im };
        }

        //  ________   _____________               _____________
        // √ a + bi = √ (r + a) / 2   + i sign(b) √ (r - a) / 2
        let r = MpFloat { inner: self.re.inner().clone().hypot(self.im.inner()) };
        let half = MpFloat::from_f64(0.5);

        let (re, im) = if self.re.inner().is_sign_positive() {
            let u = ((r * half.clone()) + self.re * half.clone()).inner.sqrt();
            (u.clone(), (self.im * half).inner.div(u))
        } else {
            let v = ((r * half.clone()) - (self.re * half.clone())).inner.sqrt();
            let v = if self.im.inner().is_sign_positive() { v } else { -v };
            ((self.im * half).inner.div(v.clone()), v)
        };

        Self { re: MpFloat { inner: re }, im: MpFloat { inner: im } }
    }
    fn abs(self) -> MpFloat { MpFloat { inner: self.re.inner.hypot(self.im.inner()) } }
    fn conj(self) -> Self { Self { re: self.re, im: -self.im } }

    // ── Power functions ────────────────────────────────────────────────────────────────
    fn powc(self, rhs: Self) -> Self {
        // z ^ w = exp(ln(z) * w)
        if self.is_zero() && rhs.re.inner().is_sign_positive() {
            return Self::zero();
        }
        (rhs * self.ln()).exp()
    }
    fn powi(self, n: i32) -> Self {
        match n {
            0 => Self::one(),
            1 => self,
            -1 => Self::one().div(self),
            _ if n > 0 => self.powu(n as u32),
            _ => Self::one().div(self).powu(n.unsigned_abs()), // Also correct for i32::MIN.
        }

    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ③ Test helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Convert MpFloat Complex to f64 Complex (for comparison)
fn to_f64(z: &MpComplex) -> Complex<f64> {
    Complex::new(z.re.inner.to_f64(), z.im.inner.to_f64())
}

/// Generate MpFloat version input values
fn mp(re: f64, im: f64) -> MpComplex {
    MpComplex {
        re: MpFloat::with_prec(MpFloat::DEFAULT_PREC, re),
        im: MpFloat::with_prec(MpFloat::DEFAULT_PREC, im),
    }
}

/// Check if result is close to expected (epsilon for f64 comparison)
fn assert_close(result: Complex<f64>, expected: Complex<f64>, eps: f64, label: &str) {
    let diff_re = (result.re - expected.re).abs();
    let diff_im = (result.im - expected.im).abs();
    assert!(
        diff_re < eps,
        "{label}: re mismatch: got {}, expected {} (diff={diff_re})",
        result.re, expected.re
    );
    assert!(
        diff_im < eps,
        "{label}: im mismatch: got {}, expected {} (diff={diff_im})",
        result.im, expected.im
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// ④ Integration tests
//
// Each test verifies the following:
//   a) formulac compiles and executes with MpFloat
//   b) Results match f64 results sufficiently (compared at f64 precision)
//   c) High precision unique to multi-precision is achieved (in some tests)
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn mp_constant_number() {
    // Numeric literals are parsed and evaluated correctly
    let f = Builder::<MpComplex, 0>::new("42", [])
        .compile()
        .expect("compile failed");
    let result = to_f64(&f.eval(&[]));
    assert_close(result, Complex::new(42.0, 0.0), 1e-10, "constant 42");
}

#[test]
fn mp_builtin_constant_pi() {
    // Built-in constant PI is calculated with multi-precision
    let f = Builder::<MpComplex, 0>::new("PI", [])
        .compile()
        .expect("compile failed");
    let result = to_f64(&f.eval(&[]));
    assert_close(result, Complex::new(std::f64::consts::PI, 0.0), 1e-15, "PI");
}

#[test]
fn mp_argument_passthrough() {
    // Arguments are passed through unchanged
    let f = Builder::<MpComplex, 1>::new("x", ["x"])
        .compile()
        .expect("compile failed");
    let result = to_f64(&f.eval(&[mp(3.5, -1.2)]));
    assert_close(result, Complex::new(3.5, -1.2), 1e-14, "argument passthrough");
}

#[test]
fn mp_addition() {
    // Addition
    let f = Builder::<MpComplex, 2>::new("x + y", ["x", "y"])
        .compile()
        .expect("compile failed");
    let x = Complex::new(2.0_f64, 1.0);
    let y = Complex::new(3.0_f64, -5.0);
    let result = to_f64(&f.eval(&[mp(x.re, x.im), mp(y.re, y.im)]));
    assert_close(result, x + y, 1e-14, "addition");
}

#[test]
fn mp_binary_operator_precedence() {
    // Operator precedence: 2 + 3 * 4 = 14
    let f = Builder::<MpComplex, 0>::new("2 + 3 * 4", [])
        .compile()
        .expect("compile failed");
    let result = to_f64(&f.eval(&[]));
    assert_close(result, Complex::new(14.0, 0.0), 1e-14, "precedence");
}

#[test]
fn mp_sin_function() {
    // sin function
    let f = Builder::<MpComplex, 1>::new("sin(x)", ["x"])
        .compile()
        .expect("compile failed");
    let x = Complex::new(1.0_f64, 0.5);
    let result = to_f64(&f.eval(&[mp(x.re, x.im)]));
    // Reference value calculated in f64
    let expected = Complex::new(
        1.0_f64.sin() * 0.5_f64.cosh(),
        1.0_f64.cos() * 0.5_f64.sinh(),
    );
    assert_close(result, expected, 1e-13, "sin(complex)");
}

#[test]
fn mp_exp_ln_roundtrip() {
    // exp(ln(z)) ≈ z (identity)
    let f = Builder::<MpComplex, 1>::new("exp(ln(x))", ["x"])
        .compile()
        .expect("compile failed");
    let x = Complex::new(2.5_f64, -1.3);
    let result = to_f64(&f.eval(&[mp(x.re, x.im)]));
    assert_close(result, x, 1e-13, "exp(ln(z)) roundtrip");
}

#[test]
fn mp_nested_expression() {
    // Nested expression: sin(x + 1)
    let f = Builder::<MpComplex, 1>::new("sin(x + 1)", ["x"])
        .compile()
        .expect("compile failed");
    let x = Complex::new(0.0_f64, 1.0);
    let result = to_f64(&f.eval(&[mp(x.re, x.im)]));
    let z = x + Complex::new(1.0, 0.0);
    let expected = Complex::new(
        z.re.sin() * z.im.cosh(),
        z.re.cos() * z.im.sinh(),
    );
    assert_close(result, expected, 1e-13, "sin(x+1)");
}

#[test]
fn mp_power_operator() {
    // Power: x^y
    let f = Builder::<MpComplex, 2>::new("pow(a, b)", ["a", "b"])
        .compile()
        .expect("compile failed");
    let a = Complex::new(2.0_f64, 0.0);
    let b = Complex::new(10.0_f64, 0.0);
    let result = to_f64(&f.eval(&[mp(a.re, a.im), mp(b.re, b.im)]));
    assert_close(result, Complex::new(1024.0, 0.0), 1e-10, "pow(2, 10)");
}

#[test]
fn mp_user_function() {
    // User-defined function: double(x) = 2 * x
    let double = UserFn::<MpComplex>::new("double", |[x]| {
        x * MpComplex { re: MpFloat::with_prec(MpFloat::DEFAULT_PREC, 2.0), im: MpFloat::zero() }
    });
    let f = Builder::<MpComplex, 1>::new("double(x)", ["x"])
        .with_user_functions([double])
        .compile()
        .expect("compile failed");
    let result = to_f64(&f.eval(&[mp(3.0, 0.0)]));
    assert_close(result, Complex::new(6.0, 0.0), 1e-14, "user fn double(3)");
}

#[test]
fn mp_ternary_user_function() {
    let poly = UserFn::<MpComplex>::new("poly", |[x, y, z]|
        mp(100.0, 0.0) * x + mp(10.0, 0.0) * y + z
    );
    let f = Builder::<MpComplex, 3>::new("poly(x, y, z)", ["x", "y", "z"])
        .with_user_functions([poly])
        .compile()
        .expect("compile failed");
    let result = to_f64(&f.eval(&[mp(1.0, 0.0), mp(2.0, 0.0), mp(3.0, 0.0)]));
    assert_close(result, Complex::new(123.0, 0.0), 1e-12, "user fn poly(1, 2, 3)");
}

#[test]
fn mp_differentiation_polynomial() {
    // diff(x^2, x) = 2*x
    let f = Builder::<MpComplex, 1>::new("diff(x^2, x)", ["x"])
        .compile()
        .expect("compile failed");
    let x = Complex::new(3.0_f64, 0.0);
    let result = to_f64(&f.eval(&[mp(x.re, x.im)]));
    assert_close(result, 2.0 * x, 1e-12, "diff(x^2, x) at x=3");
}

#[test]
fn mp_differentiation_second_order() {
    // diff(x^3, x, 2) = 6*x
    let f = Builder::<MpComplex, 1>::new("diff(x^3, x, 2)", ["x"])
        .compile()
        .expect("compile failed");
    let x = Complex::new(2.0_f64, 0.0);
    let result = to_f64(&f.eval(&[mp(x.re, x.im)]));
    assert_close(result, 6.0 * x, 1e-11, "diff(x^3, x, 2) at x=2");
}

#[test]
fn mp_differentiation_sin() {
    // diff(sin(x), x) = cos(x)
    let f = Builder::<MpComplex, 1>::new("diff(sin(x), x)", ["x"])
        .compile()
        .expect("compile failed");
    let x = Complex::new(1.0_f64, 0.0);
    let result = to_f64(&f.eval(&[mp(x.re, x.im)]));
    // Reference value for cos(1.0)
    let expected = Complex::new(1.0_f64.cos(), 0.0);
    assert_close(result, expected, 1e-13, "diff(sin(x), x) = cos(x)");
}

#[test]
fn mp_user_fn_with_derivative() {
    // User-defined function f(x) = x^2 and its derivative f'(x) = 2*x
    let df = UserFn::<MpComplex>::new("df", |[x]| {
        MpComplex { re: MpFloat::with_prec(MpFloat::DEFAULT_PREC, 2.0), im: MpFloat::zero() } * x
    });
    let func = UserFn::<MpComplex>::new("f", |[x]| x.clone() * x)
        .with_derivative(vec![df])
        .expect("derivative registration failed");

    let expr = Builder::<MpComplex, 1>::new("diff(f(x), x)", ["x"])
        .with_user_functions([func])
        .compile()
        .expect("compile failed");

    // f'(3) = 6
    let result = to_f64(&expr.eval(&[mp(3.0, 0.0)]));
    assert_close(result, Complex::new(6.0, 0.0), 1e-13, "user fn derivative f'(3)=6");
}

#[test]
fn mp_with_custom_constant() {
    // Expression with custom constant: a * x + 1
    let a = mp(2.5, 0.0);
    let f = Builder::<MpComplex, 1>::new("a * x + 1", ["x"])
        .with_constants([("a", a.clone())])
        .compile()
        .expect("compile failed");
    let x = mp(4.0, 0.0);
    let result = to_f64(&f.eval(&[x]));
    // 2.5 * 4 + 1 = 11
    assert_close(result, Complex::new(11.0, 0.0), 1e-13, "a*x+1 with custom constant");
}

#[test]
fn mp_complex_formula() {
    // Practical expression: sin(z) + a * cos(z)
    let f = Builder::<MpComplex, 1>::new("sin(z) + a * cos(z)", ["z"])
        .with_constants([("a", mp(3.0, 2.0))])
        .compile()
        .expect("compile failed");

    let z = Complex::new(1.0_f64, 0.5);
    let result = to_f64(&f.eval(&[mp(z.re, z.im)]));

    // Reference value calculated in f64
    let sin_z = Complex::new(
        1.0_f64.sin() * 0.5_f64.cosh(),
        1.0_f64.cos() * 0.5_f64.sinh(),
    );
    let cos_z = Complex::new(
        1.0_f64.cos() * 0.5_f64.cosh(),
        -(1.0_f64.sin() * 0.5_f64.sinh()),
    );
    let a = Complex::new(3.0_f64, 2.0);
    let expected = sin_z + a * cos_z;
    assert_close(result, expected, 1e-12, "sin(z) + a*cos(z)");
}

// ─────────────────────────────────────────────────────────────────────────────
// ⑤ High precision is kept end to end
//
// formulac must not route values through `f64` (literals, built-in constants,
// folded constants). These tests compare the 256-bit results with references
// written to 60 significant digits, far beyond what `f64` can hold.
// ─────────────────────────────────────────────────────────────────────────────

/// e^π - π (Gelfond's constant minus π), 60 significant digits.
const EXP_PI_MINUS_PI: &str = "19.9990999791894757672664429846690444960689368432251061724701";

/// Asserts that the real part matches `reference` within `1e-55` and the imaginary part is zero.
fn assert_high_precision(result: &MpComplex, reference: &str) {
    let reference = Float::with_val(MpFloat::DEFAULT_PREC, Float::parse(reference).unwrap());
    let diff = Float::with_val(MpFloat::DEFAULT_PREC, &result.re.inner - &reference).abs();
    let tol = Float::with_val(MpFloat::DEFAULT_PREC, Float::parse("1e-55").unwrap());
    assert!(diff < tol, "re = {}, reference = {reference}, diff = {diff}", result.re.inner);
    assert!(result.im.is_zero(), "im = {}", result.im.inner);
}

#[test]
fn mp_high_precision_exp_pi_minus_pi() {
    // Built-in constant and exp() are evaluated by the type at 256 bits.
    let f = Builder::<MpComplex, 0>::new("exp(PI) - PI", [])
        .compile()
        .expect("compile failed");
    assert_high_precision(&f.eval(&[]), EXP_PI_MINUS_PI);
}

#[test]
fn mp_high_precision_literal_is_not_rounded_to_f64() {
    // 0.1 is not representable in f64; the literal must be parsed by `MpFloat::from_str`.
    let f = Builder::<MpComplex, 0>::new("0.1 * 3", [])
        .compile()
        .expect("compile failed");
    assert_high_precision(&f.eval(&[]), "0.3");
}

// ─────────────────────────────────────────────────────────────────────────────
// ⑥ Error case: Undefined derivative
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn mp_undefined_derivative_returns_error() {
    let func = UserFn::<MpComplex>::new("f", |[x]| x);
    let result = Builder::<MpComplex, 1>::new("diff(f(x), x)", ["x"])
        .with_user_functions([func])
        .compile();
    assert!(result.is_err(), "should fail: derivative not registered");
}

// ─────────────────────────────────────────────────────────────────────────────
// ⑦ Accuracy of the sample `ComplexNum` implementation
//
// formulac only calls the `ComplexNum` methods; their numerical correctness is
// the responsibility of the implementing type. These tests compare every
// method of `MpComplex` with the `Complex<f64>` implementation, so a broken
// sample implementation is caught here and not copied by users.
// ─────────────────────────────────────────────────────────────────────────────

/// Points in all four quadrants, off the branch cuts of the inverse functions.
const REF_POINTS: [(f64, f64); 8] = [
    (1.5, -0.75), (-2.0, 0.5), (0.3, 0.4), (-0.7, -1.2),
    (0.2, -3.0), (-5.0, -0.1), (4.0, 2.5), (-0.4, 0.9),
];

/// Asserts `|got - expected| <= 1e-12 * max(1, |expected|)`.
fn assert_rel(got: Complex<f64>, expected: Complex<f64>, label: &str) {
    let tol = 1e-12 * expected.norm().max(1.0);
    let err = (got - expected).norm();
    assert!(err <= tol, "{label}: got {got}, expected {expected} (err={err:e}, tol={tol:e})");
}

#[test]
fn mp_complex_unary_methods_match_f64_reference() {
    type Mp = fn(MpComplex) -> MpComplex;
    type F64 = fn(Complex<f64>) -> Complex<f64>;
    let methods: [(&str, Mp, F64); 18] = [
        ("sin", ComplexNum::sin, ComplexNum::sin),
        ("cos", ComplexNum::cos, ComplexNum::cos),
        ("tan", ComplexNum::tan, ComplexNum::tan),
        ("asin", ComplexNum::asin, ComplexNum::asin),
        ("acos", ComplexNum::acos, ComplexNum::acos),
        ("atan", ComplexNum::atan, ComplexNum::atan),
        ("sinh", ComplexNum::sinh, ComplexNum::sinh),
        ("cosh", ComplexNum::cosh, ComplexNum::cosh),
        ("tanh", ComplexNum::tanh, ComplexNum::tanh),
        ("asinh", ComplexNum::asinh, ComplexNum::asinh),
        ("acosh", ComplexNum::acosh, ComplexNum::acosh),
        ("atanh", ComplexNum::atanh, ComplexNum::atanh),
        ("exp", ComplexNum::exp, ComplexNum::exp),
        ("ln", ComplexNum::ln, ComplexNum::ln),
        ("log10", ComplexNum::log10, ComplexNum::log10),
        ("sqrt", ComplexNum::sqrt, ComplexNum::sqrt),
        ("conj", ComplexNum::conj, ComplexNum::conj),
        ("neg", |z: MpComplex| -z, |z: Complex<f64>| -z),
    ];
    for (name, mp_fn, f64_fn) in methods {
        for (re, im) in REF_POINTS {
            let got = to_f64(&mp_fn(mp(re, im)));
            let expected = f64_fn(Complex::new(re, im));
            assert_rel(got, expected, &format!("{name}({re}{im:+}i)"));
        }
    }
}

#[test]
fn mp_complex_other_methods_match_f64_reference() {
    for (re, im) in REF_POINTS {
        let (z, mz) = (Complex::new(re, im), mp(re, im));

        let abs = ComplexNum::abs(mz.clone()).inner().to_f64();
        assert_rel(Complex::new(abs, 0.0), Complex::new(ComplexNum::abs(z), 0.0), "abs");

        let (s, c) = ComplexNum::sin_cos(mz.clone());
        assert_rel(to_f64(&s), ComplexNum::sin(z), "sin_cos.0");
        assert_rel(to_f64(&c), ComplexNum::cos(z), "sin_cos.1");

        for n in [-3, -2, -1, 0, 1, 2, 3, 7] {
            assert_rel(to_f64(&ComplexNum::powi(mz.clone(), n)), ComplexNum::powi(z, n), &format!("powi({z}, {n})"));
        }

        for (wre, wim) in REF_POINTS {
            let (w, mw) = (Complex::new(wre, wim), mp(wre, wim));
            assert_rel(to_f64(&ComplexNum::div(mz.clone(), mw.clone())), ComplexNum::div(z, w), &format!("{z} / {w}"));
            assert_rel(to_f64(&(mz.clone() * mw.clone())), z * w, &format!("{z} * {w}"));
            assert_rel(to_f64(&ComplexNum::powc(mz.clone(), mw.clone())), ComplexNum::powc(z, w), &format!("{z} ^ {w}"));
        }
    }
}

#[test]
fn mp_complex_sqrt_on_real_axis_follows_sign_of_zero() {
    // sqrt(-4 + 0i) = 2i, sqrt(-4 - 0i) = -2i (C99 csqrt)
    assert_eq!(to_f64(&ComplexNum::sqrt(mp(-4.0, 0.0))), Complex::new(0.0, 2.0));
    assert_eq!(to_f64(&ComplexNum::sqrt(mp(-4.0, -0.0))), Complex::new(0.0, -2.0));
    assert_eq!(to_f64(&ComplexNum::sqrt(mp(4.0, 0.0))), Complex::new(2.0, 0.0));
}

#[test]
fn mp_division_through_formula() {
    let f = Builder::<MpComplex, 2>::new("x / y + 1 / x", ["x", "y"])
        .compile()
        .expect("compile failed");
    let (x, y) = (Complex::new(1.5, -0.75), Complex::new(-2.0, 0.5));
    let result = to_f64(&f.eval(&[mp(x.re, x.im), mp(y.re, y.im)]));
    assert_rel(result, x / y + x.inv(), "x / y + 1 / x");
}

#[test]
fn mp_words_accepted_by_from_str_are_not_literals() {
    // `rug::Float::parse` accepts "nan" and "inf"; formulac must not hand words to it.
    for word in ["nan", "inf", "infi"] {
        assert!(Builder::<MpComplex, 0>::new(word, []).compile().is_err(), "{word}");
    }
    let f = Builder::<MpComplex, 1>::new("nan + 1", ["nan"])
        .compile()
        .expect("an argument named nan must be accepted");
    assert_close(to_f64(&f.eval(&[mp(2.0, 0.0)])), Complex::new(3.0, 0.0), 1e-14, "nan + 1 with nan = 2");
}
