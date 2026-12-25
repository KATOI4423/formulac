//! # constants.rs
//!
//! Mathematical constants used in formula parsing.
//!
//! This module provides a centralized store of predefined mathematical constants
//! (E, PI, SQRT_2, etc.) that can be referenced in expressions.

use std::collections::HashMap;

use crate::core::{
    ComplexNum,
    Real,
};

/// The constants given to a builder, on top of the built-in constants.
///
/// A constant inserted into the table takes precedence over the built-in
/// constant of the same name.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Constants<T: ComplexNum>
{
    map: HashMap<String, T>,
}

impl<T: ComplexNum> Constants<T>
{
    /// Creates a table that holds only the built-in constants.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Constructs a table from an iterator of key-value pairs.
    pub(crate) fn from<I, S, V>(items: I) -> Self
    where
        I: IntoIterator<Item = (S, V)>,
        S: Into<String>,
        T: From<V>,
    {
        let mut consts = Self::new();
        for (key, val) in items {
            consts.insert(key, val);
        }
        consts
    }

    /// Inserts a constant into the table, replacing a constant of the same name.
    pub(crate) fn insert<S, V>(&mut self, key: S, value: V)
    where
        S: Into<String>,
        T: From<V>,
    {
        self.map.insert(key.into(), T::from(value));
    }

    /// Returns the value of the constant `key`: an inserted constant, or else
    /// the built-in constant of that name.
    pub(crate) fn get<S>(&self, key: S) -> Option<T>
    where
        S: AsRef<str>,
    {
        let key = key.as_ref();
        self.map.get(key).cloned().or_else(|| Self::resolve_builtin(key))
    }

    /// Returns the names of the inserted constants (built-in constants are not included).
    pub(crate) fn keys(&self) -> impl Iterator<Item = &str>
    {
        self.map.keys().map(|s| s.as_str())
    }
}

impl<S, V, R: ComplexNum> FromIterator<(S, V)> for Constants<R>
where
    S: Into<String>,
    R: From<V>,
{
    fn from_iter<T: IntoIterator<Item = (S, V)>>(iter: T) -> Self
    {
        Self::from(iter)
    }
}

macro_rules! define_builtin_constants {
    ($( $name:expr => $func:ident ),* $(,)? ) => {
        /// Names of the built-in constants, which every formula can use.
        ///
        /// A constant given to [`Builder::with_constants`](crate::Builder::with_constants)
        /// under one of these names replaces the built-in constant.
        pub const BUILTIN_CONSTANT_NAMES: &'static [&'static str] = &[
            $( $name, )*
        ];

        impl<T: ComplexNum> Constants<T> {
            /// Helper to build builtin constants
            fn resolve_builtin(name: &str) -> Option<T> {
                match name {
                    $( $name => Some(T::from(T::Real::$func())), )*
                    _ => None,
                }
            }
        }
    };
}

define_builtin_constants! {
    "E" => e,
    "FRAC_1_PI" => frac_1_pi,
    "FRAC_1_SQRT_2" => frac_1_sqrt_2,
    "FRAC_2_PI" => frac_2_pi,
    "FRAC_2_SQRT_PI" => frac_2_sqrt_pi,
    "FRAC_PI_2" => frac_pi_2,
    "FRAC_PI_3" => frac_pi_3,
    "FRAC_PI_4" => frac_pi_4,
    "FRAC_PI_6" => frac_pi_6,
    "FRAC_PI_8" => frac_pi_8,
    "LN_2" => ln_2,
    "LN_10" => ln_10,
    "LOG2_10" => log2_10,
    "LOG2_E" => log2_e,
    "LOG10_2" => log10_2,
    "LOG10_E" => log10_e,
    "PI" => pi,
    "SQRT_2" => sqrt_2,
    "TAU" => tau,
}

impl<T: ComplexNum> Default for Constants<T>
{
    fn default() -> Self
    {
        Self { map: HashMap::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    #[test]
    fn test_new_insert_get() {
        let mut c = Constants::<Complex<f64>>::new();
        assert_eq!(c.keys().count(), 0);

        c.insert("X", Complex::new(3.25, 0.0));
        assert_eq!(c.get("X"), Some(Complex::new(3.25, 0.0)));
        assert_eq!(c.get("Y"), None);
        assert_eq!(c.keys().collect::<Vec<_>>(), ["X"]);
    }

    #[test]
    fn test_builtin_constants() {
        let c = Constants::<Complex<f64>>::new();
        for name in BUILTIN_CONSTANT_NAMES {
            assert!(c.get(name).is_some(), "{name}");
        }
        assert_eq!(c.get("PI"), Some(Complex::from(std::f64::consts::PI)));
        // Built-in constants are not inserted constants.
        assert_eq!(c.keys().count(), 0);
    }

    #[test]
    fn test_inserted_constant_overrides_builtin() {
        let mut c = Constants::<Complex<f64>>::new();
        assert_eq!(c.get("E"), Some(Complex::from(std::f64::consts::E)));
        c.insert("E", Complex::new(5.0, 0.0));
        assert_eq!(c.get("E"), Some(Complex::new(5.0, 0.0)));
        assert_eq!(c.get("PI"), Some(Complex::from(std::f64::consts::PI)));
    }

    #[test]
    fn test_from_and_from_iter() {
        let c = Constants::<Complex<f64>>::from([("A", Complex::new(1.0, 0.5))]);
        assert_eq!(c.get("A"), Some(Complex::new(1.0, 0.5)));

        let c2: Constants<Complex<f64>> = vec![("B", Complex::from(2.0f64))].into_iter().collect();
        assert_eq!(c2.get("B"), Some(Complex::new(2.0, 0.0)));
    }
}
