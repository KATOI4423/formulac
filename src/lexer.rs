//! Source positions ([`Span`]) and the imaginary unit of the formula language.
//!
//! The lexer itself is internal: it splits an input string into lexemes, each a
//! continuous piece of text with its position in the original string.
//!
//! The lexer handles identifiers, numeric literals (including decimal, scientific
//! notation, and imaginary unit), and single-character operators or punctuation.

use std::ops::Range;

/// The character used to denote the imaginary unit in numeric literals.
///
/// For example, `3i` is lexed as a single numeric lexeme representing a
/// purely imaginary value.
pub const IMAGINARY_UNIT: char = 'i';

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// A half-open byte range within the source expression.
///
/// `start` is inclusive and `end` is exclusive. The indices correspond to
/// byte offsets in the original UTF-8 source string.
pub struct Span {
    start: usize,
    end: usize,
}

impl Span {
    /// Creates an empty span with both bounds set to zero.
    pub fn new() -> Self
    {
        Self { start: 0, end: 0 }
    }

    /// Returns the inclusive start byte offset.
    pub fn start(&self) -> usize
    {
        self.start
    }

    /// Returns the exclusive end byte offset.
    pub fn end(&self) -> usize
    {
        self.end
    }

    /// Returns the span as a byte range, which can index the formula string.
    ///
    /// ```rust
    /// use formulac::Builder;
    /// use num_complex::Complex;
    ///
    /// let formula = "x + @";
    /// let err = Builder::<Complex<f64>, 1>::new(formula, ["x"]).compile().unwrap_err();
    /// assert_eq!(&formula[err.span().unwrap().range()], "@");
    /// ```
    pub fn range(&self) -> Range<usize>
    {
        self.start..self.end
    }
}

impl From<Span> for Range<usize> {
    fn from(value: Span) -> Self {
        value.range()
    }
}

impl Default for Span {
    fn default() -> Self {
        Self::new()
    }
}

impl From<Range<usize>> for Span {
    fn from(value: Range<usize>) -> Self {
        Self {
            start: value.start,
            end:   value.end,
        }
    }
}

impl std::fmt::Display for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{start}..{end}", start = self.start, end = self.end)
    }
}

type CharIter<'a> = std::iter::Peekable<std::str::CharIndices<'a>>;

#[derive(Debug, Clone)]
struct LexemeParser<'a> {
    pub(crate) input: &'a str,
    pub(crate) chars: CharIter<'a>,
}

/// Represents a single lexeme extracted from the input string.
///
/// A `Lexeme` stores a text slice and its span (start..end indices) within
/// the original input string.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Lexeme<'a> {
    text: &'a str,
    span: Span,
}

impl<'a> Lexeme<'a> {
    /// Create a new `Lexeme`.
    ///
    /// # Argument
    ///
    /// * `text` - The slice of text corresponding to the lexeme.
    /// * `span` - The range of the lexeme in the original input string.
    pub(crate) fn new(text: &'a str, span: Range<usize>) -> Self {
        Self {
            text,
            span: Span::from(span),
        }
    }

    /// Returns the text slice of the lexeme.
    pub(crate) fn text(&self) -> &str {
        self.text
    }

    /// Returns the span index (start, end) of the lexeme in the original input string.
    pub(crate) fn span(&self) -> Span {
        self.span
    }

    // Create a new `Lexeme` from `LexemeParser`
    fn from(parser: &mut LexemeParser<'a>) -> Option<Self> {
        while parser.chars.next_if(|&(_, ch)| ch.is_whitespace()).is_some() {
            continue;
        }

        let &(start_idx, ch) = parser.chars.peek()?;

        let size = Self::parse_lexeme_size(&ch, parser);
        let range = start_idx..(start_idx + size);

        Some(Self::new(&parser.input[range.clone()], range))
    }

    fn parse_lexeme_size(start: &char, parser: &mut LexemeParser<'a>) -> usize {
        match start {
            '0'..='9' | '.' => Self::parse_number(parser),
            ch if ch.is_alphabetic() || *ch == '_' => Self::parse_ident(parser),
            _ => parser.chars.next().unwrap().1.len_utf8(),
        }
    }

    /// Parses an identifier starting at `start_idx`.
    ///
    /// An identifier is a sequence of alphanumeric characters or underscores.
    ///
    /// # Returns
    ///
    /// The size of the identifier.
    fn parse_ident(parser: &mut LexemeParser<'a>) -> usize
    {
        let mut size = 0;
        while let Some(&(_, ch)) = parser.chars.peek() {
            if ch.is_alphanumeric() || ch == '_' {
                let (_, ch) = parser.chars.next().unwrap();
                size += ch.len_utf8();
            } else {
                break;
            }
        }
        size
    }

    /// Parses a numeric literal starting at `start_idx`.
    ///
    /// Supports integers, decimals, scientific notation, and the imaginary unit.
    /// `inf` and `NaN` are not numeric literals.
    ///
    /// # Returns
    ///
    /// The size of the numeric literal.
    fn parse_number(parser: &mut LexemeParser<'a>) -> usize {
        let mut size = 0;
        let mut seen_e = false;

        while let Some(&(_, ch)) = parser.chars.peek() {
            let accept = match ch {
                d if d.is_ascii_digit() || d == '.' => true,
                'e' | 'E' if !seen_e => {
                    seen_e = true;
                    if let Some((_, next)) = parser.chars.clone().nth(1)
                        && matches!(next, '+' | '-')
                    {
                        // consume the exponent marker.
                        parser.chars.next().unwrap();
                        size += ch.len_utf8();
                    }
                    true
                },
                IMAGINARY_UNIT => {
                    // the imaginary unit ends a number token
                    let (_, ch) = parser.chars.next().unwrap();
                    size += ch.len_utf8();
                    break;
                },
                _ => false,
            };

            if accept {
                let (_, ch) = parser.chars.next().unwrap();
                size += ch.len_utf8();
            } else {
                break;
            }
        }

        size
    }
}

impl<'a> std::fmt::Display for Lexeme<'a>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{name} [{start}, {end})", name=self.text, start=self.span.start, end=self.span.end)
    }
}

/// Type alias for a collection of lexemes.
pub(crate) type Lexemes<'a> = Vec<Lexeme<'a>>;

/// Splits the input string into a sequence of `Lexeme`s.
///
/// # Arguments
///
/// * `input` - The input string to lex.
///
/// # Returns
///
/// A `Vec` of lexemes representing identifiers, numbers, and single-character tokens.
pub(crate) fn from<'a>(input: &'a str) -> Lexemes<'a> {
    let mut lexemes = Lexemes::default();
    let mut parser = LexemeParser {
        input,
        chars: input.char_indices().peekable(),
    };
    while let Some(lexeme) = Lexeme::from(&mut parser) {
        lexemes.push(lexeme);
    }

    lexemes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lex_texts(input: &str) -> Vec<String> {
        from(input).iter().map(|l| l.text().to_string()).collect()
    }

    #[test]
    fn test_empty_and_whitespace() {
        let lexemes = from("");
        assert!(lexemes.is_empty());

        let lexemes = from("   \t\n  ");
        assert!(lexemes.is_empty());
    }

    #[test]
    fn test_identifiers() {
        // Simple identifier
        assert_eq!(lex_texts("x"), vec!["x"]);
        // Identifier with underscore and digits
        assert_eq!(lex_texts("var_1"), vec!["var_1"]);
        // Consecutive identifiers separated by space
        assert_eq!(lex_texts("a b_c D1"), vec!["a", "b_c", "D1"]);
    }

    #[test]
    fn test_numbers() {
        // Integer
        assert_eq!(lex_texts("123"), vec!["123"]);
        // Decimal
        assert_eq!(lex_texts("3.14"), vec!["3.14"]);
        // Scientific notation
        assert_eq!(lex_texts("1e10"), vec!["1e10"]);
        assert_eq!(lex_texts("2E-3"), vec!["2E-3"]);
        assert_eq!(lex_texts("5.0e+2"), vec!["5.0e+2"]);
        // Mixed with identifiers
        assert_eq!(lex_texts("x1 2.0"), vec!["x1", "2.0"]);
        assert_eq!(lex_texts("1e5-2"), vec!["1e5", "-", "2"]);
        assert_eq!(lex_texts("1e5+2"), vec!["1e5", "+", "2"]);
        assert_eq!(lex_texts("1e-5+2"), vec!["1e-5", "+", "2"]);
        assert_eq!(lex_texts("1e+5-2"), vec!["1e+5", "-", "2"]);
        assert_eq!(lex_texts("2e5^3"), vec!["2e5", "^", "3"]);
        assert_eq!(lex_texts("2e--2"), vec!["2e-", "-", "2"]);
        assert_eq!(lex_texts("1e"), vec!["1e"]);
    }

    #[test]
    fn test_imaginary_numbers() {
        // Imaginary unit only
        assert_eq!(lex_texts("i"), vec!["i"]);
        // Imaginary with numeric prefix
        assert_eq!(lex_texts("3i"), vec!["3i"]);
        assert_eq!(lex_texts("3.14i"), vec!["3.14i"]);
        assert_eq!(lex_texts("2e10i"), vec!["2e10i"]);
    }

    #[test]
    fn test_single_char_tokens() {
        assert_eq!(lex_texts("()+-*/^,"), vec!["(", ")", "+", "-", "*", "/", "^", ","]);
    }

    #[test]
    fn test_mixed_expression() {
        let expr = "sin(x) + 3.0i - var_1 / 2e-3";
        let expected = vec!["sin", "(", "x", ")", "+", "3.0i", "-", "var_1", "/", "2e-3"];
        assert_eq!(lex_texts(expr), expected);
    }

    #[test]
    fn test_boundary_values() {
        // Leading zeros
        assert_eq!(lex_texts("0001 0.0"), vec!["0001", "0.0"]);
        // Extremely small/large exponents
        assert_eq!(lex_texts("1e-100 1e+100"), vec!["1e-100", "1e+100"]);
        // Decimal without leading digit
        assert_eq!(lex_texts(".5 0.5"), vec![".5", "0.5"]);
    }

    #[test]
    fn test_invalid_cases() {
        // Unexpected characters are treated as single-char tokens
        assert_eq!(lex_texts("@#%"), vec!["@", "#", "%"]);
        // Mixed invalid + valid
        assert_eq!(lex_texts("x$3i"), vec!["x", "$", "3i"]);
        // Multiple consecutive symbols
        assert_eq!(lex_texts("++--**//"), vec!["+", "+", "-", "-", "*", "*", "/", "/"]);
    }

    #[test]
    fn test_whitespace_sensitivity() {
        assert_eq!(lex_texts("  x   +  3 "), vec!["x", "+", "3"]);
        assert_eq!(lex_texts("\t\na\tb\n"), vec!["a", "b"]);
    }

    #[test]
    fn test_identifier_and_number_boundary() {
        // Identifier immediately followed by number
        assert_eq!(lex_texts("var123"), vec!["var123"]);
        // Number immediately followed by identifier (should split)
        assert_eq!(lex_texts("123abc"), vec!["123", "abc"]);
    }

    #[test]
    fn test_signed_numbers_and_operators() {
        // Single-character operators
        assert_eq!(lex_texts("+ -"), vec!["+", "-"]);
        // Signed numbers
        assert_eq!(lex_texts("+3 -4.5  -2e10 +0.1"), vec!["+", "3", "-", "4.5", "-", "2e10", "+", "0.1"]);
        // Mixed with identifiers
        assert_eq!(lex_texts("x+3 y-2"), vec!["x", "+", "3", "y", "-", "2"]);
        // Edge case: consecutive signs
        assert_eq!(lex_texts("x+-y"), vec!["x", "+", "-", "y"]);
    }

    #[test]
    fn unicode_identifiers() {
        assert_eq!(lex_texts("αβ + θ1"), ["αβ", "+", "θ1"]);
    }

    #[test]
    fn non_alphabetic_symbols_stay_single_char() {
        assert_eq!(lex_texts("√3 + 2"), ["√", "3", "+", "2"]);
        assert_eq!(lex_texts("∑n"), ["∑", "n"]);
    }

    #[test]
    fn unicode_spans_are_byte_offsets() {
        let lexemes = from("αβ + x");
        let spans = [0..4, 5..6, 7..8].map(|r| r.into());

        for (lexeme, span) in lexemes.iter().zip(spans) {
            assert_eq!(lexeme.span(), span);
        }
    }
}
