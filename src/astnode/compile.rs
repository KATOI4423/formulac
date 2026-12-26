//! # astnode/compile.rs
//!
//! Compiles an [`AstNode`] tree into a flat sequence of postfix [`Instruction`]s
//! (Reverse Polish Notation) for stack-based evaluation.
//!
//! ## Entry point
//! [`AstNode::compile`] performs a depth-first traversal of the AST
//! and emits instructions in evaluation order. [`AstNode::compile_all`] does
//! the same for several trees in one program. A subexpression that occurs more
//! than once, in one tree or across trees, is evaluated once (see [`Emitter`]).
//! The resulting instruction sequence is consumed by the executor in [`crate::Builder`].

use std::collections::{
    BTreeMap,
    HashMap,
};
use std::rc::Rc;

use crate::astnode::AstNode;
use crate::core::{
    ComplexNum,
    Real,
};
use crate::functions::{
    FunctionKind,
    UserFn,
};
use crate::operators::{
    BinaryOperatorKind,
    UnaryOperatorKind,
};

/// A single executable instruction of the stack machine.
///
/// Unlike [`Token`](crate::token::Token), which exists only for the parser,
/// an `Instruction` carries no source span and no parser-only variants, so
/// the evaluator can `match` it exhaustively.
///
/// Instructions are emitted in postfix order by [`AstNode::compile`].
/// Each one consumes values from the evaluation stack and pushes exactly some results.
///
/// | Instruction                              | Pops      | Pushes | Net stack effect |
/// |------------------------------------------|-----------|--------|------------------|
/// | [`Constant`](Self::Constant)             | 0         | 1      | `+1`             |
/// | [`Argument`](Self::Argument)             | 0         | 1      | `+1`             |
/// | [`UnaryOperator`](Self::UnaryOperator)   | 1         | 1      | `0`              |
/// | [`BinaryOperator`](Self::BinaryOperator) | 2         | 1      | `-1`             |
/// | [`Function`](Self::Function)             | `arity`   | 1      | `1 - arity`      |
/// | [`SinCos`](Self::SinCos)                 | 1         | 2      | `+1`             |
/// | [`Swap`](Self::Swap)                     | 2         | 2      | `0`              |
/// | [`PowiConst`](Self::PowiConst)           | 1         | 1      | `0`              |
/// | [`UserFunction`](Self::UserFunction)     | `arity`   | 1      | `1 - arity`      |
/// | [`Store`](Self::Store)                   | 0         | 0      | `0`              |
/// | [`Stash`](Self::Stash)                   | 1         | 0      | `-1`             |
/// | [`Load`](Self::Load)                     | 0         | 1      | `+1`             |
///
/// A valid program leaves one value on the stack for each of its results,
/// and its maximum depth equals [`Program::stack_size`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Instruction<T: ComplexNum> {
    /// Pushes a clone of a numeric literal.
    Constant(T),

    /// Pushes a clone of the evaluation argument at this position.
    ///
    /// The index is resolved from the argument names when the formula is
    /// parsed, so it is always within the `N` arguments of the formula.
    Argument(usize),

    /// Pops one value, applies the unary operator, and pushes the result.
    UnaryOperator(UnaryOperatorKind),

    /// Pops the right operand, then the left operand (the right one is on top),
    /// applies the binary operator, and pushes the result.
    BinaryOperator(BinaryOperatorKind),

    /// Pops `arity` values and pushes the result of a built-in function.
    ///
    /// The arguments are consumed in their original order: the first
    /// argument is the deepest of the popped values, so `pow(x, y)` has `y`
    /// on top of the stack.
    Function(FunctionKind),

    /// Pops one value and pushes its sine and cosine, sharing intermediate calculations.
    ///
    /// When `cos_first` is true, cosine is pushed before sine; otherwise sine
    /// is pushed before cosine. This preserves the operand order of the original
    /// binary expression.
    SinCos { cos_first: bool },

    /// Swaps the two topmost values of the stack.
    ///
    /// Used after [`SinCos`](Self::SinCos) when the operand that was pushed last
    /// (the one on top) has to be consumed before the one below it.
    Swap,

    /// Pops one value, raises it to the compile-time integer power, pushes the result.
    PowiConst(i32),

    /// Pops `arity` values and pushes the result of a user-defined function.
    ///
    /// The argument order is the same as for [`Function`](Self::Function).
    UserFunction(UserFn<T>),

    /// Keeps a clone of the value on top of the stack in a slot, for a
    /// subexpression that occurs again later.
    ///
    /// Slots are numbered in the order they are written, and each is written
    /// once, so the slot is always the next one.
    Store(usize),

    /// Pops a value into a slot: the second result of a
    /// [`SinCos`](Self::SinCos) that is used elsewhere.
    Stash(usize),

    /// Pushes a clone of the value in a slot.
    Load(usize),
}

impl<T: ComplexNum> Instruction<T> {
    /// Returns the stack depth after executing this instruction.
    pub(crate) fn stack_size_after(&self, current_stack_size: usize) -> usize {
        match self {
            Self::Constant(..) | Self::Argument(..) => current_stack_size + 1,
            Self::UnaryOperator(..) => current_stack_size,
            Self::BinaryOperator(..) => current_stack_size - 1,
            // Add first, so a zero-arity function does not underflow
            Self::Function(kind) => current_stack_size + 1 - kind.arity(),
            Self::SinCos { .. } => current_stack_size + 1,
            Self::Swap => current_stack_size,
            Self::UserFunction(kind) => current_stack_size + 1 - kind.arity(),
            Self::PowiConst(..) => current_stack_size,
            Self::Store(..) => current_stack_size,
            Self::Stash(..) => current_stack_size - 1,
            Self::Load(..) => current_stack_size + 1,
        }
    }
}

/// Analyzed executable (immutable and shareable)
#[derive(Debug, Clone)]
pub(crate) struct Program<T: ComplexNum> {
    code: Vec<Instruction<T>>,
    stack_size: usize,
    slot_count: usize,
}

impl<T: ComplexNum> Program<T> {
    /// Creates a program that leaves `results` values on the stack.
    pub(crate) fn new(code: Vec<Instruction<T>>, results: usize) -> Self {
        let stack_size = Self::calc_stack_size(&code, results);
        let slot_count = code.iter()
            .filter(|i| matches!(i, Instruction::Store(..) | Instruction::Stash(..)))
            .count();

        Self {
            code,
            stack_size,
            slot_count,
        }
    }

    /// Calculates the minimum stack capacity required to evaluate this code.
    fn calc_stack_size(code: &[Instruction<T>], results: usize) -> usize {
        let (mut cur, mut max) = (0, 0);
        for instruction in code {
            cur = instruction.stack_size_after(cur);
            max = max.max(cur);
        }

        debug_assert_eq!(cur, results, "the final stack depth must be the number of results");
        max
    }

    /// The number of slots written by [`Instruction::Store`] and [`Instruction::Stash`].
    pub(crate) fn slot_count(&self) -> usize {
        self.slot_count
    }

    pub(crate) fn code(&self) -> &[Instruction<T>] {
        &self.code
    }

    pub(crate) fn stack_size(&self) -> usize {
        self.stack_size
    }
}


/// An operand of the form `trig(u)`, `c * trig(u)` or `trig(u) * c`, where `trig` is `sin` or `cos`.
struct TrigTerm<'a, T: ComplexNum> {
    /// `FunctionKind::Sin` or `FunctionKind::Cos`.
    kind: FunctionKind,
    /// The shared argument `u`.
    arg: &'a AstNode<T>,
    /// The factor next to `trig(u)`, if any.
    coeff: Option<&'a AstNode<T>>,
}

/// A fast hasher for the maps of [`Emitter`], whose keys are addresses and
/// small ids (the multiply-rotate scheme of the Firefox hasher).
///
/// The default SipHash took most of the time of a small compile. It resists
/// keys chosen to collide, which these are not: they come from the tree
/// being compiled, not from its text.
#[derive(Default)]
struct IdHasher(u64);

impl std::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(u64::from(b)));
    }

    fn write_u64(&mut self, word: u64) {
        const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(SEED);
    }

    fn write_u8(&mut self, word: u8) {
        self.write_u64(u64::from(word));
    }

    fn write_usize(&mut self, word: usize) {
        self.write_u64(word as u64);
    }
}

type IdMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<IdHasher>>;

/// A number literal ordered exactly ([`AstNode::exact_number_cmp`]), so that
/// `0` and `-0` get different ids.
struct ExactNumber<'a, T: ComplexNum>(&'a T);

impl<T: ComplexNum> Ord for ExactNumber<'_, T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        AstNode::exact_number_cmp(self.0, other.0)
    }
}

impl<T: ComplexNum> PartialOrd for ExactNumber<'_, T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: ComplexNum> PartialEq for ExactNumber<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl<T: ComplexNum> Eq for ExactNumber<'_, T> {}

/// A node in terms of the ids of its children: two subtrees get the same key
/// exactly when they compare equal with [`AstNode::exact_cmp`].
#[derive(PartialEq, Eq, Hash)]
enum NodeKey {
    Number(usize),
    Argument(usize),
    /// The variant of the node, its operator or function, and the ids of its
    /// children: the first two (`usize::MAX` if there are fewer), then the
    /// rest, so that a key for a built-in function allocates nothing.
    Inner { variant: u8, kind: usize, first: usize, second: usize, rest: Vec<usize> },
}

impl NodeKey {
    fn inner(variant: u8, kind: usize, mut children: impl Iterator<Item = usize>) -> Self {
        let first = children.next().unwrap_or(usize::MAX);
        let second = children.next().unwrap_or(usize::MAX);
        Self::Inner { variant, kind, first, second, rest: children.collect() }
    }
}

/// Emits the instructions of one or more trees, evaluating each repeated
/// subexpression once.
///
/// A subexpression that occurs more than once is kept in a slot with
/// [`Instruction::Store`] after its first evaluation, and its later occurrences
/// [`Load`](Instruction::Load) it. When a `sin(u)` and a `cos(u)` both occur,
/// the first one evaluated computes both with [`Instruction::SinCos`] and
/// [`Stash`](Instruction::Stash)es the other. This also works across the trees
/// of one program, such as a function and its derivative.
///
/// Before any code is emitted, every subtree gets an id, the same for subtrees
/// of the same value, and the occurrences of each id are counted. The code
/// generator does not emit every node it counts (for example `sin(u) + cos(u)`
/// computes `u` once, without slots), so [`Self::finish`] removes the slots
/// that are never loaded: the counts only have to be close.
struct Emitter<'a, T: ComplexNum> {
    out: Vec<Instruction<T>>,
    /// The id of every subtree, by address. A subtree shared by `Rc` is counted
    /// once more each time it occurs, without visiting it again.
    ids: IdMap<*const AstNode<T>, usize>,
    keys: IdMap<NodeKey, usize>,
    numbers: BTreeMap<ExactNumber<'a, T>, usize>,
    /// The number of occurrences of each id.
    counts: Vec<usize>,
    /// The ids of the `sin(u)` and `cos(u)` nodes, by function and the id of `u`.
    trig: IdMap<(FunctionKind, usize), usize>,
    /// The slot of each id whose value is kept.
    slots: IdMap<usize, usize>,
    next_slot: usize,
}

impl<'a, T: ComplexNum> Emitter<'a, T> {
    fn new(roots: &'a [AstNode<T>], share: bool) -> Self {
        let mut emitter = Self {
            out: Vec::new(),
            ids: IdMap::default(),
            keys: IdMap::default(),
            numbers: BTreeMap::new(),
            counts: Vec::new(),
            trig: IdMap::default(),
            slots: IdMap::default(),
            next_slot: 0,
        };
        if share {
            roots.iter().for_each(|root| { emitter.count(root); });
        }
        emitter
    }

    /// Counts an occurrence of `node` and of every subtree in it, and returns its id.
    fn count(&mut self, node: &'a AstNode<T>) -> usize {
        let id = match self.ids.get(&std::ptr::from_ref(node)) {
            Some(&id) => id,
            None => {
                let id = self.id_of(node);
                self.ids.insert(std::ptr::from_ref(node), id);
                if let AstNode::FunctionCall { kind: kind @ (FunctionKind::Sin | FunctionKind::Cos), args, .. } = node {
                    let arg = self.ids[&Rc::as_ptr(&args[0])];
                    self.trig.entry((*kind, arg)).or_insert(id);
                }
                id
            }
        };
        self.counts[id] += 1;
        id
    }

    /// Returns the id of a node not seen at this address before, counting its children.
    fn id_of(&mut self, node: &'a AstNode<T>) -> usize {
        let key = match node {
            AstNode::Number { value, .. } => {
                let next = self.numbers.len();
                NodeKey::Number(*self.numbers.entry(ExactNumber(value)).or_insert(next))
            }
            AstNode::Argument { index, .. } => NodeKey::Argument(*index),
            AstNode::UnaryOperator { kind, expr, .. } => {
                let expr = self.count(expr);
                NodeKey::inner(0, *kind as usize, [expr].into_iter())
            }
            AstNode::BinaryOperator { kind, left, right, .. } => {
                let (left, right) = (self.count(left), self.count(right));
                NodeKey::inner(1, *kind as usize, [left, right].into_iter())
            }
            AstNode::FunctionCall { kind, args, .. } => {
                let kind = *kind as usize;
                NodeKey::inner(2, kind, args.iter().map(|a| self.count(a)))
            }
            // The closure identifies the function (see `UserFn::same_fn`).
            AstNode::UserFunctionCall { func, args, .. } => {
                let kind = func.fn_addr();
                NodeKey::inner(3, kind, args.iter().map(|a| self.count(a)))
            }
            AstNode::Derivative { expr, var, order, .. } => {
                let expr = self.count(expr);
                NodeKey::inner(4, *var, [expr, *order].into_iter())
            }
        };
        let next = self.keys.len();
        let id = *self.keys.entry(key).or_insert(next);
        if id == self.counts.len() {
            self.counts.push(0);
        }
        id
    }

    fn push(&mut self, instruction: Instruction<T>) {
        self.out.push(instruction);
    }

    /// Returns the id of a node worth keeping in a slot, if it was counted.
    fn id(&self, node: &AstNode<T>) -> Option<usize> {
        if !node.can_be_shared() {
            return None;
        }
        self.ids.get(&std::ptr::from_ref(node)).copied()
    }

    fn new_slot(&mut self, id: usize) -> usize {
        let slot = self.next_slot;
        self.next_slot += 1;
        self.slots.insert(id, slot);
        slot
    }

    /// Returns the id of the `cos(u)` for `kind == Sin` (or of the `sin(u)` for
    /// `kind == Cos`) when it occurs somewhere and its value is not kept yet.
    fn unkept_partner(&self, kind: FunctionKind, arg: &AstNode<T>) -> Option<usize> {
        let partner = match kind {
            FunctionKind::Sin => FunctionKind::Cos,
            FunctionKind::Cos => FunctionKind::Sin,
            _ => return None,
        };
        let arg = *self.ids.get(&std::ptr::from_ref(arg))?;
        let id = *self.trig.get(&(partner, arg))?;
        (!self.slots.contains_key(&id)).then_some(id)
    }

    /// Removes the slots that are never loaded and numbers the others in the
    /// order they are written.
    fn finish(self) -> Vec<Instruction<T>> {
        let mut loads = vec![0usize; self.next_slot];
        for instruction in &self.out {
            if let Instruction::Load(slot) = instruction {
                loads[*slot] += 1;
            }
        }

        let mut renumbered = vec![usize::MAX; self.next_slot];
        let mut next = 0;
        let mut code = Vec::with_capacity(self.out.len());
        for instruction in self.out {
            match instruction {
                Instruction::Store(slot) if loads[slot] == 0 => (),
                // The other result of the `SinCos` right before is not used: compute only one.
                Instruction::Stash(slot) if loads[slot] == 0 => {
                    let Some(Instruction::SinCos { cos_first }) = code.pop() else {
                        unreachable!("a Stash follows its SinCos");
                    };
                    code.push(Instruction::Function(if cos_first { FunctionKind::Cos } else { FunctionKind::Sin }));
                }
                Instruction::Store(slot) => {
                    renumbered[slot] = next;
                    next += 1;
                    code.push(Instruction::Store(renumbered[slot]));
                }
                Instruction::Stash(slot) => {
                    renumbered[slot] = next;
                    next += 1;
                    code.push(Instruction::Stash(renumbered[slot]));
                }
                Instruction::Load(slot) => code.push(Instruction::Load(renumbered[slot])),
                other => code.push(other),
            }
        }
        code
    }
}

impl<T: ComplexNum> AstNode<T> {
    /// Compiles the AST into a flat sequence of postfix `Instruction`s.
    pub(crate) fn compile(self) -> Program<T> {
        Self::compile_all(vec![self])
    }

    /// Compiles several trees into one program that leaves their values on the
    /// stack in order, evaluating a subexpression they share only once.
    pub(crate) fn compile_all(roots: Vec<Self>) -> Program<T> {
        Self::compile_all_with(roots, true)
    }

    /// Compiles without keeping repeated subexpressions in slots, to check
    /// that sharing does not change any result.
    #[cfg(test)]
    pub(crate) fn compile_unshared(self) -> Program<T> {
        Self::compile_all_with(vec![self], false)
    }

    fn compile_all_with(roots: Vec<Self>, share: bool) -> Program<T> {
        let results = roots.len();
        let roots: Vec<Self> = roots.into_iter().map(Self::horner).collect();
        let mut out = Emitter::new(&roots, share);
        roots.iter().for_each(|root| root.compile_into(&mut out));
        Program::new(out.finish(), results)
    }

    /// Returns whether the value of this node is worth keeping in a slot:
    /// numbers and arguments are pushed by one instruction anyway.
    fn can_be_shared(&self) -> bool {
        !matches!(self, Self::Number { .. } | Self::Argument { .. }) && self.signed_literal().is_none()
    }

    fn get_const_powi_exponent(&self) -> Option<i32> {
        let Self::FunctionCall { kind: FunctionKind::Powi, args, .. } = self else {
            return None;
        };
        let Self::Number { value, .. } = args[1].as_ref() else {
            return None;
        };
        if Self::is_i32_compatible(value) {
            Some(value.re().to_i32())
        } else {
            None
        }
    }

    /// Returns true if the leftmost factor of a product chain is the constant -1.
    fn has_leading_neg_one(&self) -> bool {
        match self {
            Self::BinaryOperator { kind: BinaryOperatorKind::Mul, left, .. } => {
                left.is_neg_one() || left.has_leading_neg_one()
            }
            _ => false,
        }
    }

    /// Compiles a product chain whose leading factor is -1, without that factor.
    fn compile_without_leading_neg_one<'a>(&'a self, out: &mut Emitter<'a, T>) {
        let Self::BinaryOperator { left, right, .. } = self else { unreachable!() };
        if left.is_neg_one() {
            right.compile_into(out);
        } else {
            left.compile_without_leading_neg_one(out);
            right.compile_into(out);
            out.push(Instruction::BinaryOperator(BinaryOperatorKind::Mul));
        }
    }

    /// Interprets this node as `trig(u)`, `c * trig(u)` or `trig(u) * c`.
    fn trig_term(&self) -> Option<TrigTerm<'_, T>> {
        fn bare<T: ComplexNum>(node: &AstNode<T>) -> Option<(FunctionKind, &AstNode<T>)> {
            match node {
                AstNode::FunctionCall { kind: kind @ (FunctionKind::Sin | FunctionKind::Cos), args, .. }
                    if args.len() == 1 => Some((*kind, args[0].as_ref())),
                _ => None,
            }
        }

        if let Some((kind, arg)) = bare(self) {
            return Some(TrigTerm { kind, arg, coeff: None });
        }
        let Self::BinaryOperator { kind: BinaryOperatorKind::Mul, left, right, .. } = self else {
            return None;
        };
        if let Some((kind, arg)) = bare(right) {
            return Some(TrigTerm { kind, arg, coeff: Some(left.as_ref()) });
        }
        let (kind, arg) = bare(left)?;
        Some(TrigTerm { kind, arg, coeff: Some(right.as_ref()) })
    }

    /// Returns the two operands of a binary expression when they are a `sin` term and a
    /// `cos` term sharing a structurally identical argument.
    ///
    /// User-defined functions are pure (see [`UserFn`]), so an argument that calls
    /// one is evaluated once as well.
    fn sin_cos_pair(&self) -> Option<(TrigTerm<'_, T>, TrigTerm<'_, T>)> {
        let Self::BinaryOperator { left, right, .. } = self else {
            return None;
        };
        let (l, r) = (left.trig_term()?, right.trig_term()?);
        let fusable = l.kind != r.kind && l.arg.exact_cmp(r.arg).is_eq();
        fusable.then_some((l, r))
    }

    fn compile_sin_cos_pair<'a>(kind: &BinaryOperatorKind, left: TrigTerm<'a, T>, right: TrigTerm<'a, T>, out: &mut Emitter<'a, T>) {
        left.arg.compile_into(out);

        // Without a left coefficient the natural order [l, r] works as is.
        // With one, push r first so that l is on top, build `c * l`, then `Swap`.
        let l_on_top = left.coeff.is_some();
        let cos_first = if l_on_top {
            right.kind == FunctionKind::Cos
        } else {
            left.kind == FunctionKind::Cos
        };
        out.push(Instruction::SinCos { cos_first });

        if let Some(c) = left.coeff {
            c.compile_into(out);
            out.push(Instruction::BinaryOperator(BinaryOperatorKind::Mul));
            out.push(Instruction::Swap);
        }

        let mut op = *kind;
        if let Some(c) = right.coeff {
            if op == BinaryOperatorKind::Add && c.is_neg_one() {
                op = BinaryOperatorKind::Sub; // a + (-1) * b => a - b
            } else if op == BinaryOperatorKind::Add && c.has_leading_neg_one() {
                c.compile_without_leading_neg_one(out);
                out.push(Instruction::BinaryOperator(BinaryOperatorKind::Mul));
                op = BinaryOperatorKind::Sub;
            } else {
                c.compile_into(out);
                out.push(Instruction::BinaryOperator(BinaryOperatorKind::Mul));
            }
        }
        out.push(Instruction::BinaryOperator(op));
    }

    /// Emits the code of this node, or loads its value if it is kept in a slot.
    fn compile_into<'a>(&'a self, out: &mut Emitter<'a, T>) {
        let id = out.id(self);
        if let Some(id) = id
            && let Some(&slot) = out.slots.get(&id)
        {
            out.push(Instruction::Load(slot));
            return;
        }
        self.compile_node(out);
        if let Some(id) = id
            && out.counts[id] > 1
        {
            let slot = out.new_slot(id);
            out.push(Instruction::Store(slot));
        }
    }

    fn compile_node<'a>(&'a self, out: &mut Emitter<'a, T>) {
        match self {
            Self::Number { value, .. } => out.push(Instruction::Constant(value.clone())),
            Self::Argument { index, .. } => out.push(Instruction::Argument(*index)),
            Self::UnaryOperator { .. } if let Some(value) = self.signed_literal() => {
                out.push(Instruction::Constant(value));
            }
            Self::UnaryOperator { kind: UnaryOperatorKind::Positive, expr, .. } => {
                expr.compile_into(out);
            }
            Self::UnaryOperator { kind, expr, .. } => {
                expr.compile_into(out);
                out.push(Instruction::UnaryOperator(*kind));
            }
            // sin(u) / cos(u) with a shared `u`: evaluate `u` once.
            Self::BinaryOperator { kind, .. }
                if let Some((l, r)) = self.sin_cos_pair() =>
            {
                Self::compile_sin_cos_pair(kind, l, r, out);
            },
            // a + (-1)*b ... => a - b ...
            Self::BinaryOperator { kind: BinaryOperatorKind::Add, left, right, .. }
                if right.has_leading_neg_one() =>
            {
                left.compile_into(out);
                right.compile_without_leading_neg_one(out);
                out.push(Instruction::BinaryOperator(BinaryOperatorKind::Sub));
            },
            // (-1)*a ... + b => b - a ...  (a constant is placed last by simplify, e.g. `1 - x`)
            Self::BinaryOperator { kind: BinaryOperatorKind::Add, left, right, .. }
                if left.has_leading_neg_one() =>
            {
                right.compile_into(out);
                left.compile_without_leading_neg_one(out);
                out.push(Instruction::BinaryOperator(BinaryOperatorKind::Sub));
            },
            // (-1) * x => -x
            Self::BinaryOperator { kind: BinaryOperatorKind::Mul, left, right, .. }
                if left.is_neg_one() =>
            {
                right.compile_into(out);
                out.push(Instruction::UnaryOperator(UnaryOperatorKind::Negative))
            },
            // x * (-1) => -x
            Self::BinaryOperator { kind: BinaryOperatorKind::Mul, left, right, .. }
                if right.is_neg_one() =>
            {
                left.compile_into(out);
                out.push(Instruction::UnaryOperator(UnaryOperatorKind::Negative))
            },
            // x * y^(-1) => x / y
            Self::BinaryOperator { kind: BinaryOperatorKind::Mul, left, right, .. }
                if right.get_const_powi_exponent() == Some(-1) =>
            {
                left.compile_into(out);
                let Self::FunctionCall { args, .. } = right.as_ref() else { unreachable!() };
                args[0].compile_into(out);
                out.push(Instruction::BinaryOperator(BinaryOperatorKind::Div));
            },
            //  y^(-1) * x => x / y
            Self::BinaryOperator { kind: BinaryOperatorKind::Mul, left, right, .. }
                if left.get_const_powi_exponent() == Some(-1) =>
            {
                right.compile_into(out);
                let Self::FunctionCall { args, .. } = left.as_ref() else { unreachable!() };
                args[0].compile_into(out);
                out.push(Instruction::BinaryOperator(BinaryOperatorKind::Div));
            },
            Self::BinaryOperator { kind, left, right, .. } => {
                left.compile_into(out);
                right.compile_into(out);
                out.push(Instruction::BinaryOperator(*kind));
            }
            Self::FunctionCall { kind: FunctionKind::Powi, args, .. }
                if let Some(n) = self.get_const_powi_exponent() =>
            {
                if n == -1 {
                    // 1 / x
                    out.push(Instruction::Constant(T::one()));
                    args[0].compile_into(out);
                    out.push(Instruction::BinaryOperator(BinaryOperatorKind::Div));
                } else {
                    args[0].compile_into(out);
                    out.push(Instruction::PowiConst(n)); // Convert only once during compilation.
                }
            },
            // sin(u) where cos(u) occurs elsewhere, or the other way round:
            // compute both, and keep the other for later.
            Self::FunctionCall { kind: kind @ (FunctionKind::Sin | FunctionKind::Cos), args, .. }
                if let Some(partner) = out.unkept_partner(*kind, &args[0]) =>
            {
                args[0].compile_into(out);
                // The value of this node first, the partner on top.
                out.push(Instruction::SinCos { cos_first: *kind == FunctionKind::Cos });
                let slot = out.new_slot(partner);
                out.push(Instruction::Stash(slot));
            }
            Self::FunctionCall { kind, args, .. } => {
                args.iter().for_each(|arg| arg.compile_into(out));
                out.push(Instruction::Function(*kind));
            }
            Self::UserFunctionCall { func, args, .. } => {
                args.iter().for_each(|arg| arg.compile_into(out));
                out.push(Instruction::UserFunction(func.clone()));
            }
            Self::Derivative { .. } => {
                unreachable!("Derivative nodes must be resolved before compile()")
            }
        }
    }
}

#[cfg(test)]
mod stack_size_tests {
    use super::*;
    use crate::operators::{BinaryOperatorKind, UnaryOperatorKind};
    use num_complex::Complex;

    fn arg() -> Instruction<Complex<f64>> {
        Instruction::Argument(0)
    }

    fn constant() -> Instruction<Complex<f64>> {
        Instruction::Constant(Complex::ONE)
    }

    fn assert_stack_size(code: &[Instruction<Complex<f64>>], expected: usize) {
        let prog = Program::new(Vec::from(code), 1);
        assert_eq!(prog.stack_size(), expected);
    }

    #[test]
    fn test_calc_stack_size_single_value() {
        assert_stack_size(&[constant()], 1);
        assert_stack_size(&[arg()], 1);
    }

    #[test]
    fn test_calc_stack_size_unary_operator() {
        assert_stack_size(
            &[
                arg(),
                Instruction::UnaryOperator(UnaryOperatorKind::Positive),
            ],
            1,
        );
    }

    #[test]
    fn test_calc_stack_size_binary_operator() {
        assert_stack_size(
            &[
                arg(),
                arg(),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
            2,
        );
    }

    #[test]
    fn test_calc_stack_size_left_associative_expression() {
        // (a + b) * (c + d)
        assert_stack_size(
            &[
                arg(),
                arg(),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
                arg(),
                arg(),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
            ],
            3,
        );
    }

    #[test]
    fn test_calc_stack_size_right_nested_expression() {
        // a + (b * (c + d))
        assert_stack_size(
            &[
                arg(),
                arg(),
                arg(),
                arg(),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
            4,
        );
    }

    #[test]
    fn test_calc_stack_size_function_call() {
        // sin(a)
        assert_stack_size(
            &[
                arg(),
                Instruction::Function(FunctionKind::Sin),
            ],
            1,
        );
    }

    #[test]
    fn test_calc_stack_size_nested_function_calls() {
        // sin(cos(a))
        assert_stack_size(
            &[
                arg(),
                Instruction::Function(FunctionKind::Cos),
                Instruction::Function(FunctionKind::Sin),
            ],
            1,
        );
    }

    #[test]
    fn test_calc_stack_size_sin_cos() {
        assert_stack_size(
            &[arg(), Instruction::SinCos { cos_first: false },
              Instruction::BinaryOperator(BinaryOperatorKind::Add)],
            2,
        );
    }

    #[test]
    fn test_calc_stack_size_powi_const() {
        // powi(a, 3) is compiled to a single argument followed by PowiConst.
        assert_stack_size(
            &[
                arg(),
                Instruction::PowiConst(3),
            ],
            1,
        );
    }

    #[test]
    fn test_calc_stack_size_optimized_subtraction() {
        // a + (-1) * b => a - b
        assert_stack_size(
            &[
                arg(),
                arg(),
                Instruction::BinaryOperator(BinaryOperatorKind::Sub),
            ],
            2,
        );
    }

    #[test]
    fn test_calc_stack_size_optimized_division() {
        // a * b^(-1) => a / b
        assert_stack_size(
            &[
                arg(),
                arg(),
                Instruction::BinaryOperator(BinaryOperatorKind::Div),
            ],
            2,
        );
    }

    #[test]
    fn test_calc_stack_size_unary() {
        // (+x)
        assert_stack_size(
            &[
                arg(),
                Instruction::UnaryOperator(UnaryOperatorKind::Positive),
            ],
            1,
        );

        // (-x)
        assert_stack_size(
            &[
                arg(),
                Instruction::UnaryOperator(UnaryOperatorKind::Negative),
            ],
            1,
        );

        // x + (+y)
        assert_stack_size(
            &[
                arg(),
                constant(),
                Instruction::UnaryOperator(UnaryOperatorKind::Positive),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
            2,
        );
    }

    #[test]
    fn test_stack_size_arg0_userfn() {
        let func = UserFn::new("f", |[]| { num_complex::Complex::<f64>::ONE });
        // 1 + f()
        assert_stack_size(
            &[
                constant(),
                Instruction::UserFunction(func),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
            2,
        );
    }

    // in stack_size_tests
    #[test]
    fn test_calc_stack_size_swap() {
        // u, SinCos, c, Mul, Swap, c, Mul, Add : max depth 3
        assert_stack_size(
            &[
                arg(),
                Instruction::SinCos { cos_first: true },
                constant(),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
                Instruction::Swap,
                constant(),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
            3,
        );
    }
}

#[cfg(test)]
mod astnode_tests {
    use super::*;
    use crate::functions::FunctionKind;
    use crate::operators::{
        BinaryOperatorKind,
        UnaryOperatorKind,
    };
    use crate::lexer::Span;
    use num_complex::Complex;

    #[test]
    fn test_compile_number() {
        let ast = AstNode::Number { value: Complex::new(1.0, 0.0), span: Span::from(0..1) };
        let program = ast.compile();
        assert_eq!(program.code, vec![Instruction::Constant(Complex::new(1.0, 0.0))]);
        assert_eq!(program.stack_size, 1);
    }

    #[test]
    fn test_compile_argument() {
        let ast = AstNode::<num_complex::Complex<f64>>::Argument { index: 1, span: Span::from(0..1) };
        let program = ast.compile();
        assert_eq!(program.code, vec![Instruction::Argument(1)]);
        assert_eq!(program.stack_size, 1);
    }

    #[test]
    fn test_compile_unary_operator() {
        let ast = -AstNode::<Complex<f64>>::Argument { index: 0, span: Span::from(2..3) };
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![Instruction::Argument(0), Instruction::UnaryOperator(UnaryOperatorKind::Negative)],
        );
        assert_eq!(program.stack_size, 1);

        // A signed literal is a constant `0 - v`.
        let ast = -AstNode::Number { value: Complex::new(1.0f64, 0.0), span: Span::from(2..3) };
        let program = ast.compile();
        assert_eq!(program.code, vec![Instruction::Constant(Complex::new(-1.0, 0.0))]);
        assert!(matches!(&program.code[0], Instruction::Constant(v) if v.im.is_sign_positive()));
        assert_eq!(program.stack_size, 1);
    }

    #[test]
    fn test_compile_binary_operator() {
        let ast = AstNode::Number { value: Complex::new(1.0, 0.0), span: Span::from(0..1) } + AstNode::Argument { index: 1, span: Span::from(4..5) };
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Constant(Complex::new(1.0, 0.0)),
                Instruction::Argument(1),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ]
        );
        assert_eq!(program.stack_size, 2);
    }

    #[test]
    fn test_compile_function_single_argument() {
        let ast = AstNode::Number { value: Complex::new(1.0, 0.0), span: Span::from(0..1) }.sin();
        let program = ast.compile();
        assert_eq!(program.code, vec![Instruction::Constant(Complex::new(1.0, 0.0)), Instruction::Function(FunctionKind::Sin)]);
        assert_eq!(program.stack_size, 1);
    }

    #[test]
    fn test_compile_function_multi_arguments() {
        let ast = AstNode::Number { value: Complex::new(2.0, 0.0), span: Span::from(0..1) }.pow(AstNode::Argument { index: 0, span: Span::from(4..5) });
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Constant(Complex::new(2.0, 0.0)),
                Instruction::Argument(0),
                Instruction::Function(FunctionKind::Pow),
            ]
        );
        assert_eq!(program.stack_size, 2);
    }

    #[test]
    fn test_compile_nested_expression() {
        // cos(1 + 2)
        let ast = (AstNode::Number { value: Complex::new(1.0, 0.0), span: Span::from(0..1) } + AstNode::Number { value: Complex::new(2.0, 0.0), span: Span::from(4..5) }).cos();
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Constant(Complex::new(1.0, 0.0)),
                Instruction::Constant(Complex::new(2.0, 0.0)),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
                Instruction::Function(FunctionKind::Cos),
            ]
        );
        assert_eq!(program.stack_size, 2);
    }

    #[test]
    fn test_required_stack_size_function_with_nested_arguments() {
        let ast = AstNode::Number {
            value: Complex::new(1.0, 0.0),
            span: Span::from(0..1),
        }
        .pow(
            AstNode::Number {
                value: Complex::new(2.0, 0.0),
                span: Span::from(3..4),
            } + AstNode::Number {
                value: Complex::new(3.0, 0.0),
                span: Span::from(7..8),
            } * AstNode::Number {
                value: Complex::new(4.0, 0.0),
                span: Span::from(11..12),
            },
        );

        let program = ast.compile();

        assert_eq!(program.stack_size, 4);
    }

    #[test]
    fn test_compile_fuses_sin_cos_with_same_argument() {
        let x1 = AstNode::<num_complex::Complex<f64>>::Argument { index: 0, span: Span::from(0..1) };
        let x2 = AstNode::<num_complex::Complex<f64>>::Argument { index: 0, span: Span::from(8..9) };
        let ast = x1.sin() + x2.cos();
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Argument(0),
                Instruction::SinCos { cos_first: false },
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
        );
        assert_eq!(program.stack_size, 2);
    }

    #[test]
    fn test_compile_fuses_cos_sin_in_operand_order() {
        let x1 = AstNode::<num_complex::Complex<f64>>::Argument { index: 0, span: Span::from(0..1) };
        let x2 = AstNode::<num_complex::Complex<f64>>::Argument { index: 0, span: Span::from(8..9) };
        let ast = x1.cos() - x2.sin();
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Argument(0),
                Instruction::SinCos { cos_first: true },
                Instruction::BinaryOperator(BinaryOperatorKind::Sub),
            ],
        );
    }

    #[test]
    fn test_instruction_large_enum_variant() {
        assert!(size_of::<Instruction<num_complex::Complex<f64>>>() <= 32);
    }

    // in astnode_tests
    fn num(v: f64) -> AstNode<num_complex::Complex<f64>> {
        AstNode::Number { value: num_complex::Complex::new(v, 0.0), span: Span::from(0..1) }
    }

    fn x_at(start: usize) -> AstNode<num_complex::Complex<f64>> {
        AstNode::Argument { index: 0, span: Span::from(start..start + 1) }
    }

    #[test]
    fn test_compile_fuses_sin_cos_with_coefficients() {
        // A*sin(x) + B*cos(x)
        let ast = num(2.0).mul(x_at(0).sin()) + num(3.0).mul(x_at(8).cos());
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Argument(0),
                Instruction::SinCos { cos_first: true },
                Instruction::Constant(Complex::new(2.0, 0.0)),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
                Instruction::Swap,
                Instruction::Constant(Complex::new(3.0, 0.0)),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
        );
        assert_eq!(program.stack_size, 3);
    }

    #[test]
    fn test_compile_fuses_sin_cos_right_coefficient_only() {
        // sin(x) + B*cos(x): natural order, no Swap
        let ast = x_at(0).sin() + num(3.0).mul(x_at(8).cos());
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Argument(0),
                Instruction::SinCos { cos_first: false },
                Instruction::Constant(Complex::new(3.0, 0.0)),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
                Instruction::BinaryOperator(BinaryOperatorKind::Add),
            ],
        );
    }

    #[test]
    fn test_compile_sin_cos_with_negated_product_coefficient_as_sub() {
        // cos(x) + ((-1)*x)*sin(x) is emitted as a subtraction, without a `Neg`
        let ast = x_at(0).cos() + (num(-1.0) * x_at(2)).mul(x_at(8).sin());
        let program = ast.compile();
        assert!(program.code().iter().any(|i| matches!(i, Instruction::BinaryOperator(BinaryOperatorKind::Sub))));
        assert!(!program.code().iter().any(|i| matches!(i, Instruction::UnaryOperator(UnaryOperatorKind::Negative))));
    }

    #[test]
    fn test_compile_fuses_cos_minus_sin_as_sub() {
        // cos(x) + (-1)*sin(x) is emitted as a subtraction, without `* -1`
        let ast = x_at(0).cos() + num(-1.0).mul(x_at(8).sin());
        let program = ast.compile();
        assert_eq!(
            program.code,
            vec![
                Instruction::Argument(0),
                Instruction::SinCos { cos_first: true },
                Instruction::BinaryOperator(BinaryOperatorKind::Sub),
            ],
        );
    }

    #[test]
    // (-1) * x -> Neg(x)
    fn test_compile_to_negative_operator() {
        let ast = num(-1.0) * x_at(0);
        let program = ast.compile();
        assert_eq!(
            program.code(),
            vec![
                Instruction::Argument(0),
                Instruction::UnaryOperator(UnaryOperatorKind::Negative),
            ],
        );

        // (-1) * func(...) -> Neg(func(...))
        let ast = (x_at(0) + num(2.0)).cos();
        let program = (num(-1.0) * ast.clone()).compile();
        let cos = ast.clone().compile();
        let mut expected = cos.code().to_vec();
        expected.push(Instruction::UnaryOperator(UnaryOperatorKind::Negative));

        assert_eq!(
            program.code(),
            expected,
        );

        // x * (-1) -> Neg(x)
        let ast = x_at(0) * num(-1.0);
        let program = ast.compile();
        assert_eq!(
            program.code(),
            vec![
                Instruction::Argument(0),
                Instruction::UnaryOperator(UnaryOperatorKind::Negative),
            ],
        );

        // (-2) * x -> not changed
        let ast = num(-2.0) * x_at(0);
        let program = ast.compile();
        assert_eq!(
            program.code(),
            vec![
                Instruction::Constant(Complex::new(-2.0, 0.0)),
                Instruction::Argument(0),
                Instruction::BinaryOperator(BinaryOperatorKind::Mul),
            ],
        );
    }

    #[test]
    fn reciprocal_multiplication_is_lowered_to_div_instruction() {
        let arg = |idx, span| AstNode::<Complex<f64>>::Argument { index: idx, span: (span..span+1).into() };

        // x * powi(y, -1) => x / y
        let ast = arg(0, 0).mul(arg(1, 1).powi(-1));
        let program = ast.compile();
        assert!(program.code().iter().any(|i| matches!(i, Instruction::BinaryOperator(BinaryOperatorKind::Div))));
        assert!(!program.code().iter().any(|i| matches!(i, Instruction::PowiConst(-1))));

        // powi(y, -1) * x => x / y
        let ast = arg(1, 1).powi(-1).mul(arg(0, 0));
        let program = ast.simplify().compile();
        assert!(program.code().iter().any(|i| matches!(i, Instruction::BinaryOperator(BinaryOperatorKind::Div))));
        assert!(!program.code().iter().any(|i| matches!(i, Instruction::PowiConst(-1))));
        assert_eq!(
            program.code(),
            vec![
                Instruction::Argument(0),
                Instruction::Argument(1),
                Instruction::BinaryOperator(BinaryOperatorKind::Div),
            ],
        );
    }

    #[test]
    fn reciprocal_is_lowered() {
        // 1 / x
        let ast = num(1.0).div(x_at(0));
        let program = ast.simplify().compile();
        assert_eq!(
            program.code(),
            vec![
                Instruction::Constant(Complex::new(1.0, 0.0)),
                Instruction::Argument(0),
                Instruction::BinaryOperator(BinaryOperatorKind::Div),
            ],
        );
    }

    #[test]
    fn div_chain_compiles_to_two_div_instructions() {
        let arg = |idx, span| AstNode::<Complex<f64>>::Argument { index: idx, span: (span..span+1).into() };

        let ast = arg(0, 0).div(arg(1, 1)).div(arg(2, 2));
        let program = ast.compile();
        assert_eq!(program.code().iter()
            .filter(|ast| *ast == &Instruction::<Complex<f64>>::BinaryOperator(BinaryOperatorKind::Div))
            .count(),
            2
        );

        let ast = arg(0, 0).mul(arg(1, 1)).div(arg(2, 2));
        let program = ast.simplify().compile();
        assert_eq!(program.code().iter()
            .filter(|ast| *ast == &Instruction::<Complex<f64>>::BinaryOperator(BinaryOperatorKind::Mul))
            .count(),
            1
        );
        assert_eq!(program.code().iter()
            .filter(|ast| *ast == &Instruction::<Complex<f64>>::BinaryOperator(BinaryOperatorKind::Div))
            .count(),
            1
        );
    }

    #[test]
    fn negative_power_other_than_minus_one_is_unchanged() {
        let ast = num(2.0).mul(x_at(0).powi(-2));
        let program = ast.simplify().compile();
        assert!(!program.code().iter().any(|i| matches!(i, Instruction::BinaryOperator(BinaryOperatorKind::Div))));
        assert!(program.code().iter().any(|i| matches!(i, Instruction::PowiConst(-2))));
    }
}

#[cfg(test)]
mod sharing_tests {
    use super::*;
    use crate::lexer::Span;
    use num_complex::Complex;

    type C = Complex<f64>;

    fn x() -> AstNode<C> {
        AstNode::Argument { index: 0, span: Span::new() }
    }

    fn num(re: f64, im: f64) -> AstNode<C> {
        AstNode::Number { value: Complex::new(re, im), span: Span::new() }
    }

    fn count(program: &Program<C>, wanted: fn(&Instruction<C>) -> bool) -> usize {
        program.code().iter().filter(|i| wanted(i)).count()
    }

    #[test]
    fn finish_removes_slots_that_are_never_loaded() {
        let mut emitter = Emitter::<C>::new(&[], false);
        emitter.out = vec![
            Instruction::Argument(0),
            Instruction::Store(0),            // never loaded: removed
            Instruction::SinCos { cos_first: true },
            Instruction::Stash(1),            // never loaded: only cos is computed
            Instruction::Argument(0),
            Instruction::SinCos { cos_first: false },
            Instruction::Stash(2),            // loaded: renumbered to 0
            Instruction::Load(2),
            Instruction::BinaryOperator(BinaryOperatorKind::Mul),
            Instruction::BinaryOperator(BinaryOperatorKind::Add),
        ];
        emitter.next_slot = 3;
        assert_eq!(emitter.finish(), vec![
            Instruction::Argument(0),
            Instruction::Function(FunctionKind::Cos),
            Instruction::Argument(0),
            Instruction::SinCos { cos_first: false },
            Instruction::Stash(0),
            Instruction::Load(0),
            Instruction::BinaryOperator(BinaryOperatorKind::Mul),
            Instruction::BinaryOperator(BinaryOperatorKind::Add),
        ]);
    }

    #[test]
    fn subtrees_shared_across_trees_are_evaluated_once() {
        // f = exp(x*x), g = sin(x*x) * cos(x*x)
        let u = || x().mul(x());
        let program = AstNode::compile_all(vec![u().exp(), u().sin().mul(u().cos())]);
        assert_eq!(count(&program, |i| *i == Instruction::BinaryOperator(BinaryOperatorKind::Mul)), 2);
        assert_eq!(count(&program, |i| matches!(i, Instruction::SinCos { .. })), 1);
        assert_eq!(program.slot_count(), 1); // x*x; the binary sin*cos needs no slot
        assert_eq!(program.stack_size(), 3);
    }

    #[test]
    fn sin_and_cos_in_different_trees_share_one_sin_cos() {
        let program = AstNode::compile_all(vec![x().sin().sub(x()), x().cos().sub(num(1.0, 0.0))]);
        assert_eq!(count(&program, |i| matches!(i, Instruction::SinCos { .. })), 1);
        assert_eq!(count(&program, |i| matches!(i, Instruction::Function(..))), 0);
        assert_eq!(count(&program, |i| matches!(i, Instruction::Stash(..))), 1);
        assert_eq!(count(&program, |i| matches!(i, Instruction::Load(..))), 1);
    }

    #[test]
    fn numbers_equal_only_as_values_are_not_shared() {
        // sqrt(x * (-1+0i)) and sqrt(x * (-1-0i)) differ on the branch cut.
        let f = |im| x().mul(num(-1.0, im)).sqrt();
        let program = AstNode::compile_all(vec![f(0.0), f(-0.0)]);
        assert_eq!(program.slot_count(), 0);
        let program = AstNode::compile_all(vec![f(0.0), f(0.0)]);
        assert_eq!(program.slot_count(), 1);

        assert!(num(0.0, 0.0).structural_cmp(&num(-0.0, 0.0)).is_eq());
        assert!(num(0.0, 0.0).exact_cmp(&num(-0.0, 0.0)).is_ne());
        assert!(num(f64::NAN, 0.0).exact_cmp(&num(f64::NAN, 0.0)).is_eq());
    }
}
