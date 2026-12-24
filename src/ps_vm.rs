//! Compiled, loop-compressed PostScript Type 4 Calculator Function VM.
//!
//! PDF Type 4 functions (ISO 32000-1 §7.10.5) are stack-based PostScript
//! programs evaluated once per pixel in Function-Based shadings. Complex
//! shadings often unroll loops into hundreds of thousands of operators.
//!
//! The compiler uses four stages to reduce work across repeated evaluations.
//! 1. **Flat jump bytecode**: `{ ... } if` and `{ ... } { ... } ifelse` compile
//!    to direct relative PC jumps so false branches are skipped in O(1).
//! 2. **Exact loop rerolling**: consecutive identical instruction blocks
//!    collapse into `Repeat { count, body_len, guard_exit }`, with automatic
//!    early exit when an iteration starts with a stack-preserving guard.
//! 3. **Parameterized template folding**: consecutive blocks with identical
//!    opcodes and varying immediate constants collapse into `RepeatParam` with
//!    a packed constant table.
//! 4. **Register lowering**: the stack is resolved at compile time and the
//!    function runs over up to 64 pixels per instruction (`eval_batch`), in
//!    safe loops LLVM auto-vectorizes. A program that cannot be
//!    lowered runs on the stack VM, one pixel at a time (`eval_one`).
//!
//! Folding only works on repetitions spelled alike, so equivalent idioms are
//! first rewritten to one form by `canonicalize`.

use crate::error::{ReaderError, Result};

const STACK_LIMIT: usize = 128;

/// Flat PostScript Type 4 bytecode instruction.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Push(f64),
    /// Pop a parameter from the current `RepeatParam` iteration's constant table.
    PushParam(u16),
    // Arithmetic
    Abs,
    Add,
    Atan,
    Ceiling,
    Cos,
    Cvi,
    Cvr,
    Div,
    Exp,
    Floor,
    Idiv,
    Ln,
    Log,
    Mod,
    Mul,
    Neg,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    // Relational & bitwise/boolean
    And,
    Bitshift,
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    Not,
    Or,
    Xor,
    // Stack manipulation
    Copy,
    Dup,
    Exch,
    Index,
    Pop,
    Roll,
    // Control flow (relative target = absolute index in `code`)
    JumpIfFalse(usize),
    Jump(usize),
    /// Exact repetition of `body_len` instructions following this op.
    /// When `guard_exit` is true, if the first `JumpIfFalse` inside the body
    /// jumps straight to the end of the body, the remaining iterations are
    /// skipped immediately (exact because the state is unchanged).
    /// `counter_mask` marks relative stack offsets `k` below entry `sp`
    /// (`stack[sp - 1 - k]`) that are statically proven to be pure additive
    /// loop counters / untouched slots that never influence any branch or
    /// non-counter state, enabling exact Brent cycle detection with O(1)
    /// counter extrapolation.
    Repeat {
        count: u32,
        body_len: usize,
        guard_exit: bool,
        counter_mask: u16,
    },
    /// Parameterized repetition: executes `body_len` instructions `count` times,
    /// indexing into `param_tables[table_id]` with stride `params_per_iter`.
    RepeatParam {
        count: u32,
        body_len: usize,
        params_per_iter: u16,
        table_id: usize,
        branchless: bool,
    },
}

/// A compiled PostScript Type 4 function ready for lock-free parallel evaluation.
#[derive(Debug, Clone)]
pub struct CompiledPsFn {
    pub code: Vec<Op>,
    pub param_tables: Vec<Vec<f64>>,
    /// The same function for the register VM, when it can be lowered.
    program: Option<regvm::Program>,
    /// A boolean may survive a branch or a stack operation and later meet
    /// `not`, `eq`, or `ne`. Only these programs need runtime object types.
    track_types: bool,
    pub domain: Vec<f64>,
    pub range: Vec<f64>,
    /// Whether to evaluate this function in batches. True when the program had
    /// no branches, and when the ones it had were lowered to selects.
    pub is_branchless: bool,
}

#[derive(Debug, Clone)]
enum Token<'a> {
    Num(f64),
    Ident(&'a str),
    LBrace,
    RBrace,
}

fn tokenize_ps(src: &[u8]) -> Result<Vec<Token<'_>>> {
    let mut tokens = Vec::new();
    let mut i = 0usize;
    let n = src.len();

    while i < n {
        let b = src[i];
        // Whitespace
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
            i += 1;
            continue;
        }
        // Comment to EOL
        if b == b'%' {
            while i < n && src[i] != b'\n' && src[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'{' {
            tokens.push(Token::LBrace);
            i += 1;
            continue;
        }
        if b == b'}' {
            tokens.push(Token::RBrace);
            i += 1;
            continue;
        }
        let start = i;
        while i < n
            && !matches!(
                src[i],
                b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00 | b'{' | b'}' | b'%'
            )
        {
            i += 1;
        }
        let word = std::str::from_utf8(&src[start..i])
            .map_err(|_| ReaderError::Pdf("invalid UTF-8 in PostScript Type 4 function".into()))?;
        if let Ok(v) = word.parse::<f64>() {
            if v.is_finite() {
                tokens.push(Token::Num(v));
                continue;
            }
        }
        tokens.push(Token::Ident(word));
    }

    Ok(tokens)
}

#[derive(Debug, Clone)]
enum Expr {
    Op(Op),
    Block(Vec<Expr>),
    If(Vec<Expr>),
    IfElse(Vec<Expr>, Vec<Expr>),
}

fn parse_block(tokens: &[Token<'_>], pos: &mut usize, depth: usize) -> Result<Vec<Expr>> {
    if depth > 256 {
        return Err(ReaderError::Pdf(
            "PS Type 4 block nesting exceeds limit".into(),
        ));
    }
    let mut out = Vec::new();
    while *pos < tokens.len() {
        match &tokens[*pos] {
            Token::RBrace => {
                if out.iter().any(|e| matches!(e, Expr::Block(_))) {
                    return Err(ReaderError::Pdf("PS block without if or ifelse".into()));
                }
                *pos += 1;
                return Ok(out);
            }
            Token::LBrace => {
                *pos += 1;
                let inner = parse_block(tokens, pos, depth + 1)?;
                out.push(Expr::Block(inner));
            }
            Token::Num(v) => {
                out.push(Expr::Op(Op::Push(*v)));
                *pos += 1;
            }
            Token::Ident(name) => {
                *pos += 1;
                match *name {
                    "if" => {
                        let Some(Expr::Block(body)) = out.pop() else {
                            return Err(ReaderError::Pdf("PS `if` without preceding block".into()));
                        };
                        out.push(Expr::If(body));
                    }
                    "ifelse" => {
                        let (Some(Expr::Block(else_b)), Some(Expr::Block(then_b))) =
                            (out.pop(), out.pop())
                        else {
                            return Err(ReaderError::Pdf(
                                "PS `ifelse` without two preceding blocks".into(),
                            ));
                        };
                        out.push(Expr::IfElse(then_b, else_b));
                    }
                    "true" | "false" => {
                        // Produce a boolean, just like a comparison in the input.
                        // The register VM constant-folds both instructions.
                        out.push(Expr::Op(Op::Push(0.0)));
                        out.push(Expr::Op(Op::Dup));
                        out.push(Expr::Op(if *name == "true" { Op::Eq } else { Op::Ne }));
                    }
                    op_name => out.push(Expr::Op(parse_op(op_name)?)),
                }
            }
        }
    }
    Err(ReaderError::Pdf("unclosed PS Type 4 block".into()))
}

fn parse_op(name: &str) -> Result<Op> {
    Ok(match name {
        "abs" => Op::Abs,
        "add" => Op::Add,
        "atan" => Op::Atan,
        "ceiling" => Op::Ceiling,
        "cos" => Op::Cos,
        "cvi" => Op::Cvi,
        "cvr" => Op::Cvr,
        "div" => Op::Div,
        "exp" => Op::Exp,
        "floor" => Op::Floor,
        "idiv" => Op::Idiv,
        "ln" => Op::Ln,
        "log" => Op::Log,
        "mod" => Op::Mod,
        "mul" => Op::Mul,
        "neg" => Op::Neg,
        "round" => Op::Round,
        "sin" => Op::Sin,
        "sqrt" => Op::Sqrt,
        "sub" => Op::Sub,
        "truncate" => Op::Truncate,
        "and" => Op::And,
        "bitshift" => Op::Bitshift,
        "eq" => Op::Eq,
        "ge" => Op::Ge,
        "gt" => Op::Gt,
        "le" => Op::Le,
        "lt" => Op::Lt,
        "ne" => Op::Ne,
        "not" => Op::Not,
        "or" => Op::Or,
        "xor" => Op::Xor,
        "copy" => Op::Copy,
        "dup" => Op::Dup,
        "exch" => Op::Exch,
        "index" => Op::Index,
        "pop" => Op::Pop,
        "roll" => Op::Roll,
        other => {
            return Err(ReaderError::Pdf(format!(
                "unsupported PostScript Type 4 operator `{other}`"
            )));
        }
    })
}

fn emit_exprs(exprs: &[Expr], out: &mut Vec<Op>) {
    for expr in exprs {
        match expr {
            Expr::Op(op) => out.push(op.clone()),
            Expr::Block(inner) => emit_exprs(inner, out),
            Expr::If(body) => {
                let jump_idx = out.len();
                out.push(Op::JumpIfFalse(0));
                emit_exprs(body, out);
                let target = out.len();
                out[jump_idx] = Op::JumpIfFalse(target);
            }
            Expr::IfElse(then_b, else_b) => {
                let jf_idx = out.len();
                out.push(Op::JumpIfFalse(0));
                emit_exprs(then_b, out);
                let j_idx = out.len();
                out.push(Op::Jump(0));
                let else_start = out.len();
                out[jf_idx] = Op::JumpIfFalse(else_start);
                emit_exprs(else_b, out);
                let end = out.len();
                out[j_idx] = Op::Jump(end);
            }
        }
    }
}

/// Normalize jump targets inside a candidate slice into relative offsets so two
/// blocks at different positions compare equal iff their control flow matches.
fn ops_equal_relative(code: &[Op], a: usize, b: usize, len: usize) -> bool {
    for k in 0..len {
        match (&code[a + k], &code[b + k]) {
            (Op::JumpIfFalse(ta), Op::JumpIfFalse(tb)) => {
                let ra = ta.checked_sub(a);
                let rb = tb.checked_sub(b);
                if ra != rb || ra.is_none_or(|r| r > len) {
                    return false;
                }
            }
            (Op::Jump(ta), Op::Jump(tb)) => {
                let ra = ta.checked_sub(a);
                let rb = tb.checked_sub(b);
                if ra != rb || ra.is_none_or(|r| r > len) {
                    return false;
                }
            }
            (Op::Push(x), Op::Push(y)) if x.to_bits() != y.to_bits() => return false,
            (oa, ob) if oa == ob => {}
            _ => return false,
        }
    }
    true
}

/// A hash of the four instructions starting at each position. No block is
/// shorter than four, so where the hashes differ no block repeats, and a run of
/// lengths is ruled out in one vector comparison.
struct Windows(Vec<u32>);

impl Windows {
    const LEN: usize = 4;

    fn over(items: &[u64]) -> Self {
        let hash = |w: &[u64]| (w.iter().fold(0, |h, &v| Self::mix(h, v)) >> 32) as u32;
        Windows(items.windows(Self::LEN).map(hash).collect())
    }

    fn mix(h: u64, v: u64) -> u64 {
        (h.rotate_left(23) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }

    /// Block lengths for which the block at `start` seems to come `times`
    /// times in a row. `max * times` instructions must be left from there.
    fn candidates(
        &self,
        start: usize,
        max: usize,
        times: usize,
    ) -> impl Iterator<Item = usize> + '_ {
        const RUN: usize = 16;
        let first = self.0[start];
        let ahead = &self.0[start + Self::LEN..=start + max];
        ahead
            .chunks(RUN)
            .enumerate()
            .filter(move |(_, run)| run.iter().fold(false, |hit, &h| hit | (h == first)))
            .flat_map(move |(k, run)| {
                let hits = run.iter().enumerate().filter(move |&(_, &h)| h == first);
                hits.map(move |(i, _)| k * RUN + i + Self::LEN)
            })
            .filter(move |&len| {
                let inside = (times - 1) * len + 1 - Self::LEN;
                self.0[start..start + inside] == self.0[start + len..start + len + inside]
            })
    }

    /// Windows equal wherever [`ops_equal_relative`] could say yes, and windows
    /// equal wherever [`ops_same_skeleton`] could: immediates left out.
    fn exact_and_skeleton(code: &[Op]) -> (Self, Self) {
        let tag = |op: &Op| -> u64 {
            // Discriminants are opaque, and hashing one is exact here.
            let mut h = std::hash::DefaultHasher::new();
            std::hash::Hash::hash(&std::mem::discriminant(op), &mut h);
            std::hash::Hasher::finish(&h)
        };
        let shape: Vec<u64> = code.iter().map(tag).collect();
        let whole: Vec<u64> = code
            .iter()
            .enumerate()
            .map(|(pc, op)| match *op {
                Op::Push(v) => Self::mix(shape[pc], v.to_bits()),
                Op::Jump(t) | Op::JumpIfFalse(t) => Self::mix(shape[pc], t.wrapping_sub(pc) as u64),
                _ => shape[pc],
            })
            .collect();
        (Self::over(&whole), Self::over(&shape))
    }
}

/// Check if two slices share the exact same opcode skeleton, allowing `Push(f64)`
/// immediate values to differ (for parameterized template folding).
fn ops_same_skeleton(code: &[Op], a: usize, b: usize, len: usize) -> bool {
    for k in 0..len {
        match (&code[a + k], &code[b + k]) {
            (Op::Push(_), Op::Push(_)) => {}
            (Op::JumpIfFalse(_), _) | (_, Op::JumpIfFalse(_)) => return false,
            (Op::Jump(_), _) | (_, Op::Jump(_)) => return false,
            (Op::Repeat { .. }, _) | (_, Op::Repeat { .. }) => return false,
            (Op::RepeatParam { .. }, _) | (_, Op::RepeatParam { .. }) => return false,
            (oa, ob) if oa == ob => {}
            _ => return false,
        }
    }
    true
}

/// Passes [`canonicalize`] may take. Each shortens an idiom or moves it one
/// step towards its normal form, so real programs settle in three or four; the
/// cap only bounds what a pathological one can cost.
const MAX_CANON_PASSES: usize = 32;

/// Rewrite equivalent PostScript idioms to one spelling, to a fixed point.
///
/// Loop folding compares instructions, so two spellings of one step hide a
/// repetition. A producer is free to mix them, and one rewrite often exposes
/// the next (`4 ge not` / `4 lt`, or `sub neg` / `exch sub` after an `exch`
/// that `dup exch mul` left behind).
///
/// Most rules are exact for every input, bit for bit. Those that are not
/// differ only where PostScript has no value to give:
///
/// * `sub neg` -> `exch sub`, and `0 add` -> nothing: the same number, but a
///   zero may change sign. Type 4 compares, prints and clamps -0 as 0.
/// * `ge not` -> `lt` and the other three orderings: the opposite answer when an
///   operand is NaN, which a conforming program cannot hold -- the operators
///   that would make one raise `undefinedresult` instead. (`eq not` -> `ne` is
///   exact even then.)
///
/// `x + x` is written `2 mul` rather than `dup add`, and `x sub` as `-x add`,
/// so that the constant keeps a place of its own in the instruction stream: a
/// run of steps differing only in that constant then still folds.
fn canonicalize(mut code: Vec<Op>) -> Vec<Op> {
    for _ in 0..MAX_CANON_PASSES {
        let (next, changed) = canonicalize_pass(&code);
        code = next;
        if !changed {
            break;
        }
    }
    code
}

/// What two neighbouring instructions become, if there is a better spelling.
fn rewrite_pair(a: &Op, b: &Op) -> Option<[Option<Op>; 2]> {
    let nothing = Some([None, None]);
    let one = |op| Some([Some(op), None]);
    let two = |a, b| Some([Some(a), Some(b)]);
    match (a, b) {
        (Op::Push(v), Op::Index) if *v == 0.0 => one(Op::Dup),
        (Op::Push(v), Op::Copy) if *v == 1.0 => one(Op::Dup),
        (Op::Push(v), Op::Copy) if *v == 0.0 => nothing,
        (Op::Push(v), Op::Add) if *v == 0.0 => nothing,
        (Op::Push(v), Op::Mul | Op::Div) if *v == 1.0 => nothing,
        (Op::Push(v), Op::Neg) => one(Op::Push(-*v)),
        (Op::Push(v), Op::Sub) => two(Op::Push(-*v), Op::Add),
        (Op::Push(_), Op::Pop) | (Op::Dup, Op::Pop) => nothing,

        (Op::Dup, Op::Exch) => one(Op::Dup),
        (Op::Dup, Op::Add) => two(Op::Push(2.0), Op::Mul),

        (Op::Exch, Op::Exch) => nothing,
        (Op::Exch, Op::Add | Op::Mul | Op::Eq | Op::Ne | Op::And | Op::Or | Op::Xor) => {
            one(b.clone())
        }
        (Op::Exch, Op::Gt) => one(Op::Lt),
        (Op::Exch, Op::Lt) => one(Op::Gt),
        (Op::Exch, Op::Ge) => one(Op::Le),
        (Op::Exch, Op::Le) => one(Op::Ge),

        (Op::Neg, Op::Neg) => nothing,
        (Op::Neg, Op::Add) => one(Op::Sub),
        (Op::Neg, Op::Sub) => one(Op::Add),
        (Op::Sub, Op::Neg) => two(Op::Exch, Op::Sub),

        (Op::Ge, Op::Not) => one(Op::Lt),
        (Op::Gt, Op::Not) => one(Op::Le),
        (Op::Le, Op::Not) => one(Op::Gt),
        (Op::Lt, Op::Not) => one(Op::Ge),
        (Op::Eq, Op::Not) => one(Op::Ne),
        (Op::Ne, Op::Not) => one(Op::Eq),
        _ => None,
    }
}

/// `n j roll` with `j` brought into `0..n`, and its two trivial cases.
fn rewrite_roll(n: f64, j: f64) -> Option<Vec<Op>> {
    let whole = |v: f64| v.fract() == 0.0 && v.abs() < 1e9;
    if !whole(n) || !whole(j) || n < 1.0 {
        return None;
    }
    let shift = (j as i64).rem_euclid(n as i64);
    Some(match (n as i64, shift) {
        (_, 0) => Vec::new(),
        (2, _) => vec![Op::Exch],
        _ => vec![Op::Push(n), Op::Push(shift as f64), Op::Roll],
    })
}

/// One left-to-right pass, and whether it changed anything. An idiom with a
/// jump landing inside it is left alone.
fn canonicalize_pass(code: &[Op]) -> (Vec<Op>, bool) {
    let n = code.len();
    let mut is_target = vec![false; n + 1];
    for op in code {
        if let Op::Jump(t) | Op::JumpIfFalse(t) = *op {
            if t <= n {
                is_target[t] = true;
            }
        }
    }

    let mut out: Vec<Op> = Vec::with_capacity(n);
    let mut pc_map = vec![usize::MAX; n + 1];
    let mut changed = false;
    let mut i = 0usize;
    while i < n {
        pc_map[i] = out.len();
        let whole = |len: usize| i + len <= n && !is_target[i + 1..i + len].contains(&true);

        // `1 index 1 index` === `2 copy`
        if whole(4) {
            if let [Op::Push(a), Op::Index, Op::Push(b), Op::Index] = &code[i..i + 4] {
                if *a == 1.0 && *b == 1.0 {
                    out.push(Op::Push(2.0));
                    out.push(Op::Copy);
                    changed = true;
                    i += 4;
                    continue;
                }
            }
        }
        if whole(3) {
            if let [Op::Push(size), Op::Push(by), Op::Roll] = &code[i..i + 3] {
                if let Some(ops) = rewrite_roll(*size, *by) {
                    changed |= ops != code[i..i + 3];
                    out.extend(ops);
                    i += 3;
                    continue;
                }
            }
        }
        if whole(2) {
            if let Some(ops) = rewrite_pair(&code[i], &code[i + 1]) {
                out.extend(ops.into_iter().flatten());
                changed = true;
                i += 2;
                continue;
            }
        }
        out.push(code[i].clone());
        i += 1;
    }
    pc_map[n] = out.len();

    for op in &mut out {
        if let Op::Jump(t) | Op::JumpIfFalse(t) = op {
            if let Some(&to) = pc_map.get(*t).filter(|&&to| to != usize::MAX) {
                *t = to;
            }
        }
    }
    (out, changed)
}
/// Check whether a candidate exact-repeat block starts with a pure guard:
/// a straight-line condition followed by `JumpIfFalse(block_end)` that only
/// reads pre-existing stack values without mutating them and leaves stack depth
/// unchanged when the guard evaluates false.
fn detect_guard_exit(code: &[Op], start: usize, len: usize) -> bool {
    let end = start + len;
    // Simulate stack depth relative to entry (0). Pre-existing stack slots are
    // strictly `< 0`; any mutation of `< 0` disqualifies pure guard-exit.
    let mut depth: isize = 0;
    for k in 0..len {
        match &code[start + k] {
            Op::JumpIfFalse(target) => {
                return *target == end && depth == 1;
            }
            Op::Jump(_) => return false,
            Op::Push(_) | Op::PushParam(_) | Op::Dup => depth += 1,
            Op::Pop => {
                if depth <= 0 {
                    return false;
                }
                depth -= 1;
            }
            Op::Exch => {
                if depth < 2 {
                    return false;
                }
            }
            Op::Roll => return false,
            Op::Index => {
                if depth < 1 {
                    return false;
                }
                // Consumes index count (1), pushes copied value (+1) => net 0.
            }
            Op::Copy => {
                // `N copy`: requires preceding literal Push(N) to know delta.
                if k == 0 {
                    return false;
                }
                let Op::Push(n_val) = code[start + k - 1] else {
                    return false;
                };
                if !(0.0..=STACK_LIMIT as f64).contains(&n_val) || n_val.fract() != 0.0 {
                    return false;
                }
                // Consumes N (-1), pushes N copies (+N).
                depth += n_val as isize - 1;
            }
            // Unary ops: read top (must be >= 1, i.e., newly pushed value).
            Op::Abs
            | Op::Ceiling
            | Op::Cos
            | Op::Cvi
            | Op::Cvr
            | Op::Floor
            | Op::Ln
            | Op::Log
            | Op::Neg
            | Op::Not
            | Op::Round
            | Op::Sin
            | Op::Sqrt
            | Op::Truncate => {
                if depth < 1 {
                    return false;
                }
            }
            // Binary ops: consume 2 newly pushed values, push 1 (net -1).
            Op::Add
            | Op::Atan
            | Op::Div
            | Op::Exp
            | Op::Idiv
            | Op::Mod
            | Op::Mul
            | Op::Sub
            | Op::And
            | Op::Bitshift
            | Op::Eq
            | Op::Ge
            | Op::Gt
            | Op::Le
            | Op::Lt
            | Op::Ne
            | Op::Or
            | Op::Xor => {
                if depth < 2 {
                    return false;
                }
                depth -= 1;
            }
            Op::Repeat { .. } | Op::RepeatParam { .. } => return false,
        }
    }
    false
}

/// Statically prove which relative stack slots `k in 0..16` (where `k = 0` is
/// top-of-stack `stack[sp - 1]` at loop entry) are pure additive counters or
/// untouched carry-through slots across ALL control-flow paths of a `Repeat`
/// body:
/// - Net stack depth delta is 0 along every path.
/// - Slot `k` is NEVER read by any branch condition, dynamic stack-index op,
///   comparison, bitwise, or non-additive arithmetic op, nor combined with any
///   non-constant value.
/// - Along every path, slot `k` returns to its own entry position `k` (with
///   only constant `add`/`sub` applied) and appears nowhere else on the stack.
///
/// Any bit `k` set in the returned mask is 100% mathematically safe to exclude
/// from Brent cycle equality checks and extrapolate linearly (`+= skips * delta`)
/// when the remaining non-counter state repeats bit-for-bit.
fn detect_pure_counters(code: &[Op], start: usize, len: usize) -> u16 {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SymVal {
        Slot(u8),
        Const(Option<i32>),
        Other,
    }

    const ENTRY_LEN: usize = 16;
    let end = start + len;

    let mut init_stack = Vec::with_capacity(32);
    for idx in (0..ENTRY_LEN as u8).rev() {
        init_stack.push(SymVal::Slot(idx));
    }

    let mut worklist: Vec<(usize, Vec<SymVal>)> = vec![(start, init_stack)];
    let mut tainted: u16 = 0;
    let mut eligible: u16 = 0xFFFF;
    let mut explored = 0usize;

    let taint_val = |v: SymVal, tainted: &mut u16| {
        if let SymVal::Slot(k) = v {
            *tainted |= 1u16 << k;
        }
    };

    while let Some((mut pc, mut stack)) = worklist.pop() {
        explored += 1;
        if explored > 64 {
            return 0;
        }
        while pc < end {
            // Do not let symbolic copies grow beyond the operand stack.
            if stack.len() > STACK_LIMIT {
                return 0;
            }
            match code[pc] {
                Op::Push(v) => {
                    let int_v = if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e6 {
                        Some(v as i32)
                    } else {
                        None
                    };
                    stack.push(SymVal::Const(int_v));
                    pc += 1;
                }
                Op::PushParam(_) => {
                    stack.push(SymVal::Other);
                    pc += 1;
                }
                Op::Dup => {
                    let Some(&top) = stack.last() else {
                        return 0;
                    };
                    stack.push(top);
                    pc += 1;
                }
                Op::Pop => {
                    if stack.pop().is_none() {
                        return 0;
                    }
                    pc += 1;
                }
                Op::Exch => {
                    let n = stack.len();
                    if n < 2 {
                        return 0;
                    }
                    stack.swap(n - 1, n - 2);
                    pc += 1;
                }
                Op::Index => {
                    let Some(SymVal::Const(Some(idx))) = stack.pop() else {
                        return 0;
                    };
                    if idx < 0 || (idx as usize) >= stack.len() {
                        return 0;
                    }
                    let v = stack[stack.len() - 1 - idx as usize];
                    stack.push(v);
                    pc += 1;
                }
                Op::Copy => {
                    let Some(SymVal::Const(Some(n))) = stack.pop() else {
                        return 0;
                    };
                    if n < 0 || (n as usize) > stack.len() || stack.len() + n as usize > STACK_LIMIT
                    {
                        return 0;
                    }
                    let count = n as usize;
                    let base = stack.len() - count;
                    for k in 0..count {
                        let v = stack[base + k];
                        stack.push(v);
                    }
                    pc += 1;
                }
                Op::Roll => {
                    let Some(SymVal::Const(Some(j))) = stack.pop() else {
                        return 0;
                    };
                    let Some(SymVal::Const(Some(n))) = stack.pop() else {
                        return 0;
                    };
                    if n < 1 || (n as usize) > stack.len() {
                        return 0;
                    }
                    let count = n as usize;
                    let base = stack.len() - count;
                    let shift = (j as isize).rem_euclid(count as isize) as usize;
                    if shift > 0 {
                        stack[base..].rotate_right(shift);
                    }
                    pc += 1;
                }
                Op::Add => {
                    let (Some(b), Some(a)) = (stack.pop(), stack.pop()) else {
                        return 0;
                    };
                    let res = match (a, b) {
                        (SymVal::Slot(k), SymVal::Const(_))
                        | (SymVal::Const(_), SymVal::Slot(k)) => SymVal::Slot(k),
                        (SymVal::Const(_), SymVal::Const(_)) => SymVal::Const(None),
                        _ => {
                            taint_val(a, &mut tainted);
                            taint_val(b, &mut tainted);
                            SymVal::Other
                        }
                    };
                    stack.push(res);
                    pc += 1;
                }
                Op::Sub => {
                    let (Some(b), Some(a)) = (stack.pop(), stack.pop()) else {
                        return 0;
                    };
                    let res = match (a, b) {
                        (SymVal::Slot(k), SymVal::Const(_)) => SymVal::Slot(k),
                        (SymVal::Const(_), SymVal::Const(_)) => SymVal::Const(None),
                        _ => {
                            taint_val(a, &mut tainted);
                            taint_val(b, &mut tainted);
                            SymVal::Other
                        }
                    };
                    stack.push(res);
                    pc += 1;
                }
                Op::Cvr => {
                    pc += 1;
                }
                Op::Abs
                | Op::Ceiling
                | Op::Cos
                | Op::Cvi
                | Op::Floor
                | Op::Ln
                | Op::Log
                | Op::Neg
                | Op::Not
                | Op::Round
                | Op::Sin
                | Op::Sqrt
                | Op::Truncate => {
                    let Some(a) = stack.pop() else {
                        return 0;
                    };
                    if matches!(a, SymVal::Const(_)) {
                        stack.push(SymVal::Const(None));
                    } else {
                        taint_val(a, &mut tainted);
                        stack.push(SymVal::Other);
                    }
                    pc += 1;
                }
                Op::Atan
                | Op::Div
                | Op::Exp
                | Op::Idiv
                | Op::Mod
                | Op::Mul
                | Op::And
                | Op::Bitshift
                | Op::Eq
                | Op::Ge
                | Op::Gt
                | Op::Le
                | Op::Lt
                | Op::Ne
                | Op::Or
                | Op::Xor => {
                    let (Some(b), Some(a)) = (stack.pop(), stack.pop()) else {
                        return 0;
                    };
                    if matches!((a, b), (SymVal::Const(_), SymVal::Const(_))) {
                        stack.push(SymVal::Const(None));
                    } else {
                        taint_val(a, &mut tainted);
                        taint_val(b, &mut tainted);
                        stack.push(SymVal::Other);
                    }
                    pc += 1;
                }
                Op::Jump(target) => {
                    if target <= pc || target > end {
                        return 0;
                    }
                    pc = target;
                }
                Op::JumpIfFalse(target) => {
                    if target <= pc || target > end {
                        return 0;
                    }
                    let Some(cond) = stack.pop() else {
                        return 0;
                    };
                    taint_val(cond, &mut tainted);
                    worklist.push((target, stack.clone()));
                    pc += 1;
                }
                Op::Repeat { .. } | Op::RepeatParam { .. } => return 0,
            }
        }

        if stack.len() != ENTRY_LEN {
            return 0;
        }
        let mut counts = [0u8; ENTRY_LEN];
        for &v in &stack {
            if let SymVal::Slot(k) = v {
                counts[k as usize] = counts[k as usize].saturating_add(1);
            }
        }
        let mut path_ok: u16 = 0;
        for k in 0..ENTRY_LEN {
            if stack[ENTRY_LEN - 1 - k] == SymVal::Slot(k as u8) && counts[k] == 1 {
                path_ok |= 1u16 << k;
            }
        }
        eligible &= path_ok;
        if (eligible & !tainted) == 0 {
            return 0;
        }
    }

    eligible & !tainted
}

/// Compress consecutive repeated exact blocks and parameterized templates into
/// `Repeat` / `RepeatParam`, adjusting all remaining jump targets accurately.
fn compress_loops(code: Vec<Op>) -> (Vec<Op>, Vec<Vec<f64>>) {
    // Only worth running on programs large enough to hold a repeated loop.
    if code.len() < 32 {
        return (code, Vec::new());
    }

    // Where each position is jumped to from, at the earliest. A repeat must not
    // be entered anywhere but at its top.
    let mut entered_from = vec![usize::MAX; code.len() + 1];
    for (pc, op) in code.iter().enumerate() {
        if let Op::Jump(t) | Op::JumpIfFalse(t) = *op {
            if let Some(from) = entered_from.get_mut(t) {
                *from = pc.min(*from);
            }
        }
    }

    let mut out: Vec<Op> = Vec::with_capacity(code.len() / 4);
    let mut param_tables: Vec<Vec<f64>> = Vec::new();
    // Map old PC -> new PC so outer jumps can be remapped cleanly.
    let mut pc_map = vec![usize::MAX; code.len() + 1];

    let (exact, skeleton) = Windows::exact_and_skeleton(&code);
    let mut i = 0usize;
    let n = code.len();
    while i < n {
        pc_map[i] = out.len();

        // 1. Try exact repetition (block lengths 4..=128).
        let mut folded = false;
        if let Some((len, count)) = find_exact_repeat(&code, &exact, &entered_from, i) {
            let guard_exit = detect_guard_exit(&code, i, len);
            let counter_mask = detect_pure_counters(&code, i, len);
            let body_start = out.len() + 1;
            out.push(Op::Repeat {
                count: count as u32,
                body_len: len,
                guard_exit,
                counter_mask,
            });
            for k in 0..len {
                let op = match &code[i + k] {
                    Op::JumpIfFalse(t) => Op::JumpIfFalse(body_start + (*t - i)),
                    Op::Jump(t) => Op::Jump(body_start + (*t - i)),
                    other => other.clone(),
                };
                out.push(op);
            }
            for step in 1..len * count {
                pc_map[i + step] = out.len();
            }
            i += len * count;
            folded = true;
        }

        // 2. Try parameterized template folding (branchless blocks of length 4..=40).
        if !folded {
            if let Some((len, count)) = find_param_repeat(&code, &skeleton, &entered_from, i) {
                // Identify which positions inside `0..len` actually vary across iterations.
                let mut varying_slots = Vec::new();
                for k in 0..len {
                    if let Op::Push(first_val) = code[i + k] {
                        let mut varies = false;
                        for iter in 1..count {
                            if let Op::Push(v) = code[i + iter * len + k] {
                                if v.to_bits() != first_val.to_bits() {
                                    varies = true;
                                    break;
                                }
                            }
                        }
                        if varies {
                            varying_slots.push(k);
                        }
                    }
                }

                if !varying_slots.is_empty() && varying_slots.len() <= 16 {
                    let params_per_iter = varying_slots.len() as u16;
                    let mut table = Vec::with_capacity(count * varying_slots.len());
                    for iter in 0..count {
                        for &k in &varying_slots {
                            if let Op::Push(v) = code[i + iter * len + k] {
                                table.push(v);
                            }
                        }
                    }
                    let table_id = param_tables.len();
                    param_tables.push(table);

                    out.push(Op::RepeatParam {
                        count: count as u32,
                        body_len: len,
                        params_per_iter,
                        table_id,
                        branchless: true,
                    });
                    for k in 0..len {
                        if let Some(pidx) = varying_slots.iter().position(|&s| s == k) {
                            out.push(Op::PushParam(pidx as u16));
                        } else {
                            out.push(code[i + k].clone());
                        }
                    }
                    for step in 1..len * count {
                        pc_map[i + step] = out.len();
                    }
                    i += len * count;
                    folded = true;
                }
            }
        }

        if !folded {
            out.push(code[i].clone());
            i += 1;
        }
    }
    pc_map[n] = out.len();

    // Remap any remaining outer jumps (jumps inside Repeat bodies were already
    // rewritten to their final indices, so skip inside Repeat bodies).
    let mut pc = 0usize;
    while pc < out.len() {
        match out[pc] {
            Op::Repeat { body_len, .. } | Op::RepeatParam { body_len, .. } => {
                pc += 1 + body_len;
            }
            Op::JumpIfFalse(old_t) => {
                if old_t < pc_map.len() && pc_map[old_t] != usize::MAX {
                    out[pc] = Op::JumpIfFalse(pc_map[old_t]);
                }
                pc += 1;
            }
            Op::Jump(old_t) => {
                if old_t < pc_map.len() && pc_map[old_t] != usize::MAX {
                    out[pc] = Op::Jump(pc_map[old_t]);
                }
                pc += 1;
            }
            _ => pc += 1,
        }
    }

    (out, param_tables)
}

fn find_exact_repeat(
    code: &[Op],
    windows: &Windows,
    entered_from: &[usize],
    start: usize,
) -> Option<(usize, usize)> {
    let rem = code.len() - start;
    if rem < 16 {
        return None;
    }
    let max_len = (rem / 4).min(128);
    // Find the first period `len` where the block repeats >= 4 times cleanly.
    for len in windows.candidates(start, max_len, 4) {
        if !ops_equal_relative(code, start, start + len, len) {
            continue;
        }
        if is_entered(entered_from, start, start + 1..start + 2 * len) {
            continue;
        }
        let mut count = 2usize;
        while start + (count + 1) * len <= code.len()
            && ops_equal_relative(code, start, start + count * len, len)
            && !is_entered(
                entered_from,
                start,
                start + count * len..start + (count + 1) * len,
            )
        {
            count += 1;
        }
        if count >= 4 {
            return Some((len, count));
        }
    }
    None
}

/// Whether a jump from before `start` lands in `range`: an `if` whose arm ends
/// among the blocks being compared, however alike they are.
fn is_entered(entered_from: &[usize], start: usize, range: std::ops::Range<usize>) -> bool {
    entered_from[range].iter().any(|&from| from < start)
}

fn find_param_repeat(
    code: &[Op],
    windows: &Windows,
    entered_from: &[usize],
    start: usize,
) -> Option<(usize, usize)> {
    let rem = code.len() - start;
    if rem < 32 {
        return None;
    }
    let max_len = (rem / 8).min(40);
    for len in windows.candidates(start, max_len, 8) {
        // Must be completely branchless inside the template.
        if (0..len).any(|k| {
            matches!(
                code[start + k],
                Op::Jump(_) | Op::JumpIfFalse(_) | Op::Repeat { .. } | Op::RepeatParam { .. }
            )
        }) {
            continue;
        }
        if !ops_same_skeleton(code, start, start + len, len) {
            continue;
        }
        if is_entered(entered_from, start, start + 1..start + 2 * len) {
            continue;
        }
        let mut count = 2usize;
        while start + (count + 1) * len <= code.len()
            && ops_same_skeleton(code, start, start + count * len, len)
            && !is_entered(
                entered_from,
                start,
                start + count * len..start + (count + 1) * len,
            )
        {
            count += 1;
        }
        if count >= 8 {
            return Some((len, count));
        }
    }
    None
}

/// Comparisons consumed immediately by `if` / `ifelse` cannot put a boolean
/// on the numerical stack. If one escapes, only a later type-sensitive
/// operator can distinguish it from 0 or 1. Check before folding repetitions.
fn needs_types(code: &[Op]) -> bool {
    let mut escaped = false;
    for (i, op) in code.iter().enumerate() {
        if escaped && matches!(op, Op::Eq | Op::Ne | Op::Not) {
            return true;
        }
        if matches!(op, Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge)
            && !matches!(code.get(i + 1), Some(Op::JumpIfFalse(_)))
        {
            escaped = true;
        }
    }
    false
}

/// A false, stack-preserving guard skips remaining repetitions. An
/// operand error instead returns None through every enclosing loop.
enum Iteration {
    Complete,
    GuardExit,
}

impl CompiledPsFn {
    /// Compile a PDF Type 4 PostScript calculator stream.
    pub fn compile(stream: &[u8], domain: Vec<f64>, range: Vec<f64>) -> Result<Self> {
        let invalid = |b: &[f64]| b.len() != 2 || b[0] > b[1] || b.iter().any(|v| !v.is_finite());
        if domain.chunks(2).chain(range.chunks(2)).any(invalid) {
            return Err(ReaderError::Pdf("invalid PS Type 4 domain or range".into()));
        }
        let tokens = tokenize_ps(stream)?;
        if !matches!(tokens.first(), Some(Token::LBrace)) {
            return Err(ReaderError::Pdf("missing PS Type 4 opening brace".into()));
        }
        let mut pos = 1;
        let ast = parse_block(&tokens, &mut pos, 0)?;
        if pos != tokens.len() {
            return Err(ReaderError::Pdf("trailing PS Type 4 tokens".into()));
        }
        let mut raw_code = Vec::with_capacity(tokens.len());
        emit_exprs(&ast, &mut raw_code);

        let code = canonicalize(raw_code);
        let track_types = needs_types(&code);
        let (code, param_tables) = compress_loops(code);
        // Batches are of pixels, so of two inputs.
        let program = (domain.len() <= 4)
            .then(|| regvm::lower(&code, &param_tables, &domain))
            .flatten();

        Ok(Self {
            code,
            param_tables,
            is_branchless: program.is_some(),
            track_types,
            program,
            domain,
            range,
        })
    }

    /// Evaluate the function on a single input tuple, writing clamped outputs.
    #[inline]
    pub fn eval_one(&self, inputs: &[f64], out: &mut [f64]) {
        let mut stack = [0.0f64; STACK_LIMIT];
        let mut sp = 0usize;

        for (i, &v) in inputs.iter().enumerate() {
            if sp >= stack.len() {
                break;
            }
            let d0 = self.domain.get(i * 2).copied().unwrap_or(f64::NEG_INFINITY);
            let d1 = self.domain.get(i * 2 + 1).copied().unwrap_or(f64::INFINITY);
            stack[sp] = v.clamp(d0, d1);
            sp += 1;
        }

        // On malformed programs, return the last valid stack prefix and
        // apply the same output clamping as for an incomplete function.
        let mut boolean = [false; STACK_LIMIT];
        let _ = if self.track_types {
            self.exec::<true, false>(0, self.code.len(), &[], &mut stack, &mut sp, &mut boolean)
        } else {
            self.exec::<false, false>(0, self.code.len(), &[], &mut stack, &mut sp, &mut boolean)
        };

        let n_out = out.len();
        let base = sp.saturating_sub(n_out);
        for (i, slot) in out.iter_mut().enumerate() {
            let v = if base + i < sp { stack[base + i] } else { 0.0 };
            let r0 = self.range.get(i * 2).copied().unwrap_or(0.0);
            let r1 = self.range.get(i * 2 + 1).copied().unwrap_or(1.0);
            *slot = if v.is_finite() { v.clamp(r0, r1) } else { r0 };
        }
    }

    /// Evaluate 8 pixels at once. See [`Self::eval_batch`], which costs less
    /// per pixel the more it is given, up to [`Self::BATCH`].
    pub fn eval_batch8(&self, x: [f64; 8], y: [f64; 8], out: &mut [[f64; 4]; 8], n_out: usize) {
        self.eval_batch(&x, &y, out, n_out);
    }

    /// The number of pixels [`Self::eval_batch`] handles together. Rows are
    /// best cut into pieces this long.
    pub const BATCH: usize = regvm::LANES;

    /// Evaluate a run of pixels, writing `n_out` clamped components of each.
    /// Any length works; the shortest slice decides. The results are those of
    /// [`Self::eval_one`], to the bit.
    pub fn eval_batch(&self, x: &[f64], y: &[f64], out: &mut [[f64; 4]], n_out: usize) {
        let n_out = n_out.min(4);
        let bounds = |b: &[f64], i: usize, or: (f64, f64)| {
            (
                b.get(i * 2).copied().unwrap_or(or.0),
                b.get(i * 2 + 1).copied().unwrap_or(or.1),
            )
        };
        let everything = (f64::NEG_INFINITY, f64::INFINITY);
        let (dx, dy) = (
            bounds(&self.domain, 0, everything),
            bounds(&self.domain, 1, everything),
        );
        let runs = x.chunks(Self::BATCH).zip(y.chunks(Self::BATCH));
        for ((x, y), out) in runs.zip(out.chunks_mut(Self::BATCH)) {
            let len = x.len().min(y.len()).min(out.len());
            let (x, y, out) = (&x[..len], &y[..len], &mut out[..len]);
            let mut vx = [0.0f64; Self::BATCH];
            let mut vy = [0.0f64; Self::BATCH];
            let mut finite = true;
            for l in 0..len {
                vx[l] = x[l].clamp(dx.0, dx.1);
                vy[l] = y[l].clamp(dy.0, dy.1);
                finite &= vx[l].is_finite() && vy[l].is_finite();
            }
            // What the lowering proved about ranges, it proved of numbers.
            let Some(program) = self.program.as_ref().filter(|_| finite && len > 0) else {
                for l in 0..len {
                    self.eval_one(&[x[l], y[l]], &mut out[l][..n_out]);
                }
                continue;
            };
            let write = |c: usize, lanes: &[f64]| {
                let (r0, r1) = bounds(&self.range, c, (0.0, 1.0));
                for (px, &v) in out.iter_mut().zip(lanes) {
                    px[c] = if v.is_finite() { v.clamp(r0, r1) } else { r0 };
                }
            };
            let inputs = [&vx[..len], &vy[..len]];
            if len <= 8 {
                program.eval::<1>(inputs, n_out, write);
            } else {
                program.eval::<8>(inputs, n_out, write);
            }
        }
    }

    // The numeric VM elides the tag stack. With types, keep the tags alive
    // across loop iterations and skip numeric-only cycle detection.
    #[inline(always)]
    fn exec<const TYPED: bool, const GUARDED: bool>(
        &self,
        start: usize,
        end: usize,
        params: &[f64],
        stack: &mut [f64; STACK_LIMIT],
        sp: &mut usize,
        boolean: &mut [bool; STACK_LIMIT],
    ) -> Option<Iteration> {
        let mut in_guard = GUARDED;
        let code = &self.code;
        let mut pc = start;
        while pc < end {
            match code[pc] {
                Op::Push(v) => {
                    if *sp >= stack.len() {
                        return None;
                    }
                    stack[*sp] = v;
                    if TYPED {
                        boolean[*sp] = false;
                    }
                    *sp += 1;
                    pc += 1;
                }
                Op::PushParam(idx) => {
                    if *sp >= stack.len() || (idx as usize) >= params.len() {
                        return None;
                    }
                    stack[*sp] = params[idx as usize];
                    if TYPED {
                        boolean[*sp] = false;
                    }
                    *sp += 1;
                    pc += 1;
                }
                Op::Dup => {
                    if *sp == 0 || *sp >= stack.len() {
                        return None;
                    }
                    if TYPED {
                        boolean[*sp] = boolean[*sp - 1];
                    }
                    let v = stack[*sp - 1];
                    stack[*sp] = v;
                    *sp += 1;
                    pc += 1;
                }
                Op::Pop => {
                    if *sp == 0 {
                        return None;
                    }
                    *sp -= 1;
                    pc += 1;
                }
                Op::Exch => {
                    if *sp < 2 {
                        return None;
                    }
                    stack.swap(*sp - 1, *sp - 2);
                    if TYPED {
                        boolean.swap(*sp - 1, *sp - 2);
                    }
                    pc += 1;
                }
                Op::Index => {
                    if *sp == 0 {
                        return None;
                    }
                    *sp -= 1;
                    let nf = stack[*sp];
                    if !nf.is_finite() || nf < 0.0 {
                        return None;
                    }
                    let n = nf as usize;
                    if n >= *sp {
                        return None;
                    }
                    if TYPED {
                        boolean[*sp] = boolean[*sp - 1 - n];
                    }
                    let v = stack[*sp - 1 - n];
                    stack[*sp] = v;
                    *sp += 1;
                    pc += 1;
                }
                Op::Copy => {
                    if *sp == 0 {
                        return None;
                    }
                    *sp -= 1;
                    let nf = stack[*sp];
                    if !nf.is_finite() || nf < 0.0 {
                        return None;
                    }
                    let n = nf as usize;
                    if n > *sp || *sp + n > stack.len() {
                        return None;
                    }
                    let base = *sp - n;
                    for k in 0..n {
                        stack[*sp + k] = stack[base + k];
                        if TYPED {
                            boolean[*sp + k] = boolean[base + k];
                        }
                    }
                    *sp += n;
                    pc += 1;
                }
                Op::Roll => {
                    if *sp < 2 {
                        return None;
                    }
                    *sp -= 2;
                    let nf = stack[*sp];
                    let jf = stack[*sp + 1];
                    if !nf.is_finite() || !jf.is_finite() || nf < 0.0 {
                        return None;
                    }
                    let n = nf as usize;
                    if n > *sp {
                        return None;
                    }
                    let j = jf as isize;
                    if n > 1 {
                        let base = *sp - n;
                        let shift = j.rem_euclid(n as isize) as usize;
                        if shift > 0 {
                            stack[base..*sp].rotate_right(shift);
                            if TYPED {
                                boolean[base..*sp].rotate_right(shift);
                            }
                        }
                    }
                    pc += 1;
                }
                Op::Cvr => {
                    // The VM already represents numeric values as f64.
                    if *sp == 0 {
                        return None;
                    }
                    pc += 1;
                }
                Op::JumpIfFalse(target) => {
                    if *sp == 0 {
                        return None;
                    }
                    *sp -= 1;
                    if stack[*sp] == 0.0 {
                        if in_guard && target == end {
                            return Some(Iteration::GuardExit);
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                    in_guard = false;
                }
                Op::Jump(target) => {
                    pc = target;
                }
                Op::Repeat {
                    count,
                    body_len,
                    guard_exit,
                    counter_mask,
                } => {
                    let body_start = pc + 1;
                    let body_end = body_start + body_len;
                    if !TYPED && count >= 32 && *sp > 0 && *sp <= 16 {
                        self.exec_repeat_brent(
                            body_start,
                            body_end,
                            count,
                            guard_exit,
                            counter_mask,
                            params,
                            stack,
                            sp,
                        )?;
                    } else if !TYPED && guard_exit {
                        for _ in 0..count {
                            if let Iteration::GuardExit = self.exec::<false, true>(
                                body_start, body_end, params, stack, sp, boolean,
                            )? {
                                break;
                            }
                        }
                    } else {
                        for _ in 0..count {
                            self.exec::<TYPED, false>(
                                body_start, body_end, params, stack, sp, boolean,
                            )?;
                        }
                    }
                    pc = body_end;
                }
                Op::RepeatParam {
                    count,
                    body_len,
                    params_per_iter,
                    table_id,
                    ..
                } => {
                    let body_start = pc + 1;
                    let body_end = body_start + body_len;
                    let stride = params_per_iter as usize;
                    let table = &self.param_tables[table_id];
                    for iter in 0..count as usize {
                        let slice = &table[iter * stride..(iter + 1) * stride];
                        self.exec::<TYPED, false>(body_start, body_end, slice, stack, sp, boolean)?;
                    }
                    pc = body_end;
                }
                ref op => {
                    use regvm::{BinOp, UnOp};
                    if let Some(op) = regvm::un_op(op) {
                        if *sp == 0 {
                            return None;
                        }
                        let i = *sp - 1;
                        if TYPED && boolean[i] && op == UnOp::Not {
                            stack[i] = f64::from(stack[i] == 0.0);
                        } else {
                            stack[i] = regvm::un(op, stack[i]);
                            if TYPED {
                                boolean[i] = false;
                            }
                        }
                    } else if let Some(op) = regvm::bin_op(op) {
                        if *sp < 2 {
                            return None;
                        }
                        *sp -= 1;
                        let i = *sp - 1;
                        let different_types = TYPED && boolean[i] != boolean[*sp];
                        stack[i] = if different_types && matches!(op, BinOp::Eq | BinOp::Ne) {
                            f64::from(op == BinOp::Ne)
                        } else {
                            regvm::bin(op, stack[i], stack[*sp])
                        };
                        if TYPED && !op.preserves_type() {
                            boolean[i] = op.is_comparison();
                        }
                    } else {
                        unreachable!("unhandled calculator operator");
                    }
                    pc += 1;
                }
            }
        }
        Some(Iteration::Complete)
    }

    /// Execute a `Repeat` loop with exact bit-level Brent cycle detection and
    /// O(1) extrapolation for statically-proven pure additive counters.
    ///
    /// Bit-for-bit identical to running all `count` iterations.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn exec_repeat_brent(
        &self,
        body_start: usize,
        body_end: usize,
        count: u32,
        guard_exit: bool,
        counter_mask: u16,
        params: &[f64],
        stack: &mut [f64; STACK_LIMIT],
        sp: &mut usize,
    ) -> Option<()> {
        const EXACT_INT_LIMIT: f64 = 4_503_599_627_370_496.0; // 2^52
        let entry_sp = *sp;

        // Convert relative-from-top `counter_mask` into absolute stack indices `0..entry_sp`.
        let mut is_counter = [false; 16];
        let mut has_counter = false;
        for (rel, flag) in is_counter[..entry_sp].iter_mut().rev().enumerate() {
            *flag = counter_mask & (1u16 << rel) != 0;
            has_counter |= *flag;
        }

        let mut tortoise_bits = [0u64; 16];
        let mut tortoise_vals = [0.0f64; 16];
        for s in 0..entry_sp {
            tortoise_vals[s] = stack[s];
            tortoise_bits[s] = stack[s].to_bits();
        }

        let mut power: u32 = 1;
        let mut lam: u32 = 0;
        let mut i: u32 = 0;

        let step = |stack: &mut [f64; STACK_LIMIT], sp: &mut usize| {
            if guard_exit {
                self.exec::<false, true>(
                    body_start,
                    body_end,
                    params,
                    stack,
                    sp,
                    &mut [false; STACK_LIMIT],
                )
            } else {
                self.exec::<false, false>(
                    body_start,
                    body_end,
                    params,
                    stack,
                    sp,
                    &mut [false; STACK_LIMIT],
                )
            }
        };
        while i < count {
            if let Iteration::GuardExit = step(stack, sp)? {
                return Some(());
            }
            i += 1;
            lam += 1;

            if *sp == entry_sp {
                // Check exact IEEE-754 bit identity across every non-counter slot.
                let mut same = true;
                for s in 0..entry_sp {
                    if !is_counter[s] && stack[s].to_bits() != tortoise_bits[s] {
                        same = false;
                        break;
                    }
                }
                if same {
                    let rem = count - i;
                    if rem >= lam {
                        let skips = rem / lam;
                        let mut exact_ok = true;
                        if has_counter {
                            for s in 0..entry_sp {
                                if !is_counter[s] {
                                    continue;
                                }
                                let cur = stack[s];
                                let prev = tortoise_vals[s];
                                let delta = cur - prev;
                                if !cur.is_finite() || !prev.is_finite() || !delta.is_finite() {
                                    exact_ok = false;
                                    break;
                                }
                                if delta != 0.0
                                    && (delta.fract() != 0.0
                                        || cur.fract() != 0.0
                                        || cur.abs() + (skips as f64) * delta.abs()
                                            >= EXACT_INT_LIMIT)
                                {
                                    exact_ok = false;
                                    break;
                                }
                            }
                        }
                        if exact_ok {
                            if has_counter {
                                for s in 0..entry_sp {
                                    if is_counter[s] {
                                        let delta = stack[s] - tortoise_vals[s];
                                        // Adding 0 would turn a -0 into 0.
                                        if delta != 0.0 {
                                            stack[s] += (skips as f64) * delta;
                                        }
                                    }
                                }
                            }
                            i += skips * lam;
                            // Run the tiny `< lam` tail directly without further snapshots.
                            while i < count {
                                if let Iteration::GuardExit = step(stack, sp)? {
                                    return Some(());
                                }
                                i += 1;
                            }
                            return Some(());
                        }
                    }
                }
            }

            if lam == power && *sp == entry_sp {
                for s in 0..entry_sp {
                    tortoise_vals[s] = stack[s];
                    tortoise_bits[s] = stack[s].to_bits();
                }
                power = power.saturating_mul(2);
                lam = 0;
            }
        }
        Some(())
    }
}

/// Register VM: one instruction, up to 64 pixels.
///
/// The stack in a Type 4 function is notation. Which slot an operator reads is
/// known before the first pixel is, so the program is run once on *names*
/// instead of numbers and comes out as arithmetic between named values:
/// `dup`, `exch`, `index`, `copy` and `roll` disappear, and what is left runs
/// over fixed-size arrays in loops the compiler turns into vector code.
///
/// * **Lowering** ([`Builder`]) runs the stack program symbolically. A branch
///   becomes both arms and a select; a long arm is skipped when no pixel in
///   the batch takes it. A `Repeat` stays a loop, over the slots it changes.
/// * **Ranges** ([`Range`]) follow the domain through the arithmetic. A value
///   proven to be an integer no larger than 2^24 is computed in `f32` lanes,
///   where it is exact and twice as many fit in a vector; `mod` by a constant
///   becomes a multiplication by its reciprocal wherever that is provably
///   exact.
/// * **Loops** ([`run_loop`]) drop each pixel as soon as its remaining
///   iterations are known, and close the gap it leaves.
///
/// Every lane holds exactly the bits the stack VM would have produced: the two
/// share their scalar definitions ([`un`], [`bin`]), and what cannot be lowered
/// is left to the stack VM whole.
// Lane loops index several arrays in step; written so, they vectorize.
#[allow(clippy::needless_range_loop)]
mod regvm {
    use super::Op;

    /// Pixels in a full batch.
    pub(super) const LANES: usize = 64;
    /// Lanes handled together inside a kernel.
    const W: usize = 8;
    /// Registers in each file. A program with more live values stays on the
    /// stack VM.
    const REGS: usize = 64;
    /// Deepest stack followed, short of the stack VM's own 128 so that a
    /// program it would abandon is never accepted here.
    const MAX_DEPTH: usize = 100;
    const MAX_NODES: usize = 1 << 22;
    /// Slots a loop may carry from one iteration to the next.
    const MAX_STATE: usize = 12;
    /// A repeat no longer than this, unrolled, is not worth a loop.
    const UNROLL_ALWAYS: usize = 512;
    /// The most a repeat that cannot be a loop may be unrolled to.
    const UNROLL_LIMIT: usize = 1 << 20;
    /// An arm shorter than this costs less to run than to ask about.
    const SKIP_MIN: usize = 24;
    /// Integers up to here are exact in `f32` and in `f64`.
    const F32_EXACT: f64 = 16_777_216.0;
    const F64_EXACT: f64 = 9_007_199_254_740_992.0;
    /// Adding 1.5 * 2^(mantissa bits) rounds to the nearest integer.
    const F32_ROUND: f32 = 12_582_912.0;
    const F64_ROUND: f64 = 6_755_399_441_055_744.0;

    // ------------------------------------------------------------------
    // Scalar definitions, shared with the stack VM
    // ------------------------------------------------------------------

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum UnOp {
        Abs,
        Neg,
        Sqrt,
        Sin,
        Cos,
        Ln,
        Log,
        Floor,
        Ceiling,
        Round,
        Truncate,
        Not,
        Copy,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum BinOp {
        Add,
        Sub,
        Mul,
        Div,
        Idiv,
        Mod,
        Atan,
        Exp,
        Eq,
        Ne,
        Lt,
        Le,
        Gt,
        Ge,
        And,
        Or,
        Xor,
        Bitshift,
    }

    impl BinOp {
        pub(super) fn is_comparison(self) -> bool {
            matches!(
                self,
                Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
            )
        }

        pub(super) fn preserves_type(self) -> bool {
            matches!(self, Self::And | Self::Or | Self::Xor)
        }
    }

    #[inline(always)]
    fn truth(b: bool) -> f64 {
        if b {
            1.0
        } else {
            0.0
        }
    }

    /// Largest angle, in degrees, [`sin_quadrant`] reduces exactly.
    const ANGLE_LIMIT: f64 = 1e9;

    /// Sine of `x + 90 * quarter` degrees, for `|x| <= ANGLE_LIMIT`.
    ///
    /// Reduced in degrees, where a quarter turn is the integer 90 and the
    /// subtraction is exact, so `180 sin` is zero rather than 1.2e-16. The
    /// polynomials are fdlibm's, good to about an ulp on an eighth of a turn.
    /// It is written without branches or calls so that it vectorizes, and the
    /// stack VM uses it too: a pixel must not depend on which VM drew it.
    #[inline(always)]
    fn sin_quadrant(x: f64, quarter: u64) -> f64 {
        let turned = x * (1.0 / 90.0) + F64_ROUND;
        let r = (x - (turned - F64_ROUND) * 90.0) * (std::f64::consts::PI / 180.0);
        let q = turned.to_bits().wrapping_add(quarter);
        let z = r * r;
        let s = r + r
            * z
            * (-1.666_666_666_666_663_2e-1
                + z * (8.333_333_333_322_49e-3
                    + z * (-1.984_126_982_985_795e-4
                        + z * (2.755_731_370_707_006_8e-6
                            + z * (-2.505_076_025_340_686_3e-8 + z * 1.589_690_995_211_55e-10)))));
        let half = 0.5 * z;
        let w = 1.0 - half;
        let tail = z
            * z
            * (4.166_666_666_666_66e-2
                + z * (-1.388_888_888_887_411e-3
                    + z * (2.480_158_728_947_673e-5
                        + z * (-2.755_731_435_139_066_3e-7
                            + z * (2.087_572_321_298_175e-9 + z * -1.135_964_755_778_819_5e-11)))));
        let c = w + ((1.0 - w) - half + tail);
        let odd = (q & 1).wrapping_neg();
        let v = (s.to_bits() & !odd) | (c.to_bits() & odd);
        f64::from_bits(v ^ ((q & 2) << 62))
    }

    #[inline]
    fn sin_deg(x: f64, quarter: u64) -> f64 {
        if x.abs() <= ANGLE_LIMIT {
            sin_quadrant(x, quarter)
        } else {
            // `%` is exact; infinities and NaN come out as NaN.
            sin_quadrant(x % 360.0, quarter)
        }
    }

    #[inline(always)]
    pub(super) fn un(op: UnOp, a: f64) -> f64 {
        match op {
            UnOp::Abs => a.abs(),
            UnOp::Neg => -a,
            UnOp::Sqrt => a.sqrt(),
            UnOp::Sin => sin_deg(a, 0),
            UnOp::Cos => sin_deg(a, 1),
            UnOp::Ln => a.ln(),
            UnOp::Log => a.log10(),
            UnOp::Floor => a.floor(),
            UnOp::Ceiling => a.ceil(),
            UnOp::Round => (a + 0.5).floor(),
            UnOp::Truncate => a.trunc(),
            UnOp::Not => (!(a as i32)) as f64,
            UnOp::Copy => a,
        }
    }

    #[inline(always)]
    pub(super) fn bin(op: BinOp, a: f64, b: f64) -> f64 {
        match op {
            BinOp::Add => a + b,
            BinOp::Sub => a - b,
            BinOp::Mul => a * b,
            BinOp::Div => a / b,
            BinOp::Idiv => (a as i64).checked_div(b as i64).unwrap_or(0) as f64,
            BinOp::Mod => (a as i64).checked_rem(b as i64).unwrap_or(0) as f64,
            BinOp::Atan => {
                let deg = a.atan2(b).to_degrees();
                if deg < 0.0 {
                    deg + 360.0
                } else {
                    deg
                }
            }
            BinOp::Exp => a.powf(b),
            BinOp::Eq => truth(a == b),
            BinOp::Ne => truth(a != b),
            BinOp::Lt => truth(a < b),
            BinOp::Le => truth(a <= b),
            BinOp::Gt => truth(a > b),
            BinOp::Ge => truth(a >= b),
            BinOp::And => ((a as i64) & (b as i64)) as f64,
            BinOp::Or => ((a as i64) | (b as i64)) as f64,
            BinOp::Xor => ((a as i64) ^ (b as i64)) as f64,
            BinOp::Bitshift => {
                let (val, shift) = (a as i32, b as i32);
                let res = if shift >= 0 {
                    val.checked_shl(shift as u32).unwrap_or(0)
                } else {
                    (val as u32).checked_shr(shift.unsigned_abs()).unwrap_or(0) as i32
                };
                res as f64
            }
        }
    }

    // ------------------------------------------------------------------
    // Values and what is known about them
    // ------------------------------------------------------------------

    #[derive(Debug, Clone, Copy)]
    enum Val {
        K(f64),
        N(u32),
    }

    /// A calculator object during lowering. The tag normally folds to a
    /// constant, but two branches can produce different types at the same
    /// depth. Give that case a select rather than guessing from the value.
    #[derive(Clone, Copy)]
    struct Slot {
        value: Val,
        boolean: Val,
    }

    impl Slot {
        fn number(value: Val) -> Self {
            Self {
                value,
                boolean: Val::K(0.0),
            }
        }
    }

    impl Val {
        fn same(self, other: Val) -> bool {
            match (self, other) {
                (Val::K(a), Val::K(b)) => a.to_bits() == b.to_bits(),
                (Val::N(a), Val::N(b)) => a == b,
                _ => false,
            }
        }

        fn key(self) -> (u8, u64) {
            match self {
                Val::K(k) => (0, k.to_bits()),
                Val::N(n) => (1, n as u64),
            }
        }
    }

    /// Bounds a value cannot leave. Finite bounds also promise it is not NaN;
    /// `int` promises it is a whole number no larger than 2^53.
    ///
    /// Bounds are computed in the same rounding as the values, and rounding is
    /// monotonic, so they hold for the rounded results as well.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Range {
        lo: f64,
        hi: f64,
        int: bool,
    }

    impl Range {
        const ANY: Range = Range {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            int: false,
        };
        const BOOL: Range = Range {
            lo: 0.0,
            hi: 1.0,
            int: true,
        };

        fn new(lo: f64, hi: f64, int: bool) -> Range {
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                let int = int && lo >= -F64_EXACT && hi <= F64_EXACT;
                Range { lo, hi, int }
            } else {
                Range::ANY
            }
        }

        fn known(self) -> bool {
            self.lo.is_finite() && self.hi.is_finite()
        }

        fn magnitude(self) -> f64 {
            self.lo.abs().max(self.hi.abs())
        }

        fn union(self, o: Range) -> Range {
            Range::new(self.lo.min(o.lo), self.hi.max(o.hi), self.int && o.int)
        }

        fn corners(a: Range, b: Range, int: bool, f: impl Fn(f64, f64) -> f64) -> Range {
            let c = [f(a.lo, b.lo), f(a.lo, b.hi), f(a.hi, b.lo), f(a.hi, b.hi)];
            if c.iter().any(|v| !v.is_finite()) {
                return Range::ANY;
            }
            Range::new(
                c.iter().copied().fold(f64::INFINITY, f64::min),
                c.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                int,
            )
        }

        fn of_un(op: UnOp, a: Range) -> Range {
            if !a.known() {
                return Range::ANY;
            }
            match op {
                UnOp::Copy => a,
                UnOp::Abs => {
                    let lo = if a.lo > 0.0 {
                        a.lo
                    } else if a.hi < 0.0 {
                        -a.hi
                    } else {
                        0.0
                    };
                    Range::new(lo, a.magnitude(), a.int)
                }
                UnOp::Neg => Range::new(-a.hi, -a.lo, a.int),
                UnOp::Sqrt if a.lo >= 0.0 => Range::new(a.lo.sqrt(), a.hi.sqrt(), false),
                UnOp::Sin | UnOp::Cos => Range::new(-1.001, 1.001, false),
                UnOp::Floor | UnOp::Ceiling | UnOp::Round | UnOp::Truncate => {
                    Range::new(un(op, a.lo), un(op, a.hi), true)
                }
                _ => Range::ANY,
            }
        }

        fn of_bin(op: BinOp, a: Range, b: Range, square: bool) -> Range {
            use BinOp::*;
            if op.is_comparison() {
                return Range::BOOL;
            }
            if op == Mod && b.lo == b.hi {
                let m = b.lo.trunc().abs();
                if (1.0..=F64_EXACT).contains(&m) {
                    return if a.int && a.lo >= 0.0 {
                        Range::new(0.0, a.hi.min(m - 1.0), true)
                    } else {
                        Range::new(1.0 - m, m - 1.0, true)
                    };
                }
            }
            if !a.known() || !b.known() {
                return Range::ANY;
            }
            let int = a.int && b.int;
            match op {
                Add => Range::new(a.lo + b.lo, a.hi + b.hi, int),
                Sub => Range::new(a.lo - b.hi, a.hi - b.lo, int),
                Mul => {
                    let r = Range::corners(a, b, int, |x, y| x * y);
                    if square && r.known() {
                        let least = if a.lo > 0.0 {
                            a.lo * a.lo
                        } else if a.hi < 0.0 {
                            a.hi * a.hi
                        } else {
                            0.0
                        };
                        Range::new(least, r.hi, int)
                    } else {
                        r
                    }
                }
                Div if b.lo == b.hi && b.lo != 0.0 => Range::corners(a, b, false, |x, y| x / y),
                Atan => Range::new(0.0, 360.0, false),
                _ => Range::ANY,
            }
        }
    }

    /// The divisor `m` when `a mod k` can be done with a reciprocal, in a
    /// float whose integers are exact up to `exact`.
    ///
    /// With `q` the rounded `a * (1/m)`: the two roundings put `a * (1/m)`
    /// within `2.01 / exact` of `a/m` relatively, a quarter at most while
    /// `a/m < exact / 8`, and rounding to an integer adds a half. So
    /// `|a - q*m| < m`, both `q*m` and the difference are integers the float
    /// holds exactly while `a + m <= exact`, and one conditional `+ m` ends in
    /// `0..m`.
    fn reciprocal_divisor(a: Range, k: Val, exact: f64) -> Option<f64> {
        let Val::K(k) = k else {
            return None;
        };
        let m = k.trunc().abs();
        (a.int && a.lo >= 0.0 && m >= 1.0 && a.hi + m <= exact && a.hi / m < exact / 8.0)
            .then_some(m)
    }

    // ------------------------------------------------------------------
    // The program as a graph
    // ------------------------------------------------------------------

    #[derive(Debug, Clone, Copy)]
    enum Node {
        /// A stack slot as it was on entry.
        Input,
        Un(UnOp, Val),
        Bin(BinOp, Val, Val),
        Select(Val, Val, Val),
        Loop(u32),
        /// Slot `.1` of the loop at node `.0`, once it has finished.
        LoopOut(u32, u16),
    }

    /// Nodes `start..end` only matter to pixels where `cond` is true (or
    /// false, for an `else` arm).
    #[derive(Debug, Clone, Copy)]
    struct Region {
        start: u32,
        end: u32,
        cond: u32,
        when: bool,
    }

    #[derive(Debug, Default)]
    struct Graph {
        nodes: Vec<Node>,
        range: Vec<Range>,
        loops: Vec<LoopGraph>,
        regions: Vec<Region>,
    }

    #[derive(Debug)]
    struct LoopGraph {
        count: u32,
        body: Graph,
        /// Body input node, and the value it starts from.
        inputs: Vec<(u32, Val)>,
        /// Body input node, what it becomes, and whether it only counts.
        state: Vec<(u32, Val, bool)>,
    }

    impl Graph {
        fn range(&self, v: Val) -> Range {
            match v {
                Val::K(k) => Range::new(k, k, k.fract() == 0.0),
                Val::N(n) => self.range[n as usize],
            }
        }

        fn for_operands(&self, id: usize, mut f: impl FnMut(Val)) {
            match self.nodes[id] {
                Node::Input => {}
                Node::Un(_, a) => f(a),
                Node::Bin(_, a, b) => {
                    f(a);
                    f(b);
                }
                Node::Select(c, a, b) => {
                    f(c);
                    f(a);
                    f(b);
                }
                Node::Loop(l) => self.loops[l as usize]
                    .inputs
                    .iter()
                    .for_each(|&(_, v)| f(v)),
                Node::LoopOut(l, _) => f(Val::N(l)),
            }
        }

        /// How many live nodes and outputs read each node.
        fn uses(&self, outs: &[Val]) -> Vec<u32> {
            let mut uses = vec![0u32; self.nodes.len()];
            for &v in outs {
                if let Val::N(n) = v {
                    uses[n as usize] += 1;
                }
            }
            for id in (0..self.nodes.len()).rev() {
                if uses[id] > 0 {
                    self.for_operands(id, |v| {
                        if let Val::N(n) = v {
                            uses[n as usize] += 1;
                        }
                    });
                }
            }
            uses
        }

        /// Whether the slot entering at `input` and leaving as `out` only has
        /// whole constants added to it, and nothing else looks at it.
        fn is_counter(&self, uses: &[u32], input: u32, out: Val, others: &[Val]) -> bool {
            let mut derived = vec![false; self.nodes.len()];
            derived[input as usize] = true;
            let is = |d: &[bool], v: Val| matches!(v, Val::N(n) if d[n as usize]);
            for id in input as usize + 1..self.nodes.len() {
                let mut reads = false;
                self.for_operands(id, |v| reads |= is(&derived, v));
                if !reads || uses[id] == 0 {
                    continue;
                }
                derived[id] = match self.nodes[id] {
                    Node::Bin(BinOp::Add, _, Val::K(k)) => k.fract() == 0.0,
                    Node::Select(c, a, b) => !is(&derived, c) && is(&derived, a) && is(&derived, b),
                    _ => false,
                };
                if !derived[id] {
                    return false;
                }
            }
            is(&derived, out) && !others.iter().any(|&o| is(&derived, o))
        }
    }

    // ------------------------------------------------------------------
    // Lowering: the stack program, run on names
    // ------------------------------------------------------------------

    const CSE_SLOTS: usize = 4096;

    struct Builder<'a> {
        code: &'a [Op],
        tables: &'a [Vec<f64>],
        g: Graph,
        /// Last node seen with each hash; a collision only loses a merge.
        seen: Vec<u32>,
        /// Node ranges of finished arms. What was computed there may have been
        /// skipped, so nothing outside may reuse it.
        closed: Vec<(u32, u32)>,
        in_loop: bool,
    }

    impl<'a> Builder<'a> {
        fn new(code: &'a [Op], tables: &'a [Vec<f64>], in_loop: bool) -> Self {
            Builder {
                code,
                tables,
                g: Graph::default(),
                seen: vec![u32::MAX; CSE_SLOTS],
                closed: Vec::new(),
                in_loop,
            }
        }

        fn push(&mut self, node: Node, range: Range) -> Val {
            self.g.nodes.push(node);
            self.g.range.push(range);
            Val::N(self.g.nodes.len() as u32 - 1)
        }

        /// Add a node, or find the one that already computes it.
        fn node(&mut self, node: Node, range: Range) -> Val {
            let key = |n: &Node| match *n {
                Node::Un(op, a) => (op as u8, a.key(), (2, 0), (2, 0)),
                Node::Bin(op, a, b) => (32 + op as u8, a.key(), b.key(), (2, 0)),
                Node::Select(c, a, b) => (64, c.key(), a.key(), b.key()),
                Node::Input | Node::Loop(_) | Node::LoopOut(..) => (255, (2, 0), (2, 0), (2, 0)),
            };
            let k = key(&node);
            let mut h = k.0 as u64;
            for (tag, bits) in [k.1, k.2, k.3] {
                h = (h ^ bits ^ ((tag as u64) << 56)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                h ^= h >> 29;
            }
            let slot = h as usize % CSE_SLOTS;
            let old = self.seen[slot];
            if old != u32::MAX && key(&self.g.nodes[old as usize]) == k && !self.is_closed(old) {
                return Val::N(old);
            }
            let v = self.push(node, range);
            self.seen[slot] = self.g.nodes.len() as u32 - 1;
            v
        }

        fn is_closed(&self, id: u32) -> bool {
            let after = self.closed.partition_point(|r| r.0 <= id);
            after > 0 && id < self.closed[after - 1].1
        }

        fn un(&mut self, op: UnOp, a: Val) -> Val {
            if let Val::K(k) = a {
                return Val::K(un(op, k));
            }
            let r = self.g.range(a);
            // Not `round`: it turns -0 into 0.
            if r.int && matches!(op, UnOp::Floor | UnOp::Ceiling | UnOp::Truncate) {
                return a;
            }
            self.node(Node::Un(op, a), Range::of_un(op, r))
        }

        /// Every rewrite here gives the same bits, NaN payloads aside.
        fn bin(&mut self, op: BinOp, a: Val, b: Val) -> Val {
            use BinOp::*;
            if let (Val::K(x), Val::K(y)) = (a, b) {
                return Val::K(bin(op, x, y));
            }
            let (mut op, mut a, mut b) = (op, a, b);
            let swap = match (a, b) {
                (Val::K(_), Val::N(_)) => true,
                (Val::N(x), Val::N(y)) => x > y,
                _ => false,
            };
            if swap {
                let mirrored = match op {
                    Add | Mul | Eq | Ne | And | Or | Xor => Some(op),
                    Lt => Some(Gt),
                    Gt => Some(Lt),
                    Le => Some(Ge),
                    Ge => Some(Le),
                    _ => None,
                };
                if let Some(m) = mirrored {
                    op = m;
                    std::mem::swap(&mut a, &mut b);
                }
            }
            if let Val::K(k) = b {
                if op == Sub {
                    op = Add;
                    b = Val::K(-k);
                }
                // Dividing by a power of two is multiplying by another.
                let inverse = 1.0 / k;
                if op == Div && k.is_normal() && inverse.is_normal() && k.to_bits() << 12 == 0 {
                    op = Mul;
                    b = Val::K(inverse);
                }
            }
            if let Val::K(k) = b {
                let nothing =
                    (op == Mul && k == 1.0) || (op == Add && k == 0.0 && k.is_sign_negative());
                if nothing {
                    return a;
                }
            }
            let range = Range::of_bin(op, self.g.range(a), self.g.range(b), a.same(b));
            self.node(Node::Bin(op, a, b), range)
        }

        fn select(&mut self, c: Val, a: Val, b: Val) -> Val {
            if let Val::K(k) = c {
                return if k == 0.0 { b } else { a };
            }
            if a.same(b) {
                return a;
            }
            let range = self.g.range(a).union(self.g.range(b));
            self.node(Node::Select(c, a, b), range)
        }

        /// Run `pc..end`. `None` means this program is not one for registers:
        /// a stack error, a computed stack index, or too much of something.
        fn run(
            &mut self,
            mut pc: usize,
            end: usize,
            params: &[f64],
            st: &mut Vec<Slot>,
        ) -> Option<()> {
            while pc < end {
                if self.g.nodes.len() > MAX_NODES || st.len() > MAX_DEPTH {
                    return None;
                }
                let op = &self.code[pc];
                pc += 1;
                match *op {
                    Op::Push(v) => st.push(Slot::number(Val::K(v))),
                    Op::PushParam(i) => st.push(Slot::number(Val::K(*params.get(i as usize)?))),
                    Op::Dup => st.push(*st.last()?),
                    Op::Pop => {
                        st.pop()?;
                    }
                    Op::Exch => {
                        let n = st.len();
                        if n < 2 {
                            return None;
                        }
                        st.swap(n - 1, n - 2);
                    }
                    Op::Index => {
                        let n = stack_count(st.pop()?.value)?;
                        st.push(*st.get(st.len().checked_sub(n + 1)?)?);
                    }
                    Op::Copy => {
                        let n = stack_count(st.pop()?.value)?;
                        if n > MAX_DEPTH {
                            return None;
                        }
                        st.extend_from_within(st.len().checked_sub(n)?..);
                    }
                    Op::Roll => {
                        let Val::K(j) = st.pop()?.value else {
                            return None;
                        };
                        let n = stack_count(st.pop()?.value)?;
                        let base = st.len().checked_sub(n)?;
                        if !j.is_finite() {
                            return None;
                        }
                        if n > 1 {
                            st[base..].rotate_right((j as isize).rem_euclid(n as isize) as usize);
                        }
                    }
                    Op::Cvr => {
                        st.last()?;
                    }
                    Op::Jump(t) => {
                        // An `else` with nothing in it. Any other jump was
                        // consumed with its `if`.
                        if t != pc {
                            return None;
                        }
                    }
                    Op::JumpIfFalse(t) => {
                        if t < pc || t > end {
                            return None;
                        }
                        let (then_end, next) = match self.code[t - 1] {
                            Op::Jump(e) if t > pc && e > t && e <= end => (t - 1, e),
                            _ => (t, t),
                        };
                        match st.pop()?.value {
                            Val::K(0.0) => self.run(t, next, params, st)?,
                            Val::K(_) => self.run(pc, then_end, params, st)?,
                            Val::N(c) => {
                                let mut other = st.clone();
                                self.arm(pc, then_end, params, st, c, true)?;
                                self.arm(t, next, params, &mut other, c, false)?;
                                if st.len() != other.len() {
                                    return None;
                                }
                                for (a, &b) in st.iter_mut().zip(&other) {
                                    a.value = self.select(Val::N(c), a.value, b.value);
                                    a.boolean = self.select(Val::N(c), a.boolean, b.boolean);
                                }
                            }
                        }
                        pc = next;
                    }
                    Op::Repeat {
                        count, body_len, ..
                    } => {
                        let (start, stop) = (pc, pc + body_len);
                        let unrolled = body_len.saturating_mul(count as usize);
                        if self.in_loop && unrolled > UNROLL_ALWAYS {
                            return None;
                        }
                        if unrolled <= UNROLL_ALWAYS
                            || self.repeat(start, stop, count, st).is_none()
                        {
                            if unrolled > UNROLL_LIMIT {
                                return None;
                            }
                            for _ in 0..count {
                                self.run(start, stop, &[], st)?;
                            }
                        }
                        pc = stop;
                    }
                    Op::RepeatParam {
                        count,
                        body_len,
                        params_per_iter,
                        table_id,
                        ..
                    } => {
                        let stride = params_per_iter as usize;
                        let tables = self.tables;
                        for iter in 0..count as usize {
                            let row = tables
                                .get(table_id)?
                                .get(iter * stride..(iter + 1) * stride)?;
                            self.run(pc, pc + body_len, row, st)?;
                        }
                        pc += body_len;
                    }
                    ref op => {
                        if let Some(op) = un_op(op) {
                            let a = st.pop()?;
                            let value = self.un(op, a.value);
                            if op == UnOp::Not {
                                let logical = self.bin(BinOp::Eq, a.value, Val::K(0.0));
                                st.push(Slot {
                                    value: self.select(a.boolean, logical, value),
                                    ..a
                                });
                            } else {
                                st.push(Slot::number(value));
                            }
                        } else {
                            let op = bin_op(op)?;
                            let b = st.pop()?;
                            let a = st.pop()?;
                            let mut value = self.bin(op, a.value, b.value);
                            if matches!(op, BinOp::Eq | BinOp::Ne) && !a.boolean.same(b.boolean) {
                                let same = self.bin(BinOp::Eq, a.boolean, b.boolean);
                                value = self.select(same, value, Val::K(truth(op == BinOp::Ne)));
                            }
                            let boolean = if op.preserves_type() {
                                a.boolean
                            } else {
                                Val::K(truth(op.is_comparison()))
                            };
                            st.push(Slot { value, boolean });
                        }
                    }
                }
            }
            (st.len() <= MAX_DEPTH).then_some(())
        }

        fn arm(
            &mut self,
            pc: usize,
            end: usize,
            params: &[f64],
            st: &mut Vec<Slot>,
            cond: u32,
            when: bool,
        ) -> Option<()> {
            let start = self.g.nodes.len() as u32;
            self.run(pc, end, params, st)?;
            let end = self.g.nodes.len() as u32;
            if (end - start) as usize >= SKIP_MIN {
                while self.closed.last().is_some_and(|r| r.0 >= start) {
                    self.closed.pop();
                }
                self.closed.push((start, end));
                self.g.regions.push(Region {
                    start,
                    end,
                    cond,
                    when,
                });
            }
            Some(())
        }

        /// Lower a repeat as a loop over the slots its body changes.
        ///
        /// Every slot is first assumed to survive the body untouched and to
        /// stay within the range it had on entry; the body is lowered on those
        /// assumptions, whichever fail are dropped, and it is lowered again
        /// until none do. What is left holds by induction.
        fn repeat(
            &mut self,
            start: usize,
            end: usize,
            count: u32,
            stack: &mut [Slot],
        ) -> Option<()> {
            // Treat a changing object type like any other loop-carried value.
            // Constant tags never become registers.
            let mut st: Vec<_> = stack.iter().flat_map(|v| [v.value, v.boolean]).collect();
            let depth = st.len();
            let mut changes = vec![false; depth];
            let mut range: Vec<Range> = st.iter().map(|&v| self.g.range(v)).collect();
            let mut round = 0;
            let (b, entry, exit) = loop {
                let mut b = Builder::new(self.code, self.tables, true);
                let entry: Vec<Val> = (0..depth)
                    .map(|s| match st[s] {
                        Val::K(k) if !changes[s] => Val::K(k),
                        _ => b.push(Node::Input, range[s]),
                    })
                    .collect();
                let mut body: Vec<_> = entry
                    .chunks_exact(2)
                    .map(|v| Slot {
                        value: v[0],
                        boolean: v[1],
                    })
                    .collect();
                b.run(start, end, &[], &mut body)?;
                if body.len() != stack.len() {
                    return None;
                }
                let exit: Vec<_> = body
                    .into_iter()
                    .flat_map(|v| [v.value, v.boolean])
                    .collect();
                let mut stable = true;
                for s in 0..depth {
                    if !changes[s] && exit[s].same(entry[s]) {
                        continue;
                    }
                    let grown = range[s].union(b.g.range(exit[s]));
                    if !changes[s] || grown != range[s] {
                        changes[s] = true;
                        range[s] = if round < 4 { grown } else { Range::ANY };
                        stable = false;
                    }
                }
                round += 1;
                if stable {
                    break (b, entry, exit);
                }
            };
            let slots: Vec<usize> = (0..depth).filter(|&s| changes[s]).collect();
            if slots.len() > MAX_STATE {
                return None;
            }
            if slots.is_empty() {
                return Some(());
            }

            let id = |v: Val| match v {
                Val::N(n) => n,
                Val::K(_) => u32::MAX,
            };
            let outs: Vec<Val> = slots.iter().map(|&s| exit[s]).collect();
            let uses = b.g.uses(&outs);
            let state = slots
                .iter()
                .enumerate()
                .map(|(k, &s)| {
                    let mut others = outs.clone();
                    others.remove(k);
                    let counts = b.g.is_counter(&uses, id(entry[s]), exit[s], &others);
                    (id(entry[s]), exit[s], counts)
                })
                .collect();
            let inputs = (0..depth)
                .filter(|&s| changes[s] || matches!(entry[s], Val::N(n) if uses[n as usize] > 0))
                .map(|s| (id(entry[s]), st[s]))
                .collect();
            self.g.loops.push(LoopGraph {
                count,
                body: b.g,
                inputs,
                state,
            });
            let l = self.push(Node::Loop(self.g.loops.len() as u32 - 1), Range::ANY);
            for (k, &s) in slots.iter().enumerate() {
                st[s] = self.push(Node::LoopOut(id(l), k as u16), range[s]);
            }
            for (slot, pair) in stack.iter_mut().zip(st.chunks_exact(2)) {
                *slot = Slot {
                    value: pair[0],
                    boolean: pair[1],
                };
            }
            Some(())
        }
    }

    /// A literal stack count, read the way the stack VM reads it.
    fn stack_count(v: Val) -> Option<usize> {
        match v {
            Val::K(k) if k.is_finite() && k >= 0.0 => Some(k as usize).filter(|&n| n <= 1 << 16),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn un_op(op: &Op) -> Option<UnOp> {
        Some(match op {
            Op::Abs => UnOp::Abs,
            Op::Neg => UnOp::Neg,
            Op::Sqrt => UnOp::Sqrt,
            Op::Sin => UnOp::Sin,
            Op::Cos => UnOp::Cos,
            Op::Ln => UnOp::Ln,
            Op::Log => UnOp::Log,
            Op::Floor => UnOp::Floor,
            Op::Ceiling => UnOp::Ceiling,
            Op::Round => UnOp::Round,
            Op::Truncate | Op::Cvi => UnOp::Truncate,
            Op::Not => UnOp::Not,
            _ => return None,
        })
    }

    #[inline]
    pub(super) fn bin_op(op: &Op) -> Option<BinOp> {
        Some(match op {
            Op::Add => BinOp::Add,
            Op::Sub => BinOp::Sub,
            Op::Mul => BinOp::Mul,
            Op::Div => BinOp::Div,
            Op::Idiv => BinOp::Idiv,
            Op::Mod => BinOp::Mod,
            Op::Atan => BinOp::Atan,
            Op::Exp => BinOp::Exp,
            Op::Eq => BinOp::Eq,
            Op::Ne => BinOp::Ne,
            Op::Lt => BinOp::Lt,
            Op::Le => BinOp::Le,
            Op::Gt => BinOp::Gt,
            Op::Ge => BinOp::Ge,
            Op::And => BinOp::And,
            Op::Or => BinOp::Or,
            Op::Xor => BinOp::Xor,
            Op::Bitshift => BinOp::Bitshift,
            _ => return None,
        })
    }

    // ------------------------------------------------------------------
    // Instructions
    // ------------------------------------------------------------------

    #[derive(Debug, Clone, Copy)]
    enum Src<T> {
        R(u32),
        K(T),
    }

    /// `(a * b + k + e) mod m`, the step of every linear congruence and of
    /// most integer hashes, without storing anything in between.
    #[derive(Debug, Clone, Copy)]
    struct MulAddMod<T> {
        d: u32,
        a: u32,
        b: Src<T>,
        k: T,
        e: Option<u32>,
        m: T,
        inv: T,
    }

    /// Operands are node ids until [`allocate`] turns them into registers.
    /// `W`-prefixed instructions work on the `f64` file, `N` on the `f32` one.
    #[derive(Debug, Clone, Copy)]
    enum Inst {
        WUn(UnOp, u32, Src<f64>),
        WBin(BinOp, u32, Src<f64>, Src<f64>),
        WSelect(u32, u32, Src<f64>, Src<f64>),
        WMod(u32, u32, f64, f64),
        WMulAddMod(MulAddMod<f64>),
        NAdd(u32, Src<f32>, Src<f32>),
        NSub(u32, Src<f32>, Src<f32>),
        NMul(u32, Src<f32>, Src<f32>),
        NMod(u32, u32, f32, f32),
        NMulAddMod(MulAddMod<f32>),
        Narrow(u32, u32),
        Widen(u32, u32),
        /// Continue at `to` unless some lane of `cond` is `when`.
        Skip {
            cond: u32,
            when: bool,
            to: u32,
        },
        Loop(u32),
    }

    const WIDE: usize = 0;
    const NARROW: usize = 1;

    fn src<T>(s: &mut Src<T>, file: usize, f: &mut dyn FnMut(usize, &mut u32)) {
        if let Src::R(r) = s {
            f(file, r);
        }
    }

    impl<T> MulAddMod<T> {
        fn sources(&mut self, file: usize, f: &mut dyn FnMut(usize, &mut u32)) {
            f(file, &mut self.a);
            src(&mut self.b, file, f);
            if let Some(e) = &mut self.e {
                f(file, e);
            }
        }
    }

    impl Inst {
        fn sources(&mut self, f: &mut dyn FnMut(usize, &mut u32)) {
            match self {
                Inst::WUn(_, _, a) => src(a, WIDE, f),
                Inst::WBin(_, _, a, b) => {
                    src(a, WIDE, f);
                    src(b, WIDE, f);
                }
                Inst::WSelect(_, c, a, b) => {
                    f(WIDE, c);
                    src(a, WIDE, f);
                    src(b, WIDE, f);
                }
                Inst::WMod(_, a, ..) | Inst::Narrow(_, a) => f(WIDE, a),
                Inst::WMulAddMod(x) => x.sources(WIDE, f),
                Inst::NAdd(_, a, b) | Inst::NSub(_, a, b) | Inst::NMul(_, a, b) => {
                    src(a, NARROW, f);
                    src(b, NARROW, f);
                }
                Inst::NMod(_, a, ..) | Inst::Widen(_, a) => f(NARROW, a),
                Inst::NMulAddMod(x) => x.sources(NARROW, f),
                Inst::Skip { cond, .. } => f(WIDE, cond),
                Inst::Loop(_) => {}
            }
        }

        fn target(&mut self) -> Option<(usize, &mut u32)> {
            match self {
                Inst::WUn(_, d, _)
                | Inst::WBin(_, d, ..)
                | Inst::WSelect(d, ..)
                | Inst::WMod(d, ..)
                | Inst::Widen(d, _) => Some((WIDE, d)),
                Inst::WMulAddMod(x) => Some((WIDE, &mut x.d)),
                Inst::NAdd(d, ..)
                | Inst::NSub(d, ..)
                | Inst::NMul(d, ..)
                | Inst::NMod(d, ..)
                | Inst::Narrow(d, _) => Some((NARROW, d)),
                Inst::NMulAddMod(x) => Some((NARROW, &mut x.d)),
                Inst::Skip { .. } | Inst::Loop(_) => None,
            }
        }
    }

    #[derive(Debug, Clone)]
    struct LoopPlan {
        count: u32,
        insts: Vec<Inst>,
        /// Register in the loop's own file, and the outer value it starts from.
        inputs: Vec<(u32, Src<f64>)>,
        /// Register of each carried slot, and whether it only counts.
        state: Vec<(u32, bool)>,
        /// Outer register each carried slot ends in, if anyone wants it.
        outs: Vec<Option<u32>>,
    }

    /// A function lowered to registers.
    #[derive(Debug, Clone)]
    pub(super) struct Program {
        insts: Vec<Inst>,
        loops: Vec<LoopPlan>,
        inputs: Vec<(u16, u32)>,
        /// The top of the final stack, at most four deep.
        outs: Vec<Src<f64>>,
    }

    // ------------------------------------------------------------------
    // From graph to instructions
    // ------------------------------------------------------------------

    struct Emitter<'g> {
        g: &'g Graph,
        insts: Vec<Inst>,
        uses: Vec<u32>,
        narrow: Vec<bool>,
        /// Values that exist in the file they were not computed in.
        converted: Vec<bool>,
        absorbed: Vec<bool>,
    }

    /// The pieces of a dividend that [`MulAddMod`] can hold.
    #[derive(Default)]
    struct Terms {
        product: Option<(Val, Val)>,
        k: f64,
        extra: Option<Val>,
        magnitude: f64,
        nodes: Vec<u32>,
    }

    impl<'g> Emitter<'g> {
        fn new(g: &'g Graph, outs: &[Val]) -> Self {
            let n = g.nodes.len();
            let mut e = Emitter {
                g,
                insts: Vec::new(),
                uses: g.uses(outs),
                narrow: vec![false; n],
                converted: vec![false; n],
                absorbed: vec![false; n],
            };
            e.choose_narrow(outs);
            e
        }

        /// Pick the values to compute in `f32` lanes, if enough of them hang
        /// together that moving values between the files is lost in the total.
        fn choose_narrow(&mut self, outs: &[Val]) {
            let g = self.g;
            // A conversion made inside a skipped arm would be missing outside.
            if !g.regions.is_empty() {
                return;
            }
            let fits = |v: Val| {
                let r = g.range(v);
                r.int && r.magnitude() <= F32_EXACT
            };
            let mut count = 0usize;
            for id in 0..g.nodes.len() {
                let Node::Bin(op, a, b) = g.nodes[id] else {
                    continue;
                };
                self.narrow[id] = self.uses[id] > 0
                    && fits(Val::N(id as u32))
                    && fits(a)
                    && fits(b)
                    && match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul => true,
                        BinOp::Mod => reciprocal_divisor(g.range(a), b, F32_EXACT).is_some(),
                        _ => false,
                    };
                count += self.narrow[id] as usize;
            }
            let mut crossings = 0usize;
            for id in 0..g.nodes.len() {
                if self.uses[id] > 0 {
                    g.for_operands(id, |v| {
                        if let Val::N(n) = v {
                            crossings += (self.narrow[n as usize] != self.narrow[id]) as usize;
                        }
                    });
                }
            }
            for &v in outs {
                crossings += matches!(v, Val::N(n) if self.narrow[n as usize]) as usize;
            }
            if count < 16 || crossings * 4 > count {
                self.narrow.fill(false);
            }
        }

        fn wide(&mut self, v: Val) -> Src<f64> {
            match v {
                Val::K(k) => Src::K(k),
                Val::N(n) => {
                    if self.narrow[n as usize] && !self.converted[n as usize] {
                        self.converted[n as usize] = true;
                        self.insts.push(Inst::Widen(n, n));
                    }
                    Src::R(n)
                }
            }
        }

        fn small(&mut self, v: Val) -> Src<f32> {
            match v {
                Val::K(k) => Src::K(k as f32),
                Val::N(n) => {
                    if !self.narrow[n as usize] && !self.converted[n as usize] {
                        self.converted[n as usize] = true;
                        self.insts.push(Inst::Narrow(n, n));
                    }
                    Src::R(n)
                }
            }
        }

        /// Take `v` apart into `terms`, going through sums nobody else needs.
        fn collect(&self, v: Val, narrow: bool, terms: &mut Terms) -> Option<()> {
            let r = self.g.range(v);
            if !r.int || terms.nodes.len() > 8 {
                return None;
            }
            if let Val::K(k) = v {
                terms.k += k;
                terms.magnitude += k.abs();
                return Some(());
            }
            let Val::N(n) = v else {
                return None;
            };
            let id = n as usize;
            let private = self.uses[id] == 1 && self.narrow[id] == narrow && !self.absorbed[id];
            match self.g.nodes[id] {
                Node::Bin(BinOp::Add, a, b) if private => {
                    terms.nodes.push(n);
                    self.collect(a, narrow, terms)?;
                    self.collect(b, narrow, terms)
                }
                Node::Bin(BinOp::Mul, a, b) if private && terms.product.is_none() => {
                    if !self.g.range(a).int || !self.g.range(b).int {
                        return None;
                    }
                    terms.nodes.push(n);
                    terms.product = Some((a, b));
                    terms.magnitude += r.magnitude();
                    Some(())
                }
                _ if terms.extra.is_none() => {
                    terms.extra = Some(v);
                    terms.magnitude += r.magnitude();
                    Some(())
                }
                _ => None,
            }
        }

        /// Sums may be regrouped here because every term is an integer and
        /// their magnitudes together stay exact, so no grouping rounds.
        fn fusion(&self, id: usize) -> Option<(Terms, f64)> {
            let Node::Bin(BinOp::Mod, a, k) = self.g.nodes[id] else {
                return None;
            };
            let narrow = self.narrow[id];
            let exact = if narrow { F32_EXACT } else { F64_EXACT };
            let m = reciprocal_divisor(self.g.range(a), k, exact)?;
            let mut terms = Terms::default();
            self.collect(a, narrow, &mut terms)?;
            (terms.product.is_some() && terms.nodes.len() > 1 && terms.magnitude <= exact)
                .then_some((terms, m))
        }

        fn emit(&mut self) {
            let g = self.g;
            let mut fused: Vec<(usize, Terms, f64)> = Vec::new();
            for id in 0..g.nodes.len() {
                if self.uses[id] > 0 {
                    if let Some((terms, m)) = self.fusion(id) {
                        for &n in &terms.nodes {
                            self.absorbed[n as usize] = true;
                        }
                        fused.push((id, terms, m));
                    }
                }
            }
            let mut fused = fused.into_iter().peekable();
            let mut regions: Vec<Region> = g
                .regions
                .iter()
                .copied()
                .filter(|r| self.uses[r.cond as usize] > 0)
                .collect();
            regions.sort_by_key(|r| (r.start, std::cmp::Reverse(r.end)));
            let mut regions = regions.into_iter().peekable();
            let mut open: Vec<(u32, usize)> = Vec::new();

            for id in 0..=g.nodes.len() {
                while let Some(&(end, at)) = open.last() {
                    if end as usize != id {
                        break;
                    }
                    open.pop();
                    let here = self.insts.len() as u32;
                    if let Inst::Skip { to, .. } = &mut self.insts[at] {
                        *to = here;
                    }
                }
                while let Some(r) = regions.next_if(|r| r.start as usize == id) {
                    open.push((r.end, self.insts.len()));
                    self.insts.push(Inst::Skip {
                        cond: r.cond,
                        when: r.when,
                        to: 0,
                    });
                }
                if id == g.nodes.len() || self.uses[id] == 0 || self.absorbed[id] {
                    continue;
                }
                let d = id as u32;
                if let Some((_, terms, m)) = fused.next_if(|f| f.0 == id) {
                    self.emit_fused(d, terms, m);
                    continue;
                }
                match g.nodes[id] {
                    Node::Input | Node::LoopOut(..) => {}
                    Node::Un(op, a) => {
                        let a = self.wide(a);
                        self.insts.push(Inst::WUn(op, d, a));
                    }
                    Node::Bin(op, a, b) if self.narrow[id] => {
                        let (x, y) = (self.small(a), self.small(b));
                        self.insts.push(match (op, x) {
                            (BinOp::Add, _) => Inst::NAdd(d, x, y),
                            (BinOp::Sub, _) => Inst::NSub(d, x, y),
                            (BinOp::Mod, Src::R(r)) => {
                                let m = reciprocal_divisor(g.range(a), b, F32_EXACT).unwrap_or(1.0);
                                Inst::NMod(d, r, m as f32, 1.0 / m as f32)
                            }
                            _ => Inst::NMul(d, x, y),
                        });
                    }
                    Node::Bin(op, a, b) => {
                        let (x, y) = (self.wide(a), self.wide(b));
                        let divisor = reciprocal_divisor(g.range(a), b, F64_EXACT);
                        self.insts.push(match (op, x, divisor) {
                            (BinOp::Mod, Src::R(r), Some(m)) => Inst::WMod(d, r, m, 1.0 / m),
                            _ => Inst::WBin(op, d, x, y),
                        });
                    }
                    Node::Select(c, a, b) => {
                        let (c, a, b) = (self.wide(c), self.wide(a), self.wide(b));
                        // A constant condition never reaches a select.
                        if let Src::R(c) = c {
                            self.insts.push(Inst::WSelect(d, c, a, b));
                        }
                    }
                    Node::Loop(l) => {
                        for &(_, v) in &g.loops[l as usize].inputs {
                            self.wide(v);
                        }
                        self.insts.push(Inst::Loop(l));
                    }
                }
            }
        }

        fn emit_fused(&mut self, d: u32, terms: Terms, m: f64) {
            let Some((a, b)) = terms.product else {
                return;
            };
            if self.narrow[d as usize] {
                let e = terms.extra.map(|v| self.small(v));
                if let (Src::R(a), b) = (self.small(a), self.small(b)) {
                    self.insts.push(Inst::NMulAddMod(MulAddMod {
                        d,
                        a,
                        b,
                        k: terms.k as f32,
                        e: e.and_then(reg),
                        m: m as f32,
                        inv: 1.0 / m as f32,
                    }));
                }
            } else {
                let e = terms.extra.map(|v| self.wide(v));
                if let (Src::R(a), b) = (self.wide(a), self.wide(b)) {
                    self.insts.push(Inst::WMulAddMod(MulAddMod {
                        d,
                        a,
                        b,
                        k: terms.k,
                        e: e.and_then(reg),
                        m,
                        inv: 1.0 / m,
                    }));
                }
            }
        }
    }

    fn reg<T>(s: Src<T>) -> Option<u32> {
        match s {
            Src::R(r) => Some(r),
            Src::K(_) => None,
        }
    }

    const NONE: u32 = u32::MAX;

    /// Linear-scan allocation, one pass, in place.
    struct Allocator {
        /// Register of each value, per file.
        at: [Vec<u32>; 2],
        /// Last instruction reading each value; `NONE` for never let go.
        last: [Vec<u32>; 2],
        free: [Vec<u32>; 2],
        fresh: [u32; 2],
    }

    impl Allocator {
        fn new(values: usize) -> Self {
            Allocator {
                at: [vec![NONE; values], vec![NONE; values]],
                last: [vec![0; values], vec![0; values]],
                free: [Vec::new(), Vec::new()],
                fresh: [0, 0],
            }
        }

        fn take(&mut self, file: usize, value: u32) -> Option<u32> {
            let r = match self.free[file].pop() {
                Some(r) => r,
                None => {
                    self.fresh[file] += 1;
                    self.fresh[file] - 1
                }
            };
            self.at[file][value as usize] = r;
            ((r as usize) < REGS).then_some(r)
        }

        /// `carried` pairs a loop slot with what replaces it. The slot's
        /// register is never given away; its replacement takes it over once
        /// the old value has had its last reader.
        fn run(
            &mut self,
            insts: &mut [Inst],
            loops: &mut [LoopPlan],
            loop_outs: &[Vec<Option<u32>>],
            carried: &[(u32, u32)],
        ) -> Option<()> {
            for (i, inst) in insts.iter_mut().enumerate() {
                let last = &mut self.last;
                let mut read = |file: usize, v: &mut u32| {
                    let l = &mut last[file][*v as usize];
                    if *l != NONE {
                        *l = i as u32;
                    }
                };
                inst.sources(&mut read);
                if let Inst::Loop(l) = inst {
                    for (_, s) in &mut loops[*l as usize].inputs {
                        src(s, WIDE, &mut read);
                    }
                }
            }
            let kept: Vec<u32> = carried
                .iter()
                .map(|&(slot, _)| self.at[WIDE][slot as usize])
                .collect();
            for (i, inst) in insts.iter_mut().enumerate() {
                let mut done: Vec<(usize, u32)> = Vec::new();
                let (at, last) = (&self.at, &self.last);
                let mut read = |file: usize, v: &mut u32| {
                    let r = at[file][*v as usize];
                    if last[file][*v as usize] == i as u32
                        && !done.contains(&(file, r))
                        && !(file == WIDE && kept.contains(&r))
                    {
                        done.push((file, r));
                    }
                    *v = r;
                };
                inst.sources(&mut read);
                if let Inst::Loop(l) = inst {
                    for (_, s) in &mut loops[*l as usize].inputs {
                        src(s, WIDE, &mut read);
                    }
                }
                for (file, r) in done {
                    self.free[file].push(r);
                }
                if let Some((file, d)) = inst.target() {
                    let home = carried.iter().position(|&(slot, out)| {
                        file == WIDE && out == *d && self.last[WIDE][slot as usize] <= i as u32
                    });
                    *d = match home {
                        Some(k) => {
                            self.at[WIDE][*d as usize] = kept[k];
                            kept[k]
                        }
                        None => self.take(file, *d)?,
                    };
                }
                if let Inst::Loop(l) = inst {
                    let l = *l as usize;
                    for &out in &loop_outs[l] {
                        let r = match out {
                            Some(v) => Some(self.take(WIDE, v)?),
                            None => None,
                        };
                        loops[l].outs.push(r);
                    }
                }
            }
            Some(())
        }
    }

    fn plan_loop(l: &LoopGraph) -> Option<LoopPlan> {
        let outs: Vec<Val> = l.state.iter().map(|s| s.1).collect();
        let mut e = Emitter::new(&l.body, &outs);
        e.emit();
        // Each slot needs a value of its own to end on: not a constant, not
        // another slot (which may be overwritten first), not a shared one.
        let mut values = l.body.nodes.len() as u32;
        let mut ends: Vec<u32> = Vec::new();
        for &out in &outs {
            let s = e.wide(out);
            let own = match s {
                Src::R(n) => !matches!(l.body.nodes[n as usize], Node::Input) && !ends.contains(&n),
                Src::K(_) => false,
            };
            if let (Src::R(n), true) = (s, own) {
                ends.push(n);
            } else {
                e.insts.push(Inst::WUn(UnOp::Copy, values, s));
                ends.push(values);
                values += 1;
            }
        }
        let mut insts = e.insts;
        let mut alloc = Allocator::new(values as usize);
        for &(input, _) in &l.inputs {
            alloc.take(WIDE, input)?;
            if !l.state.iter().any(|s| s.0 == input) {
                alloc.last[WIDE][input as usize] = NONE;
            }
        }
        for &v in &ends {
            alloc.last[WIDE][v as usize] = NONE;
        }
        let carried: Vec<(u32, u32)> = l.state.iter().map(|s| s.0).zip(ends).collect();
        alloc.run(&mut insts, &mut [], &[], &carried)?;
        let at = |v: u32| alloc.at[WIDE][v as usize];
        for &(slot, end) in &carried {
            if at(slot) != at(end) {
                insts.push(Inst::WUn(UnOp::Copy, at(slot), Src::R(at(end))));
            }
        }
        Some(LoopPlan {
            count: l.count,
            insts,
            // The outer half is filled in with outer registers later.
            inputs: l
                .inputs
                .iter()
                .map(|&(input, v)| {
                    let start = match v {
                        Val::K(k) => Src::K(k),
                        Val::N(n) => Src::R(n),
                    };
                    (at(input), start)
                })
                .collect(),
            state: l.state.iter().map(|s| (at(s.0), s.2)).collect(),
            outs: Vec::new(),
        })
    }

    /// Lower a compiled function of two inputs, or say it is not one for
    /// registers.
    pub(super) fn lower(code: &[Op], tables: &[Vec<f64>], domain: &[f64]) -> Option<Program> {
        let mut b = Builder::new(code, tables, false);
        let mut st: Vec<Slot> = (0..2u16)
            .map(|i| {
                let bound = |k: usize| domain.get(i as usize * 2 + k).copied();
                let range = match (bound(0), bound(1)) {
                    (Some(lo), Some(hi)) => Range::new(lo, hi, false),
                    _ => Range::ANY,
                };
                Slot::number(b.push(Node::Input, range))
            })
            .collect();
        b.run(0, code.len(), &[], &mut st)?;
        let outs: Vec<_> = st[st.len().saturating_sub(4)..]
            .iter()
            .map(|s| s.value)
            .collect();
        let g = b.g;

        let mut e = Emitter::new(&g, &outs);
        e.emit();
        let outs: Vec<Src<f64>> = outs.iter().map(|&v| e.wide(v)).collect();
        let (mut insts, uses) = (e.insts, e.uses);
        let mut loops = g.loops.iter().map(plan_loop).collect::<Option<Vec<_>>>()?;
        let mut loop_outs: Vec<Vec<Option<u32>>> =
            g.loops.iter().map(|l| vec![None; l.state.len()]).collect();
        for (id, node) in g.nodes.iter().enumerate() {
            if let (Node::LoopOut(at, k), true) = (*node, uses[id] > 0) {
                if let Node::Loop(l) = g.nodes[at as usize] {
                    loop_outs[l as usize][k as usize] = Some(id as u32);
                }
            }
        }

        let mut alloc = Allocator::new(g.nodes.len());
        let mut inputs = Vec::new();
        for i in 0..2u16 {
            if uses[i as usize] > 0 {
                inputs.push((i, alloc.take(WIDE, i as u32)?));
            }
        }
        for s in &outs {
            if let Src::R(v) = s {
                alloc.last[WIDE][*v as usize] = NONE;
            }
        }
        alloc.run(&mut insts, &mut loops, &loop_outs, &[])?;
        let outs = outs
            .into_iter()
            .map(|s| match s {
                Src::R(v) => Src::R(alloc.at[WIDE][v as usize]),
                k => k,
            })
            .collect();
        Some(Program {
            insts,
            loops,
            inputs,
            outs,
        })
    }

    // ------------------------------------------------------------------
    // Execution
    // ------------------------------------------------------------------

    /// `C` chunks of `W` lanes in every register.
    type File<T, const C: usize> = [[[T; W]; C]; REGS];

    struct Regs<const C: usize> {
        w: File<f64, C>,
        n: File<f32, C>,
    }

    impl<const C: usize> Regs<C> {
        fn new() -> Self {
            Regs {
                w: [[[0.0; W]; C]; REGS],
                n: [[[0.0; W]; C]; REGS],
            }
        }
    }

    /// Registers are below `REGS` already; the mask is what tells the compiler.
    #[inline(always)]
    fn ix(r: u32) -> usize {
        r as usize % REGS
    }

    #[inline(always)]
    fn map1<T: Copy + Default>(x: [T; W], f: impl Fn(T) -> T) -> [T; W] {
        let mut o = [T::default(); W];
        for l in 0..W {
            o[l] = f(x[l]);
        }
        o
    }

    #[inline(always)]
    fn map2<T: Copy + Default>(x: [T; W], y: [T; W], f: impl Fn(T, T) -> T) -> [T; W] {
        let mut o = [T::default(); W];
        for l in 0..W {
            o[l] = f(x[l], y[l]);
        }
        o
    }

    #[inline(always)]
    fn lanes1<T: Copy + Default, const C: usize>(
        file: &mut File<T, C>,
        n: usize,
        d: u32,
        a: Src<T>,
        f: impl Fn(T) -> T,
    ) {
        match a {
            Src::R(a) => {
                for c in 0..n.min(C) {
                    file[ix(d)][c] = map1(file[ix(a)][c], &f);
                }
            }
            Src::K(k) => file[ix(d)] = [[f(k); W]; C],
        }
    }

    #[inline(always)]
    fn lanes2<T: Copy + Default, const C: usize>(
        file: &mut File<T, C>,
        n: usize,
        d: u32,
        a: Src<T>,
        b: Src<T>,
        f: impl Fn(T, T) -> T,
    ) {
        match (a, b) {
            (Src::R(a), Src::R(b)) => {
                for c in 0..n.min(C) {
                    file[ix(d)][c] = map2(file[ix(a)][c], file[ix(b)][c], &f);
                }
            }
            (Src::R(a), Src::K(k)) => {
                for c in 0..n.min(C) {
                    file[ix(d)][c] = map1(file[ix(a)][c], |x| f(x, k));
                }
            }
            (Src::K(k), Src::R(b)) => {
                for c in 0..n.min(C) {
                    file[ix(d)][c] = map1(file[ix(b)][c], |y| f(k, y));
                }
            }
            (Src::K(x), Src::K(y)) => file[ix(d)] = [[f(x, y); W]; C],
        }
    }

    #[inline(always)]
    fn select<const C: usize>(
        file: &mut File<f64, C>,
        n: usize,
        d: u32,
        cond: u32,
        a: Src<f64>,
        b: Src<f64>,
    ) {
        for c in 0..n.min(C) {
            let load = |s: Src<f64>| match s {
                Src::R(r) => file[ix(r)][c],
                Src::K(k) => [k; W],
            };
            let (t, x, y) = (file[ix(cond)][c], load(a), load(b));
            let mut o = [0.0; W];
            for l in 0..W {
                o[l] = if t[l] != 0.0 { x[l] } else { y[l] };
            }
            file[ix(d)][c] = o;
        }
    }

    /// `x mod m` for the integers [`reciprocal_divisor`] vouched for.
    macro_rules! modulo {
        ($x:expr, $m:expr, $inv:expr, $round:expr) => {{
            let x = $x;
            let t = x - ((x * $inv + $round) - $round) * $m;
            t + if t < 0.0 { $m } else { 0.0 }
        }};
    }

    /// `i.b` and `i.e` may each be missing from the registers. The choice is
    /// made out here because a loop that makes it inside does not vectorize.
    #[inline(always)]
    fn fused<T: Copy + Default, const C: usize>(
        file: &mut File<T, C>,
        n: usize,
        i: &MulAddMod<T>,
        f: impl Fn(T, T, T) -> T,
    ) {
        let (d, a) = (ix(i.d), ix(i.a));
        match (i.b, i.e) {
            (Src::R(b), Some(e)) => {
                for c in 0..n.min(C) {
                    let (x, y, z) = (file[a][c], file[ix(b)][c], file[ix(e)][c]);
                    let mut o = [T::default(); W];
                    for l in 0..W {
                        o[l] = f(x[l], y[l], z[l]);
                    }
                    file[d][c] = o;
                }
            }
            (Src::K(k), Some(e)) => {
                for c in 0..n.min(C) {
                    file[d][c] = map2(file[a][c], file[ix(e)][c], |x, z| f(x, k, z));
                }
            }
            (Src::R(b), None) => {
                for c in 0..n.min(C) {
                    file[d][c] = map2(file[a][c], file[ix(b)][c], |x, y| f(x, y, T::default()));
                }
            }
            (Src::K(k), None) => {
                for c in 0..n.min(C) {
                    file[d][c] = map1(file[a][c], |x| f(x, k, T::default()));
                }
            }
        }
    }

    /// Sine and cosine leave the vector path only for a chunk holding an
    /// angle too large to reduce there.
    #[inline(always)]
    fn sines<const C: usize>(file: &mut File<f64, C>, n: usize, d: u32, a: Src<f64>, quarter: u64) {
        let Src::R(a) = a else {
            return lanes1(file, n, d, a, |x| sin_deg(x, quarter));
        };
        for c in 0..n.min(C) {
            let x = file[ix(a)][c];
            let mut small = true;
            for v in x {
                small &= v.abs() <= ANGLE_LIMIT;
            }
            file[ix(d)][c] = if small {
                map1(x, |v| sin_quadrant(v, quarter))
            } else {
                map1(x, |v| sin_deg(v, quarter))
            };
        }
    }

    macro_rules! each_op {
        ($enum:ident, $op:expr, $call:ident! $args:tt; $($name:ident)*) => {
            match $op { $($enum::$name => $call!($enum::$name, $args),)* }
        };
    }
    macro_rules! wide_un {
        ($op:expr, ($file:expr, $n:expr, $d:expr, $a:expr)) => {
            lanes1($file, $n, $d, $a, |x| un($op, x))
        };
    }
    macro_rules! wide_bin {
        ($op:expr, ($file:expr, $n:expr, $d:expr, $a:expr, $b:expr)) => {
            lanes2($file, $n, $d, $a, $b, |x, y| bin($op, x, y))
        };
    }

    /// Run `insts` over the first `n` chunks.
    fn exec<const C: usize>(insts: &[Inst], loops: &[LoopPlan], r: &mut Regs<C>, n: usize) {
        let mut at = 0usize;
        while let Some(inst) = insts.get(at) {
            at += 1;
            match *inst {
                Inst::NMulAddMod(ref i) => {
                    let (k, m, inv) = (i.k, i.m, i.inv);
                    fused(&mut r.n, n, i, |x, y, z| {
                        modulo!(x * y + k + z, m, inv, F32_ROUND)
                    })
                }
                Inst::WMulAddMod(ref i) => {
                    let (k, m, inv) = (i.k, i.m, i.inv);
                    fused(&mut r.w, n, i, |x, y, z| {
                        modulo!(x * y + k + z, m, inv, F64_ROUND)
                    })
                }
                Inst::WBin(op, d, a, b) => each_op!(BinOp, op, wide_bin!(&mut r.w, n, d, a, b);
                    Add Sub Mul Div Idiv Mod Atan Exp Eq Ne Lt Le Gt Ge And Or Xor Bitshift),
                Inst::WSelect(d, c, a, b) => select(&mut r.w, n, d, c, a, b),
                Inst::WUn(UnOp::Sin, d, a) => sines(&mut r.w, n, d, a, 0),
                Inst::WUn(UnOp::Cos, d, a) => sines(&mut r.w, n, d, a, 1),
                Inst::WUn(op, d, a) => each_op!(UnOp, op, wide_un!(&mut r.w, n, d, a);
                    Abs Neg Sqrt Sin Cos Ln Log Floor Ceiling Round Truncate Not Copy),
                Inst::WMod(d, a, m, inv) => {
                    lanes1(&mut r.w, n, d, Src::R(a), |x| modulo!(x, m, inv, F64_ROUND))
                }
                Inst::NAdd(d, a, b) => lanes2(&mut r.n, n, d, a, b, |x, y| x + y),
                Inst::NSub(d, a, b) => lanes2(&mut r.n, n, d, a, b, |x, y| x - y),
                Inst::NMul(d, a, b) => lanes2(&mut r.n, n, d, a, b, |x, y| x * y),
                Inst::NMod(d, a, m, inv) => {
                    lanes1(&mut r.n, n, d, Src::R(a), |x| modulo!(x, m, inv, F32_ROUND))
                }
                Inst::Narrow(d, a) => {
                    for (d, a) in r.n[ix(d)].iter_mut().zip(&r.w[ix(a)]) {
                        for l in 0..W {
                            d[l] = a[l] as f32;
                        }
                    }
                }
                Inst::Widen(d, a) => {
                    for (d, a) in r.w[ix(d)].iter_mut().zip(&r.n[ix(a)]) {
                        for l in 0..W {
                            d[l] = a[l] as f64;
                        }
                    }
                }
                Inst::Skip { cond, when, to } => {
                    let live = &r.w[ix(cond)][..n.min(C)];
                    if !live.as_flattened().iter().any(|&v| (v != 0.0) == when) {
                        at = to as usize;
                    }
                }
                Inst::Loop(l) => run_loop(&loops[l as usize], r, n),
            }
        }
    }

    /// Iterations after which a pixel's state is compared with what it was.
    fn check_interval(i: u32) -> u32 {
        (i / 8).clamp(4, 64)
    }

    const EXACT_COUNT: f64 = 4_503_599_627_370_496.0; // 2^52

    /// The lanes of one loop: which pixel each holds, and when it is finished.
    struct Lanes {
        pixel: [u8; LANES],
        /// Iteration each lane's answer is ready at; `NONE` once taken.
        stop: [u32; LANES],
        /// What the skipped iterations would have added to each slot.
        skipped: [[f64; LANES]; MAX_STATE],
    }

    /// Run a loop, giving up on each pixel as soon as its future is known.
    ///
    /// An iteration is a function of the carried slots alone, so a pixel whose
    /// slots return to earlier bits will go round that cycle for ever: only
    /// the remainder of the count is run, and slots that merely count are
    /// advanced by whole cycles. A pixel that stops changing is a cycle of one.
    /// Lanes that finish are dropped and the rest moved up, so a batch costs
    /// what its unfinished pixels cost.
    fn run_loop<const C: usize>(plan: &LoopPlan, outer: &mut Regs<C>, chunks: usize) {
        let mut r = Regs::<C>::new();
        for &(d, s) in &plan.inputs {
            r.w[ix(d)] = match s {
                Src::R(a) => outer.w[ix(a)],
                Src::K(k) => [[k; W]; C],
            };
        }
        let count = plan.count;
        let states = plan.state.len().min(MAX_STATE);
        let probe = plan.state.iter().position(|s| !s.1);
        let mut n = chunks.min(C);
        let mut lanes = Lanes {
            pixel: std::array::from_fn(|l| l as u8),
            stop: [count; LANES],
            skipped: [[0.0; LANES]; MAX_STATE],
        };
        let mut waiting = n * W;
        let mut before = [[[0.0f64; W]; C]; MAX_STATE];
        let mut anchor = before;
        for (s, &(reg, _)) in plan.state.iter().enumerate().take(states) {
            anchor[s] = r.w[ix(reg)];
        }
        let mut anchored_at = 0u32;
        let mut i = 0u32;
        let mut check = 1u32;
        let mut first_stop = count;

        while waiting > 0 {
            let event = check.min(first_stop).min(count);
            let mut returned = false;
            while i < event && !returned {
                if i + 1 == check {
                    for (s, &(reg, _)) in plan.state.iter().enumerate().take(states) {
                        before[s] = r.w[ix(reg)];
                    }
                }
                exec(&plan.insts, &[], &mut r, n);
                i += 1;
                if let Some(p) = probe {
                    returned = any_equal(&r.w[ix(plan.state[p].0)][..n], &anchor[p][..n]);
                }
            }

            let checking = i == check;
            if checking || returned {
                for lane in 0..n * W {
                    if lanes.stop[lane] != count {
                        continue;
                    }
                    let (c, l) = (lane / W, lane % W);
                    if checking {
                        settle(plan, &r, &before, &mut lanes, lane, i, 1);
                    }
                    if lanes.stop[lane] == count {
                        settle(plan, &r, &anchor, &mut lanes, lane, i, i - anchored_at);
                    }
                    // Either answered, or equal in a way that answers nothing:
                    // asking again every iteration would not help.
                    if let Some(p) = probe {
                        if r.w[ix(plan.state[p].0)][c][l] == anchor[p][c][l] {
                            anchor[p][c][l] = f64::NAN;
                        }
                    }
                }
            }
            if checking {
                check = i + check_interval(i);
                if i >= 2 * anchored_at {
                    for (s, &(reg, _)) in plan.state.iter().enumerate().take(states) {
                        anchor[s] = r.w[ix(reg)];
                    }
                    anchored_at = i;
                    if let Some(p) = probe {
                        for lane in (0..n * W).filter(|&lane| lanes.stop[lane] != count) {
                            anchor[p][lane / W][lane % W] = f64::NAN;
                        }
                    }
                }
            }

            first_stop = count;
            for lane in 0..n * W {
                let (c, l) = (lane / W, lane % W);
                if lanes.stop[lane] <= i {
                    let (pc, pl) = (
                        lanes.pixel[lane] as usize / W,
                        lanes.pixel[lane] as usize % W,
                    );
                    for (s, &(reg, counts)) in plan.state.iter().enumerate().take(states) {
                        if let Some(Some(d)) = plan.outs.get(s) {
                            let v = r.w[ix(reg)][c][l];
                            // Not `+ 0.0` elsewhere: it would lose a -0.
                            let v = if counts && lanes.skipped[s][lane] != 0.0 {
                                v + lanes.skipped[s][lane]
                            } else {
                                v
                            };
                            outer.w[ix(*d)][pc % C][pl] = v;
                        }
                    }
                    lanes.stop[lane] = NONE;
                    waiting -= 1;
                    if let Some(p) = probe {
                        anchor[p][c][l] = f64::NAN;
                    }
                }
                first_stop = first_stop.min(lanes.stop[lane]);
            }

            if waiting.div_ceil(W) < n && waiting > 0 {
                n = compact(plan, &mut r, &mut anchor, &mut lanes, n);
            }
        }
    }

    #[inline(always)]
    fn any_equal(a: &[[f64; W]], b: &[[f64; W]]) -> bool {
        let mut hit = false;
        for (x, y) in a.iter().zip(b) {
            let mut h = 0u64;
            for l in 0..W {
                h |= (x[l] == y[l]) as u64;
            }
            hit |= h != 0;
        }
        hit
    }

    /// If `lane` is back where it was `period` iterations ago, work out when
    /// its answer will be ready and what to add to it.
    fn settle<const C: usize>(
        plan: &LoopPlan,
        r: &Regs<C>,
        then: &[[[f64; W]; C]; MAX_STATE],
        lanes: &mut Lanes,
        lane: usize,
        i: u32,
        period: u32,
    ) {
        let (c, l) = (lane / W % C, lane % W);
        let left = plan.count - i;
        if period == 0 {
            return;
        }
        let cycles = (left / period) as f64;
        let mut added = [0.0f64; MAX_STATE];
        for (s, &(reg, counts)) in plan.state.iter().enumerate().take(MAX_STATE) {
            let (now, was) = (r.w[ix(reg)][c][l], then[s][c][l]);
            if now.to_bits() == was.to_bits() {
                continue;
            }
            let step = now - was;
            let whole = now.fract() == 0.0
                && step.fract() == 0.0
                && now.abs() + cycles * step.abs() < EXACT_COUNT;
            if !counts || !whole {
                return;
            }
            added[s] = cycles * step;
        }
        for (skipped, add) in lanes.skipped.iter_mut().zip(added) {
            skipped[lane] = add;
        }
        lanes.stop[lane] = i + left % period;
    }

    /// Move the unfinished lanes up into as few chunks as hold them.
    fn compact<const C: usize>(
        plan: &LoopPlan,
        r: &mut Regs<C>,
        anchor: &mut [[[f64; W]; C]; MAX_STATE],
        lanes: &mut Lanes,
        n: usize,
    ) -> usize {
        let mut to = 0usize;
        for from in 0..n * W {
            if lanes.stop[from] == NONE {
                continue;
            }
            if from != to {
                for &(reg, _) in &plan.inputs {
                    let reg = &mut r.w[ix(reg)];
                    reg[to / W][to % W] = reg[from / W][from % W];
                }
                for a in anchor.iter_mut() {
                    a[to / W][to % W] = a[from / W][from % W];
                }
                for s in lanes.skipped.iter_mut() {
                    s[to] = s[from];
                }
                lanes.pixel[to] = lanes.pixel[from];
                lanes.stop[to] = lanes.stop[from];
                lanes.stop[from] = NONE;
            }
            to += 1;
        }
        let kept = to.div_ceil(W);
        if let Some(p) = plan.state.iter().position(|s| !s.1) {
            for lane in to..kept * W {
                anchor[p][lane / W][lane % W] = f64::NAN;
            }
        }
        kept
    }

    impl Program {
        /// Evaluate up to `C * W` pixels whose inputs are finite and inside
        /// the domain. `emit` gets each output's component and its lanes.
        pub(super) fn eval<const C: usize>(
            &self,
            inputs: [&[f64]; 2],
            n_out: usize,
            mut emit: impl FnMut(usize, &[f64]),
        ) {
            let len = inputs[0].len().min(C * W);
            let mut r = Regs::<C>::new();
            for &(i, d) in &self.inputs {
                let lanes = r.w[ix(d)].as_flattened_mut();
                lanes[..len].copy_from_slice(&inputs[i as usize][..len]);
                // Repeat a real pixel in the empty lanes of the last chunk.
                lanes[len..].fill(inputs[i as usize][len - 1]);
            }
            exec(&self.insts, &self.loops, &mut r, len.div_ceil(W));
            let base = self.outs.len().saturating_sub(n_out);
            for c in 0..n_out {
                match self.outs.get(base + c) {
                    Some(Src::R(d)) => emit(c, &r.w[ix(*d)].as_flattened()[..len]),
                    Some(Src::K(k)) => emit(c, &[*k; LANES][..len]),
                    None => emit(c, &[0.0; LANES][..len]),
                }
            }
        }
    }

    #[cfg(test)]
    impl Program {
        pub(super) fn count(&self, what: fn(&str) -> bool) -> usize {
            let named = |i: &&Inst| what(&format!("{i:?}"));
            self.insts.iter().filter(named).count()
                + self
                    .loops
                    .iter()
                    .map(|l| l.insts.iter().filter(named).count())
                    .sum::<usize>()
        }

        pub(super) fn loops(&self) -> usize {
            self.loops.len()
        }

        pub(super) fn counters(&self) -> usize {
            self.loops
                .iter()
                .flat_map(|l| &l.state)
                .filter(|s| s.1)
                .count()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculator_distinguishes_logical_and_integer_operands() {
        // ISO 32000-1 §7.10.5 imports the PostScript operators. In particular
        // the integers 0 and 1 remain integers through cvi and the stack ops.
        let domain = [0.0, 1.0, 0.0, 1.0];
        let points = [(0.0, 0.0), (1.0, 0.0)].repeat(37);
        for (body, expected) in [
            ("cvi not", [-1.0, -2.0]),
            ("cvi dup 1 xor and not", [-1.0, -1.0]),
            ("cvi true eq { 7 } { 8 } ifelse", [8.0, 8.0]),
            ("cvi false ne { 7 } { 8 } ifelse", [7.0, 7.0]),
            ("0 eq dup not exch xor { 1 } { 2 } ifelse", [1.0, 1.0]),
            ("0 eq true and not { 1 } { 2 } ifelse", [2.0, 1.0]),
            (
                "0 eq { false } { 0 } ifelse not true eq { 3 } { 4 } ifelse",
                [3.0, 4.0],
            ),
            (
                "0 eq 2 1 3 -1 roll 3 1 roll pop pop not { 7 } { 9 } ifelse",
                [9.0, 7.0],
            ),
        ] {
            let f = compiled(&format!("{{ pop {body} }}"), &domain, &[-10.0, 10.0]);
            for (i, want) in expected.iter().enumerate() {
                let mut out = [0.0];
                f.eval_one(&[i as f64, 0.0], &mut out);
                assert_eq!(out[0], *want, "{body} at {i}");
            }
            assert_batches_match(&f, &points, 1, body);
        }
    }

    #[test]
    fn calculator_repetition_can_change_type_without_changing_the_number() {
        let step = "dup false eq { pop 0 } { pop false } ifelse ";
        let d = [0., 1., 0., 1.];
        for (count, expected) in [(64, [9., 7.]), (65, [7., 9.])] {
            let src = format!(
                "{{ pop 0 eq {{ 0 }} {{ false }} ifelse {} false eq {{ 7 }} {{ 9 }} ifelse }}",
                step.repeat(count),
            );
            let f = compiled(&src, &d, &[0., 10.]);
            assert!(f.program.as_ref().is_some_and(|p| p.loops() == 1));
            for (x, want) in expected.into_iter().enumerate() {
                let mut out = [0.];
                f.eval_one(&[x as f64, 0.], &mut out);
                assert_eq!(out, [want]);
            }
            assert_batches_match(&f, &[(0., 0.), (1., 0.)].repeat(36), 1, "type in loop");
        }
    }

    #[test]
    fn calculator_bitshift_drops_bits_shifted_out_of_the_word() {
        let domain = [-2147483648.0, 2147483647.0, -2147483648.0, 2147483647.0];
        let f = compiled("{ cvi exch cvi exch bitshift }", &domain, &domain[..2]);
        let examples = [
            (7.0, 3.0, 56.0),
            (142.0, -3.0, 17.0),
            (-1.0, -1.0, 2147483647.0),
            (1.0, 31.0, -2147483648.0),
            (1.0, 32.0, 0.0),
            (-1.0, -32.0, 0.0),
            (9.0, -2147483648.0, 0.0),
        ];
        for (value, shift, want) in examples {
            let mut out = [0.0];
            f.eval_one(&[value, shift], &mut out);
            assert_eq!(out[0], want, "{value} shifted by {shift}");
        }
        assert_batches_match(
            &f,
            &examples.map(|(v, n, _)| (v, n)).repeat(12),
            1,
            "bitshift",
        );
    }

    #[test]
    fn calculator_rejects_partial_programs_and_incomplete_bounds() {
        let pair = vec![0.0, 1.0];
        for src in [
            "{ dup",
            "{ 0 lt { neg } if",
            "{ dup } { pop }",
            "{ { dup } }",
            "{ pop } }",
        ] {
            assert!(
                CompiledPsFn::compile(src.as_bytes(), pair.clone(), pair.clone()).is_err(),
                "{src}"
            );
        }
        for bad in [vec![0.0], vec![0.0, 1.0, 2.0], vec![0.0, f64::INFINITY]] {
            assert!(CompiledPsFn::compile(b"{ }", bad.clone(), pair.clone()).is_err());
            assert!(CompiledPsFn::compile(b"{ }", pair.clone(), bad).is_err());
        }
        assert!(
            CompiledPsFn::compile(b"% }\r{ 0 lt { neg } if }% end", pair.clone(), pair).is_ok()
        );
    }

    #[test]
    fn stack_overflow_and_underflow_never_panic() {
        // 200 consecutive `dup`s exceed the 128-slot stack: must abort cleanly.
        let mut src = String::from("{ ");
        for _ in 0..200 {
            src.push_str("dup ");
        }
        src.push('}');
        let f = CompiledPsFn::compile(src.as_bytes(), vec![0.0, 1.0], vec![0.0, 1.0]).unwrap();
        let mut out = [0.0];
        f.eval_one(&[0.5], &mut out);
        assert!(out[0].is_finite());

        // Stack underflow (`pop pop pop` on 1 input) and out-of-bounds `index`.
        let f2 = CompiledPsFn::compile(b"{ pop pop pop 99 index }", vec![0.0, 1.0], vec![0.0, 1.0])
            .unwrap();
        f2.eval_one(&[0.5], &mut out);
        assert!(out[0].is_finite());

        // Pathological brace nesting (>256) rejected cleanly at compile time.
        let mut deep = String::new();
        for _ in 0..300 {
            deep.push_str("{ ");
        }
        for _ in 0..300 {
            deep.push_str("} ");
        }
        assert!(CompiledPsFn::compile(deep.as_bytes(), vec![0.0, 1.0], vec![0.0, 1.0]).is_err());
    }

    #[test]
    fn guard_analysis_rejects_impossible_stack_counts() {
        for n in [f64::MAX, 2147483647., 0.5] {
            let code = [Op::Dup, Op::Push(n), Op::Copy, Op::JumpIfFalse(4)];
            assert!(!detect_guard_exit(&code, 0, code.len()));
        }
    }

    #[test]
    fn guarded_loops_stop_at_the_first_missing_operand() {
        // A guard that preserves the input stack does not guarantee that
        // its body will preserve it. Exercise both repetition strategies.
        for count in [12, 47] {
            for body in [
                "add",
                "sub",
                "mul",
                "div",
                "pop pop sin",
                "pop pop cos",
                "pop lt",
                "pop gt",
                "pop le",
                "pop ge",
                "pop pop { 1 } if",
                "pop pop floor",
                "pop pop exch",
                "pop pop dup",
                "pop pop 2 copy",
            ] {
                let block = format!("dup -1 gt {{ {body} }} if ");
                let src = format!("{{ {} 0.75 }}", block.repeat(count));
                let bounds = [0., 1., 0., 1.];
                let f = compiled(&src, &bounds, &bounds);
                assert!(
                    f.code.iter().any(|op| matches!(
                        op,
                        Op::Repeat {
                            guard_exit: true,
                            ..
                        }
                    )),
                    "{body}"
                );
                let control = as_written(&src, &bounds, &bounds);
                let mut expected = [0.; 2];
                control.eval_one(&[0.25, 0.5], &mut expected);
                let mut actual = [0.; 2];
                f.eval_one(&[0.25, 0.5], &mut actual);
                assert_eq!(actual, expected, "{body} repeated {count} times");
                assert_batches_match(&f, &[(0.25, 0.5); 65], 2, body);
            }
        }
    }

    #[test]
    fn compresses_exact_repeat_with_guard_exit() {
        // Simple countdown loop unrolled 20 times: if top > 0, subtract 1.
        let mut src = String::from("{ ");
        for _ in 0..20 {
            src.push_str("dup 0 gt { 1 sub } if ");
        }
        src.push('}');
        let f = CompiledPsFn::compile(src.as_bytes(), vec![0.0, 100.0], vec![0.0, 100.0]).unwrap();
        assert!(f.code.iter().any(|op| matches!(
            op,
            Op::Repeat {
                count: 20,
                guard_exit: true,
                ..
            }
        )));
        let mut out = [0.0];
        f.eval_one(&[5.0], &mut out);
        assert_eq!(out[0], 0.0);
        f.eval_one(&[25.0], &mut out);
        assert_eq!(out[0], 5.0);
    }

    #[test]
    fn compresses_parameterized_feistel_rounds() {
        // 16 rounds of (x, y) -> (y, (x + y*y + k) mod 97)
        let mut src = String::from("{ ");
        for k in 1..=16 {
            src.push_str(&format!("dup dup mul 3 -1 roll add {k} add 97 mod "));
        }
        src.push_str("96 div exch 96 div exch }");
        let f = CompiledPsFn::compile(
            src.as_bytes(),
            vec![0.0, 96.0, 0.0, 96.0],
            vec![0.0, 1.0, 0.0, 1.0],
        )
        .unwrap();
        assert!(f.is_branchless);
        assert!(f
            .code
            .iter()
            .any(|op| matches!(op, Op::RepeatParam { count: 16, .. })));

        // Verify against reference arithmetic.
        let (mut x, mut y) = (13i64, 29i64);
        for k in 1..=16 {
            let t = (x + y * y + k) % 97;
            x = y;
            y = t;
        }
        let mut batch_out = [[0.0; 4]; 8];
        f.eval_batch8([13.0; 8], [29.0; 8], &mut batch_out, 2);
        assert!((batch_out[0][0] - (x as f64 / 96.0)).abs() < 1e-12);
        assert!((batch_out[0][1] - (y as f64 / 96.0)).abs() < 1e-12);
    }

    /// The program exactly as written: nothing rewritten, folded or lowered.
    fn as_written(src: &str, domain: &[f64], range: &[f64]) -> CompiledPsFn {
        let tokens = tokenize_ps(src.as_bytes()).unwrap();
        let mut pos = 1;
        let mut code = Vec::new();
        emit_exprs(&parse_block(&tokens, &mut pos, 0).unwrap(), &mut code);
        CompiledPsFn {
            code,
            param_tables: Vec::new(),
            program: None,
            track_types: true,
            domain: domain.to_vec(),
            range: range.to_vec(),
            is_branchless: false,
        }
    }

    fn compiled(src: &str, domain: &[f64], range: &[f64]) -> CompiledPsFn {
        CompiledPsFn::compile(src.as_bytes(), domain.to_vec(), range.to_vec()).unwrap()
    }

    fn canonical(src: &str) -> Vec<Op> {
        canonicalize(as_written(&format!("{{ {src} }}"), &[], &[]).code)
    }

    /// Batches must repeat the stack VM to the bit, whatever their length.
    fn assert_batches_match(f: &CompiledPsFn, points: &[(f64, f64)], n_out: usize, what: &str) {
        let (x, y): (Vec<f64>, Vec<f64>) = points.iter().copied().unzip();
        for len in [points.len(), 1, 7, 8, 9, 63, 64, 65] {
            let len = len.min(points.len());
            let mut out = vec![[0.0; 4]; len];
            f.eval_batch(&x[..len], &y[..len], &mut out, n_out);
            for (l, got) in out.iter().enumerate() {
                let mut want = [0.0; 4];
                f.eval_one(&[x[l], y[l]], &mut want[..n_out]);
                assert_eq!(
                    got.map(f64::to_bits),
                    want.map(f64::to_bits),
                    "pixel {l} of {len} at {:?}: {got:?}, not {want:?}\n{what}",
                    points[l]
                );
            }
        }
    }

    fn grid(domain: &[f64; 4], side: usize) -> Vec<(f64, f64)> {
        let at = |lo: f64, hi: f64, i: usize| lo + (hi - lo) * (i as f64 + 0.5) / side as f64;
        (0..side * side)
            .map(|i| {
                (
                    at(domain[0], domain[1], i % side),
                    at(domain[2], domain[3], i / side),
                )
            })
            .collect()
    }

    /// xorshift64*: the tests need variety, not randomness.
    struct Dice(u64);

    impl Dice {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as usize % n
        }

        fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
            from[self.below(from.len())]
        }
    }

    #[test]
    fn equivalent_spellings_become_one() {
        for (a, b) in [
            ("dup add", "2 mul"),
            ("2 exch mul", "dup add"),
            ("1 sub", "-1 add"),
            ("1 neg add", "1 sub"),
            ("-1 sub", "1 exch add"),
            ("sub neg", "exch sub"),
            ("exch sub neg", "sub"),
            ("neg add", "sub"),
            ("neg sub", "add"),
            ("ge not", "lt"),
            ("gt not", "le"),
            ("le not", "gt"),
            ("lt not", "ge"),
            ("eq not", "ne"),
            ("ne not", "eq"),
            ("4 exch le not", "4 lt"),
            ("4 exch gt", "4 ge not"),
            ("lt not not", "lt"),
            ("1 copy", "dup"),
            ("0 index", "dup"),
            ("0 copy", ""),
            ("1 index 1 index", "2 copy"),
            ("1 copy 2 1 roll mul", "dup mul"),
            ("2 -1 roll pop", "exch pop"),
            ("3 -1 roll", "3 2 roll"),
            ("3 -2 roll", "3 1 roll"),
            (
                "dup mul exch dup exch mul sub neg",
                "dup mul exch dup mul exch sub",
            ),
            ("neg neg 1 mul 1 div 0 sub", ""),
        ] {
            assert_eq!(canonical(a), canonical(b), "`{a}` and `{b}`");
        }
        // Different programs stay different.
        for (a, b) in [
            ("sub", "exch sub"),
            ("lt", "le"),
            ("3 1 roll", "3 2 roll"),
            ("exch div", "div"),
        ] {
            assert_ne!(canonical(a), canonical(b), "`{a}` and `{b}`");
        }
    }

    #[test]
    fn an_idiom_is_not_rewritten_across_a_jump_target() {
        // The `if` ends between `sub` and `neg`: only one path takes the `sub`.
        for src in [
            "{ dup 5 gt { 3 sub } if neg abs exch pop }",
            "{ dup 5 gt { exch } if add 2 1 roll }",
            "{ 2 copy lt { dup } if add }",
            "{ 1 index 5 gt { 2 } { 3 } ifelse mul exch pop }",
        ] {
            let d = [0.0, 10.0, 0.0, 10.0];
            let (raw, f) = (
                as_written(src, &d, &[-99.0, 99.0]),
                compiled(src, &d, &[-99.0, 99.0]),
            );
            for (x, y) in grid(&d, 9) {
                let (mut a, mut b) = ([0.0], [0.0]);
                raw.eval_one(&[x, y], &mut a);
                f.eval_one(&[x, y], &mut b);
                assert_eq!(a, b, "{src} at {x}, {y}");
            }
        }
    }

    /// Escape-time steps, each written another way.
    const STEPS: [&str; 6] = [
        "2 copy dup mul exch dup mul add 4 lt { 2 copy mul 2 mul 3 1 roll dup mul exch dup mul exch sub 4 index add exch 3 index add 3 -1 roll 1 add 3 1 roll } if ",
        "2 copy dup mul 2 1 roll 1 copy mul add 4 ge not { 2 copy mul dup add 3 -2 roll dup mul exch dup exch mul sub neg 4 index exch add exch 3 index add 3 2 roll -1 sub 3 -2 roll } if ",
        "2 copy 0 index mul exch dup mul exch add 4 exch gt { 2 copy exch mul 2 exch mul 3 1 roll dup mul 2 -1 roll dup mul exch sub 4 index add exch 3 index exch add 3 -1 roll 1 exch add 3 1 roll } if ",
        "1 index 1 index dup mul exch dup mul add 4 exch le not { 2 copy mul 2 mul 3 1 roll dup mul exch dup mul sub neg 4 index add exch 3 index add 3 2 roll 1 neg sub 3 1 roll } if ",
        "2 copy dup mul exch dup mul add 4 exch neg exch neg lt { 2 copy mul 2 mul 3 1 roll dup mul exch dup mul exch sub 4 index add exch 3 index add 3 2 roll 1 add 3 1 roll } if ",
        "2 copy dup mul exch dup mul add 4 lt not not { 2 copy mul 2 mul 3 1 roll dup mul exch dup mul exch sub 4 index neg sub exch 3 index add 3 2 roll 1 add 3 1 roll } if ",
    ];

    fn escape_time(steps: usize, spellings: &[&str], after_each: &str) -> String {
        let mut dice = Dice(7);
        let mut src = String::from("{ 0 0 0 ");
        for _ in 0..steps {
            src.push_str(dice.pick(spellings));
            src.push_str(after_each);
        }
        src.push_str("pop pop 3 1 roll pop pop }");
        src
    }

    const VIEW: [f64; 4] = [-2.0, 0.6, -1.2, 1.2];

    #[test]
    fn mixed_spellings_fold_into_one_loop_and_draw_the_same() {
        // The fifth spelling compares negated numbers, which is another
        // computation; it is there to be lowered, not to be folded.
        let same = [STEPS[0], STEPS[1], STEPS[2], STEPS[3], STEPS[5]];
        let src = escape_time(600, &same, "");
        let f = compiled(&src, &VIEW, &[0.0, 1e9]);
        let folded = |op: &Op| matches!(op, Op::Repeat { count: 600, .. });
        assert!(f.code.iter().any(folded), "{} ops left", f.code.len());

        let program = f.program.as_ref().expect("lowered");
        assert_eq!((program.loops(), program.counters()), (1, 1));

        let raw = as_written(&src, &VIEW, &[0.0, 1e9]);
        let points = grid(&VIEW, 40);
        for &(x, y) in &points {
            let (mut a, mut b) = ([0.0], [0.0]);
            raw.eval_one(&[x, y], &mut a);
            f.eval_one(&[x, y], &mut b);
            assert_eq!(a, b, "at {x}, {y}");
        }
        assert_batches_match(&f, &points, 1, "escape time");

        let f = compiled(&escape_time(120, &STEPS, ""), &VIEW, &[0.0, 1e9]);
        assert!(f.program.is_some());
        assert_batches_match(&f, &points, 1, "six spellings");
    }

    #[test]
    fn loops_with_a_trap_and_a_long_tail_match() {
        let trap = "2 copy 163 mul sin exch 163 mul sin mul .86 gt { exch pop 100 exch } if ";
        for steps in [100, 1000, 3001] {
            let f = compiled(&escape_time(steps, &STEPS[..4], trap), &VIEW, &[0.0, 1e9]);
            assert_eq!(f.program.as_ref().map(|p| p.loops()), Some(1));
            assert_batches_match(&f, &grid(&VIEW, 24), 1, trap);
        }
    }

    #[test]
    fn loops_that_cycle_count_and_swap_match() {
        // (body, repeats): short cycles with counters of several kinds, slots
        // trading places, a slot reset by one path, NaN that never settles.
        for (step, count) in [
            ("exch neg 3 1 roll ", 1001),
            ("3 1 roll ", 1000),
            ("7 mul 3 add 1009 mod 3 1 roll 1 add 3 1 roll ", 5000),
            ("7 mul 3 add 1009 mod 3 1 roll 0.1 add 3 1 roll ", 700),
            ("7 mul 3 add 1009 mod 3 1 roll 0.5 add 3 1 roll ", 700),
            ("neg 3 1 roll 1 add 3 1 roll ", 999),
            ("dup 50 gt { pop 0 } { 1 add } ifelse ", 900),
            ("dup 50 gt { 3 1 roll 1 add 3 1 roll } if 1 add ", 900),
            ("dup sub dup div ", 600),
            ("0.5 mul ", 3000),
            ("dup mul 1 sub ", 2000),
            (
                "exch 1 add exch dup 3 mod 0 eq { 2 idiv } { 5 add } ifelse ",
                2000,
            ),
        ] {
            let src = format!("{{ 1 {} }}", step.repeat(count));
            let d = [0.0, 100.0, -3.0, 3.0];
            let r = [-1e12, 1e12, -1e12, 1e12, -1e12, 1e12];
            let f = compiled(&src, &d, &r);
            assert_eq!(f.program.as_ref().map(|p| p.loops()), Some(1), "{step}");
            assert_batches_match(&f, &grid(&d, 14), 3, step);
        }
    }

    #[test]
    fn modular_rounds_run_in_narrow_lanes_and_match_integers() {
        // Alternating quadratic and linear rounds share no template to fold.
        let mut dice = Dice(99);
        let p = 3793i64;
        let mut src = String::from("{ cvi exch cvi exch ");
        let mut rounds = Vec::new();
        for _ in 0..400 {
            let (c, k) = (
                dice.below(p as usize - 2) as i64 + 2,
                dice.below(p as usize) as i64,
            );
            let roll = dice.pick(&["3 -1 roll", "3 2 roll"]);
            if dice.below(2) == 0 {
                let square = dice.pick(&["dup dup mul", "dup dup exch mul", "1 copy 0 index mul"]);
                src.push_str(&format!("{square} {k} add {roll} add {p} mod "));
                rounds.push((None, k));
            } else {
                src.push_str(&format!(
                    "dup {c} exch mul {k} exch add {roll} exch add {p} mod "
                ));
                rounds.push((Some(c), k));
            }
        }
        src.push('}');
        let d = [0.0, 1000.0, 0.0, 1000.0];
        let f = compiled(&src, &d, &[0.0, 1e4, 0.0, 1e4]);
        let program = f.program.as_ref().expect("lowered");
        assert_eq!(program.count(|i| i.starts_with("NMulAddMod")), 400);

        let points = grid(&d, 30);
        assert_batches_match(&f, &points, 2, "rounds");
        let mut out = vec![[0.0; 4]; points.len()];
        let (xs, ys): (Vec<f64>, Vec<f64>) = points.iter().copied().unzip();
        f.eval_batch(&xs, &ys, &mut out, 2);
        for (&(x, y), got) in points.iter().zip(&out) {
            let (mut x, mut y) = (x as i64, y as i64);
            for &(c, k) in &rounds {
                (x, y) = (y, (y * c.unwrap_or(y) + k + x) % p);
            }
            assert_eq!([got[0], got[1]], [x as f64, y as f64]);
        }
    }

    #[test]
    fn mod_is_exact_at_every_size_and_sign() {
        // Moduli either side of what f32 and f64 lanes can prove, and
        // dividends that may be negative or fractional, which must not take
        // the reciprocal.
        for m in [
            1i64,
            2,
            3,
            7,
            10,
            97,
            4093,
            4099,
            65537,
            16_777_213,
            94_906_249,
            3_037_000_493,
        ] {
            for step in ["dup mul", "dup neg mul", "0.37 mul"] {
                let mut src = String::from("{ cvi exch cvi exch ");
                for k in 1..30 {
                    src.push_str(&format!("dup {step} {k} add 3 -1 roll add {m} mod "));
                }
                src.push('}');
                let d = [0.0, 5000.0, 0.0, 5000.0];
                let f = compiled(&src, &d, &[-1e17, 1e17, -1e17, 1e17]);
                assert!(f.program.is_some());
                assert_batches_match(&f, &grid(&d, 17), 2, &format!("{step} mod {m}"));
            }
        }
        // The first dividends in a row, and the last ones f32 holds.
        const RUN: i64 = 1 << 15;
        for m in [3i64, 641, 3793, 8191] {
            let top = (1i64 << 24) - m;
            let src = format!("{{ pop cvi dup {m} mod exch 1 add 2 sub 1 add {m} mod }}");
            let src = src.replace(" }", &" cvi 0 add 1 mul".repeat(9)) + " }";
            let f = compiled(&src, &[0.0, top as f64, 0.0, 1.0], &[0.0, 1e9, 0.0, 1e9]);
            for start in [0, top - RUN] {
                let xs: Vec<f64> = (0..RUN).map(|i| (start + i) as f64).collect();
                let mut out = vec![[0.0; 4]; xs.len()];
                f.eval_batch(&xs, &vec![0.0; xs.len()], &mut out, 2);
                for (x, o) in xs.iter().zip(&out) {
                    assert_eq!(o[0], (*x as i64 % m) as f64, "{x} mod {m}");
                }
            }
        }
    }

    #[test]
    fn sines_are_exact_on_quarter_turns_and_close_everywhere() {
        let f = compiled(
            "{ pop dup sin exch cos }",
            &[-1e300, 1e300, 0.0, 1.0],
            &[-1.0, 1.0, -1.0, 1.0],
        );
        let mut out = [0.0; 2];
        for (k, (s, c)) in [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)]
            .iter()
            .enumerate()
        {
            for turns in [-3.0, 0.0, 1.0, 1e6, 1e10] {
                f.eval_one(&[k as f64 * 90.0 + turns * 360.0, 0.0], &mut out);
                assert_eq!(out, [*s, *c], "{k} quarters and {turns} turns");
            }
        }
        let mut points = Vec::new();
        for i in 0..40_000 {
            let deg = (i as f64 - 20_000.0) * 0.037;
            f.eval_one(&[deg, 0.0], &mut out);
            assert!((out[0] - deg.to_radians().sin()).abs() < 3e-15, "sin {deg}");
            assert!((out[1] - deg.to_radians().cos()).abs() < 3e-15, "cos {deg}");
            points.push((deg, 0.0));
        }
        points.extend([
            (1e9, 0.0),
            (1e9 + 1.0, 0.0),
            (-1e12, 0.0),
            (1e300, 0.0),
            (-0.0, 0.0),
        ]);
        assert_batches_match(&f, &points, 2, "sines");
    }

    #[test]
    fn what_cannot_be_lowered_runs_on_the_stack_vm() {
        let d = [0.0, 4.0, 0.0, 4.0];
        let deep = format!("{{ {} }}", "dup ".repeat(120));
        for src in [
            "{ 7 8 9 4 index cvi index }",
            "{ 1 2 3 4 5 5 index cvi roll }",
            "{ 1 index 2 gt { 5 } if }",
            "{ pop pop pop }",
            "{ 9 index }",
            deep.as_str(),
        ] {
            let f = compiled(src, &d, &[0.0, 9.0, 0.0, 9.0]);
            assert!(f.program.is_none() && !f.is_branchless, "{src}");
            assert_batches_match(&f, &grid(&d, 9), 2, src);
        }
    }

    #[test]
    fn odd_inputs_and_bounds_never_panic() {
        let src = "{ 2 copy mul 3 1 roll cvi exch cvi 7 mod add }";
        let f = compiled(src, &[], &[]);
        let odd = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e308,
            -0.0,
            5e-324,
            3.5,
        ];
        let points: Vec<(f64, f64)> = odd
            .iter()
            .flat_map(|&x| odd.iter().map(move |&y| (x, y)))
            .collect();
        assert_batches_match(&f, &points, 2, src);
        f.eval_batch(&[], &[], &mut [], 3);

        for bounds in [vec![1.0, 0.0], vec![0.0, 1.0, f64::NAN, 1.0]] {
            assert!(CompiledPsFn::compile(b"{ }", bounds.clone(), vec![]).is_err());
            assert!(CompiledPsFn::compile(b"{ }", vec![], bounds).is_err());
        }
    }

    #[test]
    fn a_long_arm_is_skipped_or_run_to_the_same_answer() {
        let long: String = (1..60).map(|k| format!("dup {k}.5 add sin add ")).collect();
        let d = [0.0, 8.0, 0.0, 8.0];
        let r = [-1e6, 1e6, -1e6, 1e6];
        for src in [
            format!("{{ 1 index 4 gt {{ {long} }} if }}"),
            format!("{{ 1 index 4 gt {{ {long} }} {{ {long} 1 add }} ifelse }}"),
            format!("{{ 1 index 4 gt {{ dup 2 gt {{ {long} }} if {long} }} {{ 3 mul }} ifelse {long} }}"),
        ] {
            let f = compiled(&src, &d, &r);
            assert!(f.program.as_ref().is_some_and(|p| p.count(|i| i.starts_with("Skip")) > 0));
            assert_batches_match(&f, &grid(&d, 24), 2, &src);
        }
    }

    #[test]
    fn a_repeat_does_not_swallow_the_end_of_an_arm() {
        // The last steps in the arm are spelled like the ones after it.
        for step in ["3 add 2 mul 7 mod ", "dup 3 gt { 1 sub } if 1 add 9 mod "] {
            let run = step.repeat(20);
            for src in [
                format!("{{ 1 index 2 gt {{ {run} }} if {run} }}"),
                format!("{{ 1 index 2 gt {{ 5 add }} {{ {run} }} ifelse {run} }}"),
                format!("{{ {run} 1 index 2 gt {{ {run} {run} }} {{ {run} }} ifelse {run} }}"),
            ] {
                let d = [0.0, 4.0, 0.0, 4.0];
                let (raw, f) = (
                    as_written(&src, &d, &[-99.0, 99.0]),
                    compiled(&src, &d, &[-99.0, 99.0]),
                );
                for (x, y) in grid(&d, 9) {
                    let (mut a, mut b) = ([0.0], [0.0]);
                    raw.eval_one(&[x, y], &mut a);
                    f.eval_one(&[x, y], &mut b);
                    assert_eq!(a, b, "{src} at {x}, {y}");
                }
                assert_batches_match(&f, &grid(&d, 9), 1, &src);
            }
        }
    }

    /// Write `len` random operators onto a stack `depth` deep, never reading
    /// below `floor`, and return the new depth. `tame` programs cannot make a
    /// NaN, an infinity or a zero whose sign matters.
    fn babble(
        d: &mut Dice,
        out: &mut String,
        len: usize,
        mut depth: usize,
        nest: usize,
        tame: bool,
    ) -> usize {
        for _ in 0..len {
            let kind = d.below(if nest > 0 { 13 } else { 11 });
            let word = match kind {
                0 | 1 if depth < 12 => {
                    depth += 1;
                    d.pick(&["1", "2", "0", "-1", "3", "0.25", "4", "17", "-6.5", "100"])
                        .to_string()
                }
                2 | 3 if depth >= 2 => {
                    depth -= 1;
                    let wild = ["div", "atan", "idiv", "mod", "bitshift", "mul", "exp"];
                    let calm = ["add", "sub", "add neg", "mul sin", "sub neg", "neg sub"];
                    let odd = !tame && d.below(3) == 0;
                    d.pick(if odd { &wild } else { &calm }).to_string()
                }
                4 if depth >= 2 => {
                    depth -= 1;
                    d.pick(&[
                        "lt", "le", "gt not", "ge", "eq", "ne not", "lt not", "and", "or", "xor",
                    ])
                    .to_string()
                }
                5 => {
                    let wild = ["sqrt", "ln", "log", "cvr", "2 div", "0 div"];
                    let calm = [
                        "neg",
                        "abs",
                        "floor",
                        "ceiling",
                        "round",
                        "cvi",
                        "truncate",
                        "sin",
                        "cos",
                        "2 mul",
                        "1 sub",
                        "0 add",
                        "7 mod",
                        "0 eq not",
                        "cvi 1000 mod abs 5 mul 3 add 13 mod",
                    ];
                    let odd = !tame && d.below(3) == 0;
                    d.pick(if odd { &wild } else { &calm }).to_string()
                }
                6 if depth >= 2 => d.pick(&["exch", "2 1 roll", "2 -1 roll"]).to_string(),
                7 if depth >= 3 => d
                    .pick(&["3 1 roll", "3 -1 roll", "3 2 roll", "3 7 roll"])
                    .to_string(),
                8 if depth < 12 => {
                    depth += 1;
                    let n = d.below(depth - 1);
                    d.pick(&["dup", "0 index", "1 copy"]).to_string() + &format!(" pop {n} index")
                }
                9 if (2..11).contains(&depth) => {
                    depth += 2;
                    d.pick(&["2 copy", "1 index 1 index"]).to_string()
                }
                10 if depth > 3 => {
                    depth -= 1;
                    "pop".to_string()
                }
                11 if depth >= 3 => {
                    let mut arms = [String::new(), String::new()];
                    for arm in &mut arms {
                        let len = d.below(12);
                        let mut at = babble(d, arm, len, depth - 1, nest - 1, tame);
                        while at < depth - 1 {
                            arm.push_str("5 ");
                            at += 1;
                        }
                        while at > depth - 1 {
                            arm.push_str(d.pick(&["pop ", "exch pop ", "add "]));
                            at -= 1;
                        }
                    }
                    depth -= 1;
                    let test = d.pick(&["2 gt", "0 lt", "7 mod 3 ge", ""]);
                    match d.below(3) {
                        0 => format!("{test} {{ {}}} if", arms[0]),
                        _ => format!("{test} {{ {}}} {{ {}}} ifelse", arms[0], arms[1]),
                    }
                }
                12 if nest > 1 => {
                    let mut body = String::new();
                    let len = 3 + d.below(9);
                    let mut at = babble(d, &mut body, len, depth, 1, tame);
                    while at < depth {
                        body.push_str("3 ");
                        at += 1;
                    }
                    while at > depth {
                        body.push_str("exch pop ");
                        at -= 1;
                    }
                    body.repeat([5, 40, 300][d.below(3)])
                }
                _ => continue,
            };
            out.push_str(&word);
            out.push(' ');
        }
        depth
    }

    #[test]
    fn random_programs_agree_with_the_program_as_written() {
        let d = [-9.0, 9.0, 0.0, 30.0];
        let r = [-1e6, 1e6, -1e6, 1e6, -1e6, 1e6];
        let points = grid(&d, 9);
        let (mut lowered, mut looped) = (0, 0);
        const PROGRAMS: usize = 300;
        for seed in 1..=PROGRAMS as u64 {
            let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let tame = seed % 2 == 0;
            let mut src = String::from("{ 1 ");
            babble(&mut dice, &mut src, 40, 3, 3, tame);
            src.push('}');
            let f = compiled(&src, &d, &r);
            if let Some(p) = &f.program {
                lowered += 1;
                looped += (p.loops() > 0) as usize;
            }
            assert_batches_match(&f, &points, 3, &src);
            if tame {
                let raw = as_written(&src, &d, &r);
                for &(x, y) in &points {
                    let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
                    raw.eval_one(&[x, y], &mut a);
                    f.eval_one(&[x, y], &mut b);
                    // `==`, so that a zero may change sign.
                    assert_eq!(a, b, "seed {seed} at {x}, {y}\n{src}");
                }
            }
        }
        assert!(
            lowered * 10 > PROGRAMS * 9 && looped * 10 > PROGRAMS,
            "{lowered} lowered, {looped} with loops"
        );
    }
}
