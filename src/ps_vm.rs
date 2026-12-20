//! Compiled, loop-compressed PostScript Type 4 Calculator Function VM.
//!
//! PDF Type 4 functions (ISO 32000-1 §7.10.5) are stack-based PostScript
//! programs evaluated once per pixel in Function-Based shadings. Complex
//! shadings often unroll loops into hundreds of thousands of operators.
//!
//! This module provides a 100% general-purpose compiler + VM for any Type 4
//! function:
//! 1. **Flat jump bytecode**: `{ ... } if` and `{ ... } { ... } ifelse` compile
//!    to direct relative PC jumps so false branches are skipped in O(1).
//! 2. **Exact loop rerolling**: consecutive identical instruction blocks
//!    collapse into `Repeat { count, body_len, guard_exit }`, with automatic
//!    early exit when an iteration starts with a stack-preserving guard.
//! 3. **Parameterized template folding**: consecutive blocks with identical
//!    opcodes and varying immediate constants collapse into `RepeatParam` with
//!    a packed constant table — enabling an 8-wide lane-parallel evaluator
//!    (`eval_batch8`) that LLVM auto-vectorizes across SIMD lanes.

use crate::error::{ReaderError, Result};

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

/// Pre-compiled integer register loop for one `RepeatParam` table, built once
/// at function compile time so pixel evaluation performs zero allocations.
#[derive(Debug, Clone)]
struct IntLoopPlan {
    init_sp: usize,
    stride: usize,
    count: usize,
    micro: Vec<IntMicroOp>,
    int_table: Vec<i64>,
}

/// A compiled PostScript Type 4 function ready for lock-free parallel evaluation.
#[derive(Debug, Clone)]
pub struct CompiledPsFn {
    pub code: Vec<Op>,
    pub param_tables: Vec<Vec<f64>>,
    int_plans: Vec<Option<IntLoopPlan>>,
    pub domain: Vec<f64>,
    pub range: Vec<f64>,
    pub is_branchless: bool,
}

#[derive(Debug, Clone)]
enum Token {
    Num(f64),
    Ident(String),
    LBrace,
    RBrace,
}

fn tokenize_ps(src: &[u8]) -> Result<Vec<Token>> {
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
        tokens.push(Token::Ident(word.to_string()));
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

fn parse_block(tokens: &[Token], pos: &mut usize, depth: usize) -> Result<Vec<Expr>> {
    if depth > 256 {
        return Err(ReaderError::Pdf("PS Type 4 block nesting exceeds limit".into()));
    }
    let mut out = Vec::new();
    while *pos < tokens.len() {
        match &tokens[*pos] {
            Token::RBrace => {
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
                match name.as_str() {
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
                    "true" => out.push(Expr::Op(Op::Push(1.0))),
                    "false" => out.push(Expr::Op(Op::Push(0.0))),
                    op_name => out.push(Expr::Op(parse_op(op_name)?)),
                }
            }
        }
    }
    Ok(out)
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
            (oa, ob) if oa == ob => {}
            _ => return false,
        }
    }
    true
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

/// Canonicalize equivalent ISO 32000-1 PostScript idioms before loop folding so
/// mathematically identical instructions compress identically regardless of how
/// a PDF producer emitted them (e.g. `0 index` == `dup`, `3 -1 roll` == `3 2 roll`,
/// `dup exch` == `dup`, `exch add` == `add`).
fn canonicalize_ops(code: Vec<Op>) -> Vec<Op> {
    let n = code.len();
    let mut is_target = vec![false; n + 1];
    for op in &code {
        if let Op::Jump(t) | Op::JumpIfFalse(t) = *op {
            if t <= n {
                is_target[t] = true;
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut pc_map = vec![usize::MAX; n + 1];
    let mut i = 0usize;

    while i < n {
        pc_map[i] = out.len();

        // 3-op pattern: `Push(n) Push(j) Roll` -> canonical `j in 0..n`
        if i + 2 < n && !is_target[i + 1] && !is_target[i + 2] {
            if let (Op::Push(wn), Op::Push(wj), Op::Roll) = (&code[i], &code[i + 1], &code[i + 2]) {
                let win = *wn as isize;
                if win >= 1
                    && (*wn - win as f64).abs() < 1e-9
                    && (*wj - (*wj as isize) as f64).abs() < 1e-9
                {
                    let shift = (*wj as isize).rem_euclid(win);
                    pc_map[i + 1] = out.len();
                    pc_map[i + 2] = out.len();
                    if shift == 0 {
                        // Pure no-op roll.
                    } else if win == 2 && shift == 1 {
                        out.push(Op::Exch);
                    } else {
                        out.push(Op::Push(win as f64));
                        out.push(Op::Push(shift as f64));
                        out.push(Op::Roll);
                    }
                    i += 3;
                    continue;
                }
            }
        }

        // 2-op patterns
        if i + 1 < n && !is_target[i + 1] {
            match (&code[i], &code[i + 1]) {
                // `0 index` === `dup`
                (Op::Push(v), Op::Index) if *v == 0.0 => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Dup);
                    i += 2;
                    continue;
                }
                // `dup exch` === `dup`
                (Op::Dup, Op::Exch) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Dup);
                    i += 2;
                    continue;
                }
                // `exch add` === `add`, `exch mul` === `mul`
                (Op::Exch, Op::Add) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Add);
                    i += 2;
                    continue;
                }
                (Op::Exch, Op::Mul) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Mul);
                    i += 2;
                    continue;
                }
                // Commutative & anti-symmetric comparisons: `exch gt` === `lt`, etc.
                (Op::Exch, Op::Gt) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Lt);
                    i += 2;
                    continue;
                }
                (Op::Exch, Op::Lt) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Gt);
                    i += 2;
                    continue;
                }
                (Op::Exch, Op::Ge) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Le);
                    i += 2;
                    continue;
                }
                (Op::Exch, Op::Le) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Ge);
                    i += 2;
                    continue;
                }
                (Op::Exch, Op::Eq) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Eq);
                    i += 2;
                    continue;
                }
                (Op::Exch, Op::Ne) => {
                    pc_map[i + 1] = out.len();
                    out.push(Op::Ne);
                    i += 2;
                    continue;
                }
                // `exch exch` === nop
                (Op::Exch, Op::Exch) => {
                    pc_map[i + 1] = out.len();
                    i += 2;
                    continue;
                }
                // `dup pop` === nop
                (Op::Dup, Op::Pop) => {
                    pc_map[i + 1] = out.len();
                    i += 2;
                    continue;
                }
                // `0 add` === nop, `1 mul` === nop
                (Op::Push(v), Op::Add) if *v == 0.0 => {
                    pc_map[i + 1] = out.len();
                    i += 2;
                    continue;
                }
                (Op::Push(v), Op::Mul) if *v == 1.0 => {
                    pc_map[i + 1] = out.len();
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        out.push(code[i].clone());
        i += 1;
    }
    pc_map[n] = out.len();

    for op in &mut out {
        match op {
            Op::Jump(t) | Op::JumpIfFalse(t) => {
                if *t < pc_map.len() && pc_map[*t] != usize::MAX {
                    *t = pc_map[*t];
                }
            }
            _ => {}
        }
    }

    out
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
                let n = n_val as isize;
                if n < 0 {
                    return false;
                }
                // Consumes N (-1), pushes N copies (+N).
                depth += n - 1;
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
                    if n < 0 || (n as usize) > stack.len() {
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

    // Check whether any jump targets land inside a region; we only fold top-level
    // regions that have no incoming jumps from outside.
    let mut jump_target_mask = vec![false; code.len() + 1];
    for op in &code {
        if let Op::Jump(t) | Op::JumpIfFalse(t) = *op {
            if t <= code.len() {
                jump_target_mask[t] = true;
            }
        }
    }

    let mut out: Vec<Op> = Vec::with_capacity(code.len() / 4);
    let mut param_tables: Vec<Vec<f64>> = Vec::new();
    // Map old PC -> new PC so outer jumps can be remapped cleanly.
    let mut pc_map = vec![usize::MAX; code.len() + 1];

    let mut i = 0usize;
    let n = code.len();
    while i < n {
        pc_map[i] = out.len();

        // 1. Try exact repetition (block lengths 4..=128).
        let mut folded = false;
        if let Some((len, count)) = find_exact_repeat(&code, &jump_target_mask, i) {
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
            if let Some((len, count)) = find_param_repeat(&code, &jump_target_mask, i) {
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

fn find_exact_repeat(code: &[Op], targets: &[bool], start: usize) -> Option<(usize, usize)> {
    let rem = code.len() - start;
    if rem < 16 {
        return None;
    }
    let max_len = (rem / 4).min(128);
    // Find the first period `len` where the block repeats >= 4 times cleanly.
    for len in 4..=max_len {
        if !op_quick_match(&code[start], &code[start + len]) {
            continue;
        }
        if !ops_equal_relative(code, start, start + len, len) {
            continue;
        }
        // Reject if an external jump lands in the middle of the first block.
        if (start + 1..start + len).any(|p| targets[p] && !is_internal_target(code, start, len, p))
        {
            continue;
        }
        let mut count = 2usize;
        while start + (count + 1) * len <= code.len()
            && ops_equal_relative(code, start, start + count * len, len)
        {
            count += 1;
        }
        if count >= 4 {
            return Some((len, count));
        }
    }
    None
}

fn is_internal_target(code: &[Op], start: usize, len: usize, pos: usize) -> bool {
    for k in 0..len {
        if let Op::Jump(t) | Op::JumpIfFalse(t) = code[start + k] {
            if t == pos {
                return true;
            }
        }
    }
    false
}

fn find_param_repeat(code: &[Op], targets: &[bool], start: usize) -> Option<(usize, usize)> {
    let rem = code.len() - start;
    if rem < 32 {
        return None;
    }
    let max_len = (rem / 8).min(40);
    for len in 4..=max_len {
        if !op_skeleton_match(&code[start], &code[start + len]) {
            continue;
        }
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
        if (start + 1..start + len).any(|p| targets[p]) {
            continue;
        }
        let mut count = 2usize;
        while start + (count + 1) * len <= code.len()
            && ops_same_skeleton(code, start, start + count * len, len)
        {
            count += 1;
        }
        if count >= 8 {
            return Some((len, count));
        }
    }
    None
}

#[inline]
fn op_quick_match(a: &Op, b: &Op) -> bool {
    match (a, b) {
        (Op::Jump(_), Op::Jump(_)) | (Op::JumpIfFalse(_), Op::JumpIfFalse(_)) => true,
        _ => a == b,
    }
}

#[inline]
fn op_skeleton_match(a: &Op, b: &Op) -> bool {
    match (a, b) {
        (Op::Push(_), Op::Push(_)) => true,
        _ => a == b,
    }
}

impl CompiledPsFn {
    /// Compile a PDF Type 4 PostScript calculator stream.
    pub fn compile(stream: &[u8], domain: Vec<f64>, range: Vec<f64>) -> Result<Self> {
        let tokens = tokenize_ps(stream)?;
        // Strip outer `{ ... }` wrapper if present (ISO 32000-1 requires one).
        let mut pos = 0usize;
        if matches!(tokens.first(), Some(Token::LBrace)) {
            pos = 1;
        }
        let ast = parse_block(&tokens, &mut pos, 0)?;
        let mut raw_code = Vec::with_capacity(tokens.len());
        emit_exprs(&ast, &mut raw_code);

        // Two passes of peephole canonicalization handle chained idioms
        // (e.g. `0 index exch` -> `dup exch` -> `dup`).
        let canon = canonicalize_ops(canonicalize_ops(raw_code));
        let (code, param_tables) = compress_loops(canon);
        let is_branchless = code
            .iter()
            .all(|op| !matches!(op, Op::Jump(_) | Op::JumpIfFalse(_) | Op::Repeat { .. }));

        // Pre-compile integer micro-op plans once for any branchless RepeatParam
        // loops whose stack depth is statically known from the input arity.
        let mut int_plans = vec![None; param_tables.len()];
        if is_branchless {
            let input_arity = (domain.len() / 2).max(1);
            let mut sp = input_arity;
            let mut pc = 0usize;
            while pc < code.len() {
                match code[pc] {
                    Op::RepeatParam {
                        count,
                        body_len,
                        params_per_iter,
                        table_id,
                        ..
                    } => {
                        let body = &code[pc + 1..pc + 1 + body_len];
                        if let Some(plan) = build_int_loop_plan(
                            body,
                            sp,
                            count as usize,
                            params_per_iter as usize,
                            &param_tables[table_id],
                        ) {
                            int_plans[table_id] = Some(plan);
                        }
                        pc += 1 + body_len;
                    }
                    ref op => {
                        if let Some(next_sp) = static_stack_delta(op, sp) {
                            sp = next_sp;
                        } else {
                            break;
                        }
                        pc += 1;
                    }
                }
            }
        }

        Ok(Self {
            code,
            param_tables,
            int_plans,
            domain,
            range,
            is_branchless,
        })
    }

    /// Evaluate the function on a single input tuple, writing clamped outputs.
    #[inline]
    pub fn eval_one(&self, inputs: &[f64], out: &mut [f64]) {
        let mut stack = [0.0f64; 128];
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

        self.exec_slice(0, self.code.len(), &[], &mut stack, &mut sp);

        let n_out = out.len();
        let base = sp.saturating_sub(n_out);
        for (i, slot) in out.iter_mut().enumerate() {
            let v = if base + i < sp { stack[base + i] } else { 0.0 };
            let r0 = self.range.get(i * 2).copied().unwrap_or(0.0);
            let r1 = self.range.get(i * 2 + 1).copied().unwrap_or(1.0);
            *slot = if v.is_finite() { v.clamp(r0, r1) } else { r0 };
        }
    }

    /// Evaluate 8 pixels in parallel in SIMD-friendly `[f64; 8]` lanes for
    /// branchless programs (such as parameterized Feistel / polynomial chains).
    /// Falls back to `eval_one` for branching programs.
    pub fn eval_batch8(&self, x: [f64; 8], y: [f64; 8], out: &mut [[f64; 4]; 8], n_out: usize) {
        if !self.is_branchless {
            let mut tmp = [0.0f64; 4];
            for lane in 0..8 {
                self.eval_one(&[x[lane], y[lane]], &mut tmp[..n_out]);
                out[lane] = tmp;
            }
            return;
        }

        let mut stack = [[0.0f64; 8]; 64];
        let dx0 = self.domain.first().copied().unwrap_or(f64::NEG_INFINITY);
        let dx1 = self.domain.get(1).copied().unwrap_or(f64::INFINITY);
        let dy0 = self.domain.get(2).copied().unwrap_or(f64::NEG_INFINITY);
        let dy1 = self.domain.get(3).copied().unwrap_or(f64::INFINITY);

        let mut vx = [0.0f64; 8];
        let mut vy = [0.0f64; 8];
        for l in 0..8 {
            vx[l] = x[l].clamp(dx0, dx1);
            vy[l] = y[l].clamp(dy0, dy1);
        }
        stack[0] = vx;
        stack[1] = vy;
        let mut sp = 2usize;

        self.exec_slice_8(0, self.code.len(), &[], &mut stack, &mut sp);

        let base = sp.saturating_sub(n_out);
        for l in 0..8 {
            for c in 0..n_out {
                let v = if base + c < sp {
                    stack[base + c][l]
                } else {
                    0.0
                };
                let r0 = self.range.get(c * 2).copied().unwrap_or(0.0);
                let r1 = self.range.get(c * 2 + 1).copied().unwrap_or(1.0);
                out[l][c] = if v.is_finite() { v.clamp(r0, r1) } else { r0 };
            }
        }
    }

    #[inline(always)]
    fn exec_slice(
        &self,
        start: usize,
        end: usize,
        params: &[f64],
        stack: &mut [f64; 128],
        sp: &mut usize,
    ) {
        let code = &self.code;
        let mut pc = start;
        while pc < end {
            match code[pc] {
                Op::Push(v) => {
                    if *sp >= stack.len() {
                        return;
                    }
                    stack[*sp] = v;
                    *sp += 1;
                    pc += 1;
                }
                Op::PushParam(idx) => {
                    if *sp >= stack.len() || (idx as usize) >= params.len() {
                        return;
                    }
                    stack[*sp] = params[idx as usize];
                    *sp += 1;
                    pc += 1;
                }
                Op::Dup => {
                    if *sp == 0 || *sp >= stack.len() {
                        return;
                    }
                    let v = stack[*sp - 1];
                    stack[*sp] = v;
                    *sp += 1;
                    pc += 1;
                }
                Op::Pop => {
                    if *sp == 0 {
                        return;
                    }
                    *sp -= 1;
                    pc += 1;
                }
                Op::Exch => {
                    if *sp < 2 {
                        return;
                    }
                    stack.swap(*sp - 1, *sp - 2);
                    pc += 1;
                }
                Op::Index => {
                    if *sp == 0 {
                        return;
                    }
                    *sp -= 1;
                    let nf = stack[*sp];
                    if !nf.is_finite() || nf < 0.0 {
                        return;
                    }
                    let n = nf as usize;
                    if n >= *sp {
                        return;
                    }
                    let v = stack[*sp - 1 - n];
                    stack[*sp] = v;
                    *sp += 1;
                    pc += 1;
                }
                Op::Copy => {
                    if *sp == 0 {
                        return;
                    }
                    *sp -= 1;
                    let nf = stack[*sp];
                    if !nf.is_finite() || nf < 0.0 {
                        return;
                    }
                    let n = nf as usize;
                    if n > *sp || *sp + n > stack.len() {
                        return;
                    }
                    let base = *sp - n;
                    for k in 0..n {
                        stack[*sp + k] = stack[base + k];
                    }
                    *sp += n;
                    pc += 1;
                }
                Op::Roll => {
                    if *sp < 2 {
                        return;
                    }
                    *sp -= 2;
                    let nf = stack[*sp];
                    let jf = stack[*sp + 1];
                    if !nf.is_finite() || !jf.is_finite() || nf < 0.0 {
                        return;
                    }
                    let n = nf as usize;
                    if n > *sp {
                        return;
                    }
                    let j = jf as isize;
                    if n > 1 {
                        let base = *sp - n;
                        let shift = j.rem_euclid(n as isize) as usize;
                        if shift > 0 {
                            stack[base..*sp].rotate_right(shift);
                        }
                    }
                    pc += 1;
                }
                Op::Add => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] += stack[*sp];
                    pc += 1;
                }
                Op::Sub => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] -= stack[*sp];
                    pc += 1;
                }
                Op::Mul => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] *= stack[*sp];
                    pc += 1;
                }
                Op::Div => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] /= stack[*sp];
                    pc += 1;
                }
                Op::Idiv => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let b = stack[*sp] as i64;
                    let a = stack[*sp - 1] as i64;
                    stack[*sp - 1] = if b != 0 { (a / b) as f64 } else { 0.0 };
                    pc += 1;
                }
                Op::Mod => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let b = stack[*sp] as i64;
                    let a = stack[*sp - 1] as i64;
                    stack[*sp - 1] = if b != 0 { (a % b) as f64 } else { 0.0 };
                    pc += 1;
                }
                Op::Abs => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].abs();
                    pc += 1;
                }
                Op::Neg => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = -stack[*sp - 1];
                    pc += 1;
                }
                Op::Sqrt => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].sqrt();
                    pc += 1;
                }
                Op::Sin => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].to_radians().sin();
                    pc += 1;
                }
                Op::Cos => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].to_radians().cos();
                    pc += 1;
                }
                Op::Atan => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let den = stack[*sp];
                    let num = stack[*sp - 1];
                    let deg = num.atan2(den).to_degrees();
                    stack[*sp - 1] = if deg < 0.0 { deg + 360.0 } else { deg };
                    pc += 1;
                }
                Op::Exp => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = stack[*sp - 1].powf(stack[*sp]);
                    pc += 1;
                }
                Op::Ln => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].ln();
                    pc += 1;
                }
                Op::Log => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].log10();
                    pc += 1;
                }
                Op::Floor => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].floor();
                    pc += 1;
                }
                Op::Ceiling => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].ceil();
                    pc += 1;
                }
                Op::Round => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = (stack[*sp - 1] + 0.5).floor();
                    pc += 1;
                }
                Op::Truncate | Op::Cvi => {
                    if *sp == 0 { return; }
                    stack[*sp - 1] = stack[*sp - 1].trunc();
                    pc += 1;
                }
                Op::Cvr => {
                    pc += 1;
                }
                Op::Eq => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = if stack[*sp - 1] == stack[*sp] {
                        1.0
                    } else {
                        0.0
                    };
                    pc += 1;
                }
                Op::Ne => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = if stack[*sp - 1] != stack[*sp] {
                        1.0
                    } else {
                        0.0
                    };
                    pc += 1;
                }
                Op::Lt => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = if stack[*sp - 1] < stack[*sp] {
                        1.0
                    } else {
                        0.0
                    };
                    pc += 1;
                }
                Op::Le => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = if stack[*sp - 1] <= stack[*sp] {
                        1.0
                    } else {
                        0.0
                    };
                    pc += 1;
                }
                Op::Gt => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = if stack[*sp - 1] > stack[*sp] {
                        1.0
                    } else {
                        0.0
                    };
                    pc += 1;
                }
                Op::Ge => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = if stack[*sp - 1] >= stack[*sp] {
                        1.0
                    } else {
                        0.0
                    };
                    pc += 1;
                }
                Op::And => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = ((stack[*sp - 1] as i64) & (stack[*sp] as i64)) as f64;
                    pc += 1;
                }
                Op::Or => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = ((stack[*sp - 1] as i64) | (stack[*sp] as i64)) as f64;
                    pc += 1;
                }
                Op::Xor => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    stack[*sp - 1] = ((stack[*sp - 1] as i64) ^ (stack[*sp] as i64)) as f64;
                    pc += 1;
                }
                Op::Not => {
                    if *sp == 0 { return; }
                    let v = stack[*sp - 1];
                    stack[*sp - 1] = if v == 0.0 {
                        1.0
                    } else if v == 1.0 {
                        0.0
                    } else {
                        (!(v as i64)) as f64
                    };
                    pc += 1;
                }
                Op::Bitshift => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let shift = stack[*sp] as i32;
                    let val = stack[*sp - 1] as i32;
                    let res = if shift >= 0 {
                        val.wrapping_shl(shift as u32)
                    } else {
                        ((val as u32).wrapping_shr((-shift) as u32)) as i32
                    };
                    stack[*sp - 1] = res as f64;
                    pc += 1;
                }
                Op::JumpIfFalse(target) => {
                    if *sp == 0 { return; }
                    *sp -= 1;
                    if stack[*sp] == 0.0 {
                        pc = target;
                    } else {
                        pc += 1;
                    }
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
                    if count >= 32 && *sp > 0 && *sp <= 16 {
                        self.exec_repeat_brent(
                            body_start,
                            body_end,
                            count,
                            guard_exit,
                            counter_mask,
                            params,
                            stack,
                            sp,
                        );
                    } else if guard_exit {
                        for _ in 0..count {
                            if !self.exec_guarded_iter(body_start, body_end, stack, sp) {
                                break;
                            }
                        }
                    } else {
                        for _ in 0..count {
                            self.exec_slice(body_start, body_end, params, stack, sp);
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
                        self.exec_slice(body_start, body_end, slice, stack, sp);
                    }
                    pc = body_end;
                }
            }
        }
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
        stack: &mut [f64; 128],
        sp: &mut usize,
    ) {
        const EXACT_INT_LIMIT: f64 = 4_503_599_627_370_496.0; // 2^52
        let entry_sp = *sp;

        // Convert relative-from-top `counter_mask` into absolute stack indices `0..entry_sp`.
        let mut is_counter = [false; 16];
        let mut has_counter = false;
        for s in 0..entry_sp {
            let rel = entry_sp - 1 - s;
            if rel < 16 && (counter_mask & (1u16 << rel)) != 0 {
                is_counter[s] = true;
                has_counter = true;
            }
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

        while i < count {
            if guard_exit {
                if !self.exec_guarded_iter(body_start, body_end, stack, sp) {
                    return;
                }
            } else {
                self.exec_slice(body_start, body_end, params, stack, sp);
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
                                        stack[s] += (skips as f64) * delta;
                                    }
                                }
                            }
                            i += skips * lam;
                            // Run the tiny `< lam` tail directly without further snapshots.
                            while i < count {
                                if guard_exit {
                                    if !self.exec_guarded_iter(body_start, body_end, stack, sp) {
                                        return;
                                    }
                                } else {
                                    self.exec_slice(body_start, body_end, params, stack, sp);
                                }
                                i += 1;
                            }
                            return;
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
    }

    /// Execute one iteration of a guard-exit `Repeat` block without recursive
    /// dispatch overhead. Returns `false` if the top-level guard jumped
    /// directly to `body_end`.
    #[inline(always)]
    fn exec_guarded_iter(
        &self,
        body_start: usize,
        body_end: usize,
        stack: &mut [f64; 128],
        sp: &mut usize,
    ) -> bool {
        let code = &self.code;
        let mut pc = body_start;
        let mut s = *sp;
        let mut passed_guard = false;
        while pc < body_end {
            match code[pc] {
                Op::Push(v) => {
                    if s >= stack.len() { *sp = s; return false; }
                    stack[s] = v;
                    s += 1;
                    pc += 1;
                }
                Op::Dup => {
                    if s == 0 || s >= stack.len() { *sp = s; return false; }
                    stack[s] = stack[s - 1];
                    s += 1;
                    pc += 1;
                }
                Op::Pop => {
                    if s == 0 { *sp = s; return false; }
                    s -= 1;
                    pc += 1;
                }
                Op::Exch => {
                    if s < 2 { *sp = s; return false; }
                    stack.swap(s - 1, s - 2);
                    pc += 1;
                }
                Op::Index => {
                    if s == 0 { *sp = s; return false; }
                    s -= 1;
                    let nf = stack[s];
                    if !nf.is_finite() || nf < 0.0 || (nf as usize) >= s { *sp = s; return false; }
                    let n = nf as usize;
                    stack[s] = stack[s - 1 - n];
                    s += 1;
                    pc += 1;
                }
                Op::Copy => {
                    if s == 0 { *sp = s; return false; }
                    s -= 1;
                    let nf = stack[s];
                    if !nf.is_finite() || nf < 0.0 { *sp = s; return false; }
                    let n = nf as usize;
                    if n > s || s + n > stack.len() { *sp = s; return false; }
                    let base = s - n;
                    for k in 0..n {
                        stack[s + k] = stack[base + k];
                    }
                    s += n;
                    pc += 1;
                }
                Op::Roll => {
                    if s < 2 { *sp = s; return false; }
                    s -= 2;
                    let nf = stack[s];
                    let jf = stack[s + 1];
                    if !nf.is_finite() || !jf.is_finite() || nf < 0.0 { *sp = s; return false; }
                    let n = nf as usize;
                    if n > s { *sp = s; return false; }
                    let j = jf as isize;
                    if n > 1 {
                        let base = s - n;
                        let shift = j.rem_euclid(n as isize) as usize;
                        if shift > 0 {
                            stack[base..s].rotate_right(shift);
                        }
                    }
                    pc += 1;
                }
                Op::Add => {
                    s -= 1;
                    stack[s - 1] += stack[s];
                    pc += 1;
                }
                Op::Sub => {
                    s -= 1;
                    stack[s - 1] -= stack[s];
                    pc += 1;
                }
                Op::Mul => {
                    s -= 1;
                    stack[s - 1] *= stack[s];
                    pc += 1;
                }
                Op::Div => {
                    s -= 1;
                    stack[s - 1] /= stack[s];
                    pc += 1;
                }
                Op::Sin => {
                    stack[s - 1] = stack[s - 1].to_radians().sin();
                    pc += 1;
                }
                Op::Cos => {
                    stack[s - 1] = stack[s - 1].to_radians().cos();
                    pc += 1;
                }
                Op::Lt => {
                    s -= 1;
                    stack[s - 1] = if stack[s - 1] < stack[s] { 1.0 } else { 0.0 };
                    pc += 1;
                }
                Op::Gt => {
                    s -= 1;
                    stack[s - 1] = if stack[s - 1] > stack[s] { 1.0 } else { 0.0 };
                    pc += 1;
                }
                Op::Le => {
                    s -= 1;
                    stack[s - 1] = if stack[s - 1] <= stack[s] { 1.0 } else { 0.0 };
                    pc += 1;
                }
                Op::Ge => {
                    s -= 1;
                    stack[s - 1] = if stack[s - 1] >= stack[s] { 1.0 } else { 0.0 };
                    pc += 1;
                }
                Op::JumpIfFalse(target) => {
                    s -= 1;
                    if stack[s] == 0.0 {
                        if !passed_guard && target == body_end {
                            *sp = s;
                            return false;
                        }
                        pc = target;
                    } else {
                        passed_guard = true;
                        pc += 1;
                    }
                }
                Op::Jump(target) => {
                    pc = target;
                }
                _ => {
                    *sp = s;
                    self.exec_slice(pc, pc + 1, &[], stack, sp);
                    s = *sp;
                    pc += 1;
                }
            }
        }
        *sp = s;
        true
    }

    /// 8-wide branchless SIMD-friendly lane execution.
    fn exec_slice_8(
        &self,
        start: usize,
        end: usize,
        params: &[f64],
        stack: &mut [[f64; 8]; 64],
        sp: &mut usize,
    ) {
        let code = &self.code;
        let mut pc = start;
        while pc < end {
            match code[pc] {
                Op::Push(v) => {
                    if *sp >= stack.len() { return; }
                    stack[*sp] = [v; 8];
                    *sp += 1;
                    pc += 1;
                }
                Op::PushParam(idx) => {
                    if *sp >= stack.len() || (idx as usize) >= params.len() { return; }
                    stack[*sp] = [params[idx as usize]; 8];
                    *sp += 1;
                    pc += 1;
                }
                Op::Dup => {
                    if *sp == 0 || *sp >= stack.len() { return; }
                    stack[*sp] = stack[*sp - 1];
                    *sp += 1;
                    pc += 1;
                }
                Op::Pop => {
                    if *sp == 0 { return; }
                    *sp -= 1;
                    pc += 1;
                }
                Op::Exch => {
                    if *sp < 2 { return; }
                    stack.swap(*sp - 1, *sp - 2);
                    pc += 1;
                }
                Op::Index => {
                    if *sp == 0 { return; }
                    *sp -= 1;
                    let nf = stack[*sp][0];
                    if !nf.is_finite() || nf < 0.0 || (nf as usize) >= *sp { return; }
                    let n = nf as usize;
                    stack[*sp] = stack[*sp - 1 - n];
                    *sp += 1;
                    pc += 1;
                }
                Op::Copy => {
                    if *sp == 0 { return; }
                    *sp -= 1;
                    let nf = stack[*sp][0];
                    if !nf.is_finite() || nf < 0.0 { return; }
                    let n = nf as usize;
                    if n > *sp || *sp + n > stack.len() { return; }
                    let base = *sp - n;
                    for k in 0..n {
                        stack[*sp + k] = stack[base + k];
                    }
                    *sp += n;
                    pc += 1;
                }
                Op::Roll => {
                    if *sp < 2 { return; }
                    *sp -= 2;
                    let nf = stack[*sp][0];
                    let jf = stack[*sp + 1][0];
                    if !nf.is_finite() || !jf.is_finite() || nf < 0.0 { return; }
                    let n = nf as usize;
                    if n > *sp { return; }
                    let j = jf as isize;
                    if n > 1 {
                        let base = *sp - n;
                        let shift = j.rem_euclid(n as isize) as usize;
                        if shift > 0 {
                            stack[base..*sp].rotate_right(shift);
                        }
                    }
                    pc += 1;
                }
                Op::Add => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let b = stack[*sp];
                    let a = &mut stack[*sp - 1];
                    for l in 0..8 {
                        a[l] += b[l];
                    }
                    pc += 1;
                }
                Op::Sub => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let b = stack[*sp];
                    let a = &mut stack[*sp - 1];
                    for l in 0..8 {
                        a[l] -= b[l];
                    }
                    pc += 1;
                }
                Op::Mul => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let b = stack[*sp];
                    let a = &mut stack[*sp - 1];
                    for l in 0..8 {
                        a[l] *= b[l];
                    }
                    pc += 1;
                }
                Op::Div => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let b = stack[*sp];
                    let a = &mut stack[*sp - 1];
                    for l in 0..8 {
                        a[l] /= b[l];
                    }
                    pc += 1;
                }
                Op::Idiv => {
                    if *sp < 2 { return; }
                    *sp -= 1;
                    let b = stack[*sp];
                    let a = &mut stack[*sp - 1];
                    for l in 0..8 {
                        let bi = b[l] as i64;
                        a[l] = if bi != 0 {
                            (a[l] as i64 / bi) as f64
                        } else {
                            0.0
                        };
                    }
                    pc += 1;
                }
                Op::Mod => {
                    *sp -= 1;
                    let b = stack[*sp];
                    let a = &mut stack[*sp - 1];
                    for l in 0..8 {
                        let bi = b[l] as i64;
                        a[l] = if bi != 0 {
                            (a[l] as i64 % bi) as f64
                        } else {
                            0.0
                        };
                    }
                    pc += 1;
                }
                Op::Abs => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = stack[*sp - 1][l].abs();
                    }
                    pc += 1;
                }
                Op::Neg => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = -stack[*sp - 1][l];
                    }
                    pc += 1;
                }
                Op::Sqrt => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = stack[*sp - 1][l].sqrt();
                    }
                    pc += 1;
                }
                Op::Sin => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = stack[*sp - 1][l].to_radians().sin();
                    }
                    pc += 1;
                }
                Op::Cos => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = stack[*sp - 1][l].to_radians().cos();
                    }
                    pc += 1;
                }
                Op::Floor => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = stack[*sp - 1][l].floor();
                    }
                    pc += 1;
                }
                Op::Ceiling => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = stack[*sp - 1][l].ceil();
                    }
                    pc += 1;
                }
                Op::Round => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = (stack[*sp - 1][l] + 0.5).floor();
                    }
                    pc += 1;
                }
                Op::Truncate | Op::Cvi => {
                    for l in 0..8 {
                        stack[*sp - 1][l] = stack[*sp - 1][l].trunc();
                    }
                    pc += 1;
                }
                Op::Cvr => {
                    pc += 1;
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
                    if let Some(plan) = &self.int_plans[table_id] {
                        if *sp == plan.init_sp && exec_int_loop_plan_8(plan, stack) {
                            pc = body_end;
                            continue;
                        }
                    }
                    let stride = params_per_iter as usize;
                    let table = &self.param_tables[table_id];
                    for iter in 0..count as usize {
                        let slice = &table[iter * stride..(iter + 1) * stride];
                        self.exec_slice_8(body_start, body_end, slice, stack, sp);
                    }
                    pc = body_end;
                }
                // Rare ops in branchless batch: fall back per-lane cleanly.
                _ => {
                    let mut single_stack = [0.0f64; 128];
                    let old_sp = *sp;
                    let mut new_sp = old_sp;
                    for l in 0..8 {
                        for k in 0..old_sp {
                            single_stack[k] = stack[k][l];
                        }
                        let mut lsp = old_sp;
                        self.exec_slice(pc, pc + 1, params, &mut single_stack, &mut lsp);
                        new_sp = lsp;
                        for k in 0..lsp {
                            stack[k][l] = single_stack[k];
                        }
                    }
                    *sp = new_sp;
                    pc += 1;
                }
            }
        }
    }
}

/// Static register-allocated integer micro-op for branchless `RepeatParam` loops.
/// Eliminates all stack-pointer arithmetic and replaces constant-divisor `Mod`
/// with a division-free multiply-shift reduction so LLVM can auto-vectorize
/// across 8 lanes simultaneously.
#[derive(Debug, Clone, Copy)]
enum IntMicroOp {
    /// `dst = a + b`
    Add { dst: u8, a: u8, b: u8 },
    /// `dst = a + param[pidx]`
    AddParam { dst: u8, a: u8, pidx: u16 },
    /// `dst = a + imm`
    AddImm { dst: u8, a: u8, imm: i64 },
    /// `dst = a - b`
    Sub { dst: u8, a: u8, b: u8 },
    /// `dst = a * b`
    Mul { dst: u8, a: u8, b: u8 },
    /// `dst = a * imm`
    MulImm { dst: u8, a: u8, imm: i64 },
    /// `dst = a % d` using Barrett multiply-shift (exact for `0 <= a < 2^31`, falls back to `%` if negative/large)
    ModConst { dst: u8, a: u8, d: u64, recip: u64 },
    /// `dst = a % b`
    Mod { dst: u8, a: u8, b: u8 },
    /// `dst = a / b`
    Idiv { dst: u8, a: u8, b: u8 },
    /// `dst = |a|`
    Abs { dst: u8, a: u8 },
    /// `dst = -a`
    Neg { dst: u8, a: u8 },
    /// `dst = imm`
    LoadImm { dst: u8, imm: i64 },
    /// `dst = param[pidx]`
    LoadParam { dst: u8, pidx: u16 },
    /// `dst = src`
    Mov { dst: u8, src: u8 },
}

fn is_exact_int(v: f64) -> bool {
    v.is_finite() && v.fract() == 0.0 && v.abs() < (1i64 << 52) as f64
}

fn compile_int_micro_ops(body: &[Op], init_sp: usize) -> Option<Vec<IntMicroOp>> {
    // Compile the stack body into static register micro-ops once!
    // Virtual stack maps stack positions to register IDs (0..32).
    #[derive(Clone, Copy)]
    enum SymVal {
        Reg(u8),
        Imm(i64),
        Param(u16),
    }

    let mut vstack: Vec<SymVal> = (0..init_sp as u8).map(SymVal::Reg).collect();
    let mut next_reg = init_sp as u8;
    let mut micro: Vec<IntMicroOp> = Vec::with_capacity(body.len());

    let materialize = |sv: SymVal, next_reg: &mut u8, micro: &mut Vec<IntMicroOp>| -> Option<u8> {
        match sv {
            SymVal::Reg(r) => Some(r),
            SymVal::Imm(imm) => {
                if *next_reg >= 32 {
                    return None;
                }
                let r = *next_reg;
                *next_reg += 1;
                micro.push(IntMicroOp::LoadImm { dst: r, imm });
                Some(r)
            }
            SymVal::Param(pidx) => {
                if *next_reg >= 32 {
                    return None;
                }
                let r = *next_reg;
                *next_reg += 1;
                micro.push(IntMicroOp::LoadParam { dst: r, pidx });
                Some(r)
            }
        }
    };

    for op in body {
        match *op {
            Op::Push(v) => vstack.push(SymVal::Imm(v as i64)),
            Op::PushParam(pidx) => vstack.push(SymVal::Param(pidx)),
            Op::Dup => {
                let top = *vstack.last()?;
                vstack.push(top);
            }
            Op::Pop => {
                vstack.pop()?;
            }
            Op::Exch => {
                let len = vstack.len();
                if len < 2 {
                    return None;
                }
                vstack.swap(len - 1, len - 2);
            }
            Op::Index => {
                let SymVal::Imm(n) = vstack.pop()? else {
                    return None;
                };
                if n < 0 || (n as usize) >= vstack.len() {
                    return None;
                }
                let idx = vstack.len() - 1 - n as usize;
                let v = vstack[idx];
                vstack.push(v);
            }
            Op::Roll => {
                let (Some(SymVal::Imm(j)), Some(SymVal::Imm(n))) = (vstack.pop(), vstack.pop())
                else {
                    return None;
                };
                if n < 0 || (n as usize) > vstack.len() {
                    return None;
                }
                let nu = n as usize;
                if nu > 1 {
                    let base = vstack.len() - nu;
                    let shift = (j as isize).rem_euclid(nu as isize) as usize;
                    vstack[base..].rotate_right(shift);
                }
            }
            Op::Add => {
                let (Some(b), Some(a)) = (vstack.pop(), vstack.pop()) else {
                    return None;
                };
                if next_reg >= 32 {
                    return None;
                }
                match (a, b) {
                    (SymVal::Imm(x), SymVal::Imm(y)) => vstack.push(SymVal::Imm(x.wrapping_add(y))),
                    (a_sv, SymVal::Param(pidx)) | (SymVal::Param(pidx), a_sv) => {
                        let ra = materialize(a_sv, &mut next_reg, &mut micro)?;
                        let dst = next_reg;
                        next_reg += 1;
                        micro.push(IntMicroOp::AddParam { dst, a: ra, pidx });
                        vstack.push(SymVal::Reg(dst));
                    }
                    (a_sv, SymVal::Imm(imm)) | (SymVal::Imm(imm), a_sv) => {
                        let ra = materialize(a_sv, &mut next_reg, &mut micro)?;
                        let dst = next_reg;
                        next_reg += 1;
                        micro.push(IntMicroOp::AddImm { dst, a: ra, imm });
                        vstack.push(SymVal::Reg(dst));
                    }
                    (a_sv, b_sv) => {
                        let ra = materialize(a_sv, &mut next_reg, &mut micro)?;
                        let rb = materialize(b_sv, &mut next_reg, &mut micro)?;
                        let dst = next_reg;
                        next_reg += 1;
                        micro.push(IntMicroOp::Add { dst, a: ra, b: rb });
                        vstack.push(SymVal::Reg(dst));
                    }
                }
            }
            Op::Sub => {
                let (Some(b), Some(a)) = (vstack.pop(), vstack.pop()) else {
                    return None;
                };
                let ra = materialize(a, &mut next_reg, &mut micro)?;
                let rb = materialize(b, &mut next_reg, &mut micro)?;
                if next_reg >= 32 {
                    return None;
                }
                let dst = next_reg;
                next_reg += 1;
                micro.push(IntMicroOp::Sub { dst, a: ra, b: rb });
                vstack.push(SymVal::Reg(dst));
            }
            Op::Mul => {
                let (Some(b), Some(a)) = (vstack.pop(), vstack.pop()) else {
                    return None;
                };
                if next_reg >= 32 {
                    return None;
                }
                match (a, b) {
                    (SymVal::Imm(x), SymVal::Imm(y)) => vstack.push(SymVal::Imm(x.wrapping_mul(y))),
                    (a_sv, SymVal::Imm(imm)) | (SymVal::Imm(imm), a_sv) => {
                        let ra = materialize(a_sv, &mut next_reg, &mut micro)?;
                        let dst = next_reg;
                        next_reg += 1;
                        micro.push(IntMicroOp::MulImm { dst, a: ra, imm });
                        vstack.push(SymVal::Reg(dst));
                    }
                    (a_sv, b_sv) => {
                        let ra = materialize(a_sv, &mut next_reg, &mut micro)?;
                        let rb = materialize(b_sv, &mut next_reg, &mut micro)?;
                        let dst = next_reg;
                        next_reg += 1;
                        micro.push(IntMicroOp::Mul { dst, a: ra, b: rb });
                        vstack.push(SymVal::Reg(dst));
                    }
                }
            }
            Op::Mod => {
                let (Some(b), Some(a)) = (vstack.pop(), vstack.pop()) else {
                    return None;
                };
                let ra = materialize(a, &mut next_reg, &mut micro)?;
                if next_reg >= 32 {
                    return None;
                }
                let dst = next_reg;
                next_reg += 1;
                if let SymVal::Imm(d) = b {
                    if d > 1 && d < (1i64 << 31) {
                        let du = d as u64;
                        let recip = (1u64 << 32) / du;
                        micro.push(IntMicroOp::ModConst {
                            dst,
                            a: ra,
                            d: du,
                            recip,
                        });
                        vstack.push(SymVal::Reg(dst));
                        continue;
                    }
                }
                let rb = materialize(b, &mut next_reg, &mut micro)?;
                micro.push(IntMicroOp::Mod { dst, a: ra, b: rb });
                vstack.push(SymVal::Reg(dst));
            }
            Op::Idiv => {
                let (Some(b), Some(a)) = (vstack.pop(), vstack.pop()) else {
                    return None;
                };
                let ra = materialize(a, &mut next_reg, &mut micro)?;
                let rb = materialize(b, &mut next_reg, &mut micro)?;
                if next_reg >= 32 {
                    return None;
                }
                let dst = next_reg;
                next_reg += 1;
                micro.push(IntMicroOp::Idiv { dst, a: ra, b: rb });
                vstack.push(SymVal::Reg(dst));
            }
            Op::Abs => {
                let a = vstack.pop()?;
                let ra = materialize(a, &mut next_reg, &mut micro)?;
                if next_reg >= 32 {
                    return None;
                }
                let dst = next_reg;
                next_reg += 1;
                micro.push(IntMicroOp::Abs { dst, a: ra });
                vstack.push(SymVal::Reg(dst));
            }
            Op::Neg => {
                let a = vstack.pop()?;
                let ra = materialize(a, &mut next_reg, &mut micro)?;
                if next_reg >= 32 {
                    return None;
                }
                let dst = next_reg;
                next_reg += 1;
                micro.push(IntMicroOp::Neg { dst, a: ra });
                vstack.push(SymVal::Reg(dst));
            }
            Op::Cvi | Op::Cvr => {}
            _ => return None,
        }
    }

    if vstack.len() != init_sp {
        return None;
    }

    let mut out_regs = [0u8; 16];
    for (slot, &sv) in vstack.iter().enumerate() {
        out_regs[slot] = materialize(sv, &mut next_reg, &mut micro)?;
    }

    let mut temps = [0u8; 16];
    for slot in 0..init_sp {
        if out_regs[slot] < init_sp as u8 && out_regs[slot] != slot as u8 {
            if next_reg >= 32 {
                return None;
            }
            let tmp = next_reg;
            next_reg += 1;
            micro.push(IntMicroOp::Mov {
                dst: tmp,
                src: out_regs[slot],
            });
            temps[slot] = tmp;
        } else {
            temps[slot] = out_regs[slot];
        }
    }
    for slot in 0..init_sp {
        if temps[slot] != slot as u8 {
            micro.push(IntMicroOp::Mov {
                dst: slot as u8,
                src: temps[slot],
            });
        }
    }

    Some(micro)
}

fn static_stack_delta(op: &Op, sp: usize) -> Option<usize> {
    match op {
        Op::Push(_) | Op::PushParam(_) | Op::Dup => Some(sp + 1),
        Op::Pop => sp.checked_sub(1),
        Op::Exch
        | Op::Abs
        | Op::Neg
        | Op::Sqrt
        | Op::Sin
        | Op::Cos
        | Op::Ln
        | Op::Log
        | Op::Floor
        | Op::Ceiling
        | Op::Round
        | Op::Truncate
        | Op::Cvi
        | Op::Cvr
        | Op::Not => Some(sp),
        Op::Add
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::Idiv
        | Op::Mod
        | Op::Atan
        | Op::Exp
        | Op::Eq
        | Op::Ne
        | Op::Lt
        | Op::Le
        | Op::Gt
        | Op::Ge
        | Op::And
        | Op::Or
        | Op::Xor
        | Op::Bitshift => sp.checked_sub(1),
        Op::Roll => sp.checked_sub(2),
        Op::Index => Some(sp),
        _ => None,
    }
}

fn build_int_loop_plan(
    body: &[Op],
    init_sp: usize,
    count: usize,
    stride: usize,
    table: &[f64],
) -> Option<IntLoopPlan> {
    if count < 16 || init_sp == 0 || init_sp > 16 || body.len() > 64 {
        return None;
    }
    for op in body {
        match op {
            Op::Push(v) if is_exact_int(*v) => {}
            Op::PushParam(_)
            | Op::Dup
            | Op::Pop
            | Op::Exch
            | Op::Index
            | Op::Roll
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Mod
            | Op::Idiv
            | Op::Abs
            | Op::Neg
            | Op::Cvi
            | Op::Cvr => {}
            _ => return None,
        }
    }
    let mut int_table = Vec::with_capacity(table.len());
    for &x in table {
        if !is_exact_int(x) {
            return None;
        }
        int_table.push(x as i64);
    }
    let micro = compile_int_micro_ops(body, init_sp)?;
    Some(IntLoopPlan {
        init_sp,
        stride,
        count,
        micro,
        int_table,
    })
}

fn exec_int_loop_plan_8(plan: &IntLoopPlan, stack: &mut [[f64; 8]; 64]) -> bool {
    let init_sp = plan.init_sp;
    for slot in stack.iter().take(init_sp) {
        if slot.iter().any(|&v| !is_exact_int(v)) {
            return false;
        }
    }

    let mut regs = [[0i64; 8]; 32];
    for r in 0..init_sp {
        for l in 0..8 {
            regs[r][l] = stack[r][l] as i64;
        }
    }

    let stride = plan.stride;
    let int_table = &plan.int_table;
    let micro = &plan.micro;

    // Tight zero-allocation register-based inner loop over all `count` iterations!
    for iter in 0..plan.count {
        let pbase = iter * stride;
        for &mop in micro {
            match mop {
                IntMicroOp::Add { dst, a, b } => {
                    let va = regs[a as usize];
                    let vb = regs[b as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = va[l].wrapping_add(vb[l]);
                    }
                }
                IntMicroOp::AddParam { dst, a, pidx } => {
                    let k = int_table[pbase + pidx as usize];
                    let va = regs[a as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = va[l].wrapping_add(k);
                    }
                }
                IntMicroOp::AddImm { dst, a, imm } => {
                    let va = regs[a as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = va[l].wrapping_add(imm);
                    }
                }
                IntMicroOp::Sub { dst, a, b } => {
                    let va = regs[a as usize];
                    let vb = regs[b as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = va[l].wrapping_sub(vb[l]);
                    }
                }
                IntMicroOp::Mul { dst, a, b } => {
                    let va = regs[a as usize];
                    let vb = regs[b as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = va[l].wrapping_mul(vb[l]);
                    }
                }
                IntMicroOp::MulImm { dst, a, imm } => {
                    let va = regs[a as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = va[l].wrapping_mul(imm);
                    }
                }
                IntMicroOp::ModConst { dst, a, d, recip } => {
                    let va = regs[a as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        let x = va[l];
                        if x >= 0 && (x as u64) < (1u64 << 31) {
                            let xu = x as u64;
                            let q = (xu.wrapping_mul(recip)) >> 32;
                            let mut rem = xu.wrapping_sub(q.wrapping_mul(d));
                            if rem >= d {
                                rem -= d;
                            }
                            out[l] = rem as i64;
                        } else {
                            out[l] = x % (d as i64);
                        }
                    }
                }
                IntMicroOp::Mod { dst, a, b } => {
                    let va = regs[a as usize];
                    let vb = regs[b as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = if vb[l] != 0 { va[l] % vb[l] } else { 0 };
                    }
                }
                IntMicroOp::Idiv { dst, a, b } => {
                    let va = regs[a as usize];
                    let vb = regs[b as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = if vb[l] != 0 { va[l] / vb[l] } else { 0 };
                    }
                }
                IntMicroOp::Abs { dst, a } => {
                    let va = regs[a as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = va[l].abs();
                    }
                }
                IntMicroOp::Neg { dst, a } => {
                    let va = regs[a as usize];
                    let out = &mut regs[dst as usize];
                    for l in 0..8 {
                        out[l] = -va[l];
                    }
                }
                IntMicroOp::LoadImm { dst, imm } => {
                    regs[dst as usize] = [imm; 8];
                }
                IntMicroOp::LoadParam { dst, pidx } => {
                    regs[dst as usize] = [int_table[pbase + pidx as usize]; 8];
                }
                IntMicroOp::Mov { dst, src } => {
                    regs[dst as usize] = regs[src as usize];
                }
            }
        }
    }

    for r in 0..init_sp {
        for l in 0..8 {
            stack[r][l] = regs[r][l] as f64;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let f2 = CompiledPsFn::compile(
            b"{ pop pop pop 99 index }",
            vec![0.0, 1.0],
            vec![0.0, 1.0],
        )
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
}
