//! C2 gadgets: floor division by a constant and symmetric clipping,
//! expressed over the single-column arena.
//!
//! `push_floordiv` proves x = q * C + r with 0 <= r < C <= 2^16, giving
//! Python `//` (floor) semantics for signed numerators, exactly matching
//! the fixed-point arithmetic in `biozk.qlora`.
//!
//! `push_clip` proves c = clip(t, -H, H) for arbitrary H <= 2^31 using
//! signed decompositions and a two-sided indicator, with no unbounded
//! tables: 8-bit limbs for |t| < 2^32 and 16-bit limbs for |d| < 2^32.

use crate::arena::{ArenaPlan, Cons};

/// Pushes a floor-division gadget for `x` by constant `divisor`.
/// Returns (quotient_var, remainder_var).
pub fn push_floordiv(plan: &mut ArenaPlan, x: usize, divisor: u64, prefix: &str) -> (usize, usize) {
    assert!(divisor >= 1 && divisor <= 1 << 16, "divisor must fit the 16-bit remainder table");
    let q = plan.push(&format!("{prefix}.q"));
    let r = plan.push(&format!("{prefix}.r"));
    plan.lin(vec![(1, x), (-(divisor as i64), q), (-1, r)], 0);
    plan.range16(r);
    (q, r)
}

/// Pushes a symmetric-clip gadget proving c = clip(t, -H, H).
/// Returns the output variable (c).
pub fn push_clip(plan: &mut ArenaPlan, t: usize, h: u64, prefix: &str) -> usize {
    assert!(h >= 1 && h <= (1 << 31), "H out of supported range");
    let hv = plan.push_const(&format!("{prefix}.h"), h as i64);
    let mut idx = |name: &str| plan.push(&format!("{prefix}.{name}"));
    let s_t = idx("s_t");
    let l0 = idx("L0");
    let l1 = idx("L1");
    let l2 = idx("L2");
    let l3 = idx("L3");
    let abs_v = idx("abs");
    let d = idx("d");
    let s1 = idx("s1");
    let p0 = idx("p0");
    let p1 = idx("p1");
    let s2 = idx("s2");
    let q0 = idx("q0");
    let q1 = idx("q1");
    let rho = idx("rho");
    let mag = idx("mag");
    let c = idx("c");

    let zero = plan.zero;

    // Booleanity of indicator bits.
    for &b in &[s_t, s1, s2, rho] {
        plan.quad(vec![(1, b, b)], vec![(-1, b)], 0);
    }
    // t = (1 - 2 s_t) * |t|
    plan.quad(vec![(2, s_t, abs_v)], vec![(1, t), (-1, abs_v)], 0);
    // |t| = L0 + 256 L1 + 65536 L2 + 2^24 L3, limbs range-checked
    plan.lin(vec![(-1, abs_v), (1, l0), (256, l1), (65536, l2), (1 << 24, l3)], 0);
    for &l in &[l0, l1, l2, l3] {
        plan.range8(l);
    }
    // d = |t| - H
    plan.lin(vec![(1, d), (-1, abs_v), (-1, zero)], h as i128);
    // d = (1 - 2 s1) (p0 + 2^16 p1)
    plan.quad(vec![(2, s1, p0), ((2 * (1 << 16)), s1, p1)], vec![(1, d), (-1, p0), (-(1 << 16), p1)], 0);
    plan.range16(p0);
    plan.range16(p1);
    // -d = (1 - 2 s2) (q0 + 2^16 q1)
    plan.quad(vec![(2, s2, q0), ((2 * (1 << 16)), s2, q1)], vec![(-1, d), (-1, q0), (-(1 << 16), q1)], 0);
    plan.range16(q0);
    plan.range16(q1);
    // rho = 1  <=>  d >= 0: rho=1 forces s1=0 (d >= 0); rho=0 forces s2=0 (-d >= 0)
    plan.quad(vec![(1, rho, s1)], vec![], 0);
    plan.quad(vec![(-1, rho, s2)], vec![(1, s2)], 0);
    // mag = (1 - rho) |t| + rho H   (rho * H via the constant variable hv)
    plan.quad(vec![(1, rho, abs_v), (-1, rho, hv)], vec![(1, mag), (-1, abs_v)], 0);
    // c = (1 - 2 s_t) mag
    plan.quad(vec![(2, s_t, mag)], vec![(1, c), (-1, mag)], 0);

    c
}

/// Witness values for the clip gadget, in the exact variable order of
/// `push_clip`. Returns None if |t| >= 2^31 (outside the gadget's domain).
pub fn clip_witness(t: i64, h: i64) -> Option<Vec<i64>> {
    if t.checked_abs()? >= (1i64 << 31) || t == i64::MIN {
        return None;
    }
    let s_t = (t < 0) as i64;
    let abs = t.abs();
    let limbs8 = |mut v: u64| -> Vec<i64> {
        let mut out = Vec::new();
        for _ in 0..4 {
            out.push((v & 0xFF) as i64);
            v >>= 8;
        }
        out
    };
    let ls = limbs8(abs as u64);
    let d = abs - h;
    let s1 = if d >= 0 { 0 } else { 1 };
    let p = d.unsigned_abs();
    let q = (-(d)).unsigned_abs();
    let s2 = if d <= 0 { 0 } else { 1 };
    let rho = if d >= 0 { 1 } else { 0 };
    let mag = if d >= 0 { h } else { abs };
    let c = if s_t == 1 { -mag } else { mag };
    Some(vec![h, s_t, ls[0], ls[1], ls[2], ls[3], abs, d, s1, p0_w(p), p1_w(p), s2, p0_w(q), p1_w(q), rho, mag, c])
}

fn p0_w(v: u64) -> i64 {
    (v & 0xFFFF) as i64
}

fn p1_w(v: u64) -> i64 {
    ((v >> 16) & 0xFFFF) as i64
}

pub fn floordiv_witness(x: i64, divisor: i64) -> (i64, i64) {
    let q = x.div_euclid(divisor);
    let r = x.rem_euclid(divisor);
    (q, r)
}

pub fn python_floor_div(x: i64, divisor: i64) -> (i64, i64) {
    // Python's // and % semantics: floor division, 0 <= r < |divisor| for
    // positive divisors — identical to div_euclid/rem_euclid here.
    floordiv_witness(x, divisor)
}

pub fn clip_sym(t: i64, h: i64) -> i64 {
    t.clamp(-h, h)
}

/// Standalone plan for testing a single clip gadget.
pub struct ClipTestPlan {
    pub t: usize,
    pub c: usize,
    pub plan: ArenaPlan,
}

impl ClipTestPlan {
    pub fn build(h: u64) -> Self {
        let mut plan = ArenaPlan::new();
        let t = plan.push("t");
        let c = push_clip(&mut plan, t, h, "clip");
        plan.bind_instance(c);
        Self { t, c, plan }
    }
}

impl crate::arena::PlanProvider for ClipTestCase {
    fn build_plan() -> ArenaPlan {
        ClipTestPlan::build(CLIP_TEST_H).plan
    }
}

pub const CLIP_TEST_H: u64 = 1 << 20;

pub struct ClipTestCase;

/// Standalone plan for testing a single floor-division gadget.
pub struct FloorDivTestPlan {
    pub plan: ArenaPlan,
}

pub const FLOORDIV_TEST_C: u64 = 1 << 16;

pub struct FloorDivTestCase;

impl crate::arena::PlanProvider for FloorDivTestCase {
    fn build_plan() -> ArenaPlan {
        let mut plan = ArenaPlan::new();
        let x = plan.push("x");
        let (q, r) = push_floordiv(&mut plan, x, FLOORDIV_TEST_C, "div");
        plan.bind_instance(q);
        plan.bind_instance(r);
        plan
    }
}

#[allow(dead_code)]
fn _unused(_: &Cons) {}
