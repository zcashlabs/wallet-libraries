//! The public hint, computed exactly but batched across columns.
//!
//! [`crate::native::hint`] is the definition: `H = A * D`, one exact lifted
//! negacyclic product per mask block and column, reduced modulo `q`. It runs
//! each column alone through Reinspiring's lifted products, whose constant-time
//! scalar NTT over 42-bit primes is built for secret operands. A recent
//! worker rebuilds its tail hints at every publication, and nothing in a hint
//! is secret: the masks are expanded from published seeds and the plaintext
//! is the server's own table, both of which a client may reproduce or learn.
//! Timing here can reveal nothing a client does not already have. The output
//! is the reference's integers, so the published masks, their epoch and every
//! binding over them are unchanged.
//!
//! [`hint`] computes the same integers through three 30-bit NTT primes. One
//! transform runs over a tile of columns at once, so every butterfly applies a
//! single twiddle across contiguous SIMD lanes via [`zakura_simd`]. The integer
//! sum is reconstructed whole by Garner CRT in SIMD registers and only then
//! reduced modulo `q`. A shape whose bound exceeds that capacity is handed to
//! the reference ([`path`]).
//!
//! # Provenance
//!
//! Nothing here has been externally audited. The pieces are textbook:
//! - the transforms follow Algorithms 1 (Cooley–Tukey, standard order in,
//!   bit-reversed out) and 2 (Gentleman–Sande, bit-reversed in, standard out)
//!   of Longa and Naehrig, "Speeding up the Number Theoretic Transform for
//!   Faster Ideal Lattice-Based Cryptography", CANS 2016 (ePrint 2016/504),
//!   with powers of a primitive `2D`-th root merged into the twiddles;
//! - multiplication by a fixed twiddle is Shoup's precomputed-quotient method,
//!   as analysed in D. Harvey, "Faster arithmetic for number-theoretic
//!   transforms", J. Symbolic Computation 60 (2014);
//! - reconstruction is Garner's mixed-radix CRT (Knuth, TAOCP vol. 2, 4.3.2).
//!
//! Spiral's NTT, which the reference uses, transforms one polynomial at a time
//! over its own 42-bit moduli; batching lanes is the entire saving, so it is
//! not reused. The reference stays the definition: it is the fallback and the
//! oracle of the tests, beside fixed known-answer vectors computed without any
//! NTT or CRT by `testdata/batched_hint_kat.py`.
//!
//! # Derivation
//!
//! Notation: `D = 2^11`, `q = 2^54`, primes `p_i < 2^30` with
//! `p_i = 1 (mod 2D)`, `P = p_0 p_1 p_2 > 2^89.99`. Mask block `b` is `m_b`,
//! the column's block `b` is `x_b`, coefficients `u16`.
//!
//! 1. **Roots.** `psi = g^((p-1)/2D)` for the first `g` with `psi^D = -1`.
//!    Its order divides `2D = 2^12` but not `D` (else `psi^D = 1`), so it is
//!    exactly `2D`. Such `g` exists because the multiplicative group is cyclic
//!    and `2D | p - 1`; the search is checked, not assumed.
//! 2. **Evaluation order.** With `forward[k] = psi^brv(k)` (11-bit reversal),
//!    Algorithm 1 leaves `A(psi^(2 brv(k) + 1))` at index `k`: the polynomial
//!    evaluated at the `D` odd powers of `psi`, the roots of `X^D + 1`. So
//!    pointwise products are products modulo `X^D + 1`, i.e. negacyclic.
//!    Algorithm 2 with `psi^-1` inverts it up to the factor `D`, which is
//!    folded into each mask transform once (`D^-1 mod p`). Both are linear,
//!    so one inverse transform of the summed products gives
//!    `sum_b m_b * x_b mod (X^D + 1, p)`. Tests check the evaluation order
//!    by Horner and the exact inverse.
//! 3. **Residue ranges.** Every stored residue is canonical, in `[0, p)`.
//!    `add` forms `a + b < 2p < 2^31`; `sub` forms `a + p - b < 2p`; both
//!    subtract `p` once via `min(s, s - p)` (wrapping, so `s < p` keeps `s`).
//!    Shoup: with `w < p`, `w' = floor(w 2^32 / p)`, any `x < 2^32` and
//!    `e = floor(x w' / 2^32)`, `w 2^32 / p - 1 < w' <= w 2^32 / p` gives
//!    `x w / p - x / 2^32 - 1 < e <= x w / p`, so `r = x w - e p` lies in
//!    `[0, p (1 + x / 2^32)) ⊂ [0, 2p)`. As `2p < 2^32`,
//!    computing `r` modulo `2^32` with wrapping arithmetic is exact, and one
//!    conditional subtraction makes it canonical. Inputs: `u16` data and
//!    `centered(m) mod p` mask coefficients are both below `p`.
//! 4. **Signed bound.** Lift each mask coefficient to its centered value
//!    `c in (-q/2, q/2]`, congruent to it modulo `q`. Each output coefficient
//!    of the integer product is a signed sum of `D` terms `c x` per block, so
//!    `|S| <= D * 65535 * sum_b max |c_b| = B`. This is the bound
//!    `prepare_public_dot` checks in the reference.
//! 5. **CRT.** Garner yields the unique `X in [0, P)` with `X = S (mod p_i)`.
//!    Because `p_0 < 2 p_2 < 2 p_1`, `r_0 mod p_1` and `r_0 mod p_2` each need
//!    one conditional subtraction, and `low mod p_2 = (r_0 + (p_0 mod p_2) v_1) mod p_2`
//!    uses Shoup multiplication, keeping `v_1` and `v_2` entirely in 32-bit
//!    SIMD lanes with no division. Because all three primes are odd,
//!    `floor(P/2) = (P - 1)/2` has exact mixed-radix digits `(p_0/2, p_1/2, p_2/2)`,
//!    so `X > P/2` holds iff `v_2 > p_2/2` or (`v_2 == p_2/2` and
//!    `r_0 + p_0 v_1 > p_0/2 + p_0 (p_1/2)`). If `2B < P` then `B <= floor(P/2)`,
//!    so `S >= 0` gives `X = S <= P/2` and `S < 0` gives `X = P + S > P/2`:
//!    mapping `X > P/2` to `X - P` recovers `S` modulo `q = 2^54` in 64-bit
//!    SIMD lanes without 128-bit arithmetic.
//! 6. **Modulo `q`.** `S` is congruent modulo `q` to the reference's result,
//!    since lifting changes each coefficient by a multiple of `q`. With
//!    `q = 2^54`, the two's-complement `u64` of `S` masked by `q - 1` is
//!    `S mod q` in `[0, q)`, the reference's canonical output.
//!
//! The capacity `2B < P` holds for decoupled-2k-8k (`B < 2^83`) and every registry
//! geometry (at most 32 blocks, `B < 2^86`); it fails from 512 blocks of
//! extreme masks.

use crate::native::{D, Q};
use rayon::prelude::*;
use std::marker::PhantomData;
use std::sync::OnceLock;
use zakura_simd::{Operation, Simd};

const LOG_D: u32 = D.trailing_zeros();
/// NTT-friendly primes below 2^30, each 1 modulo 2D. Their product is just
/// under 2^90.
const PRIMES: [u32; 3] = [1_073_692_673, 1_073_668_097, 1_073_655_809];
/// Columns transformed together. Divisible by every `Simd::U32_LANES` (2, 4, 8, 16).
const LANES: usize = 32;
/// The largest plaintext coefficient: a u16. Byte columns are bounded by it
/// too, so the capacity check covers both.
const DATA_BOUND: u128 = u16::MAX as u128;

const _: () = {
    assert!(D.is_power_of_two());
    assert!(LANES.is_power_of_two() && LANES >= 16);
    assert!(PRIMES[0] < (1 << 30) && PRIMES[1] < (1 << 30) && PRIMES[2] < (1 << 30));
    assert!(PRIMES[0] % 2 == 1 && PRIMES[1] % 2 == 1 && PRIMES[2] % 2 == 1);
    // Single-subtraction reduction r0 mod p1 and r0 mod p2 relies on p0 < 2*p1 and p0 < 2*p2.
    assert!(PRIMES[0] < 2 * PRIMES[1] && PRIMES[0] < 2 * PRIMES[2]);
};

/// One prime's transform tables: Shoup pairs of the bit-reversed powers of a
/// primitive `2D`-th root and of its inverse.
struct Prime {
    p: u32,
    forward: Vec<(u32, u32)>,
    inverse: Vec<(u32, u32)>,
    /// `D^-1` modulo `p`.
    d_inverse: u32,
}

fn pow_mod(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut out = 1u64;
    base %= p;
    while exp > 0 {
        if exp & 1 == 1 {
            out = out * base % p;
        }
        base = base * base % p;
        exp >>= 1;
    }
    out
}

fn shoup(w: u32, p: u32) -> (u32, u32) {
    // w < p < 2^30, so (w << 32) / p < 2^32 fits in u32.
    (w, ((u64::from(w) << 32) / u64::from(p)) as u32)
}

impl Prime {
    fn new(p: u32) -> Self {
        let p64 = u64::from(p);
        let order = 2 * D as u64;
        assert_eq!((p64 - 1) % order, 0, "prime is 1 mod 2D");
        // A primitive 2D-th root: psi^D = -1.
        let psi = (2..p64)
            .map(|g| pow_mod(g, (p64 - 1) / order, p64))
            .find(|&psi| pow_mod(psi, D as u64, p64) == p64 - 1)
            .expect("a primitive 2D-th root exists");
        let psi_inverse = pow_mod(psi, p64 - 2, p64);
        let reverse = |k: usize| (k.reverse_bits() >> (usize::BITS - LOG_D)) as u64;
        let table = |root: u64| -> Vec<(u32, u32)> {
            (0..D)
                .map(|k| {
                    // pow_mod returns a residue in [0, p), and p < 2^30 fits in u32.
                    shoup(pow_mod(root, reverse(k), p64) as u32, p)
                })
                .collect()
        };
        Self {
            p,
            forward: table(psi),
            inverse: table(psi_inverse),
            // pow_mod returns a residue in [0, p), and p < 2^30 fits in u32.
            d_inverse: pow_mod(D as u64, p64 - 2, p64) as u32,
        }
    }
}

fn primes() -> &'static [Prime; 3] {
    static TABLES: OnceLock<[Prime; 3]> = OnceLock::new();
    TABLES.get_or_init(|| PRIMES.map(Prime::new))
}

/// Lane-wise `x * w mod p` for `x < 2^32`, `w < p < 2^30`, with `ws = floor(w 2^32 / p)`.
#[inline(always)]
fn mul_vec<S: Simd>(simd: S, x: S::U32, w: S::U32, ws: S::U32, p: S::U32) -> S::U32 {
    let estimate = simd.u32_mul_high(x, ws);
    let r = simd.u32_sub(simd.u32_mul(x, w), simd.u32_mul(estimate, p));
    simd.u32_min(r, simd.u32_sub(r, p))
}

/// Lane-wise `(a + b) mod p` for canonical `a, b in [0, p)` with `p < 2^30`.
#[inline(always)]
fn add_vec<S: Simd>(simd: S, a: S::U32, b: S::U32, p: S::U32) -> S::U32 {
    let s = simd.u32_add(a, b);
    simd.u32_min(s, simd.u32_sub(s, p))
}

/// Lane-wise `(a - b) mod p` for canonical `a, b in [0, p)` with `p < 2^30`.
#[inline(always)]
fn sub_vec<S: Simd>(simd: S, a: S::U32, b: S::U32, p: S::U32) -> S::U32 {
    let s = simd.u32_sub(simd.u32_add(a, p), b);
    simd.u32_min(s, simd.u32_sub(s, p))
}

/// In-place negacyclic forward transform of `LANES` interleaved polynomials,
/// coefficients in `[0, p)`, bit-reversed output.
#[inline(always)]
fn forward<S: Simd>(simd: S, a: &mut [[u32; LANES]], prime: &Prime) {
    assert_eq!(a.len(), D);
    assert!(LANES.is_multiple_of(S::U32_LANES));
    let p = simd.u32_splat(prime.p);
    let mut t = D;
    let mut m = 1;
    while m < D {
        t >>= 1;
        for i in 0..m {
            let (w, ws) = prime.forward[m + i];
            let w = simd.u32_splat(w);
            let ws = simd.u32_splat(ws);
            let (low, high) = a[2 * i * t..2 * (i + 1) * t].split_at_mut(t);
            for (x, y) in low.iter_mut().zip(high.iter_mut()) {
                for (xc, yc) in x
                    .chunks_exact_mut(S::U32_LANES)
                    .zip(y.chunks_exact_mut(S::U32_LANES))
                {
                    let u = simd.u32_load(xc);
                    let v = mul_vec(simd, simd.u32_load(yc), w, ws, p);
                    simd.u32_store(add_vec(simd, u, v, p), xc);
                    simd.u32_store(sub_vec(simd, u, v, p), yc);
                }
            }
        }
        m <<= 1;
    }
}

/// The inverse of [`forward`] without the final `D^-1` scale, which callers
/// fold into an operand.
#[inline(always)]
fn inverse<S: Simd>(simd: S, a: &mut [[u32; LANES]], prime: &Prime) {
    assert_eq!(a.len(), D);
    assert!(LANES.is_multiple_of(S::U32_LANES));
    let p = simd.u32_splat(prime.p);
    let mut t = 1;
    let mut m = D;
    while m > 1 {
        let h = m >> 1;
        for i in 0..h {
            let (w, ws) = prime.inverse[h + i];
            let w = simd.u32_splat(w);
            let ws = simd.u32_splat(ws);
            let (low, high) = a[2 * i * t..2 * (i + 1) * t].split_at_mut(t);
            for (x, y) in low.iter_mut().zip(high.iter_mut()) {
                for (xc, yc) in x
                    .chunks_exact_mut(S::U32_LANES)
                    .zip(y.chunks_exact_mut(S::U32_LANES))
                {
                    let u = simd.u32_load(xc);
                    let v = simd.u32_load(yc);
                    simd.u32_store(add_vec(simd, u, v, p), xc);
                    simd.u32_store(mul_vec(simd, sub_vec(simd, u, v, p), w, ws, p), yc);
                }
            }
        }
        t <<= 1;
        m = h;
    }
}

/// Accumulates `sum[r] += work[r] * mask[r] (mod p)` across all `D` rows and
/// `LANES` interleaved columns.
#[inline(always)]
fn accumulate_pointwise<S: Simd>(
    simd: S,
    sum: &mut [[u32; LANES]],
    work: &[[u32; LANES]],
    mask: &[(u32, u32)],
    p: u32,
) {
    assert_eq!(sum.len(), D);
    assert_eq!(work.len(), D);
    assert_eq!(mask.len(), D);
    assert!(LANES.is_multiple_of(S::U32_LANES));
    let p_vec = simd.u32_splat(p);
    for ((acc, x), &(w, ws)) in sum.iter_mut().zip(work).zip(mask) {
        let w_vec = simd.u32_splat(w);
        let ws_vec = simd.u32_splat(ws);
        for (ac, xc) in acc
            .chunks_exact_mut(S::U32_LANES)
            .zip(x.chunks_exact(S::U32_LANES))
        {
            let av = simd.u32_load(ac);
            let xv = simd.u32_load(xc);
            let prod = mul_vec(simd, xv, w_vec, ws_vec, p_vec);
            simd.u32_store(add_vec(simd, av, prod, p_vec), ac);
        }
    }
}

/// Signed representative of a canonical residue modulo `q`.
fn centered(x: u64) -> i128 {
    if x > Q / 2 {
        i128::from(x) - i128::from(Q)
    } else {
        i128::from(x)
    }
}

/// Precomputed constants for division-free Garner reconstruction of the signed
/// integer with residues `(r0, r1, r2)`, reduced modulo `q`. Exact while its
/// magnitude is below half the primes' product.
struct Crt {
    p0_inverse_mod_p1: (u32, u32),
    p0_mod_p2: (u32, u32),
    p01_inverse_mod_p2: (u32, u32),
    p01_mod_q_lo: u64,
    p01_mod_q_hi: u64,
    half_v2: u64,
    half_low: u64,
    product_mod_q: u64,
    product: u128,
}

/// Splat-cached SIMD constants for [`Crt`], hoisted outside the per-row loop.
struct CrtVec<S: Simd> {
    p1: S::U32,
    p2: S::U32,
    inv_p0_p1: S::U32,
    inv_p0_p1_s: S::U32,
    p0_mod_p2: S::U32,
    p0_mod_p2_s: S::U32,
    inv_p01_p2: S::U32,
    inv_p01_p2_s: S::U32,
    p0_64: S::U64,
    p01_lo_64: S::U64,
    p01_hi_64: S::U64,
    half_v2_64: S::U64,
    half_low_64: S::U64,
    product_mod_q_64: S::U64,
    mask32_64: S::U64,
    q_mask_64: S::U64,
}

impl<S: Simd> CrtVec<S> {
    #[inline(always)]
    fn new(simd: S, crt: &Crt) -> Self {
        Self {
            p1: simd.u32_splat(PRIMES[1]),
            p2: simd.u32_splat(PRIMES[2]),
            inv_p0_p1: simd.u32_splat(crt.p0_inverse_mod_p1.0),
            inv_p0_p1_s: simd.u32_splat(crt.p0_inverse_mod_p1.1),
            p0_mod_p2: simd.u32_splat(crt.p0_mod_p2.0),
            p0_mod_p2_s: simd.u32_splat(crt.p0_mod_p2.1),
            inv_p01_p2: simd.u32_splat(crt.p01_inverse_mod_p2.0),
            inv_p01_p2_s: simd.u32_splat(crt.p01_inverse_mod_p2.1),
            p0_64: simd.u64_splat(u64::from(PRIMES[0])),
            p01_lo_64: simd.u64_splat(crt.p01_mod_q_lo),
            p01_hi_64: simd.u64_splat(crt.p01_mod_q_hi),
            half_v2_64: simd.u64_splat(crt.half_v2),
            half_low_64: simd.u64_splat(crt.half_low),
            product_mod_q_64: simd.u64_splat(crt.product_mod_q),
            mask32_64: simd.u64_splat(0xFFFF_FFFF),
            q_mask_64: simd.u64_splat(Q - 1),
        }
    }

    /// Reconstructs `S::U64_LANES` centered outputs modulo `Q` from zero-extended
    /// `r0`, `v1` (only low 32 bits read), and `v2`.
    #[inline(always)]
    fn reconstruct_u64(&self, simd: S, r0: S::U64, v1: S::U64, v2: S::U64) -> S::U64 {
        let low = simd.u64_add(r0, simd.u64_mul_lo32(self.p0_64, v1));
        let t_lo = simd.u64_mul_lo32(self.p01_lo_64, v2);
        let t_hi = simd.u64_shl::<32>(simd.u64_mul_lo32(self.p01_hi_64, v2));
        let x_mod_2p64 = simd.u64_add(low, simd.u64_add(t_lo, t_hi));
        let gt_v2 = simd.u64_lt(self.half_v2_64, v2);
        let eq_v2 = simd.u64_eq(v2, self.half_v2_64);
        let gt_low = simd.u64_lt(self.half_low_64, low);
        let is_neg = simd.u64_or(gt_v2, simd.u64_and(eq_v2, gt_low));
        let sub_p = simd.u64_and(is_neg, self.product_mod_q_64);
        simd.u64_and(simd.u64_sub(x_mod_2p64, sub_p), self.q_mask_64)
    }

    /// Reduces one `S::U32` vector of `(r0, r1, r2)` triples into `(even, odd)`
    /// `S::U64` vectors holding lanes `(0, 2, ...)` and `(1, 3, ...)` respectively.
    #[inline(always)]
    fn reduce(&self, simd: S, r0: S::U32, r1: S::U32, r2: S::U32) -> (S::U64, S::U64) {
        // v1 = (r1 - r0) * p0^-1 mod p1. Because p0 < 2 * p1, one subtraction reduces r0 mod p1.
        let r0_mod_p1 = simd.u32_min(r0, simd.u32_sub(r0, self.p1));
        let diff1 = sub_vec(simd, r1, r0_mod_p1, self.p1);
        let v1 = mul_vec(simd, diff1, self.inv_p0_p1, self.inv_p0_p1_s, self.p1);

        // low mod p2 = (r0 + (p0 mod p2) * v1) mod p2; v2 = (r2 - low) * (p0 * p1)^-1 mod p2.
        let r0_mod_p2 = simd.u32_min(r0, simd.u32_sub(r0, self.p2));
        let p0_v1_mod_p2 = mul_vec(simd, v1, self.p0_mod_p2, self.p0_mod_p2_s, self.p2);
        let low_mod_p2 = add_vec(simd, r0_mod_p2, p0_v1_mod_p2, self.p2);
        let diff2 = sub_vec(simd, r2, low_mod_p2, self.p2);
        let v2 = mul_vec(simd, diff2, self.inv_p01_p2, self.inv_p01_p2_s, self.p2);

        // Zero-cost register reinterpret: each U64 lane packs (even_u32 | odd_u32 << 32).
        let r0_64 = simd.u32_to_u64(r0);
        let v1_64 = simd.u32_to_u64(v1);
        let v2_64 = simd.u32_to_u64(v2);

        let r0_even = simd.u64_and(r0_64, self.mask32_64);
        let v2_even = simd.u64_and(v2_64, self.mask32_64);
        // Only the low 32 bits of v1_64 are read by u64_mul_lo32 inside reconstruct_u64.
        let even = self.reconstruct_u64(simd, r0_even, v1_64, v2_even);

        let r0_odd = simd.u64_shr::<32>(r0_64);
        let v1_odd = simd.u64_shr::<32>(v1_64);
        let v2_odd = simd.u64_shr::<32>(v2_64);
        let odd = self.reconstruct_u64(simd, r0_odd, v1_odd, v2_odd);

        (even, odd)
    }
}

impl Crt {
    fn new() -> Self {
        let [p0, p1, p2] = PRIMES;
        let [p0_64, p1_64, p2_64] = PRIMES.map(u64::from);
        let p01 = u128::from(p0_64) * u128::from(p1_64);
        let product = p01 * u128::from(p2_64);
        // Residues modulo p1 and p2 are below 2^30 and fit in u32.
        let p0_inv_p1 = pow_mod(p0_64 % p1_64, p1_64 - 2, p1_64) as u32;
        let p0_mod_p2 = p0 % p2;
        let p01_inv_p2 = pow_mod((p01 % u128::from(p2_64)) as u64, p2_64 - 2, p2_64) as u32;
        // Truncating to u64 preserves value modulo Q = 2^54 (which divides 2^64).
        let p01_mod_q = (p01 as u64) & (Q - 1);
        let half_v2 = p2_64 / 2;
        let half_low = (p0_64 / 2) + p0_64 * (p1_64 / 2);
        debug_assert_eq!(
            u128::from(half_low) + p01 * u128::from(half_v2),
            product / 2
        );
        Self {
            p0_inverse_mod_p1: shoup(p0_inv_p1, p1),
            p0_mod_p2: shoup(p0_mod_p2, p2),
            p01_inverse_mod_p2: shoup(p01_inv_p2, p2),
            p01_mod_q_lo: p01_mod_q & 0xFFFF_FFFF,
            p01_mod_q_hi: p01_mod_q >> 32,
            half_v2,
            half_low,
            // Truncating to u64 preserves value modulo Q = 2^54 (which divides 2^64).
            product_mod_q: (product as u64) & (Q - 1),
            product,
        }
    }

    #[inline(always)]
    fn reduce_row<S: Simd>(
        vec: &CrtVec<S>,
        simd: S,
        r0: &[u32; LANES],
        r1: &[u32; LANES],
        r2: &[u32; LANES],
    ) -> [u64; LANES] {
        assert!(LANES.is_multiple_of(S::U32_LANES) && S::U32_LANES == 2 * S::U64_LANES);
        let mut out = [0u64; LANES];
        let mut even_buf = [0u64; LANES / 2];
        let mut odd_buf = [0u64; LANES / 2];
        for base in (0..LANES).step_by(S::U32_LANES) {
            let (even, odd) = vec.reduce(
                simd,
                simd.u32_load(&r0[base..]),
                simd.u32_load(&r1[base..]),
                simd.u32_load(&r2[base..]),
            );
            simd.u64_store(even, &mut even_buf[..S::U64_LANES]);
            simd.u64_store(odd, &mut odd_buf[..S::U64_LANES]);
            for k in 0..S::U64_LANES {
                out[base + 2 * k] = even_buf[k];
                out[base + 2 * k + 1] = odd_buf[k];
            }
        }
        out
    }

    #[cfg(test)]
    #[inline(always)]
    fn reduce<S: Simd>(
        &self,
        simd: S,
        r0: &[u32; LANES],
        r1: &[u32; LANES],
        r2: &[u32; LANES],
    ) -> [u64; LANES] {
        let vec = CrtVec::new(simd, self);
        Self::reduce_row(&vec, simd, r0, r1, r2)
    }
}

/// Mask transforms with `D^-1` folded in, as Shoup pairs: `[prime][block][row]`.
#[inline(always)]
fn transform_masks<S: Simd>(
    simd: S,
    masks: &[Vec<u64>],
    primes: &[Prime; 3],
) -> Vec<Vec<Vec<(u32, u32)>>> {
    primes
        .iter()
        .map(|prime| {
            let p = i128::from(prime.p);
            let mut out = Vec::with_capacity(masks.len());
            let mut tile = vec![[0u32; LANES]; D];
            for chunk in masks.chunks(LANES) {
                for (r, row) in tile.iter_mut().enumerate() {
                    row.fill(0);
                    for (lane, mask) in chunk.iter().enumerate() {
                        // rem_euclid(p) lies in [0, p), and p < 2^30 fits in u32.
                        row[lane] = centered(mask[r]).rem_euclid(p) as u32;
                    }
                }
                forward(simd, &mut tile, prime);
                for lane in 0..chunk.len() {
                    let transformed = tile
                        .iter()
                        .map(|row| {
                            // Residue modulo p < 2^30 fits in u32.
                            let scaled = (u64::from(row[lane]) * u64::from(prime.d_inverse)
                                % u64::from(prime.p))
                                as u32;
                            shoup(scaled, prime.p)
                        })
                        .collect();
                    out.push(transformed);
                }
            }
            out
        })
        .collect()
}

/// Per-tile SIMD kernel invoked inside each Rayon worker via `simd.execute` so
/// LLVM keeps the entire tile inside the backend's `#[target_feature]` scope.
struct TileOp<'a, 'col, T, F> {
    tile: usize,
    rows: usize,
    blocks: usize,
    column: &'a F,
    primes: &'a [Prime; 3],
    masks: &'a [Vec<Vec<(u32, u32)>>],
    crt: &'a Crt,
    _marker: PhantomData<fn() -> &'col [T]>,
}

impl<'col, S, T, F> Operation<S> for TileOp<'_, 'col, T, F>
where
    S: Simd,
    T: crate::native::Entry + 'col,
    F: Fn(usize) -> &'col [T] + Sync,
{
    type Output = Result<Vec<Vec<u64>>, String>;

    #[inline(always)]
    fn portable(self, simd: S) -> Self::Output {
        let first = self.tile * LANES;
        let data: Vec<&[T]> = (first..first + LANES).map(self.column).collect();
        if data.iter().any(|col| col.len() != self.rows) {
            return Err("native hint column length".into());
        }
        let mut plain = vec![[0u32; LANES]; D];
        let mut work = vec![[0u32; LANES]; D];
        let mut sums = [
            vec![[0u32; LANES]; D],
            vec![[0u32; LANES]; D],
            vec![[0u32; LANES]; D],
        ];
        for block in 0..self.blocks {
            for (r, row) in plain.iter_mut().enumerate() {
                for (lane, col) in data.iter().enumerate() {
                    // Entry values are u8 or u16 (<= u16::MAX), so casting to u32 is lossless.
                    row[lane] = Into::<u64>::into(col[block * D + r]) as u32;
                }
            }
            for ((prime, mask), sum) in self.primes.iter().zip(self.masks).zip(&mut sums) {
                work.copy_from_slice(&plain);
                forward(simd, &mut work, prime);
                accumulate_pointwise(simd, sum, &work, &mask[block], prime.p);
            }
        }
        for (prime, sum) in self.primes.iter().zip(&mut sums) {
            inverse(simd, sum, prime);
        }
        let crt_vec = CrtVec::new(simd, self.crt);
        let mut cols_out = vec![vec![0u64; D]; LANES];
        for r in 0..D {
            let row = Crt::reduce_row(&crt_vec, simd, &sums[0][r], &sums[1][r], &sums[2][r]);
            for (col, &val) in cols_out.iter_mut().zip(&row) {
                col[r] = val;
            }
        }
        Ok(cols_out)
    }
}

/// Top-level SIMD operation for the batched hint path, dispatched once per
/// [`hint_within`] call.
struct BatchedHintOp<'a, 'col, T, F> {
    masks: &'a [Vec<u64>],
    rows: usize,
    cols: usize,
    column: &'a F,
    crt: &'a Crt,
    primes: &'a [Prime; 3],
    _marker: PhantomData<fn() -> &'col [T]>,
}

impl<T, F> Clone for BatchedHintOp<'_, '_, T, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, F> Copy for BatchedHintOp<'_, '_, T, F> {}

impl<'col, S, T, F> Operation<S> for BatchedHintOp<'_, 'col, T, F>
where
    S: Simd,
    T: crate::native::Entry + 'col,
    F: Fn(usize) -> &'col [T] + Sync,
{
    type Output = Result<Hint, String>;

    #[inline(always)]
    fn portable(self, simd: S) -> Self::Output {
        let masks = transform_masks(simd, self.masks, self.primes);
        let blocks = self.rows / D;
        let tiles: Vec<Vec<Vec<u64>>> = (0..self.cols / LANES)
            .into_par_iter()
            .map(|tile| {
                simd.execute(TileOp {
                    tile,
                    rows: self.rows,
                    blocks,
                    column: self.column,
                    primes: self.primes,
                    masks: &masks,
                    crt: self.crt,
                    _marker: PhantomData,
                })
            })
            .collect::<Result<_, _>>()?;
        let mut columns = tiles.into_iter().flatten();
        let hint = (0..self.cols / D)
            .map(|_| columns.by_ref().take(D).collect())
            .collect();
        Ok(hint)
    }
}

/// Whether reconstruction below `capacity` is exact for masks whose largest
/// centered coefficients sum to `maxima`.
fn fits(maxima: u128, capacity: u128) -> bool {
    maxima
        .checked_mul(D as u128 * DATA_BOUND)
        .and_then(|b| b.checked_mul(2))
        .is_some_and(|b| b < capacity)
}

/// A hint: per `D`-column group, per column, `D` coefficients modulo `q`.
type Hint = Vec<Vec<Vec<u64>>>;

/// Which implementation computes a hint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// The column-batched transforms of this module.
    Batched,
    /// [`crate::native::hint`], for masks beyond this module's capacity.
    Reference,
}

/// Validates `masks` and sums their largest centered coefficients.
fn maxima(masks: &[Vec<u64>]) -> Result<u128, String> {
    let mut maxima = 0u128;
    for mask in masks {
        if mask.len() != D || mask.iter().any(|&x| x >= Q) {
            return Err("noncanonical lifted polynomial or wrong degree".into());
        }
        maxima += mask
            .iter()
            .map(|&x| centered(x).unsigned_abs())
            .max()
            .unwrap();
    }
    Ok(maxima)
}

/// The implementation [`hint`] uses for these masks: batched when the sum's
/// bound is within three-prime capacity, otherwise the reference.
pub fn path(masks: &[Vec<u64>]) -> Result<Path, String> {
    Ok(if fits(maxima(masks)?, Crt::new().product) {
        Path::Batched
    } else {
        Path::Reference
    })
}

/// The public hint `H = A * D` for one segment, byte for byte
/// [`crate::native::hint`]'s, with its shape checks and arguments.
pub fn hint<'a, T: crate::native::Entry + 'a>(
    masks: &[Vec<u64>],
    rows: usize,
    cols: usize,
    column: impl Fn(usize) -> &'a [T] + Sync,
) -> Result<Vec<Vec<Vec<u64>>>, String> {
    hint_within(masks, rows, cols, column, Crt::new().product).map(|(hint, _)| hint)
}

/// [`hint`] with reconstruction capacity `capacity` instead of the primes'
/// product, and the path taken. Only tests pass a smaller one, to exercise
/// the reference fallback without a multi-gigabyte table.
fn hint_within<'a, T: crate::native::Entry + 'a>(
    masks: &[Vec<u64>],
    rows: usize,
    cols: usize,
    column: impl Fn(usize) -> &'a [T] + Sync,
    capacity: u128,
) -> Result<(Hint, Path), String> {
    if rows == 0 || !rows.is_multiple_of(D) || !cols.is_multiple_of(D) || masks.len() != rows / D {
        return Err("native hint shape".into());
    }
    let crt = Crt::new();
    debug_assert!(capacity <= crt.product);
    // Every output coefficient is a sum of D * blocks products, each at most
    // a mask coefficient times a u16. Reconstruction is exact below half the
    // product; beyond it the reference decides, including its own refusal.
    if !fits(maxima(masks)?, capacity) {
        return crate::native::hint(masks, rows, cols, column).map(|hint| (hint, Path::Reference));
    }
    let hint = zakura_simd::dispatch(BatchedHintOp {
        masks,
        rows,
        cols,
        column: &column,
        crt: &crt,
        primes: primes(),
        _marker: PhantomData,
    })?;
    Ok((hint, Path::Batched))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;
    use sha2::{Digest, Sha256};
    use zakura_simd::{check_consistent, check_dispatch};

    /// Test operation running [`forward`] on a cloned `LANES`-wide tile.
    #[derive(Clone, Copy)]
    struct ForwardOp<'a> {
        input: &'a [[u32; LANES]],
        prime: &'a Prime,
    }

    impl<S: Simd> Operation<S> for ForwardOp<'_> {
        type Output = Vec<[u32; LANES]>;

        fn portable(self, simd: S) -> Self::Output {
            let mut buf = self.input.to_vec();
            forward(simd, &mut buf, self.prime);
            buf
        }
    }

    /// Test operation running [`inverse`] on a cloned `LANES`-wide tile.
    #[derive(Clone, Copy)]
    struct InverseOp<'a> {
        input: &'a [[u32; LANES]],
        prime: &'a Prime,
    }

    impl<S: Simd> Operation<S> for InverseOp<'_> {
        type Output = Vec<[u32; LANES]>;

        fn portable(self, simd: S) -> Self::Output {
            let mut buf = self.input.to_vec();
            inverse(simd, &mut buf, self.prime);
            buf
        }
    }

    /// Test operation running [`Crt::reduce`] on a `LANES`-wide batch of residue triples.
    #[derive(Clone, Copy)]
    struct CrtReduceOp<'a> {
        crt: &'a Crt,
        r0: &'a [u32; LANES],
        r1: &'a [u32; LANES],
        r2: &'a [u32; LANES],
    }

    impl<S: Simd> Operation<S> for CrtReduceOp<'_> {
        type Output = [u64; LANES];

        fn portable(self, simd: S) -> Self::Output {
            self.crt.reduce(simd, self.r0, self.r1, self.r2)
        }
    }

    /// Test operation running [`mul_vec`], [`add_vec`], and [`sub_vec`] across `LANES` lanes.
    #[derive(Clone, Copy)]
    struct ModArithOp<'a> {
        x: &'a [u32; LANES],
        w: (u32, u32),
        a: &'a [u32; LANES],
        b: &'a [u32; LANES],
        p: u32,
    }

    impl<S: Simd> Operation<S> for ModArithOp<'_> {
        type Output = ([u32; LANES], [u32; LANES], [u32; LANES]);

        fn portable(self, simd: S) -> Self::Output {
            let p = simd.u32_splat(self.p);
            let w = simd.u32_splat(self.w.0);
            let ws = simd.u32_splat(self.w.1);
            let mut prod = [0u32; LANES];
            let mut sum = [0u32; LANES];
            let mut diff = [0u32; LANES];
            for base in (0..LANES).step_by(S::U32_LANES) {
                let xv = simd.u32_load(&self.x[base..]);
                let av = simd.u32_load(&self.a[base..]);
                let bv = simd.u32_load(&self.b[base..]);
                simd.u32_store(mul_vec(simd, xv, w, ws, p), &mut prod[base..]);
                simd.u32_store(add_vec(simd, av, bv, p), &mut sum[base..]);
                simd.u32_store(sub_vec(simd, av, bv, p), &mut diff[base..]);
            }
            (prod, sum, diff)
        }
    }

    /// Independent `u128` Garner CRT reference for checking [`Crt::reduce`].
    fn crt_reference(r: [u32; 3]) -> u64 {
        let [p0, p1, p2] = PRIMES.map(u64::from);
        let p01 = u128::from(p0) * u128::from(p1);
        let product = p01 * u128::from(p2);
        let p0_inv_p1 = pow_mod(p0 % p1, p1 - 2, p1);
        let p01_inv_p2 = pow_mod((p01 % u128::from(p2)) as u64, p2 - 2, p2);
        let [r0, r1, r2] = r.map(u64::from);
        let v1 = (r1 + p1 - r0 % p1) % p1 * p0_inv_p1 % p1;
        let low = u128::from(r0) + u128::from(p0) * u128::from(v1);
        let v2 = (r2 + p2 - (low % u128::from(p2)) as u64) % p2 * p01_inv_p2 % p2;
        let x = low + p01 * u128::from(v2);
        let signed = if x > product / 2 {
            x as i128 - product as i128
        } else {
            x as i128
        };
        signed as u64 & (Q - 1)
    }

    /// Schoolbook negacyclic product modulo `q`.
    fn negacyclic(a: &[u64], b: &[u16]) -> Vec<u64> {
        let mut out = vec![0u64; D];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                let term = x.wrapping_mul(y as u64);
                let k = i + j;
                if k < D {
                    out[k] = out[k].wrapping_add(term);
                } else {
                    out[k - D] = out[k - D].wrapping_sub(term);
                }
            }
        }
        out.iter().map(|x| x & (Q - 1)).collect()
    }

    #[test]
    fn transforms_invert_exactly() {
        let mut rng = ChaCha20Rng::from_seed([3; 32]);
        for prime in primes() {
            let p = prime.p;
            let input: Vec<[u32; LANES]> = (0..D)
                .map(|_| std::array::from_fn(|_| rng.gen_range(0..p)))
                .collect();
            let fwd = check_dispatch(ForwardOp {
                input: &input,
                prime,
            });
            let inv = check_dispatch(InverseOp { input: &fwd, prime });
            for (r, (back_row, orig_row)) in inv.iter().zip(&input).enumerate() {
                for l in 0..LANES {
                    let back =
                        (u64::from(back_row[l]) * u64::from(prime.d_inverse) % u64::from(p)) as u32;
                    assert_eq!(back, orig_row[l], "prime {p} row {r} lane {l}");
                }
            }
        }
    }

    #[test]
    fn crt_reconstructs_signed_values_at_the_capacity_edges() {
        let crt = Crt::new();
        let [p0, p1, p2] = PRIMES.map(u128::from);
        let p01 = p0 * p1;
        let half = (crt.product / 2) as i128;
        let half_v2 = u128::from(crt.half_v2);
        let half_low = u128::from(crt.half_low);
        let mut cases: Vec<i128> = vec![
            0,
            1,
            -1,
            half,
            half - 1,
            -half,
            -half + 1,
            1 << 83,
            -(1 << 83),
            12_345_678_901_234_567,
            // Exact mixed-radix boundary around v2 == half_v2 and low == half_low.
            (p01 * half_v2) as i128,
            (p01 * half_v2 - 1) as i128,
            (p01 * half_v2 + half_low - 1) as i128,
            (p01 * half_v2 + half_low) as i128,
            (p01 * half_v2 + half_low + 1) as i128 - crt.product as i128,
            (p01 * (half_v2 + 1)) as i128 - crt.product as i128,
            // Residue edges exercising r0 >= p1 and p2 <= r0 < p1 reductions.
            (p0 - 1) as i128,
            p1 as i128,
            (p1 - 1) as i128,
            p2 as i128,
            (p2 - 1) as i128,
            -((p0 - 1) as i128),
            -(p1 as i128),
            -(p2 as i128),
        ];
        let mut rng = ChaCha20Rng::from_seed([23; 32]);
        for _ in 0..4_096 {
            // Sample signed values across [-half, half] and arbitrary residue triples.
            let lo = rng.r#gen::<u64>() as u128;
            let hi = (rng.r#gen::<u32>() as u128) << 64;
            let x = (lo | hi) % crt.product;
            let signed = if x > crt.product / 2 {
                x as i128 - crt.product as i128
            } else {
                x as i128
            };
            cases.push(signed);
        }

        for chunk in cases.chunks(LANES) {
            let mut r0 = [0u32; LANES];
            let mut r1 = [0u32; LANES];
            let mut r2 = [0u32; LANES];
            for (l, &value) in chunk.iter().enumerate() {
                let residues = PRIMES.map(|p| value.rem_euclid(i128::from(p)) as u32);
                r0[l] = residues[0];
                r1[l] = residues[1];
                r2[l] = residues[2];
            }
            let out = check_dispatch(CrtReduceOp {
                crt: &crt,
                r0: &r0,
                r1: &r1,
                r2: &r2,
            });
            for (l, &value) in chunk.iter().enumerate() {
                let expected = value as u64 & (Q - 1);
                assert_eq!(out[l], expected, "value {value}");
                assert_eq!(out[l], crt_reference([r0[l], r1[l], r2[l]]), "ref {value}");
            }
        }
    }

    /// Masks at both extremes of the centered range and data at both u16
    /// extremes, against an independent schoolbook product.
    #[test]
    fn extreme_operands_match_schoolbook_products() {
        let cols = D;
        let rows = 2 * D;
        let masks = vec![vec![Q / 2; D], vec![Q / 2 + 1; D]];
        let mut rng = ChaCha20Rng::from_seed([5; 32]);
        let data: Vec<Vec<u16>> = (0..cols)
            .map(|c| match c % 3 {
                0 => vec![u16::MAX; rows],
                1 => (0..rows).map(|_| rng.r#gen()).collect(),
                _ => vec![0; rows],
            })
            .collect();
        let fast = hint(&masks, rows, cols, |c| &data[c]).unwrap();
        for c in [0, 1, 2, 1_000, 2_047] {
            let mut expected = vec![0u64; D];
            for (block, mask) in masks.iter().enumerate() {
                let product = negacyclic(mask, &data[c][block * D..(block + 1) * D]);
                for (dst, x) in expected.iter_mut().zip(product) {
                    *dst = dst.wrapping_add(x) & (Q - 1);
                }
            }
            assert_eq!(fast[0][c], expected, "column {c}");
        }
    }

    #[test]
    fn matches_the_reference_hint_and_its_shape_refusals() {
        let mut rng = ChaCha20Rng::from_seed([9; 32]);
        let (rows, cols) = (4 * D, 2 * D);
        let masks: Vec<Vec<u64>> = (0..rows / D)
            .map(|_| (0..D).map(|_| rng.gen_range(0..Q)).collect())
            .collect();
        let data: Vec<Vec<u16>> = (0..cols)
            .map(|_| (0..rows).map(|_| rng.r#gen()).collect())
            .collect();
        assert_eq!(
            hint(&masks, rows, cols, |c| &data[c]).unwrap(),
            crate::native::hint(&masks, rows, cols, |c| &data[c]).unwrap()
        );
        assert!(hint(&masks, rows + D, cols, |c| &data[c]).is_err());
        assert!(hint(&masks, rows, cols + 1, |c| &data[c]).is_err());
        assert!(hint(&masks, rows, cols, |c| &data[c][1..]).is_err());
        let mut noncanonical = masks.clone();
        noncanonical[1][7] = Q;
        assert!(hint(&noncanonical, rows, cols, |c| &data[c]).is_err());
    }

    /// Verifies `BatchedHintOp` agrees across all 5 emulated backends and the
    /// native backend for both `u16` and `u8` entries and matches `native::hint`.
    #[test]
    fn hint_within_consistent_across_all_simd_backends() {
        let mut rng = ChaCha20Rng::from_seed([29; 32]);
        let (rows, cols) = (2 * D, D);
        let masks: Vec<Vec<u64>> = (0..rows / D)
            .map(|_| (0..D).map(|_| rng.gen_range(0..Q)).collect())
            .collect();
        let data_u16: Vec<Vec<u16>> = (0..cols)
            .map(|_| (0..rows).map(|_| rng.r#gen()).collect())
            .collect();
        let data_u8: Vec<Vec<u8>> = (0..cols)
            .map(|_| (0..rows).map(|_| rng.r#gen()).collect())
            .collect();
        let crt = Crt::new();
        let p = primes();

        let col_u16 = |c: usize| data_u16[c].as_slice();
        let op_u16 = BatchedHintOp {
            masks: &masks,
            rows,
            cols,
            column: &col_u16,
            crt: &crt,
            primes: p,
            _marker: PhantomData,
        };
        check_consistent(|| op_u16);
        let out_u16 = check_dispatch(op_u16).unwrap();
        assert_eq!(
            out_u16,
            crate::native::hint(&masks, rows, cols, col_u16).unwrap()
        );

        let col_u8 = |c: usize| data_u8[c].as_slice();
        let op_u8 = BatchedHintOp {
            masks: &masks,
            rows,
            cols,
            column: &col_u8,
            crt: &crt,
            primes: p,
            _marker: PhantomData,
        };
        let out_u8 = check_dispatch(op_u8).unwrap();
        assert_eq!(
            out_u8,
            crate::native::hint(&masks, rows, cols, col_u8).unwrap()
        );
    }

    /// The capacity edge from actual masks: 511 blocks at the centered
    /// extreme take the batched path, 512 the reference. Every registry
    /// geometry has at most 32 blocks per table.
    #[test]
    fn capacity_edge_selects_the_path() {
        let product = Crt::new().product;
        let extreme = |blocks: usize| vec![vec![Q / 2; D]; blocks];
        assert_eq!(path(&extreme(32)).unwrap(), Path::Batched);
        assert_eq!(path(&extreme(511)).unwrap(), Path::Batched);
        assert_eq!(path(&extreme(512)).unwrap(), Path::Reference);
        let edge = (product - 1) / (2 * D as u128 * DATA_BOUND);
        assert!(fits(edge, product));
        assert!(!fits(edge + 1, product));
        assert!(!fits(u128::MAX / 2, product));
        let mut noncanonical = extreme(1);
        noncanonical[0][0] = Q;
        assert!(path(&noncanonical).is_err());
    }

    fn is_prime(n: u64) -> bool {
        n >= 2
            && (2..)
                .take_while(|f| f * f <= n)
                .all(|f| !n.is_multiple_of(f))
    }

    /// The numeric premises of the derivation in the module documentation.
    #[test]
    fn primes_and_roots_satisfy_the_derivation() {
        for prime in primes() {
            let p = prime.p as u64;
            assert!(is_prime(p) && p < 1 << 30 && (p - 1).is_multiple_of(2 * D as u64));
            let psi = prime.forward[1 << (LOG_D - 1)].0 as u64;
            // forward[brv(1)] = psi^1; its order is exactly 2D.
            assert_eq!(pow_mod(psi, D as u64, p), p - 1);
            assert_eq!(pow_mod(psi, 2 * D as u64, p), 1);
            assert_eq!(prime.forward[0].0, 1);
            assert_eq!(
                prime.inverse[1 << (LOG_D - 1)].0 as u64 * psi % p,
                1,
                "inverse table uses psi^-1"
            );
            assert_eq!(prime.d_inverse as u64 * D as u64 % p, 1);
            for &(w, ws) in prime.forward.iter().chain(&prime.inverse) {
                assert!(w < prime.p);
                assert_eq!(ws as u64, ((w as u64) << 32) / p);
            }
        }
        assert!(Crt::new().product > 1 << 89);
    }

    /// Forward output index `k` is the input evaluated at
    /// `psi^(2 brv(k) + 1)`, the odd powers of psi: the roots of `X^D + 1`.
    #[test]
    fn forward_evaluates_at_odd_powers_in_bit_reversed_order() {
        let mut rng = ChaCha20Rng::from_seed([11; 32]);
        for prime in primes() {
            let p = prime.p as u64;
            let psi = prime.forward[1 << (LOG_D - 1)].0 as u64;
            let input: Vec<[u32; LANES]> = (0..D)
                .map(|_| std::array::from_fn(|_| rng.gen_range(0..prime.p)))
                .collect();
            let t = check_dispatch(ForwardOp {
                input: &input,
                prime,
            });
            for lane in [0, 1, 7, 15, 16, LANES - 1] {
                for k in [0, 1, 2, 3, 1_000, D / 2, D - 1] {
                    let brv = (k.reverse_bits() >> (usize::BITS - LOG_D)) as u64;
                    let point = pow_mod(psi, 2 * brv + 1, p);
                    let value = input
                        .iter()
                        .rev()
                        .fold(0, |acc, row| (acc * point + u64::from(row[lane])) % p);
                    assert_eq!(
                        u64::from(t[k][lane]),
                        value,
                        "prime {p} lane {lane} index {k}"
                    );
                }
            }
        }
    }

    /// Shoup multiplication and modular add/sub are canonical across the whole
    /// `u32` range of `x`, including the extremes, across all SIMD backends.
    #[test]
    fn shoup_products_are_canonical() {
        let mut rng = ChaCha20Rng::from_seed([13; 32]);
        for prime in primes() {
            let p = prime.p;
            let ws = [0, 1, 2, p / 2, p - 2, p - 1];
            let xs = [0, 1, p - 1, p, 2 * p - 1, u32::MAX - 1, u32::MAX];
            let edge_pairs = [(0, 0), (p - 1, p - 1), (0, p - 1), (p - 1, 0)];
            for &w in &ws {
                let mut x_arr = [0u32; LANES];
                let mut a_arr = [0u32; LANES];
                let mut b_arr = [0u32; LANES];
                for l in 0..LANES {
                    x_arr[l] = xs[l % xs.len()];
                    let (a, b) = edge_pairs[l % edge_pairs.len()];
                    a_arr[l] = a;
                    b_arr[l] = b;
                }
                let (prod, sum, diff) = check_dispatch(ModArithOp {
                    x: &x_arr,
                    w: shoup(w, p),
                    a: &a_arr,
                    b: &b_arr,
                    p,
                });
                for l in 0..LANES {
                    let expected_mul = (u64::from(x_arr[l]) * u64::from(w) % u64::from(p)) as u32;
                    assert_eq!(prod[l], expected_mul, "{} * {w} mod {p}", x_arr[l]);
                    assert_eq!(
                        u64::from(sum[l]),
                        (u64::from(a_arr[l]) + u64::from(b_arr[l])) % u64::from(p)
                    );
                    assert_eq!(
                        u64::from(diff[l]),
                        (u64::from(a_arr[l]) + u64::from(p) - u64::from(b_arr[l])) % u64::from(p)
                    );
                }
            }
            // 3_125 batches * 32 lanes = 100_000 random products per prime across all backends.
            for _ in 0..3_125 {
                let w = rng.gen_range(0..p);
                let x_arr: [u32; LANES] = std::array::from_fn(|_| rng.r#gen::<u32>());
                let a_arr: [u32; LANES] = std::array::from_fn(|_| rng.gen_range(0..p));
                let b_arr: [u32; LANES] = std::array::from_fn(|_| rng.gen_range(0..p));
                let (prod, sum, diff) = check_dispatch(ModArithOp {
                    x: &x_arr,
                    w: shoup(w, p),
                    a: &a_arr,
                    b: &b_arr,
                    p,
                });
                for l in 0..LANES {
                    assert_eq!(
                        u64::from(prod[l]),
                        u64::from(x_arr[l]) * u64::from(w) % u64::from(p)
                    );
                    assert_eq!(
                        u64::from(sum[l]),
                        (u64::from(a_arr[l]) + u64::from(b_arr[l])) % u64::from(p)
                    );
                    assert_eq!(
                        u64::from(diff[l]),
                        (u64::from(a_arr[l]) + u64::from(p) - u64::from(b_arr[l])) % u64::from(p)
                    );
                }
            }
        }
    }

    /// `testdata/batched_hint_kat.py`'s splitmix64, its inputs mirrored.
    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    type Case = (Vec<Vec<u64>>, Vec<Vec<u16>>);

    fn case_basis() -> Case {
        let blocks = 2;
        let mut masks = vec![vec![0; D]; blocks];
        masks[0][D - 1] = 1;
        masks[1][5] = Q - 1;
        let data = (0..D)
            .map(|c| {
                let mut col = vec![0; blocks * D];
                col[c % D] = 1;
                col[D + (3 * c + 1) % D] = 0xffff;
                col
            })
            .collect();
        (masks, data)
    }

    fn case_mixed() -> Case {
        let blocks = 3;
        let mut rng = SplitMix(0x7472_616E_7370_6172);
        let boundary = [
            0,
            1,
            Q / 2 - 1,
            Q / 2,
            Q / 2 + 1,
            Q - 2,
            Q - 1,
            (1 << 53) + 12_345,
        ];
        let mut masks = Vec::new();
        for b in 0..blocks {
            let mut mask: Vec<u64> = (0..D).map(|_| rng.next() % Q).collect();
            for (i, &value) in boundary.iter().enumerate() {
                mask[(b * 701 + i * 257) % D] = value;
            }
            masks.push(mask);
        }
        let data = (0..D)
            .map(|c| match c % 4 {
                0 => vec![0xffff; blocks * D],
                1 => {
                    let mut col = vec![0; blocks * D];
                    col[(c * 7) % (blocks * D)] = 0xffff;
                    col
                }
                2 => (0..blocks * D).map(|_| rng.next() as u16).collect(),
                _ => (0..blocks * D)
                    .map(|_| if rng.next() & 1 == 1 { 0xffff } else { 0 })
                    .collect(),
            })
            .collect();
        (masks, data)
    }

    fn case_extreme() -> Case {
        let blocks = 4;
        let masks = (0..blocks)
            .map(|b| vec![if b % 2 == 0 { Q / 2 } else { Q / 2 + 1 }; D])
            .collect();
        let mut rng = SplitMix(0x6578_7472_656D_6521);
        let data = (0..D)
            .map(|c| {
                if c % 2 == 0 {
                    vec![0xffff; blocks * D]
                } else {
                    (0..blocks * D).map(|_| rng.next() as u16).collect()
                }
            })
            .collect();
        (masks, data)
    }

    fn digest(hint: &[Vec<Vec<u64>>]) -> String {
        let mut sha = Sha256::new();
        for x in hint.iter().flatten().flatten() {
            sha.update(x.to_le_bytes());
        }
        hex::encode(sha.finalize())
    }

    /// Fixed vectors computed independently in Python, by exact big-integer
    /// products (Kronecker substitution, cross-checked by schoolbook), with no
    /// NTT and no CRT: monomials with negacyclic wrap, full-width masks with
    /// every boundary coefficient, and decoupled-2k-8k's four blocks at the
    /// centered extremes. Every SIMD backend (all 5 emulated + native) and the
    /// forced reference fallback must reproduce them bit-for-bit.
    #[test]
    fn known_answer_vectors() {
        let kat: serde_json::Value =
            serde_json::from_str(include_str!("../testdata/batched_hint_kat.json")).unwrap();
        assert_eq!(kat["d"].as_u64(), Some(D as u64));
        assert_eq!(kat["q"].as_u64(), Some(Q));
        let cases = kat["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 3);
        let crt = Crt::new();
        let p = primes();
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let (masks, data) = match name {
                "basis" => case_basis(),
                "mixed" => case_mixed(),
                "extreme" => case_extreme(),
                other => panic!("unknown case {other}"),
            };
            let rows = masks.len() * D;
            assert_eq!(case["blocks"].as_u64(), Some(masks.len() as u64));
            let expected_sha = case["sha256"].as_str().unwrap();

            // Exercise all 5 emulated SIMD backends + native backend via check_dispatch.
            let col = |c: usize| data[c].as_slice();
            let checked = check_dispatch(BatchedHintOp {
                masks: &masks,
                rows,
                cols: D,
                column: &col,
                crt: &crt,
                primes: p,
                _marker: PhantomData,
            })
            .unwrap();
            assert_eq!(digest(&checked), expected_sha, "{name} check_dispatch");

            for (capacity, expected_path) in [(crt.product, Path::Batched), (0, Path::Reference)] {
                let (out, taken) = hint_within(&masks, rows, D, col, capacity).unwrap();
                assert_eq!(taken, expected_path, "{name}");
                assert_eq!(digest(&out), expected_sha, "{name} {taken:?}");
                for sample in case["samples"].as_array().unwrap() {
                    let [c, k, v] = [0, 1, 2].map(|i| sample[i].as_u64().unwrap());
                    assert_eq!(
                        out[0][c as usize][k as usize], v,
                        "{name} {taken:?} {c} {k}"
                    );
                }
            }
        }
    }

    /// Masks over capacity go to the reference, which answers the same
    /// hint, and its refusals are returned as they are. A capacity of zero
    /// forces the fallback on a small table; at the real capacity it would
    /// need 512 blocks of extreme masks (`capacity_edge_selects_the_path`).
    #[test]
    fn over_capacity_falls_back_to_the_reference() {
        let mut rng = ChaCha20Rng::from_seed([17; 32]);
        let (rows, cols) = (2 * D, D);
        let masks: Vec<Vec<u64>> = (0..rows / D)
            .map(|_| (0..D).map(|_| rng.gen_range(0..Q)).collect())
            .collect();
        let data: Vec<Vec<u16>> = (0..cols)
            .map(|_| (0..rows).map(|_| rng.r#gen()).collect())
            .collect();
        let reference = crate::native::hint(&masks, rows, cols, |c| &data[c]).unwrap();
        let (fallback, taken) = hint_within(&masks, rows, cols, |c| &data[c], 0).unwrap();
        assert_eq!(taken, Path::Reference);
        assert_eq!(fallback, reference);
        let (batched, taken) =
            hint_within(&masks, rows, cols, |c| &data[c], Crt::new().product).unwrap();
        assert_eq!(taken, Path::Batched);
        assert_eq!(batched, reference);
        // Just below the bound these masks need: still batched. At it: not.
        let need = 2 * maxima(&masks).unwrap() * D as u128 * DATA_BOUND;
        assert_eq!(
            hint_within(&masks, rows, cols, |c| &data[c], need + 1)
                .unwrap()
                .1,
            Path::Batched
        );
        assert_eq!(
            hint_within(&masks, rows, cols, |c| &data[c], need)
                .unwrap()
                .1,
            Path::Reference
        );
        // Refusals through the fallback are the reference's own.
        let short = |c: usize| &data[c][1..];
        assert_eq!(
            hint_within(&masks, rows, cols, short, 0).unwrap_err(),
            crate::native::hint(&masks, rows, cols, short).unwrap_err()
        );
        assert_eq!(
            hint_within(&masks, rows, cols, short, 0).unwrap_err(),
            "native hint column length"
        );
        // Shape and mask checks refuse before any path is chosen.
        assert_eq!(
            hint_within(&masks, rows + D, cols, |c| &data[c], 0).unwrap_err(),
            "native hint shape"
        );
        let mut noncanonical = masks.clone();
        noncanonical[0][3] = Q;
        assert!(hint_within(&noncanonical, rows, cols, |c| &data[c], 0).is_err());
        assert!(crate::native::hint(&noncanonical, rows, cols, |c| &data[c]).is_err());
    }
}
