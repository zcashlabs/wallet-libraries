//! Multi-lane SIMD SipHash-2-4 and BIP 158 range mapping built on [`zakura_simd`].
//!
//! All kernels are zero-`unsafe` and portable across every [`Simd`] backend
//! (`EmulatedScalar`, `Neon`, `ArmV9`, `X86V3`, `X86V4C`). On `X86V4C`,
//! [`Simd::u64_rotate_left`] lowers to single-instruction `vprolq`, and
//! [`Simd::u64_mul_lo32`] lowers to single-instruction `vpmuludq` (`vmull_u32`
//! on NEON, `vpmuludq` on AVX2).

use zakura_simd::{Operation, Simd};

const V0_INIT: u64 = 0x736f_6d65_7073_6575;
const V1_INIT: u64 = 0x646f_7261_6e64_6f6d;
const V2_INIT: u64 = 0x6c79_6765_6e65_7261;
const V3_INIT: u64 = 0x7465_6462_7974_6573;

/// Maximum `S::U64_LANES` buffered on the stack (covers Scalar=1, NEON/ArmV9=2,
/// AVX2=4, and AVX-512=8). Any hypothetical wider backend falls back to scalar.
const MAX_U64_LANES: usize = 8;

/// Number of dedicated word-count buckets (`len / 8` in `0..SMALL_BUCKETS`,
/// covering element lengths `0..64` bytes, including 23B P2SH, 25B P2PKH, 35B
/// PQ keys, and 43B receivers).
const SMALL_BUCKETS: usize = 8;

#[derive(Clone, Copy)]
struct SipState<S: Simd> {
    v0: S::U64,
    v1: S::U64,
    v2: S::U64,
    v3: S::U64,
}

impl<S: Simd> SipState<S> {
    #[inline(always)]
    fn from_splatted_keys(simd: S, k0: u64, k1: u64) -> Self {
        Self {
            v0: simd.u64_splat(k0 ^ V0_INIT),
            v1: simd.u64_splat(k1 ^ V1_INIT),
            v2: simd.u64_splat(k0 ^ V2_INIT),
            v3: simd.u64_splat(k1 ^ V3_INIT),
        }
    }

    #[inline(always)]
    fn round(&mut self, simd: S) {
        self.v0 = simd.u64_add(self.v0, self.v1);
        self.v1 = simd.u64_rotate_left::<13>(self.v1);
        self.v1 = simd.u64_xor(self.v1, self.v0);
        self.v0 = simd.u64_rotate_left::<32>(self.v0);

        self.v2 = simd.u64_add(self.v2, self.v3);
        self.v3 = simd.u64_rotate_left::<16>(self.v3);
        self.v3 = simd.u64_xor(self.v3, self.v2);

        self.v0 = simd.u64_add(self.v0, self.v3);
        self.v3 = simd.u64_rotate_left::<21>(self.v3);
        self.v3 = simd.u64_xor(self.v3, self.v0);

        self.v2 = simd.u64_add(self.v2, self.v1);
        self.v1 = simd.u64_rotate_left::<17>(self.v1);
        self.v1 = simd.u64_xor(self.v1, self.v2);
        self.v2 = simd.u64_rotate_left::<32>(self.v2);
    }

    #[inline(always)]
    fn compress(&mut self, simd: S, word: S::U64) {
        self.v3 = simd.u64_xor(self.v3, word);
        self.round(simd);
        self.round(simd);
        self.v0 = simd.u64_xor(self.v0, word);
    }

    #[inline(always)]
    fn finalize(mut self, simd: S, ff: S::U64) -> S::U64 {
        self.v2 = simd.u64_xor(self.v2, ff);
        self.round(simd);
        self.round(simd);
        self.round(simd);
        self.round(simd);
        simd.u64_xor(
            simd.u64_xor(self.v0, self.v1),
            simd.u64_xor(self.v2, self.v3),
        )
    }
}

/// Vectorized 64×64 -> high-64 unsigned multiplication for BIP 158 range mapping.
#[derive(Clone, Copy)]
struct RangeMapper<S: Simd> {
    range_lo: S::U64,
    range_hi: S::U64,
    mask32: S::U64,
}

impl<S: Simd> RangeMapper<S> {
    #[inline(always)]
    fn new(simd: S, range: u64) -> Self {
        Self {
            range_lo: simd.u64_splat(range & 0xffff_ffff),
            range_hi: simd.u64_splat(range >> 32),
            mask32: simd.u64_splat(0xffff_ffff),
        }
    }

    /// Computes `((u128::from(hash) * u128::from(range)) >> 64) as u64` per lane.
    #[inline(always)]
    fn map(self, simd: S, hash: S::U64) -> S::U64 {
        let h_hi = simd.u64_shr::<32>(hash);
        let ll = simd.u64_mul_lo32(hash, self.range_lo);
        let hl = simd.u64_mul_lo32(h_hi, self.range_lo);
        let lh = simd.u64_mul_lo32(hash, self.range_hi);
        let hh = simd.u64_mul_lo32(h_hi, self.range_hi);

        // Max(hl + (ll >> 32)) = (2^32 - 1)^2 + (2^32 - 2) = 2^64 - 2^32 - 1 < 2^64.
        let t = simd.u64_add(hl, simd.u64_shr::<32>(ll));
        let t_lo = simd.u64_and(t, self.mask32);
        let t_hi = simd.u64_shr::<32>(t);
        // Max(lh + t_lo) = (2^32 - 1)^2 + (2^32 - 1) = 2^64 - 2^32 < 2^64.
        let mid = simd.u64_add(lh, t_lo);
        let hi = simd.u64_add(hh, t_hi);
        simd.u64_add(hi, simd.u64_shr::<32>(mid))
    }
}

/// Packs 0..=7 trailing bytes into the low bytes of a little-endian `u64`.
#[inline(always)]
fn read_tail_le(tail: &[u8]) -> u64 {
    let mut word = 0u64;
    let len = tail.len();
    if len >= 4 {
        word |= u64::from(u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]));
        if len >= 6 {
            word |= u64::from(u16::from_le_bytes([tail[4], tail[5]])) << 32;
            if len == 7 {
                word |= u64::from(tail[6]) << 48;
            }
        } else if len == 5 {
            word |= u64::from(tail[4]) << 32;
        }
    } else if len >= 2 {
        word |= u64::from(u16::from_le_bytes([tail[0], tail[1]]));
        if len == 3 {
            word |= u64::from(tail[2]) << 16;
        }
    } else if len == 1 {
        word |= u64::from(tail[0]);
    }
    word
}

#[inline(always)]
fn hash_fixed_lane_batch<S: Simd, const N: usize>(
    simd: S,
    init: SipState<S>,
    ff: S::U64,
    mapper: RangeMapper<S>,
    ptrs: &[&[u8; N]; MAX_U64_LANES],
) -> S::U64 {
    let lanes = S::U64_LANES;
    let mut state = init;
    let full_words = N / 8;
    let mut words = [0u64; MAX_U64_LANES];

    for w in 0..full_words {
        let offset = w * 8;
        for lane in 0..lanes {
            let elem = ptrs[lane];
            words[lane] = u64::from_le_bytes([
                elem[offset],
                elem[offset + 1],
                elem[offset + 2],
                elem[offset + 3],
                elem[offset + 4],
                elem[offset + 5],
                elem[offset + 6],
                elem[offset + 7],
            ]);
        }
        state.compress(simd, simd.u64_load(&words));
    }

    let tail_offset = full_words * 8;
    let len_tag = ((N as u64) & 0xff) << 56;
    for lane in 0..lanes {
        words[lane] = len_tag | read_tail_le(&ptrs[lane][tail_offset..]);
    }
    state.compress(simd, simd.u64_load(&words));

    let hashes = state.finalize(simd, ff);
    mapper.map(simd, hashes)
}

#[inline(always)]
fn hash_same_word_count_batch<S: Simd>(
    simd: S,
    init: SipState<S>,
    ff: S::U64,
    mapper: RangeMapper<S>,
    word_count: usize,
    ptrs: &[&[u8]; MAX_U64_LANES],
) -> S::U64 {
    let lanes = S::U64_LANES;
    let mut state = init;
    let mut words = [0u64; MAX_U64_LANES];

    for w in 0..word_count {
        let offset = w * 8;
        for lane in 0..lanes {
            let elem = ptrs[lane];
            words[lane] = u64::from_le_bytes(
                elem[offset..offset + 8]
                    .try_into()
                    .expect("word_count == elem.len() / 8 guarantees an 8-byte word"),
            );
        }
        state.compress(simd, simd.u64_load(&words));
    }

    let tail_offset = word_count * 8;
    for lane in 0..lanes {
        let elem = ptrs[lane];
        let len_tag = ((elem.len() as u64) & 0xff) << 56;
        words[lane] = len_tag | read_tail_le(&elem[tail_offset..]);
    }
    state.compress(simd, simd.u64_load(&words));

    let hashes = state.finalize(simd, ff);
    mapper.map(simd, hashes)
}

#[inline(always)]
fn hash_fixed_slice_simd<S: Simd, const N: usize>(
    simd: S,
    k0: u64,
    k1: u64,
    range: u64,
    elements: &[[u8; N]],
    out: &mut [u64],
) {
    assert_eq!(
        out.len(),
        elements.len(),
        "output slice length must match input element count"
    );
    if elements.is_empty() {
        return;
    }

    let lanes = S::U64_LANES;
    if lanes == 0 || lanes > MAX_U64_LANES {
        for (elem, dst) in elements.iter().zip(out.iter_mut()) {
            *dst = crate::hash_to_range(k0, k1, range, elem);
        }
        return;
    }

    let init = SipState::from_splatted_keys(simd, k0, k1);
    let ff = simd.u64_splat(0xff);
    let mapper = RangeMapper::new(simd, range);

    let full_chunks = elements.len() / lanes;
    let mut ptrs = [&elements[0]; MAX_U64_LANES];
    let mut out_buf = [0u64; MAX_U64_LANES];

    for chunk_idx in 0..full_chunks {
        let base = chunk_idx * lanes;
        for lane in 0..lanes {
            ptrs[lane] = &elements[base + lane];
        }
        let mapped = hash_fixed_lane_batch(simd, init, ff, mapper, &ptrs);
        simd.u64_store(mapped, &mut out[base..base + lanes]);
    }

    let rem_base = full_chunks * lanes;
    let rem = elements.len() - rem_base;
    if rem == 1 {
        out[rem_base] = crate::hash_to_range(k0, k1, range, &elements[rem_base]);
    } else if rem >= 2 {
        for lane in 0..rem {
            ptrs[lane] = &elements[rem_base + lane];
        }
        ptrs[rem..lanes].fill(&elements[rem_base]);
        let mapped = hash_fixed_lane_batch(simd, init, ff, mapper, &ptrs);
        simd.u64_store(mapped, &mut out_buf);
        out[rem_base..].copy_from_slice(&out_buf[..rem]);
    }
}

struct Bucket<'a> {
    slices: [&'a [u8]; MAX_U64_LANES],
    tags: [usize; MAX_U64_LANES],
    len: usize,
}

impl<'a> Bucket<'a> {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            slices: [&[]; MAX_U64_LANES],
            tags: [0; MAX_U64_LANES],
            len: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct HashParams<S: Simd> {
    k0: u64,
    k1: u64,
    range: u64,
    init: SipState<S>,
    ff: S::U64,
    mapper: RangeMapper<S>,
}

impl<S: Simd> HashParams<S> {
    #[inline(always)]
    fn new(simd: S, k0: u64, k1: u64, range: u64) -> Self {
        Self {
            k0,
            k1,
            range,
            init: SipState::from_splatted_keys(simd, k0, k1),
            ff: simd.u64_splat(0xff),
            mapper: RangeMapper::new(simd, range),
        }
    }
}

/// Groups arbitrary-length slices by `len / 8` (number of 8-byte SipHash blocks)
/// so each full SIMD lane group executes identical compression rounds in lockstep.
struct BucketedHasher<'a, S: Simd> {
    params: HashParams<S>,
    small: [Bucket<'a>; SMALL_BUCKETS],
    large: Bucket<'a>,
    large_wc: usize,
}

impl<'a, S: Simd> BucketedHasher<'a, S> {
    #[inline(always)]
    fn new(simd: S, k0: u64, k1: u64, range: u64) -> Self {
        Self {
            params: HashParams::new(simd, k0, k1, range),
            small: [const { Bucket::new() }; SMALL_BUCKETS],
            large: Bucket::new(),
            large_wc: 0,
        }
    }

    #[inline(always)]
    fn flush_bucket(
        simd: S,
        params: HashParams<S>,
        word_count: usize,
        bucket: &mut Bucket<'a>,
        emit: &mut impl FnMut(usize, u64),
    ) {
        let len = bucket.len;
        if len == 0 {
            return;
        }
        let lanes = S::U64_LANES;
        if len == lanes {
            let mapped = hash_same_word_count_batch(
                simd,
                params.init,
                params.ff,
                params.mapper,
                word_count,
                &bucket.slices,
            );
            let mut out_buf = [0u64; MAX_U64_LANES];
            simd.u64_store(mapped, &mut out_buf);
            for i in 0..lanes {
                emit(bucket.tags[i], out_buf[i]);
            }
        } else if len == 1 {
            emit(
                bucket.tags[0],
                crate::hash_to_range(params.k0, params.k1, params.range, bucket.slices[0]),
            );
        } else {
            let pad = bucket.slices[0];
            bucket.slices[len..lanes].fill(pad);
            let mapped = hash_same_word_count_batch(
                simd,
                params.init,
                params.ff,
                params.mapper,
                word_count,
                &bucket.slices,
            );
            let mut out_buf = [0u64; MAX_U64_LANES];
            simd.u64_store(mapped, &mut out_buf);
            for i in 0..len {
                emit(bucket.tags[i], out_buf[i]);
            }
        }
        bucket.len = 0;
    }

    #[inline(always)]
    fn push(&mut self, simd: S, slice: &'a [u8], tag: usize, emit: &mut impl FnMut(usize, u64)) {
        let lanes = S::U64_LANES;
        if lanes == 0 || lanes > MAX_U64_LANES {
            emit(
                tag,
                crate::hash_to_range(self.params.k0, self.params.k1, self.params.range, slice),
            );
            return;
        }

        let wc = slice.len() / 8;
        if wc < SMALL_BUCKETS {
            let bucket = &mut self.small[wc];
            let idx = bucket.len;
            bucket.slices[idx] = slice;
            bucket.tags[idx] = tag;
            bucket.len = idx + 1;
            if bucket.len == lanes {
                Self::flush_bucket(simd, self.params, wc, bucket, emit);
            }
        } else {
            if self.large.len > 0 && self.large_wc != wc {
                Self::flush_bucket(simd, self.params, self.large_wc, &mut self.large, emit);
            }
            self.large_wc = wc;
            let idx = self.large.len;
            self.large.slices[idx] = slice;
            self.large.tags[idx] = tag;
            self.large.len = idx + 1;
            if self.large.len == lanes {
                Self::flush_bucket(simd, self.params, self.large_wc, &mut self.large, emit);
            }
        }
    }

    #[inline(always)]
    fn finish(mut self, simd: S, emit: &mut impl FnMut(usize, u64)) {
        for wc in 0..SMALL_BUCKETS {
            if self.small[wc].len > 0 {
                Self::flush_bucket(simd, self.params, wc, &mut self.small[wc], emit);
            }
        }
        if self.large.len > 0 {
            Self::flush_bucket(simd, self.params, self.large_wc, &mut self.large, emit);
        }
    }
}

struct HashFixedIntoOp<'a, const N: usize> {
    k0: u64,
    k1: u64,
    range: u64,
    elements: &'a [[u8; N]],
    out: &'a mut [u64],
}

impl<S: Simd, const N: usize> Operation<S> for HashFixedIntoOp<'_, N> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        hash_fixed_slice_simd(simd, self.k0, self.k1, self.range, self.elements, self.out);
    }
}

#[derive(Clone, Copy)]
struct HashFixedToVecOp<'a, const N: usize> {
    k0: u64,
    k1: u64,
    range: u64,
    elements: &'a [[u8; N]],
}

impl<S: Simd, const N: usize> Operation<S> for HashFixedToVecOp<'_, N> {
    type Output = Vec<u64>;

    #[inline(always)]
    fn portable(self, simd: S) -> Vec<u64> {
        let mut out = vec![0u64; self.elements.len()];
        hash_fixed_slice_simd(simd, self.k0, self.k1, self.range, self.elements, &mut out);
        out
    }
}

struct HashBatchIntoOp<'a, T> {
    k0: u64,
    k1: u64,
    range: u64,
    elements: &'a [T],
    out: &'a mut [u64],
}

impl<S: Simd, T: AsRef<[u8]>> Operation<S> for HashBatchIntoOp<'_, T> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        assert_eq!(
            self.out.len(),
            self.elements.len(),
            "output slice length must match input element count"
        );
        if self.elements.is_empty() {
            return;
        }
        let mut hasher = BucketedHasher::new(simd, self.k0, self.k1, self.range);
        let out = self.out;
        let mut emit = |idx, hash| out[idx] = hash;
        for (idx, elem) in self.elements.iter().enumerate() {
            hasher.push(simd, elem.as_ref(), idx, &mut emit);
        }
        hasher.finish(simd, &mut emit);
    }
}

struct HashIndexedOp<'a, I> {
    k0: u64,
    k1: u64,
    range: u64,
    elements: I,
    out: &'a mut Vec<(u64, usize)>,
}

impl<'a, S: Simd, I> Operation<S> for HashIndexedOp<'_, I>
where
    I: IntoIterator<Item = (usize, &'a [u8])>,
{
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let mut hasher = BucketedHasher::new(simd, self.k0, self.k1, self.range);
        let out = self.out;
        let mut emit = |idx, hash| out.push((hash, idx));
        for (idx, elem) in self.elements {
            hasher.push(simd, elem, idx, &mut emit);
        }
        hasher.finish(simd, &mut emit);
    }
}

struct HashSortedUniqueOp<'a, I> {
    k0: u64,
    k1: u64,
    range: u64,
    count: usize,
    elements: I,
    out: &'a mut Vec<u64>,
}

impl<'a, S: Simd, I> Operation<S> for HashSortedUniqueOp<'_, I>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    type Output = Result<(), &'static str>;

    #[inline(always)]
    fn portable(self, simd: S) -> Result<(), &'static str> {
        let mut hasher = BucketedHasher::new(simd, self.k0, self.k1, self.range);
        let out = self.out;
        let mut emit = |_, hash| out.push(hash);
        let mut previous = &[][..];
        let mut seen = 0usize;
        for element in self.elements {
            if element <= previous || seen >= self.count {
                return Err("expected sorted unique nonempty GCS elements");
            }
            previous = element;
            seen += 1;
            hasher.push(simd, element, 0, &mut emit);
        }
        if seen != self.count {
            return Err("incorrect GCS element count");
        }
        hasher.finish(simd, &mut emit);
        Ok(())
    }
}

struct HashSortedUniqueFixedOp<'a, const N: usize, I> {
    k0: u64,
    k1: u64,
    range: u64,
    count: usize,
    elements: I,
    out: &'a mut Vec<u64>,
}

impl<'a, S: Simd, const N: usize, I> Operation<S> for HashSortedUniqueFixedOp<'_, N, I>
where
    I: IntoIterator<Item = &'a [u8; N]>,
{
    type Output = Result<(), &'static str>;

    #[inline(always)]
    fn portable(self, simd: S) -> Result<(), &'static str> {
        if N == 0 {
            if self.elements.into_iter().next().is_some() {
                return Err("expected sorted unique nonempty GCS elements");
            }
            if self.count != 0 {
                return Err("incorrect GCS element count");
            }
            return Ok(());
        }

        let lanes = S::U64_LANES;
        let init = SipState::from_splatted_keys(simd, self.k0, self.k1);
        let ff = simd.u64_splat(0xff);
        let mapper = RangeMapper::new(simd, self.range);

        let mut iter = self.elements.into_iter();
        let Some(first) = iter.next() else {
            if self.count != 0 {
                return Err("incorrect GCS element count");
            }
            return Ok(());
        };
        if self.count == 0 {
            return Err("expected sorted unique nonempty GCS elements");
        }

        let mut previous = first;
        let mut seen = 1usize;

        if lanes == 0 || lanes > MAX_U64_LANES {
            self.out
                .push(crate::hash_to_range(self.k0, self.k1, self.range, first));
            for element in iter {
                if element <= previous || seen >= self.count {
                    return Err("expected sorted unique nonempty GCS elements");
                }
                previous = element;
                seen += 1;
                self.out
                    .push(crate::hash_to_range(self.k0, self.k1, self.range, element));
            }
            if seen != self.count {
                return Err("incorrect GCS element count");
            }
            return Ok(());
        }

        let mut ptrs = [first; MAX_U64_LANES];
        let mut out_buf = [0u64; MAX_U64_LANES];
        let mut pending = 1usize;

        if lanes == 1 {
            let mapped = hash_fixed_lane_batch(simd, init, ff, mapper, &ptrs);
            simd.u64_store(mapped, &mut out_buf);
            self.out.push(out_buf[0]);
            pending = 0;
        }

        for element in iter {
            if element <= previous || seen >= self.count {
                return Err("expected sorted unique nonempty GCS elements");
            }
            previous = element;
            seen += 1;
            ptrs[pending] = element;
            pending += 1;
            if pending == lanes {
                let mapped = hash_fixed_lane_batch(simd, init, ff, mapper, &ptrs);
                simd.u64_store(mapped, &mut out_buf);
                self.out.extend_from_slice(&out_buf[..lanes]);
                pending = 0;
            }
        }

        if seen != self.count {
            return Err("incorrect GCS element count");
        }

        if pending == 1 {
            self.out
                .push(crate::hash_to_range(self.k0, self.k1, self.range, ptrs[0]));
        } else if pending >= 2 {
            let pad = ptrs[0];
            ptrs[pending..lanes].fill(pad);
            let mapped = hash_fixed_lane_batch(simd, init, ff, mapper, &ptrs);
            simd.u64_store(mapped, &mut out_buf);
            self.out.extend_from_slice(&out_buf[..pending]);
        }

        Ok(())
    }
}

/// Hashes a slice of fixed-size `N`-byte elements into `[0, range)` with the
/// BIP 158 SipHash-2-4 mapping, writing results into `out` in input order.
///
/// # Panics
///
/// Panics if `out.len() != elements.len()`.
pub fn hash_fixed_to_range_into<const N: usize>(
    k0: u64,
    k1: u64,
    range: u64,
    elements: &[[u8; N]],
    out: &mut [u64],
) {
    zakura_simd::dispatch(HashFixedIntoOp {
        k0,
        k1,
        range,
        elements,
        out,
    });
}

/// Hashes a slice of fixed-size `N`-byte elements into `[0, range)` with the
/// BIP 158 SipHash-2-4 mapping, returning results in input order.
pub fn hash_fixed_to_range<const N: usize>(
    k0: u64,
    k1: u64,
    range: u64,
    elements: &[[u8; N]],
) -> Vec<u64> {
    zakura_simd::dispatch(HashFixedToVecOp {
        k0,
        k1,
        range,
        elements,
    })
}

/// Hashes a batch of arbitrary-length elements into `[0, range)` with the
/// BIP 158 SipHash-2-4 mapping, writing results into `out` in input order.
///
/// Elements sharing the same 8-byte block count (`len / 8`) are automatically
/// grouped into full SIMD lanes.
///
/// # Panics
///
/// Panics if `out.len() != elements.len()`.
pub fn hash_batch_to_range_into<T: AsRef<[u8]>>(
    k0: u64,
    k1: u64,
    range: u64,
    elements: &[T],
    out: &mut [u64],
) {
    zakura_simd::dispatch(HashBatchIntoOp {
        k0,
        k1,
        range,
        elements,
        out,
    });
}

/// Hashes a batch of arbitrary-length elements into `[0, range)` with the
/// BIP 158 SipHash-2-4 mapping, returning results in input order.
pub fn hash_batch_to_range<T: AsRef<[u8]>>(
    k0: u64,
    k1: u64,
    range: u64,
    elements: &[T],
) -> Vec<u64> {
    let mut out = vec![0u64; elements.len()];
    hash_batch_to_range_into(k0, k1, range, elements, &mut out);
    out
}

/// Hashes an iterator of `(index, element)` pairs into `[0, range)` and appends
/// `(hash, index)` pairs to `out`.
///
/// Output order is unspecified because elements are grouped by 8-byte block
/// count for SIMD batching; callers that require sorted order should sort `out`.
pub fn hash_indexed_to_range<'a>(
    k0: u64,
    k1: u64,
    range: u64,
    elements: impl IntoIterator<Item = (usize, &'a [u8])>,
    out: &mut Vec<(u64, usize)>,
) {
    zakura_simd::dispatch(HashIndexedOp {
        k0,
        k1,
        range,
        elements,
        out,
    });
}

/// Validates and hashes sorted, unique, nonempty elements for [`crate::GcsFilterWriter`].
pub(crate) fn hash_sorted_unique_to_range<'a>(
    k0: u64,
    k1: u64,
    range: u64,
    count: usize,
    elements: impl IntoIterator<Item = &'a [u8]>,
    out: &mut Vec<u64>,
) -> Result<(), &'static str> {
    zakura_simd::dispatch(HashSortedUniqueOp {
        k0,
        k1,
        range,
        count,
        elements,
        out,
    })
}

/// Validates and hashes sorted, unique, fixed-size elements for [`crate::GcsFilterWriter`].
pub(crate) fn hash_sorted_unique_fixed_to_range<'a, const N: usize>(
    k0: u64,
    k1: u64,
    range: u64,
    count: usize,
    elements: impl IntoIterator<Item = &'a [u8; N]>,
    out: &mut Vec<u64>,
) -> Result<(), &'static str> {
    zakura_simd::dispatch(HashSortedUniqueFixedOp {
        k0,
        k1,
        range,
        count,
        elements,
        out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zakura_simd::{check_consistent, check_dispatch};

    const KEYS: [(u64, u64); 3] = [
        (0, 0),
        (u64::MAX, 17),
        (0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908),
    ];

    const RANGES: [u64; 7] = [
        0,
        1,
        2,
        784_931 * 1024,
        // `u32::MAX` widens losslessly to `u64`.
        u32::MAX as u64,
        (1u64 << 32) + 12345,
        u64::MAX,
    ];

    fn make_fixed<const N: usize>(count: usize, seed: u8) -> Vec<[u8; N]> {
        (0..count)
            .map(|i| {
                let mut elem = [0u8; N];
                for (j, byte) in elem.iter_mut().enumerate() {
                    *byte = seed
                        .wrapping_add((i.wrapping_mul(31) ^ j.wrapping_mul(17)) as u8)
                        .wrapping_add((i >> 8) as u8);
                }
                elem
            })
            .collect()
    }

    fn verify_fixed<const N: usize>() {
        for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 25] {
            let elements = make_fixed::<N>(count, N as u8);
            for (k0, k1) in KEYS {
                for range in RANGES {
                    let expected: Vec<u64> = elements
                        .iter()
                        .map(|elem| crate::hash_to_range(k0, k1, range, elem))
                        .collect();

                    let actual = check_dispatch(HashFixedToVecOp {
                        k0,
                        k1,
                        range,
                        elements: &elements,
                    });
                    assert_eq!(
                        actual, expected,
                        "fixed N={N}, count={count}, keys=({k0:#x}, {k1:#x}), range={range:#x}"
                    );
                    assert_eq!(hash_fixed_to_range(k0, k1, range, &elements), expected);

                    let mut into_out = vec![0xdead_beef_u64; count];
                    hash_fixed_to_range_into(k0, k1, range, &elements, &mut into_out);
                    assert_eq!(into_out, expected);
                }
            }
        }
    }

    #[test]
    fn fixed_lengths_match_scalar_across_all_backends() {
        verify_fixed::<0>();
        verify_fixed::<1>();
        verify_fixed::<7>();
        verify_fixed::<8>();
        verify_fixed::<16>();
        verify_fixed::<23>();
        verify_fixed::<25>();
        verify_fixed::<35>();
        verify_fixed::<43>();
        verify_fixed::<64>();
        verify_fixed::<256>();
    }

    #[derive(Clone, Copy)]
    struct HashBatchToVecOp<'a> {
        k0: u64,
        k1: u64,
        range: u64,
        elements: &'a [&'a [u8]],
    }

    impl<S: Simd> Operation<S> for HashBatchToVecOp<'_> {
        type Output = Vec<u64>;

        #[inline(always)]
        fn portable(self, simd: S) -> Vec<u64> {
            let mut out = vec![0u64; self.elements.len()];
            HashBatchIntoOp {
                k0: self.k0,
                k1: self.k1,
                range: self.range,
                elements: self.elements,
                out: &mut out,
            }
            .portable(simd);
            out
        }
    }

    #[test]
    fn mixed_length_batch_matches_scalar_across_all_backends() {
        let lengths = [
            0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 25, 31, 32, 35, 43, 63, 64, 65, 99,
            128, 255, 256, 257,
        ];
        // Build an interleaved mixed-length corpus exercising every small bucket,
        // partial flushes, full flushes, and large-bucket word-count transitions.
        let owned: Vec<Vec<u8>> = (0..120)
            .map(|i| {
                let len = lengths[i % lengths.len()];
                (0..len)
                    .map(|j| ((i * 37 + j * 13 + 7) & 0xff) as u8)
                    .collect()
            })
            .collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        for &batch_len in &[0usize, 1, 2, 3, 7, 8, 9, 17, 33, 64, slices.len()] {
            let batch = &slices[..batch_len];
            for (k0, k1) in KEYS {
                for range in RANGES {
                    let expected: Vec<u64> = batch
                        .iter()
                        .map(|elem| crate::hash_to_range(k0, k1, range, elem))
                        .collect();

                    let actual = check_dispatch(HashBatchToVecOp {
                        k0,
                        k1,
                        range,
                        elements: batch,
                    });
                    assert_eq!(
                        actual, expected,
                        "batch_len={batch_len}, keys=({k0:#x}, {k1:#x}), range={range:#x}"
                    );
                    assert_eq!(hash_batch_to_range(k0, k1, range, batch), expected);
                }
            }
        }
    }

    #[test]
    fn indexed_and_sorted_unique_ops_consistent_across_all_backends() {
        let owned: Vec<Vec<u8>> = (0u32..45)
            .map(|i| {
                let len = match i % 5 {
                    0 => 23,
                    1 => 25,
                    2 => 35,
                    3 => 43,
                    _ => 70,
                };
                let mut v = vec![0u8; len];
                v[0..4].copy_from_slice(&i.to_be_bytes());
                for (j, byte) in v[4..].iter_mut().enumerate() {
                    *byte = ((i as usize * 19 + j * 7) & 0xff) as u8;
                }
                v
            })
            .collect();
        let mut sorted_owned = owned.clone();
        sorted_owned.sort();
        sorted_owned.dedup();

        let (k0, k1) = KEYS[2];
        let range = 1_569_792 * sorted_owned.len() as u64;

        let mut expected_indexed: Vec<(u64, usize)> = owned
            .iter()
            .enumerate()
            .map(|(idx, e)| (crate::hash_to_range(k0, k1, range, e), idx))
            .collect();
        expected_indexed.sort_unstable();

        #[derive(Clone, Copy)]
        struct IndexedTestOp<'a> {
            k0: u64,
            k1: u64,
            range: u64,
            items: &'a [Vec<u8>],
        }
        impl<S: Simd> Operation<S> for IndexedTestOp<'_> {
            type Output = Vec<(u64, usize)>;
            fn portable(self, simd: S) -> Vec<(u64, usize)> {
                let mut out = Vec::with_capacity(self.items.len());
                HashIndexedOp {
                    k0: self.k0,
                    k1: self.k1,
                    range: self.range,
                    elements: self
                        .items
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (i, v.as_slice())),
                    out: &mut out,
                }
                .portable(simd);
                out.sort_unstable();
                out
            }
        }

        let indexed_actual = check_dispatch(IndexedTestOp {
            k0,
            k1,
            range,
            items: &owned,
        });
        assert_eq!(indexed_actual, expected_indexed);

        let mut expected_sorted: Vec<u64> = sorted_owned
            .iter()
            .map(|e| crate::hash_to_range(k0, k1, range, e))
            .collect();
        expected_sorted.sort_unstable();

        #[derive(Clone, Copy)]
        struct SortedUniqueTestOp<'a> {
            k0: u64,
            k1: u64,
            range: u64,
            items: &'a [Vec<u8>],
        }
        impl<S: Simd> Operation<S> for SortedUniqueTestOp<'_> {
            type Output = Vec<u64>;
            fn portable(self, simd: S) -> Vec<u64> {
                let mut out = Vec::with_capacity(self.items.len());
                HashSortedUniqueOp {
                    k0: self.k0,
                    k1: self.k1,
                    range: self.range,
                    count: self.items.len(),
                    elements: self.items.iter().map(Vec::as_slice),
                    out: &mut out,
                }
                .portable(simd)
                .unwrap();
                out.sort_unstable();
                out
            }
        }

        let sorted_actual = check_dispatch(SortedUniqueTestOp {
            k0,
            k1,
            range,
            items: &sorted_owned,
        });
        assert_eq!(sorted_actual, expected_sorted);

        let mut fixed_sorted = make_fixed::<43>(37, 0x5a);
        fixed_sorted.sort();
        fixed_sorted.dedup();
        let mut expected_fixed_sorted: Vec<u64> = fixed_sorted
            .iter()
            .map(|e| crate::hash_to_range(k0, k1, range, e))
            .collect();
        expected_fixed_sorted.sort_unstable();

        #[derive(Clone, Copy)]
        struct SortedUniqueFixedTestOp<'a, const N: usize> {
            k0: u64,
            k1: u64,
            range: u64,
            items: &'a [[u8; N]],
        }
        impl<S: Simd, const N: usize> Operation<S> for SortedUniqueFixedTestOp<'_, N> {
            type Output = Vec<u64>;
            fn portable(self, simd: S) -> Vec<u64> {
                let mut out = Vec::with_capacity(self.items.len());
                HashSortedUniqueFixedOp {
                    k0: self.k0,
                    k1: self.k1,
                    range: self.range,
                    count: self.items.len(),
                    elements: self.items.iter(),
                    out: &mut out,
                }
                .portable(simd)
                .unwrap();
                out.sort_unstable();
                out
            }
        }

        check_consistent(|| SortedUniqueFixedTestOp {
            k0,
            k1,
            range,
            items: &fixed_sorted,
        });
        let fixed_sorted_actual = check_dispatch(SortedUniqueFixedTestOp {
            k0,
            k1,
            range,
            items: &fixed_sorted,
        });
        assert_eq!(fixed_sorted_actual, expected_fixed_sorted);
    }

    #[test]
    fn mulhi_u64_edge_cases_match_u128() {
        let values = [
            0u64,
            1,
            2,
            0xffff_ffff,
            1 << 32,
            (1 << 32) - 1,
            (1 << 32) + 1,
            0x8000_0000_0000_0000,
            0xffff_ffff_0000_0000,
            0x0000_0000_ffff_ffff,
            u64::MAX - 1,
            u64::MAX,
        ];
        #[derive(Clone, Copy)]
        struct MulHiOp {
            a: u64,
            b: u64,
        }
        impl<S: Simd> Operation<S> for MulHiOp {
            type Output = u64;
            fn portable(self, simd: S) -> u64 {
                let mapper = RangeMapper::new(simd, self.b);
                let res = mapper.map(simd, simd.u64_splat(self.a));
                let mut out = [0u64; MAX_U64_LANES];
                simd.u64_store(res, &mut out);
                for lane in 0..S::U64_LANES {
                    assert_eq!(out[lane], out[0]);
                }
                out[0]
            }
        }
        for &a in &values {
            for &b in &values {
                let expected = ((u128::from(a) * u128::from(b)) >> 64) as u64;
                let actual = check_dispatch(MulHiOp { a, b });
                assert_eq!(actual, expected, "a={a:#x}, b={b:#x}");
            }
        }
    }
}
