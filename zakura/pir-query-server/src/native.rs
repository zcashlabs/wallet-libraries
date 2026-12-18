//! Native operations owned by the query-server role.
use rayon::prelude::*;
pub use reinspiring::native::{NativeKeys, NativePreprocessed, NativeSecret};
use std::borrow::Borrow;
use zakura_pir_protocol::native::bits::{contiguous_bytes_to_u64s, u64s_to_contiguous_bytes};
pub use zakura_pir_protocol::native::*;
pub use zakura_pir_server_core::native::{ProfilePublicationExt, publish};
/// Operations available only to this role.
pub trait ProfileQueryExt {
    /// Parses an upload whose selection was sent at `bits`, one of the
    /// profile's widths, into its packing key and the selection lifted back
    /// to `q`.
    ///
    /// The lift is the same for either rounding rule: a coefficient sent at
    /// `bits` stands for itself times `2^(Q_BITS - bits)`.
    fn parse_bits(
        &self,
        setup: &NativeSetup,
        bytes: &[u8],
        rows: usize,
        bits: usize,
    ) -> Result<(NativeKeys, Vec<u64>), String>;
    /// Parses an upload at whichever width its exact length names.
    fn parse_accepted(
        &self,
        setup: &NativeSetup,
        bytes: &[u8],
        rows: usize,
    ) -> Result<(NativeKeys, Vec<u64>), String>;
    /// Parses a full or prefix upload and returns the selection over every
    /// row; see the free [`parse_selection`].
    fn parse_selection(
        &self,
        setup: &NativeSetup,
        bytes: &[u8],
        query_rows: usize,
        rows: usize,
    ) -> Result<(NativeKeys, Vec<u64>), String>;
    /// Prepares one uploaded key for every block, then finishes each block
    /// with its scan result. Returns the switched response bodies.
    fn pack<B: Borrow<NativePreprocessed> + Sync>(
        &self,
        blocks: &[B],
        keys: &NativeKeys,
        intermediate: &[u64],
    ) -> Result<Vec<u8>, String>;
    /// Rounds response bodies to `response_bits` and bit-packs them.
    fn response(&self, bodies: &[u64]) -> Vec<u8>;
}
impl ProfileQueryExt for Profile {
    /// Parses an upload whose selection was sent at `bits`, one of the
    /// profile's widths, into its packing key and the selection lifted back
    /// to `q`.
    ///
    /// The lift is the same for either rounding rule: a coefficient sent at
    /// `bits` stands for itself times `2^(Q_BITS - bits)`.
    fn parse_bits(
        &self,
        setup: &NativeSetup,
        bytes: &[u8],
        rows: usize,
        bits: usize,
    ) -> Result<(NativeKeys, Vec<u64>), String> {
        if !(Some(bits) == self.nearest_bits || bits == self.dithered_bits)
            || rows == 0
            || !rows.is_multiple_of(D)
            || bytes.len() != self.request_len_bits(rows, bits)
        {
            return Err("native query framing".into());
        }
        let key_bytes = self.key_bytes();
        let keys = NativeKeys::from_kg_words(
            setup,
            &contiguous_bytes_to_u64s(&bytes[..key_bytes], Q_BITS),
        )
        .map_err(|e| e.to_string())?;
        let mut query = contiguous_bytes_to_u64s(&bytes[key_bytes..], bits);
        // The packing leaves up to seven padding bits, which decode as one
        // extra coefficient when they fill a whole word. They are never part
        // of the query.
        query.truncate(rows);
        if query.len() != rows {
            return Err("native query framing".into());
        }
        let lift = Q_BITS - bits;
        for x in &mut query {
            *x <<= lift;
        }
        Ok((keys, query))
    }

    /// Parses an upload at whichever width its exact length names.
    fn parse_accepted(
        &self,
        setup: &NativeSetup,
        bytes: &[u8],
        rows: usize,
    ) -> Result<(NativeKeys, Vec<u64>), String> {
        let bits = self
            .accepted_query_bits(rows, bytes.len())
            .ok_or("native query framing")?;
        self.parse_bits(setup, bytes, rows, bits)
    }

    /// Parses a full or prefix upload and returns the selection over every
    /// row; see the free [`parse_selection`].
    fn parse_selection(
        &self,
        setup: &NativeSetup,
        bytes: &[u8],
        query_rows: usize,
        rows: usize,
    ) -> Result<(NativeKeys, Vec<u64>), String> {
        if rows == 0 || !rows.is_multiple_of(D) {
            return Err("native query framing".into());
        }
        let (sent, bits) = self
            .accepted_query_shape(rows, query_rows, bytes.len())
            .ok_or("native query framing")?;
        let (keys, mut query) = self.parse_bits(setup, bytes, sent, bits)?;
        query.resize(rows, 0);
        Ok((keys, query))
    }

    /// Prepares one uploaded key for every block, then finishes each block
    /// with its scan result. Returns the switched response bodies.
    fn pack<B: Borrow<NativePreprocessed> + Sync>(
        &self,
        blocks: &[B],
        keys: &NativeKeys,
        intermediate: &[u64],
    ) -> Result<Vec<u8>, String> {
        if blocks.is_empty()
            || intermediate.len() != blocks.len() * D
            || intermediate.iter().any(|&x| x >= Q)
        {
            return Err("native intermediate shape".into());
        }
        let prepared = blocks[0]
            .borrow()
            .prepare_keys(keys)
            .map_err(|e| e.to_string())?;
        let packed = blocks
            .par_iter()
            .zip(intermediate.par_chunks_exact(D))
            .map(|(p, b)| p.borrow().prepare_pack(&prepared)?.finish_two_mask(b))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let values = packed
            .iter()
            .flat_map(|ct| ct.rows().2.iter().copied())
            .collect::<Vec<_>>();
        Ok(self.response(&values))
    }

    /// Rounds response bodies to `response_bits` and bit-packs them.
    fn response(&self, bodies: &[u64]) -> Vec<u8> {
        let switched = round_slice(bodies, self.response_bits);
        u64s_to_contiguous_bytes(&switched, self.response_bits)
    }
}
/// Parses a 49-bit upload into its packing key and the selection lifted back
/// to `q`.
pub fn parse_with(
    setup: &NativeSetup,
    bytes: &[u8],
    rows: usize,
) -> Result<(NativeKeys, Vec<u64>), String> {
    parse_bits(setup, bytes, rows, QUERY_BITS)
}

/// Parses an upload at whichever accepted width its exact length names; see
/// [`accepted_query_bits`]. Any other length is refused.
pub fn parse_accepted(
    setup: &NativeSetup,
    bytes: &[u8],
    rows: usize,
) -> Result<(NativeKeys, Vec<u64>), String> {
    P16.parse_accepted(setup, bytes, rows)
}

/// Parses an upload whose selection was sent at `bits`, which must be
/// [`QUERY_BITS`] or [`DITHERED_QUERY_BITS`], into its packing key and the
/// selection lifted back to `q`.
///
/// The lift is the same for either rounding rule: a coefficient sent at
/// `bits` stands for itself times `2^(Q_BITS - bits)`.
pub fn parse_bits(
    setup: &NativeSetup,
    bytes: &[u8],
    rows: usize,
    bits: usize,
) -> Result<(NativeKeys, Vec<u64>), String> {
    P16.parse_bits(setup, bytes, rows, bits)
}

/// Parses an upload over every one of `rows`, or over only the first
/// `query_rows`, at either accepted width ([`accepted_query_shape`]), and
/// returns the selection over every row, zero past what was sent.
///
/// A client may send the shorter upload when every row from `query_rows` on is
/// zero: those selection coefficients multiply zero rows, so the scan, and
/// therefore the response, is bit-identical to the full upload's. Encrypted
/// under a prefix of the full-shape masks and rounded to nearest, the shorter
/// upload is byte for byte the full one's prefix. `query_rows` must come from public,
/// session-bound geometry that every client of the table shares, never from
/// the target.
pub fn parse_selection(
    setup: &NativeSetup,
    bytes: &[u8],
    query_rows: usize,
    rows: usize,
) -> Result<(NativeKeys, Vec<u64>), String> {
    P16.parse_selection(setup, bytes, query_rows, rows)
}

/// Prepares one uploaded key for every block, then finishes each block with
/// its scan result. Returns the switched response bodies.
pub fn pack<B: Borrow<NativePreprocessed> + Sync>(
    blocks: &[B],
    keys: &NativeKeys,
    intermediate: &[u64],
) -> Result<Vec<u8>, String> {
    P16.pack(blocks, keys, intermediate)
}

/// Rounds response bodies to `RESPONSE_BITS` and bit-packs them.
pub fn response(bodies: &[u64]) -> Vec<u8> {
    P16.response(bodies)
}

#[cfg(any(test, feature = "testing"))]
pub mod test_server {
    use super::*;
    use zakura_pir_server_core::native::{hint, preprocess};

    /// An in-memory database of u16 coefficients, `db[col][row]`, with the
    /// preprocessing and published two-mask material a server would hold.
    pub struct Database {
        db: Vec<Vec<u16>>,
        setup: NativeSetup,
        blocks: Vec<NativePreprocessed>,
        public: Vec<u8>,
    }

    impl Database {
        /// `rows` and `cols` must be multiples of [`D`]; `masks` come from
        /// [`public_query_masks`] over the same shape, and `packing_seed` is
        /// the seed the client passes to [`packing_setup`].
        pub fn new(db: Vec<Vec<u16>>, masks: &[Vec<u64>], packing_seed: [u8; 32]) -> Self {
            let setup = packing_setup(packing_seed);
            let cols = db.len();
            let rows = db[0].len();
            assert!(cols.is_multiple_of(D) && rows.is_multiple_of(D));
            let hint = hint(masks, rows, cols, |c| db[c].as_slice()).unwrap();
            let blocks = preprocess(&setup, &hint).unwrap();
            let public = publish(&blocks).unwrap();
            Self {
                db,
                setup,
                blocks,
                public,
            }
        }

        /// Published two-mask material, [`public_len`] bytes.
        pub fn public(&self) -> &[u8] {
            &self.public
        }

        /// Answers a [`prepare_with`] or [`prepare_dithered`] payload with a
        /// [`response_len`] body. The selection may cover every row or, as a
        /// client omits rows that hold no data, a whole-block prefix; its
        /// row count and width come from the exact payload length, and any
        /// other length panics.
        pub fn answer(&self, payload: &[u8]) -> Vec<u8> {
            let (rows, bits) = (D..=self.db[0].len())
                .step_by(D)
                .find_map(|rows| accepted_query_bits(rows, payload.len()).map(|b| (rows, b)))
                .expect("a full or whole-block prefix selection at a supported width");
            let (keys, query) = parse_bits(&self.setup, payload, rows, bits).unwrap();
            let scan = scan_u16_columns(&self.db, &query);
            pack(&self.blocks, &keys, &scan).unwrap()
        }
    }
}

#[cfg(any(test, feature = "receiver", feature = "testing"))]
mod scan {
    use super::Q;
    use rayon::prelude::*;
    use zakura_simd::{Neon, Operation, Simd, X86V4C};

    const COL_BLOCK: usize = 4;

    #[cfg(any(test, feature = "receiver"))]
    #[derive(Clone, Copy)]
    pub(super) struct ScanU8Columns<'a> {
        pub(super) values: &'a [u8],
        pub(super) rows: usize,
        pub(super) query: &'a [u64],
    }

    #[cfg(any(test, feature = "receiver"))]
    struct ScanU8Block4<'a> {
        chunk: &'a [u8],
        rows: usize,
        main_rows: usize,
        q_perm: &'a [u64],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "receiver"))]
    impl<S: Simd> Operation<S> for ScanU8Block4<'_> {
        type Output = [u64; COL_BLOCK];

        #[inline(always)]
        fn portable(self, simd: S) -> [u64; COL_BLOCK] {
            let (c0, rest) = self.chunk.split_at(self.rows);
            let (c1, rest) = rest.split_at(self.rows);
            let (c2, c3) = rest.split_at(self.rows);
            let cols = [c0, c1, c2, c3];
            let lanes = S::U64_LANES;
            let block_rows = S::U8_LANES;
            let zero = simd.u64_splat(0);
            let mask_ff = simd.u64_splat(0xFF);
            let mut acc_lo = [zero; COL_BLOCK];
            let mut acc_hi = [zero; COL_BLOCK];

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = [
                    simd.u8_to_u64(simd.u8_load(&c0[r..])),
                    simd.u8_to_u64(simd.u8_load(&c1[r..])),
                    simd.u8_to_u64(simd.u8_load(&c2[r..])),
                    simd.u8_to_u64(simd.u8_load(&c3[r..])),
                ];
                for m in 0..8 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    let b_hi = simd.u64_shr::<32>(b);
                    for c in 0..COL_BLOCK {
                        let a = if m == 7 {
                            v[c]
                        } else {
                            let low = simd.u64_and(v[c], mask_ff);
                            v[c] = simd.u64_shr::<8>(v[c]);
                            low
                        };
                        acc_lo[c] = simd.u64_add(acc_lo[c], simd.u64_mul_lo32(a, b));
                        acc_hi[c] = simd.u64_add(acc_hi[c], simd.u64_mul_lo32(a, b_hi));
                    }
                }
            }

            finalize_u8_block(simd, cols, acc_lo, acc_hi, self.main_rows, self.tail_query)
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> [u64; COL_BLOCK]
        where
            S: X86V4C,
        {
            let (c0, rest) = self.chunk.split_at(self.rows);
            let (c1, rest) = rest.split_at(self.rows);
            let (c2, c3) = rest.split_at(self.rows);
            let cols = [c0, c1, c2, c3];
            let lanes = S::U64_LANES;
            let block_rows = S::U8_LANES;
            let zero = simd.u64_splat(0);
            let mask_ff = simd.u64_splat(0xFF);
            let mask_lo32 = simd.u64_splat(0xFFFF_FFFF);
            let mut acc_lo = [zero; COL_BLOCK];
            let mut acc_hi = [zero; COL_BLOCK];

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = [
                    simd.u8_to_u64(simd.u8_load(&c0[r..])),
                    simd.u8_to_u64(simd.u8_load(&c1[r..])),
                    simd.u8_to_u64(simd.u8_load(&c2[r..])),
                    simd.u8_to_u64(simd.u8_load(&c3[r..])),
                ];
                for m in 0..8 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    // Each product `a * b_half` is `< 2^8 * 2^32 = 2^40 < 2^52`, so two
                    // `VPMADD52LUQ` instructions accumulate the exact 64-bit wrapping sums.
                    let b_lo = simd.u64_and(b, mask_lo32);
                    let b_hi = simd.u64_shr::<32>(b);
                    for c in 0..COL_BLOCK {
                        let a = if m == 7 {
                            v[c]
                        } else {
                            let low = simd.u64_and(v[c], mask_ff);
                            v[c] = simd.u64_shr::<8>(v[c]);
                            low
                        };
                        acc_lo[c] = simd.u64_madd52lo(acc_lo[c], a, b_lo);
                        acc_hi[c] = simd.u64_madd52lo(acc_hi[c], a, b_hi);
                    }
                }
            }

            finalize_u8_block(simd, cols, acc_lo, acc_hi, self.main_rows, self.tail_query)
        }
    }

    #[cfg(any(test, feature = "receiver"))]
    struct ScanU8Col1<'a> {
        col: &'a [u8],
        main_rows: usize,
        q_perm: &'a [u64],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "receiver"))]
    impl<S: Simd> Operation<S> for ScanU8Col1<'_> {
        type Output = u64;

        #[inline(always)]
        fn portable(self, simd: S) -> u64 {
            let lanes = S::U64_LANES;
            let block_rows = S::U8_LANES;
            let mask_ff = simd.u64_splat(0xFF);
            let mut acc_lo = simd.u64_splat(0);
            let mut acc_hi = simd.u64_splat(0);

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = simd.u8_to_u64(simd.u8_load(&self.col[r..]));
                for m in 0..8 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    let b_hi = simd.u64_shr::<32>(b);
                    let a = if m == 7 {
                        v
                    } else {
                        let low = simd.u64_and(v, mask_ff);
                        v = simd.u64_shr::<8>(v);
                        low
                    };
                    acc_lo = simd.u64_add(acc_lo, simd.u64_mul_lo32(a, b));
                    acc_hi = simd.u64_add(acc_hi, simd.u64_mul_lo32(a, b_hi));
                }
            }

            finalize_u8_col(
                simd,
                self.col,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> u64
        where
            S: X86V4C,
        {
            let lanes = S::U64_LANES;
            let block_rows = S::U8_LANES;
            let mask_ff = simd.u64_splat(0xFF);
            let mask_lo32 = simd.u64_splat(0xFFFF_FFFF);
            let mut acc_lo = simd.u64_splat(0);
            let mut acc_hi = simd.u64_splat(0);

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = simd.u8_to_u64(simd.u8_load(&self.col[r..]));
                for m in 0..8 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    let b_lo = simd.u64_and(b, mask_lo32);
                    let b_hi = simd.u64_shr::<32>(b);
                    let a = if m == 7 {
                        v
                    } else {
                        let low = simd.u64_and(v, mask_ff);
                        v = simd.u64_shr::<8>(v);
                        low
                    };
                    acc_lo = simd.u64_madd52lo(acc_lo, a, b_lo);
                    acc_hi = simd.u64_madd52lo(acc_hi, a, b_hi);
                }
            }

            finalize_u8_col(
                simd,
                self.col,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }
    }

    #[cfg(any(test, feature = "receiver"))]
    struct ScanU8Block4Neon<'a> {
        chunk: &'a [u8],
        rows: usize,
        main_rows: usize,
        q_lo: &'a [u32],
        q_hi: &'a [u32],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "receiver"))]
    impl<S: Neon> Operation<S> for ScanU8Block4Neon<'_> {
        type Output = [u64; COL_BLOCK];

        #[inline(always)]
        fn portable(self, simd: S) -> [u64; COL_BLOCK] {
            let (c0, rest) = self.chunk.split_at(self.rows);
            let (c1, rest) = rest.split_at(self.rows);
            let (c2, c3) = rest.split_at(self.rows);
            let cols = [c0, c1, c2, c3];
            let mask_ff = simd.u32_splat(0xFF);
            let zero = simd.u64_splat(0);
            let mut acc_lo = [zero; COL_BLOCK];
            let mut acc_hi = [zero; COL_BLOCK];

            for r in (0..self.main_rows).step_by(16) {
                let mut v = [
                    simd.u8_to_u32(simd.u8_load(&c0[r..])),
                    simd.u8_to_u32(simd.u8_load(&c1[r..])),
                    simd.u8_to_u32(simd.u8_load(&c2[r..])),
                    simd.u8_to_u32(simd.u8_load(&c3[r..])),
                ];
                for m in 0..4 {
                    let b_lo = simd.u32_load(&self.q_lo[r + m * 4..]);
                    let b_hi = simd.u32_load(&self.q_hi[r + m * 4..]);
                    for c in 0..COL_BLOCK {
                        let a = if m == 3 {
                            v[c]
                        } else {
                            let low = simd.u32_and(v[c], mask_ff);
                            v[c] = simd.u32_shr::<8>(v[c]);
                            low
                        };
                        acc_lo[c] = simd.u32_widen_madd_lo(acc_lo[c], a, b_lo);
                        acc_lo[c] = simd.u32_widen_madd_hi(acc_lo[c], a, b_lo);
                        acc_hi[c] = simd.u32_widen_madd_lo(acc_hi[c], a, b_hi);
                        acc_hi[c] = simd.u32_widen_madd_hi(acc_hi[c], a, b_hi);
                    }
                }
            }

            finalize_u8_block(simd, cols, acc_lo, acc_hi, self.main_rows, self.tail_query)
        }
    }

    #[cfg(any(test, feature = "receiver"))]
    struct ScanU8Col1Neon<'a> {
        col: &'a [u8],
        main_rows: usize,
        q_lo: &'a [u32],
        q_hi: &'a [u32],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "receiver"))]
    impl<S: Neon> Operation<S> for ScanU8Col1Neon<'_> {
        type Output = u64;

        #[inline(always)]
        fn portable(self, simd: S) -> u64 {
            let mask_ff = simd.u32_splat(0xFF);
            let mut acc_lo = simd.u64_splat(0);
            let mut acc_hi = simd.u64_splat(0);

            for r in (0..self.main_rows).step_by(16) {
                let mut v = simd.u8_to_u32(simd.u8_load(&self.col[r..]));
                for m in 0..4 {
                    let b_lo = simd.u32_load(&self.q_lo[r + m * 4..]);
                    let b_hi = simd.u32_load(&self.q_hi[r + m * 4..]);
                    let a = if m == 3 {
                        v
                    } else {
                        let low = simd.u32_and(v, mask_ff);
                        v = simd.u32_shr::<8>(v);
                        low
                    };
                    acc_lo = simd.u32_widen_madd_lo(acc_lo, a, b_lo);
                    acc_lo = simd.u32_widen_madd_hi(acc_lo, a, b_lo);
                    acc_hi = simd.u32_widen_madd_lo(acc_hi, a, b_hi);
                    acc_hi = simd.u32_widen_madd_hi(acc_hi, a, b_hi);
                }
            }

            finalize_u8_col(
                simd,
                self.col,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }
    }

    #[cfg(any(test, feature = "receiver"))]
    #[inline(always)]
    fn finalize_u8_col<S: Simd>(
        simd: S,
        col: &[u8],
        acc_lo: S::U64,
        acc_hi: S::U64,
        main_rows: usize,
        tail_query: &[u64],
    ) -> u64 {
        let combined = simd.u64_add(acc_lo, simd.u64_shl::<32>(acc_hi));
        let mut sum = simd.u64_sum(combined);
        for (&a, &b) in col[main_rows..].iter().zip(tail_query) {
            sum = sum.wrapping_add(u64::from(a).wrapping_mul(b));
        }
        sum & (Q - 1)
    }

    #[cfg(any(test, feature = "receiver"))]
    #[inline(always)]
    fn finalize_u8_block<S: Simd>(
        simd: S,
        cols: [&[u8]; COL_BLOCK],
        acc_lo: [S::U64; COL_BLOCK],
        acc_hi: [S::U64; COL_BLOCK],
        main_rows: usize,
        tail_query: &[u64],
    ) -> [u64; COL_BLOCK] {
        core::array::from_fn(|c| {
            finalize_u8_col(simd, cols[c], acc_lo[c], acc_hi[c], main_rows, tail_query)
        })
    }

    #[cfg(any(test, feature = "receiver"))]
    impl<S: Simd> Operation<S> for ScanU8Columns<'_> {
        type Output = Vec<u64>;

        fn portable(self, simd: S) -> Vec<u64> {
            if self.rows == 0 || self.values.is_empty() {
                return Vec::new();
            }
            let lanes = S::U64_LANES;
            let block_rows = S::U8_LANES;
            let main_rows = (self.rows / block_rows) * block_rows;
            let mut q_perm = vec![0u64; main_rows];
            for r in (0..main_rows).step_by(block_rows) {
                for m in 0..8 {
                    for k in 0..lanes {
                        q_perm[r + m * lanes + k] = self.query[r + 8 * k + m];
                    }
                }
            }
            let tail_query = &self.query[main_rows..];
            let cols = self.values.len() / self.rows;
            let mut out = vec![0u64; cols];
            out.par_chunks_mut(COL_BLOCK)
                .zip(self.values.par_chunks(COL_BLOCK * self.rows))
                .for_each(|(out_chunk, val_chunk)| {
                    if out_chunk.len() == COL_BLOCK {
                        let res = simd.execute(ScanU8Block4 {
                            chunk: val_chunk,
                            rows: self.rows,
                            main_rows,
                            q_perm: &q_perm,
                            tail_query,
                        });
                        out_chunk.copy_from_slice(&res);
                    } else {
                        for (slot, col) in
                            out_chunk.iter_mut().zip(val_chunk.chunks_exact(self.rows))
                        {
                            *slot = simd.execute(ScanU8Col1 {
                                col,
                                main_rows,
                                q_perm: &q_perm,
                                tail_query,
                            });
                        }
                    }
                });
            out
        }

        fn neon(self, simd: S) -> Vec<u64>
        where
            S: Neon,
        {
            if self.rows == 0 || self.values.is_empty() {
                return Vec::new();
            }
            debug_assert_eq!(S::U8_LANES, 16);
            debug_assert_eq!(S::U32_LANES, 4);
            let main_rows = (self.rows / 16) * 16;
            let mut q_lo = vec![0u32; main_rows];
            let mut q_hi = vec![0u32; main_rows];
            for r in (0..main_rows).step_by(16) {
                for m in 0..4 {
                    for k in 0..4 {
                        let q = self.query[r + 4 * k + m];
                        // Splitting a `u64` into its low and high 32-bit halves.
                        q_lo[r + m * 4 + k] = q as u32;
                        q_hi[r + m * 4 + k] = (q >> 32) as u32;
                    }
                }
            }
            let tail_query = &self.query[main_rows..];
            let cols = self.values.len() / self.rows;
            let mut out = vec![0u64; cols];
            out.par_chunks_mut(COL_BLOCK)
                .zip(self.values.par_chunks(COL_BLOCK * self.rows))
                .for_each(|(out_chunk, val_chunk)| {
                    if out_chunk.len() == COL_BLOCK {
                        let res = simd.execute(ScanU8Block4Neon {
                            chunk: val_chunk,
                            rows: self.rows,
                            main_rows,
                            q_lo: &q_lo,
                            q_hi: &q_hi,
                            tail_query,
                        });
                        out_chunk.copy_from_slice(&res);
                    } else {
                        for (slot, col) in
                            out_chunk.iter_mut().zip(val_chunk.chunks_exact(self.rows))
                        {
                            *slot = simd.execute(ScanU8Col1Neon {
                                col,
                                main_rows,
                                q_lo: &q_lo,
                                q_hi: &q_hi,
                                tail_query,
                            });
                        }
                    }
                });
            out
        }
    }

    /// Vectorized column-major `u8 × u64 (mod Q)` matrix-vector scan.
    #[cfg(any(test, feature = "receiver"))]
    pub(crate) fn scan_u8_columns(values: &[u8], rows: usize, query: &[u64]) -> Vec<u64> {
        zakura_simd::dispatch(ScanU8Columns {
            values,
            rows,
            query,
        })
    }

    #[cfg(any(test, feature = "testing"))]
    #[derive(Clone, Copy)]
    pub(super) struct ScanU16Columns<'a> {
        pub(super) cols: &'a [Vec<u16>],
        pub(super) query: &'a [u64],
    }

    #[cfg(any(test, feature = "testing"))]
    struct ScanU16Block4<'a> {
        cols: [&'a [u16]; COL_BLOCK],
        main_rows: usize,
        q_perm: &'a [u64],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "testing"))]
    impl<S: Simd> Operation<S> for ScanU16Block4<'_> {
        type Output = [u64; COL_BLOCK];

        #[inline(always)]
        fn portable(self, simd: S) -> [u64; COL_BLOCK] {
            let lanes = S::U64_LANES;
            let block_rows = S::U16_LANES;
            let zero = simd.u64_splat(0);
            let mask_ffff = simd.u64_splat(0xFFFF);
            let mut acc_lo = [zero; COL_BLOCK];
            let mut acc_hi = [zero; COL_BLOCK];

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = [
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[0][r..]))),
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[1][r..]))),
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[2][r..]))),
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[3][r..]))),
                ];
                for m in 0..4 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    let b_hi = simd.u64_shr::<32>(b);
                    for c in 0..COL_BLOCK {
                        let a = if m == 3 {
                            v[c]
                        } else {
                            let low = simd.u64_and(v[c], mask_ffff);
                            v[c] = simd.u64_shr::<16>(v[c]);
                            low
                        };
                        acc_lo[c] = simd.u64_add(acc_lo[c], simd.u64_mul_lo32(a, b));
                        acc_hi[c] = simd.u64_add(acc_hi[c], simd.u64_mul_lo32(a, b_hi));
                    }
                }
            }

            finalize_u16_block(
                simd,
                self.cols,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> [u64; COL_BLOCK]
        where
            S: X86V4C,
        {
            let lanes = S::U64_LANES;
            let block_rows = S::U16_LANES;
            let zero = simd.u64_splat(0);
            let mask_ffff = simd.u64_splat(0xFFFF);
            let mask_lo32 = simd.u64_splat(0xFFFF_FFFF);
            let mut acc_lo = [zero; COL_BLOCK];
            let mut acc_hi = [zero; COL_BLOCK];

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = [
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[0][r..]))),
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[1][r..]))),
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[2][r..]))),
                    simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.cols[3][r..]))),
                ];
                for m in 0..4 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    // Each product `a * b_half` is `< 2^16 * 2^32 = 2^48 < 2^52`, so two
                    // `VPMADD52LUQ` instructions accumulate the exact 64-bit wrapping sums.
                    let b_lo = simd.u64_and(b, mask_lo32);
                    let b_hi = simd.u64_shr::<32>(b);
                    for c in 0..COL_BLOCK {
                        let a = if m == 3 {
                            v[c]
                        } else {
                            let low = simd.u64_and(v[c], mask_ffff);
                            v[c] = simd.u64_shr::<16>(v[c]);
                            low
                        };
                        acc_lo[c] = simd.u64_madd52lo(acc_lo[c], a, b_lo);
                        acc_hi[c] = simd.u64_madd52lo(acc_hi[c], a, b_hi);
                    }
                }
            }

            finalize_u16_block(
                simd,
                self.cols,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }
    }

    #[cfg(any(test, feature = "testing"))]
    struct ScanU16Col1<'a> {
        col: &'a [u16],
        main_rows: usize,
        q_perm: &'a [u64],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "testing"))]
    impl<S: Simd> Operation<S> for ScanU16Col1<'_> {
        type Output = u64;

        #[inline(always)]
        fn portable(self, simd: S) -> u64 {
            let lanes = S::U64_LANES;
            let block_rows = S::U16_LANES;
            let mask_ffff = simd.u64_splat(0xFFFF);
            let mut acc_lo = simd.u64_splat(0);
            let mut acc_hi = simd.u64_splat(0);

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.col[r..])));
                for m in 0..4 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    let b_hi = simd.u64_shr::<32>(b);
                    let a = if m == 3 {
                        v
                    } else {
                        let low = simd.u64_and(v, mask_ffff);
                        v = simd.u64_shr::<16>(v);
                        low
                    };
                    acc_lo = simd.u64_add(acc_lo, simd.u64_mul_lo32(a, b));
                    acc_hi = simd.u64_add(acc_hi, simd.u64_mul_lo32(a, b_hi));
                }
            }

            finalize_u16_col(
                simd,
                self.col,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> u64
        where
            S: X86V4C,
        {
            let lanes = S::U64_LANES;
            let block_rows = S::U16_LANES;
            let mask_ffff = simd.u64_splat(0xFFFF);
            let mask_lo32 = simd.u64_splat(0xFFFF_FFFF);
            let mut acc_lo = simd.u64_splat(0);
            let mut acc_hi = simd.u64_splat(0);

            for r in (0..self.main_rows).step_by(block_rows) {
                let mut v = simd.u8_to_u64(simd.u16_to_u8(simd.u16_load(&self.col[r..])));
                for m in 0..4 {
                    let b = simd.u64_load(&self.q_perm[r + m * lanes..]);
                    let b_lo = simd.u64_and(b, mask_lo32);
                    let b_hi = simd.u64_shr::<32>(b);
                    let a = if m == 3 {
                        v
                    } else {
                        let low = simd.u64_and(v, mask_ffff);
                        v = simd.u64_shr::<16>(v);
                        low
                    };
                    acc_lo = simd.u64_madd52lo(acc_lo, a, b_lo);
                    acc_hi = simd.u64_madd52lo(acc_hi, a, b_hi);
                }
            }

            finalize_u16_col(
                simd,
                self.col,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }
    }

    #[cfg(any(test, feature = "testing"))]
    struct ScanU16Block4Neon<'a> {
        cols: [&'a [u16]; COL_BLOCK],
        main_rows: usize,
        q_lo: &'a [u32],
        q_hi: &'a [u32],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "testing"))]
    impl<S: Neon> Operation<S> for ScanU16Block4Neon<'_> {
        type Output = [u64; COL_BLOCK];

        #[inline(always)]
        fn portable(self, simd: S) -> [u64; COL_BLOCK] {
            let mask_ffff = simd.u32_splat(0xFFFF);
            let zero = simd.u64_splat(0);
            let mut acc_lo = [zero; COL_BLOCK];
            let mut acc_hi = [zero; COL_BLOCK];

            for r in (0..self.main_rows).step_by(8) {
                let v = [
                    simd.u8_to_u32(simd.u16_to_u8(simd.u16_load(&self.cols[0][r..]))),
                    simd.u8_to_u32(simd.u16_to_u8(simd.u16_load(&self.cols[1][r..]))),
                    simd.u8_to_u32(simd.u16_to_u8(simd.u16_load(&self.cols[2][r..]))),
                    simd.u8_to_u32(simd.u16_to_u8(simd.u16_load(&self.cols[3][r..]))),
                ];
                let b_lo0 = simd.u32_load(&self.q_lo[r..]);
                let b_hi0 = simd.u32_load(&self.q_hi[r..]);
                let b_lo1 = simd.u32_load(&self.q_lo[r + 4..]);
                let b_hi1 = simd.u32_load(&self.q_hi[r + 4..]);
                for c in 0..COL_BLOCK {
                    let a0 = simd.u32_and(v[c], mask_ffff);
                    let a1 = simd.u32_shr::<16>(v[c]);
                    acc_lo[c] = simd.u32_widen_madd_lo(acc_lo[c], a0, b_lo0);
                    acc_lo[c] = simd.u32_widen_madd_hi(acc_lo[c], a0, b_lo0);
                    acc_hi[c] = simd.u32_widen_madd_lo(acc_hi[c], a0, b_hi0);
                    acc_hi[c] = simd.u32_widen_madd_hi(acc_hi[c], a0, b_hi0);
                    acc_lo[c] = simd.u32_widen_madd_lo(acc_lo[c], a1, b_lo1);
                    acc_lo[c] = simd.u32_widen_madd_hi(acc_lo[c], a1, b_lo1);
                    acc_hi[c] = simd.u32_widen_madd_lo(acc_hi[c], a1, b_hi1);
                    acc_hi[c] = simd.u32_widen_madd_hi(acc_hi[c], a1, b_hi1);
                }
            }

            finalize_u16_block(
                simd,
                self.cols,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }
    }

    #[cfg(any(test, feature = "testing"))]
    struct ScanU16Col1Neon<'a> {
        col: &'a [u16],
        main_rows: usize,
        q_lo: &'a [u32],
        q_hi: &'a [u32],
        tail_query: &'a [u64],
    }

    #[cfg(any(test, feature = "testing"))]
    impl<S: Neon> Operation<S> for ScanU16Col1Neon<'_> {
        type Output = u64;

        #[inline(always)]
        fn portable(self, simd: S) -> u64 {
            let mask_ffff = simd.u32_splat(0xFFFF);
            let mut acc_lo = simd.u64_splat(0);
            let mut acc_hi = simd.u64_splat(0);

            for r in (0..self.main_rows).step_by(8) {
                let v = simd.u8_to_u32(simd.u16_to_u8(simd.u16_load(&self.col[r..])));
                let a0 = simd.u32_and(v, mask_ffff);
                let a1 = simd.u32_shr::<16>(v);
                let b_lo0 = simd.u32_load(&self.q_lo[r..]);
                let b_hi0 = simd.u32_load(&self.q_hi[r..]);
                let b_lo1 = simd.u32_load(&self.q_lo[r + 4..]);
                let b_hi1 = simd.u32_load(&self.q_hi[r + 4..]);
                acc_lo = simd.u32_widen_madd_lo(acc_lo, a0, b_lo0);
                acc_lo = simd.u32_widen_madd_hi(acc_lo, a0, b_lo0);
                acc_hi = simd.u32_widen_madd_lo(acc_hi, a0, b_hi0);
                acc_hi = simd.u32_widen_madd_hi(acc_hi, a0, b_hi0);
                acc_lo = simd.u32_widen_madd_lo(acc_lo, a1, b_lo1);
                acc_lo = simd.u32_widen_madd_hi(acc_lo, a1, b_lo1);
                acc_hi = simd.u32_widen_madd_lo(acc_hi, a1, b_hi1);
                acc_hi = simd.u32_widen_madd_hi(acc_hi, a1, b_hi1);
            }

            finalize_u16_col(
                simd,
                self.col,
                acc_lo,
                acc_hi,
                self.main_rows,
                self.tail_query,
            )
        }
    }

    #[cfg(any(test, feature = "testing"))]
    #[inline(always)]
    fn finalize_u16_col<S: Simd>(
        simd: S,
        col: &[u16],
        acc_lo: S::U64,
        acc_hi: S::U64,
        main_rows: usize,
        tail_query: &[u64],
    ) -> u64 {
        let combined = simd.u64_add(acc_lo, simd.u64_shl::<32>(acc_hi));
        let mut sum = simd.u64_sum(combined);
        for (&a, &b) in col[main_rows..].iter().zip(tail_query) {
            sum = sum.wrapping_add(u64::from(a).wrapping_mul(b));
        }
        sum & (Q - 1)
    }

    #[cfg(any(test, feature = "testing"))]
    #[inline(always)]
    fn finalize_u16_block<S: Simd>(
        simd: S,
        cols: [&[u16]; COL_BLOCK],
        acc_lo: [S::U64; COL_BLOCK],
        acc_hi: [S::U64; COL_BLOCK],
        main_rows: usize,
        tail_query: &[u64],
    ) -> [u64; COL_BLOCK] {
        core::array::from_fn(|c| {
            finalize_u16_col(simd, cols[c], acc_lo[c], acc_hi[c], main_rows, tail_query)
        })
    }

    #[cfg(any(test, feature = "testing"))]
    impl<S: Simd> Operation<S> for ScanU16Columns<'_> {
        type Output = Vec<u64>;

        fn portable(self, simd: S) -> Vec<u64> {
            if self.cols.is_empty() {
                return Vec::new();
            }
            let rows = self.query.len();
            if rows == 0 {
                return vec![0; self.cols.len()];
            }
            let lanes = S::U64_LANES;
            let block_rows = S::U16_LANES;
            let main_rows = (rows / block_rows) * block_rows;
            let mut q_perm = vec![0u64; main_rows];
            for r in (0..main_rows).step_by(block_rows) {
                for m in 0..4 {
                    for k in 0..lanes {
                        q_perm[r + m * lanes + k] = self.query[r + 4 * k + m];
                    }
                }
            }
            let tail_query = &self.query[main_rows..];
            let mut out = vec![0u64; self.cols.len()];
            out.par_chunks_mut(COL_BLOCK)
                .zip(self.cols.par_chunks(COL_BLOCK))
                .for_each(|(out_chunk, col_chunk)| {
                    if out_chunk.len() == COL_BLOCK && col_chunk.iter().all(|c| c.len() >= rows) {
                        let res = simd.execute(ScanU16Block4 {
                            cols: [
                                &col_chunk[0][..rows],
                                &col_chunk[1][..rows],
                                &col_chunk[2][..rows],
                                &col_chunk[3][..rows],
                            ],
                            main_rows,
                            q_perm: &q_perm,
                            tail_query,
                        });
                        out_chunk.copy_from_slice(&res);
                    } else {
                        for (slot, col) in out_chunk.iter_mut().zip(col_chunk) {
                            let len = col.len().min(rows);
                            let col_main = (len / block_rows) * block_rows;
                            *slot = simd.execute(ScanU16Col1 {
                                col: &col[..len],
                                main_rows: col_main,
                                q_perm: &q_perm[..col_main],
                                tail_query: &self.query[col_main..len],
                            });
                        }
                    }
                });
            out
        }

        fn neon(self, simd: S) -> Vec<u64>
        where
            S: Neon,
        {
            if self.cols.is_empty() {
                return Vec::new();
            }
            let rows = self.query.len();
            if rows == 0 {
                return vec![0; self.cols.len()];
            }
            debug_assert_eq!(S::U16_LANES, 8);
            debug_assert_eq!(S::U32_LANES, 4);
            let main_rows = (rows / 8) * 8;
            let mut q_lo = vec![0u32; main_rows];
            let mut q_hi = vec![0u32; main_rows];
            for r in (0..main_rows).step_by(8) {
                for m in 0..2 {
                    for k in 0..4 {
                        let q = self.query[r + 2 * k + m];
                        // Splitting a `u64` into its low and high 32-bit halves.
                        q_lo[r + m * 4 + k] = q as u32;
                        q_hi[r + m * 4 + k] = (q >> 32) as u32;
                    }
                }
            }
            let tail_query = &self.query[main_rows..];
            let mut out = vec![0u64; self.cols.len()];
            out.par_chunks_mut(COL_BLOCK)
                .zip(self.cols.par_chunks(COL_BLOCK))
                .for_each(|(out_chunk, col_chunk)| {
                    if out_chunk.len() == COL_BLOCK && col_chunk.iter().all(|c| c.len() >= rows) {
                        let res = simd.execute(ScanU16Block4Neon {
                            cols: [
                                &col_chunk[0][..rows],
                                &col_chunk[1][..rows],
                                &col_chunk[2][..rows],
                                &col_chunk[3][..rows],
                            ],
                            main_rows,
                            q_lo: &q_lo,
                            q_hi: &q_hi,
                            tail_query,
                        });
                        out_chunk.copy_from_slice(&res);
                    } else {
                        for (slot, col) in out_chunk.iter_mut().zip(col_chunk) {
                            let len = col.len().min(rows);
                            let col_main = (len / 8) * 8;
                            *slot = simd.execute(ScanU16Col1Neon {
                                col: &col[..len],
                                main_rows: col_main,
                                q_lo: &q_lo[..col_main],
                                q_hi: &q_hi[..col_main],
                                tail_query: &self.query[col_main..len],
                            });
                        }
                    }
                });
            out
        }
    }

    /// Vectorized `u16 × u64 (mod Q)` column-list matrix-vector scan.
    #[cfg(any(test, feature = "testing"))]
    pub(super) fn scan_u16_columns(cols: &[Vec<u16>], query: &[u64]) -> Vec<u64> {
        zakura_simd::dispatch(ScanU16Columns { cols, query })
    }
}

#[cfg(any(test, feature = "receiver"))]
pub(crate) use scan::scan_u8_columns;

#[cfg(any(test, feature = "testing"))]
use scan::scan_u16_columns;

#[cfg(test)]
mod tests {
    use super::scan::{ScanU8Columns, ScanU16Columns};
    use super::*;

    fn reference_u8(values: &[u8], rows: usize, query: &[u64]) -> Vec<u64> {
        if rows == 0 || values.is_empty() {
            return Vec::new();
        }
        values
            .chunks_exact(rows)
            .map(|col| {
                let exact: u128 = col
                    .iter()
                    .zip(query)
                    .map(|(&a, &b)| u128::from(a) * u128::from(b))
                    .sum();
                (exact % u128::from(Q)) as u64
            })
            .collect()
    }

    fn reference_u16(cols: &[Vec<u16>], query: &[u64]) -> Vec<u64> {
        cols.iter()
            .map(|col| {
                let exact: u128 = col
                    .iter()
                    .zip(query)
                    .map(|(&a, &b)| u128::from(a) * u128::from(b))
                    .sum();
                (exact % u128::from(Q)) as u64
            })
            .collect()
    }

    fn sample_query(rows: usize) -> Vec<u64> {
        let mut query: Vec<u64> = (0..rows)
            .map(|r| {
                ((r as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0x243F_6A88_85A3_08D3))
                    & (Q - 1)
            })
            .collect();
        let edges = [
            0,
            1,
            (1u64 << 32) - 1,
            1u64 << 32,
            (1u64 << 52) - 1,
            1u64 << 52,
            3u64 << 52,
            Q - 1,
        ];
        for (slot, &edge) in query.iter_mut().zip(&edges) {
            *slot = edge;
        }
        query
    }

    #[test]
    fn scan_u8_columns_matches_reference_across_all_backends() {
        for rows in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 35, 63, 64, 65, 131] {
            let query = sample_query(rows);
            for cols in [0, 1, 2, 3, 4, 5, 7, 8, 13] {
                let mut values: Vec<u8> = (0..cols * rows)
                    .map(|i| (i as u8).wrapping_mul(157).wrapping_add(19))
                    .collect();
                // Force maximum-value lanes to exercise carry/overflow boundaries.
                if let Some(first) = values.first_mut() {
                    *first = u8::MAX;
                }
                if let Some(last) = values.last_mut() {
                    *last = u8::MAX;
                }
                let expected = reference_u8(&values, rows, &query);
                let actual = zakura_simd::check_dispatch(ScanU8Columns {
                    values: &values,
                    rows,
                    query: &query,
                });
                assert_eq!(
                    actual, expected,
                    "scan_u8_columns mismatch for rows={rows}, cols={cols}"
                );
                assert_eq!(scan_u8_columns(&values, rows, &query), expected);
            }
        }
    }

    #[test]
    fn scan_u16_columns_matches_reference_across_all_backends() {
        for rows in [0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            let query = sample_query(rows);
            for cols in [0, 1, 2, 3, 4, 5, 7, 8, 13] {
                let db: Vec<Vec<u16>> = (0..cols)
                    .map(|c| {
                        let mut col: Vec<u16> = (0..rows)
                            .map(|r| {
                                ((c * 131 + r * 257) as u16)
                                    .wrapping_mul(4099)
                                    .wrapping_add(17)
                            })
                            .collect();
                        if let Some(first) = col.first_mut() {
                            *first = u16::MAX;
                        }
                        col
                    })
                    .collect();
                let expected = reference_u16(&db, &query);
                let actual = zakura_simd::check_dispatch(ScanU16Columns {
                    cols: &db,
                    query: &query,
                });
                assert_eq!(
                    actual, expected,
                    "scan_u16_columns mismatch for rows={rows}, cols={cols}"
                );
                assert_eq!(scan_u16_columns(&db, &query), expected);
            }
        }
    }
}
