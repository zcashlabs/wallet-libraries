// SPDX-License-Identifier: CC0-1.0
// Extracted from rust-bitcoin 0.32.102, src/bip158.rs (CC0-1.0).
// Upstream credits Tamas Blummer's murmel implementation, relicensed CC0.

use std::io::{self, Write};
use std::{cmp, collections::BTreeSet};

use crate::{bits::BitStreamWriter, write_compact_size};

/// Golomb-Rice encoded filter writer.
pub struct GcsFilterWriter<'a, W> {
    filter: GcsFilter,
    writer: &'a mut W,
    elements: BTreeSet<Vec<u8>>,
    m: u64,
}

impl<'a, W: Write> GcsFilterWriter<'a, W> {
    /// Creates a writer with the supplied SipHash keys and GCS parameters.
    ///
    /// `m` must be nonzero and `p` at most 63. Invalid parameters are reported by
    /// [`Self::finish`] before writing any bytes.
    pub fn new(writer: &'a mut W, k0: u64, k1: u64, m: u64, p: u8) -> GcsFilterWriter<'a, W> {
        GcsFilterWriter {
            filter: GcsFilter::new(k0, k1, p),
            writer,
            elements: BTreeSet::new(),
            m,
        }
    }

    /// Adds raw bytes to the set, ignoring empty items and deduplicating equal bytes.
    pub fn add_element(&mut self, element: &[u8]) {
        if !element.is_empty() {
            self.elements.insert(element.to_vec());
        }
    }

    /// Writes a CompactSize count followed by Golomb-Rice coded sorted deltas.
    ///
    /// Returns the number of bytes written. Invalid parameters or an overflowing
    /// `count * m` return `InvalidInput`; write failures are propagated. A write
    /// failure may leave a partial filter in the destination.
    pub fn finish(&mut self) -> Result<usize, io::Error> {
        Self::write_sorted_unique(
            self.writer,
            self.filter.k0,
            self.filter.k1,
            self.m,
            self.filter.p,
            self.elements.len(),
            self.elements.iter().map(Vec::as_slice),
        )
    }

    /// Write a sorted set of borrowed elements without copying the keys.
    /// The element count sets the hash range. Check it before writing any bytes.
    pub fn write_sorted_unique<'b>(
        output: &mut W,
        k0: u64,
        k1: u64,
        m: u64,
        p: u8,
        count: usize,
        elements: impl IntoIterator<Item = &'b [u8]>,
    ) -> io::Result<usize> {
        let invalid = |reason| io::Error::new(io::ErrorKind::InvalidInput, reason);
        if m == 0 || p > 63 {
            return Err(invalid("invalid GCS parameters"));
        }
        let nm = (count as u64)
            .checked_mul(m)
            .ok_or_else(|| invalid("GCS hash range overflows"))?;
        let filter = GcsFilter::new(k0, k1, p);
        let mut mapped = Vec::new();
        mapped
            .try_reserve_exact(count)
            .map_err(|_| invalid("cannot reserve space for GCS elements"))?;
        crate::siphash::hash_sorted_unique_to_range(k0, k1, nm, count, elements, &mut mapped)
            .map_err(invalid)?;
        Self::write_mapped(output, &filter, mapped)
    }

    /// Write a sorted set of fixed-size borrowed elements without copying them.
    /// The element count sets the hash range. Check it before writing any bytes.
    pub fn write_sorted_unique_fixed<'b, const N: usize>(
        output: &mut W,
        k0: u64,
        k1: u64,
        m: u64,
        p: u8,
        count: usize,
        elements: impl IntoIterator<Item = &'b [u8; N]>,
    ) -> io::Result<usize> {
        let invalid = |reason| io::Error::new(io::ErrorKind::InvalidInput, reason);
        if m == 0 || p > 63 {
            return Err(invalid("invalid GCS parameters"));
        }
        let nm = (count as u64)
            .checked_mul(m)
            .ok_or_else(|| invalid("GCS hash range overflows"))?;
        let filter = GcsFilter::new(k0, k1, p);
        let mut mapped = Vec::new();
        mapped
            .try_reserve_exact(count)
            .map_err(|_| invalid("cannot reserve space for GCS elements"))?;
        crate::siphash::hash_sorted_unique_fixed_to_range(k0, k1, nm, count, elements, &mut mapped)
            .map_err(invalid)?;
        Self::write_mapped(output, &filter, mapped)
    }

    fn write_mapped(output: &mut W, filter: &GcsFilter, mut mapped: Vec<u64>) -> io::Result<usize> {
        mapped.sort_unstable();

        // write number of elements as varint
        let mut wrote = write_compact_size(output, mapped.len() as u64)?;

        // write out deltas of sorted values into a Golomb-Rice coded bit stream
        let mut writer = BitStreamWriter::new(output);
        let mut last = 0;
        for data in mapped {
            wrote += filter.golomb_rice_encode(&mut writer, data - last)?;
            last = data;
        }
        wrote += writer.flush()?;
        Ok(wrote)
    }
}

/// Golomb Coded Set Filter.
struct GcsFilter {
    k0: u64, // sip hash key
    k1: u64, // sip hash key
    p: u8,
}

impl GcsFilter {
    /// Creates a new [`GcsFilter`].
    fn new(k0: u64, k1: u64, p: u8) -> GcsFilter {
        GcsFilter { k0, k1, p }
    }

    /// Golomb-Rice encodes a number `n` to a bit stream (parameter 2^k).
    fn golomb_rice_encode<W>(
        &self,
        writer: &mut BitStreamWriter<'_, W>,
        n: u64,
    ) -> Result<usize, io::Error>
    where
        W: Write,
    {
        let mut wrote = 0;
        let mut q = n >> self.p;
        while q > 0 {
            let nbits = cmp::min(q, 64);
            wrote += writer.write(!0u64, nbits as u8)?;
            q -= nbits;
        }
        wrote += writer.write(0, 1)?;
        wrote += writer.write(n, self.p)?;
        Ok(wrote)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_sorted_unique_fixed_matches_slice_writer_and_checks_errors() {
        let mut elems: Vec<[u8; 43]> = (0u32..40)
            .map(|i| {
                let mut e = [0x42u8; 43];
                e[..4].copy_from_slice(&i.to_be_bytes());
                e
            })
            .collect();
        elems.sort();

        for &count in &[0usize, 1, 2, 7, 8, 9, 17, 40] {
            let subset = &elems[..count];
            let mut fixed_out = Vec::new();
            let mut slice_out = Vec::new();
            let fixed_len = GcsFilterWriter::write_sorted_unique_fixed(
                &mut fixed_out,
                0x0706_0504_0302_0100,
                0x0f0e_0d0c_0b0a_0908,
                1_569_792,
                20,
                count,
                subset,
            )
            .unwrap();
            let slice_len = GcsFilterWriter::write_sorted_unique(
                &mut slice_out,
                0x0706_0504_0302_0100,
                0x0f0e_0d0c_0b0a_0908,
                1_569_792,
                20,
                count,
                subset.iter().map(|e| e.as_slice()),
            )
            .unwrap();
            assert_eq!(fixed_len, slice_len);
            assert_eq!(fixed_out, slice_out, "count={count}");
        }

        // Zero-length fixed elements are rejected when non-empty.
        let mut out = Vec::new();
        assert_eq!(
            GcsFilterWriter::write_sorted_unique_fixed::<0>(&mut out, 0, 1, 1, 0, 1, &[[]])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(out.is_empty());

        // Duplicates, out-of-order, and count mismatches fail before writing.
        let a = [1u8; 4];
        let b = [2u8; 4];
        for (count, items) in [
            (2, vec![a, a]),
            (2, vec![b, a]),
            (2, vec![a]),
            (1, vec![a, b]),
            (0, vec![a]),
        ] {
            let mut out = Vec::new();
            assert_eq!(
                GcsFilterWriter::write_sorted_unique_fixed(&mut out, 0, 1, 1, 0, count, &items)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            assert!(out.is_empty());
        }
    }
}
