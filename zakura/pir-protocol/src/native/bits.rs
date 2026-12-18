//! Shared wire codec, moved unchanged from IPIR-SP revision 5ea080a.

/// Write the low `num_bits` bits of `val` into `data` at `bit_offs`, little-endian within bytes.
pub fn write_bits(data: &mut [u8], mut val: u64, bit_offs: usize, mut num_bits: usize) {
    if num_bits == 0 {
        return;
    }
    let mut byte_index = bit_offs / 8;
    if byte_index >= data.len() {
        return;
    }
    let mut bit_index = bit_offs % 8;

    if num_bits <= 64 && byte_index + 8 <= data.len() {
        let mask = if num_bits == 64 {
            u64::MAX
        } else {
            (1u64 << num_bits) - 1
        };
        let masked = val & mask;
        let existing = u64::from_le_bytes(
            data[byte_index..byte_index + 8]
                .try_into()
                .expect("checked byte_index + 8 <= data.len()"),
        );
        let updated = existing | (masked << bit_index);
        data[byte_index..byte_index + 8].copy_from_slice(&updated.to_le_bytes());
        if bit_index + num_bits > 64 && byte_index + 8 < data.len() {
            // `bit_index` is in `1..=7`, so `64 - bit_index` is in `57..=63` and the
            // shifted value fits in `u8` without truncation.
            data[byte_index + 8] |= (masked >> (64 - bit_index)) as u8;
        }
        return;
    }

    while num_bits > 0 && byte_index < data.len() {
        let bits_to_write = std::cmp::min(8 - bit_index, num_bits);
        let bitmask = (1u64 << bits_to_write) - 1;
        let bits = (val & bitmask) << bit_index;

        // `bits_to_write <= 8 - bit_index`, so `bits` fits in `u8`.
        data[byte_index] |= bits as u8;

        num_bits -= bits_to_write;
        bit_index += bits_to_write;

        if bit_index == 8 {
            byte_index += 1;
            bit_index = 0;
        }

        val >>= bits_to_write;
    }
}

/// Read `num_bits` bits from `data` at `bit_offs`, little-endian within bytes.
#[must_use]
pub fn read_bits(data: &[u8], bit_offs: usize, num_bits: usize) -> u64 {
    assert!(
        (1..=64).contains(&num_bits),
        "invalid number of bits: {num_bits}"
    );

    let byte_pos = bit_offs / 8;
    if byte_pos >= data.len() {
        return 0;
    }
    let bit_pos = bit_offs % 8;
    let mask = if num_bits == 64 {
        u64::MAX
    } else {
        (1u64 << num_bits) - 1
    };

    if byte_pos + 8 <= data.len() {
        let word = u64::from_le_bytes(
            data[byte_pos..byte_pos + 8]
                .try_into()
                .expect("checked byte_pos + 8 <= data.len()"),
        );
        let mut result = word >> bit_pos;
        if bit_pos + num_bits > 64 && byte_pos + 8 < data.len() {
            // `bit_pos` is in `1..=7`, so `64 - bit_pos` is in `57..=63`.
            result |= u64::from(data[byte_pos + 8]) << (64 - bit_pos);
        }
        return result & mask;
    }

    let rem = data.len() - byte_pos;
    let mut tail = [0u8; 8];
    tail[..rem].copy_from_slice(&data[byte_pos..]);
    (u64::from_le_bytes(tail) >> bit_pos) & mask
}

/// Pack integers into a contiguous byte string using exactly `inp_mod_bits` bits per value.
#[must_use]
pub fn u64s_to_contiguous_bytes(data: &[u64], inp_mod_bits: usize) -> Vec<u8> {
    if inp_mod_bits == 0 || data.is_empty() {
        return Vec::new();
    }
    let total_sz = (data.len() * inp_mod_bits).div_ceil(8);
    if inp_mod_bits > 64 {
        let mut out = vec![0u8; total_sz];
        let mut bit_offs = 0;
        for val in data {
            write_bits(&mut out, *val, bit_offs, inp_mod_bits);
            bit_offs += inp_mod_bits;
        }
        return out;
    }

    let mut out = Vec::with_capacity(total_sz);
    let mask = if inp_mod_bits == 64 {
        u64::MAX
    } else {
        (1u64 << inp_mod_bits) - 1
    };
    let mut buf: u128 = 0;
    let mut bits_in_buf: usize = 0;
    for &val in data {
        buf |= u128::from(val & mask) << bits_in_buf;
        bits_in_buf += inp_mod_bits;
        if bits_in_buf >= 64 {
            // Emitting the low 64 bits of the accumulator as little-endian bytes.
            out.extend_from_slice(&(buf as u64).to_le_bytes());
            buf >>= 64;
            bits_in_buf -= 64;
        }
    }
    if bits_in_buf > 0 {
        let rem_bytes = bits_in_buf.div_ceil(8);
        // `bits_in_buf < 64`, so all remaining packed bits live in the low 64 bits of `buf`.
        out.extend_from_slice(&(buf as u64).to_le_bytes()[..rem_bytes]);
    }
    debug_assert_eq!(out.len(), total_sz);
    out
}

/// Unpack a byte string produced by [`u64s_to_contiguous_bytes`].
#[must_use]
pub fn contiguous_bytes_to_u64s(data: &[u8], out_mod_bits: usize) -> Vec<u64> {
    let out_len = (data.len() * 8) / out_mod_bits;
    if out_len == 0 {
        return Vec::new();
    }
    assert!(
        (1..=64).contains(&out_mod_bits),
        "invalid number of bits: {out_mod_bits}"
    );

    let mut out = Vec::with_capacity(out_len);
    let mask = if out_mod_bits == 64 {
        u64::MAX
    } else {
        (1u64 << out_mod_bits) - 1
    };
    let mut buf: u128 = 0;
    let mut bits_in_buf: usize = 0;
    let mut pos: usize = 0;
    for _ in 0..out_len {
        if bits_in_buf < out_mod_bits {
            let avail = data.len() - pos;
            if avail >= 8 {
                let word =
                    u64::from_le_bytes(data[pos..pos + 8].try_into().expect("checked avail >= 8"));
                buf |= u128::from(word) << bits_in_buf;
                bits_in_buf += 64;
                pos += 8;
            } else if avail > 0 {
                let mut tail = [0u8; 8];
                tail[..avail].copy_from_slice(&data[pos..]);
                let word = u64::from_le_bytes(tail);
                buf |= u128::from(word) << bits_in_buf;
                bits_in_buf += avail * 8;
                pos = data.len();
            }
        }
        // Only the low `out_mod_bits <= 64` bits are extracted.
        out.push((buf as u64) & mask);
        buf >>= out_mod_bits;
        bits_in_buf -= out_mod_bits;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_write_bits(data: &mut [u8], mut val: u64, bit_offs: usize, mut num_bits: usize) {
        let mut byte_index = bit_offs / 8;
        let mut bit_index = bit_offs % 8;
        while num_bits > 0 && byte_index < data.len() {
            let bits_to_write = std::cmp::min(8 - bit_index, num_bits);
            let bitmask = (1u64 << bits_to_write) - 1;
            let bits = (val & bitmask) << bit_index;
            data[byte_index] |= bits as u8;
            num_bits -= bits_to_write;
            bit_index += bits_to_write;
            if bit_index == 8 {
                byte_index += 1;
                bit_index = 0;
            }
            val >>= bits_to_write;
        }
    }

    fn ref_read_bits(data: &[u8], bit_offs: usize, num_bits: usize) -> u64 {
        let byte_pos = bit_offs / 8;
        let mut bit_pos = bit_offs % 8;
        let mut result = 0u64;
        let mut remaining_bits = num_bits;
        for byte in data.iter().skip(byte_pos) {
            let can_take = std::cmp::min(8 - bit_pos, remaining_bits);
            let value = if can_take < 8 {
                (byte >> bit_pos) & ((1 << can_take) - 1)
            } else {
                byte >> bit_pos
            };
            result |= (value as u64) << (num_bits - remaining_bits);
            remaining_bits -= can_take;
            if remaining_bits == 0 {
                break;
            }
            bit_pos = 0;
        }
        result
    }

    #[test]
    fn write_and_read_bits_match_ypir_layout() {
        let mut buffer = [0u8; 4];
        write_bits(&mut buffer, 0b11010101, 1, 6);
        assert_eq!(buffer, [0b00101010, 0, 0, 0]);

        let value = read_bits(&buffer, 1, 6);
        assert_eq!(value, 0b010101);
    }

    #[test]
    fn contiguous_roundtrip_handles_non_byte_widths() {
        let vals = [0, 1, 42, 8191, 1234, 7];
        let packed = u64s_to_contiguous_bytes(&vals, 13);
        assert_eq!(contiguous_bytes_to_u64s(&packed, 13), vals);
    }

    #[test]
    fn write_and_read_bits_match_reference_across_widths_and_boundaries() {
        for num_bits in 1..=64 {
            let val = 0xFEDC_BA98_7654_3210u64.rotate_left(num_bits as u32);
            for buf_len in [1, 4, 8, 9, 12, 17] {
                for bit_offs in [0, 1, 5, 7, 8, 13, buf_len * 8 - 3, buf_len * 8] {
                    let seed: Vec<u8> = (0..buf_len)
                        .map(|i| (i as u8).wrapping_mul(37) & 0x05)
                        .collect();
                    let mut actual = seed.clone();
                    let mut expected = seed;
                    write_bits(&mut actual, val, bit_offs, num_bits);
                    ref_write_bits(&mut expected, val, bit_offs, num_bits);
                    assert_eq!(
                        actual, expected,
                        "write_bits mismatch for bits={num_bits}, len={buf_len}, offs={bit_offs}"
                    );
                    assert_eq!(
                        read_bits(&actual, bit_offs, num_bits),
                        ref_read_bits(&expected, bit_offs, num_bits),
                        "read_bits mismatch for bits={num_bits}, len={buf_len}, offs={bit_offs}"
                    );
                }
            }
        }
    }

    #[test]
    fn contiguous_pack_and_unpack_match_reference_across_all_widths() {
        for bits in [1, 6, 7, 8, 9, 10, 13, 22, 28, 29, 32, 44, 49, 54, 63, 64] {
            let mask = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            for count in [0, 1, 2, 3, 7, 8, 15, 16, 65, 257] {
                let vals: Vec<u64> = (0..count)
                    .map(|i| {
                        // Deliberately include bits above `bits` to verify masking matches reference.
                        (i as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(0xDEAD_BEEF_CAFE_BABE)
                    })
                    .collect();
                let packed = u64s_to_contiguous_bytes(&vals, bits);
                let mut expected_packed = vec![0u8; (vals.len() * bits).div_ceil(8)];
                for (i, &v) in vals.iter().enumerate() {
                    ref_write_bits(&mut expected_packed, v, i * bits, bits);
                }
                assert_eq!(
                    packed, expected_packed,
                    "pack mismatch for bits={bits}, count={count}"
                );

                let unpacked = contiguous_bytes_to_u64s(&packed, bits);
                let expected_len = (packed.len() * 8) / bits;
                let expected_unpacked: Vec<u64> = (0..expected_len)
                    .map(|i| ref_read_bits(&packed, i * bits, bits))
                    .collect();
                assert_eq!(
                    unpacked, expected_unpacked,
                    "unpack mismatch for bits={bits}, count={count}"
                );
                for (actual, &orig) in unpacked.iter().zip(&vals) {
                    assert_eq!(*actual, orig & mask);
                }
            }
        }
    }
}
