//! Local matching of wallet scripts against a validated filter.
//!
//! Matching is entirely local. The wallet's script list is never sent to the
//! server, and a range request never carries script, address or match
//! information.

use crate::transparent::filter::error::FilterError;
use crate::transparent::filter::hash::{BlockHash, FilterKeys, ShardKey};
use crate::transparent::filter::script::{LookupKey, ScriptBytes};
use crate::transparent::filter::validate::ValidatedFilter;

/// Returns the indices of **every** wallet script that matches the filter.
///
/// A boolean would be insufficient: the caller needs the identities of the
/// matching scripts to decide which private lookups to run.
///
/// A match is not proof of activity. BIP 158 filters have false positives by
/// construction, so a match means "fetch and check exactly", and a script that
/// is absent from the block can still match. Callers must resolve every match
/// against real data; a false positive may only ever cost extra work, never
/// fabricate a payment or a balance change.
///
/// An empty wallet list returns an empty result — after the filter has been
/// validated, so a malformed filter is still reported as an error rather than
/// silently passing as "nothing matched".
pub fn match_scripts(
    filter: &ValidatedFilter,
    block_hash: BlockHash,
    wallet_scripts: &[ScriptBytes],
) -> Result<Vec<usize>, FilterError> {
    match_keyed(filter, block_hash.filter_keys(), wallet_scripts)
}

/// [`match_scripts`] for a shard filter, under the range profile's keying.
pub fn match_range_scripts(
    filter: &ValidatedFilter,
    shard_key: ShardKey,
    wallet_scripts: &[ScriptBytes],
) -> Result<Vec<usize>, FilterError> {
    match_keyed(filter, shard_key.filter_keys(), wallet_scripts)
}

/// [`match_range_scripts`] over typed [`LookupKey`] values (legacy scripts and
/// domain-separated post-quantum keys).
pub fn match_range_keys(
    filter: &ValidatedFilter,
    shard_key: ShardKey,
    wallet_keys: &[LookupKey],
) -> Result<Vec<usize>, FilterError> {
    match_mapped(
        filter,
        &map_wallet_keys_keyed(filter, shard_key.filter_keys(), wallet_keys),
    )
}

/// Maps typed wallet [`LookupKey`] values into `filter`'s range using each key's
/// domain-separated table/filter bytes.
pub fn map_wallet_keys_keyed(
    filter: &ValidatedFilter,
    keys: FilterKeys,
    wallet_keys: &[LookupKey],
) -> Vec<(u64, usize)> {
    if wallet_keys.is_empty() {
        return Vec::new();
    }
    let FilterKeys { k0, k1 } = keys;
    let range = filter.range();
    let mut mapped = Vec::with_capacity(wallet_keys.len());
    let mut pq_bytes = Vec::new();
    let mut pq_indices = Vec::new();
    let mut has_legacy = false;

    for (index, key) in wallet_keys.iter().enumerate() {
        match key {
            LookupKey::Legacy(script) if script.is_filter_element() => {
                has_legacy = true;
            }
            LookupKey::Legacy(_) => {}
            LookupKey::Pq(pq) => {
                pq_bytes.push(pq.to_table_key());
                pq_indices.push(index);
            }
        }
    }

    if has_legacy {
        zakura_filters::hash_indexed_to_range(
            k0,
            k1,
            range,
            wallet_keys
                .iter()
                .enumerate()
                .filter_map(|(index, key)| match key {
                    LookupKey::Legacy(script) if script.is_filter_element() => {
                        Some((index, script.as_slice()))
                    }
                    _ => None,
                }),
            &mut mapped,
        );
    }

    if !pq_bytes.is_empty() {
        let pq_hashes = zakura_filters::hash_fixed_to_range(k0, k1, range, &pq_bytes);
        mapped.extend(pq_hashes.into_iter().zip(pq_indices));
    }

    mapped.sort_unstable();
    mapped
}

/// Matching under keys the caller has already derived.
///
/// The keying is the only thing that differs between profiles, so both public
/// entry points land here. Taking [`FilterKeys`] rather than a hash keeps it
/// impossible to match a filter under keys that no profile produces.
pub fn match_keyed(
    filter: &ValidatedFilter,
    keys: FilterKeys,
    wallet_scripts: &[ScriptBytes],
) -> Result<Vec<usize>, FilterError> {
    match_mapped(
        filter,
        &map_wallet_scripts_keyed(filter, keys, wallet_scripts),
    )
}

/// The wallet's scripts mapped into this filter's range, paired with their
/// original indices.
///
/// Exposed so a caller syncing many blocks can hash its script set once per
/// block instead of once per script per block.
pub fn map_wallet_scripts(
    filter: &ValidatedFilter,
    block_hash: BlockHash,
    wallet_scripts: &[ScriptBytes],
) -> Vec<(u64, usize)> {
    map_wallet_scripts_keyed(filter, block_hash.filter_keys(), wallet_scripts)
}

/// [`map_wallet_scripts`] under keys the caller has already derived.
///
/// A wallet syncing many shards hashes its script set once per shard, which is
/// where the saving is: the per-shard cost is one pass over the wallet's
/// scripts, not one pass per block in the shard's range.
pub fn map_wallet_scripts_keyed(
    filter: &ValidatedFilter,
    keys: FilterKeys,
    wallet_scripts: &[ScriptBytes],
) -> Vec<(u64, usize)> {
    if wallet_scripts.is_empty() {
        return Vec::new();
    }
    let FilterKeys { k0, k1 } = keys;
    let range = filter.range();
    let mut mapped = Vec::with_capacity(wallet_scripts.len());
    zakura_filters::hash_indexed_to_range(
        k0,
        k1,
        range,
        wallet_scripts
            .iter()
            .enumerate()
            .filter(|(_, script)| script.is_filter_element())
            .map(|(index, script)| (index, script.as_slice())),
        &mut mapped,
    );
    mapped.sort_unstable();
    mapped
}

/// Merges pre-mapped wallet values against the filter's sorted value set.
pub fn match_mapped(
    filter: &ValidatedFilter,
    mapped: &[(u64, usize)],
) -> Result<Vec<usize>, FilterError> {
    let values = filter.values();
    let mut matches = Vec::new();
    let mut cursor = 0usize;
    for (value, index) in mapped {
        while cursor < values.len() && values[cursor] < *value {
            cursor += 1;
        }
        // Do not advance past an equal value: several wallet scripts may map to
        // the same filter value, and each of them matches.
        if cursor < values.len() && values[cursor] == *value {
            matches.push(*index);
        }
    }
    matches.sort_unstable();
    Ok(matches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transparent::filter::gcs::GcsFilterWriter;
    use crate::transparent::filter::profile::{M, P};
    use crate::transparent::filter::script::{OP_RETURN, PQ_LOOKUP_KEY_FORMAT_V0};
    use crate::transparent::filter::validate::{FilterLimits, validate_filter};

    fn dummy_filter(keys: FilterKeys, count: usize) -> ValidatedFilter {
        let mut raw = Vec::new();
        let mut writer = GcsFilterWriter::new(&mut raw, keys.k0, keys.k1, M, P);
        for i in 0..count {
            writer.add_element(&(i as u32).to_be_bytes());
        }
        writer.finish().unwrap();
        validate_filter(&raw, FilterLimits::ZCASH_MAINNET).unwrap()
    }

    #[test]
    fn batch_key_and_script_mapping_matches_scalar_reference() {
        let keys = FilterKeys {
            k0: 0x0706_0504_0302_0100,
            k1: 0x0f0e_0d0c_0b0a_0908,
        };
        let filter = dummy_filter(keys, 250);
        let range = filter.range();

        let mut scripts = Vec::new();
        let mut lookup_keys = Vec::new();
        for i in 0u32..35 {
            match i % 6 {
                0 => {
                    // Empty script (excluded)
                    let s = ScriptBytes::new(vec![]);
                    scripts.push(s.clone());
                    lookup_keys.push(LookupKey::Legacy(s));
                }
                1 => {
                    // OP_RETURN script (excluded)
                    let s = ScriptBytes::new(vec![OP_RETURN, i as u8, 0x99]);
                    scripts.push(s.clone());
                    lookup_keys.push(LookupKey::Legacy(s));
                }
                2 => {
                    // 23-byte P2SH-sized script
                    let mut b = vec![0xa9; 23];
                    b[1..5].copy_from_slice(&i.to_le_bytes());
                    let s = ScriptBytes::new(b);
                    scripts.push(s.clone());
                    lookup_keys.push(LookupKey::Legacy(s));
                }
                3 => {
                    // 25-byte P2PKH-sized script
                    let mut b = vec![0x76; 25];
                    b[2..6].copy_from_slice(&i.to_le_bytes());
                    let s = ScriptBytes::new(b);
                    scripts.push(s.clone());
                    lookup_keys.push(LookupKey::Legacy(s));
                }
                4 => {
                    // 35-byte PQ key
                    let mut commitment = [0xab; 32];
                    commitment[0..4].copy_from_slice(&i.to_le_bytes());
                    lookup_keys.push(LookupKey::pq(PQ_LOOKUP_KEY_FORMAT_V0, 1, commitment));
                }
                _ => {
                    // Non-standard 11-byte script
                    let mut b = vec![0x51; 11];
                    b[1..5].copy_from_slice(&i.to_le_bytes());
                    let s = ScriptBytes::new(b);
                    scripts.push(s.clone());
                    lookup_keys.push(LookupKey::Legacy(s));
                }
            }
        }

        let mut expected_scripts: Vec<(u64, usize)> = scripts
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_filter_element())
            .map(|(i, s)| {
                (
                    zakura_filters::hash_to_range(keys.k0, keys.k1, range, s.as_slice()),
                    i,
                )
            })
            .collect();
        expected_scripts.sort_unstable();
        assert_eq!(
            map_wallet_scripts_keyed(&filter, keys, &scripts),
            expected_scripts
        );
        assert!(map_wallet_scripts_keyed(&filter, keys, &[]).is_empty());

        let mut expected_keys: Vec<(u64, usize)> = lookup_keys
            .iter()
            .enumerate()
            .filter_map(|(i, k)| {
                let bytes = k.to_table_key()?;
                Some((
                    zakura_filters::hash_to_range(keys.k0, keys.k1, range, bytes.as_ref()),
                    i,
                ))
            })
            .collect();
        expected_keys.sort_unstable();
        assert_eq!(
            map_wallet_keys_keyed(&filter, keys, &lookup_keys),
            expected_keys
        );
        assert!(map_wallet_keys_keyed(&filter, keys, &[]).is_empty());

        // PQ-only batch exercises the zero-legacy fast path.
        let pq_only: Vec<LookupKey> = lookup_keys.iter().filter(|k| k.is_pq()).cloned().collect();
        let mut expected_pq: Vec<(u64, usize)> = pq_only
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let bytes = k.to_table_key().unwrap();
                (
                    zakura_filters::hash_to_range(keys.k0, keys.k1, range, bytes.as_ref()),
                    i,
                )
            })
            .collect();
        expected_pq.sort_unstable();
        assert_eq!(map_wallet_keys_keyed(&filter, keys, &pq_only), expected_pq);
    }
}
