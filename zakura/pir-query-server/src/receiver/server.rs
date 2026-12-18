//! The receiver evaluator: P8 directory and companion tables, each prepared on its
//! own. HTTP admission and concurrency limits belong to the service.
use super::*;
use crate::native::{NativePreprocessed, P8, ProfileQueryExt as _, Q, scan_u8_columns};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use zakura_pir_protocol::receiver::{
    Hash,
    native::{COLS, MAGIC, Profile, profile},
    session::{Error, HEADER_BYTES},
};
use zakura_pir_server_core::native::{ProfilePublicationExt as _, hint, preprocess};
use zakura_simd::{Operation, Simd};

/// One table's rows prepared for P8 evaluation.
struct Prepared {
    kind: Kind,
    profile: &'static Profile,
    query_rows: u32,
    public: Vec<u8>,
    /// The rows as byte coefficients, column-major, scanned modulo the native `q`.
    database: Database,
    preprocessed: Vec<NativePreprocessed>,
}

impl Prepared {
    /// Prepares `data`, already validated, for a table of `M`'s kind and shape:
    /// the public hint is the query masks times the rows, and each packing
    /// block's two-mask preprocessing comes from it.
    fn new<M: Table>(manifest: &M, data: Vec<u8>) -> Result<Self, Error> {
        let kind = M::KIND;
        let profile = profile(kind, manifest.rows())?;
        let database = Database::new(profile.rows, &data)?;
        let hint = hint(&profile.masks, profile.rows, COLS, |col| {
            &database.values[col * profile.rows..(col + 1) * profile.rows]
        })
        .map_err(|_| Error::Pir)?;
        let preprocessed = preprocess(&profile.setup, &hint).map_err(|_| Error::Pir)?;
        let public = P8.publish(&preprocessed).map_err(|_| Error::Pir)?;
        Ok(Self {
            kind,
            profile,
            query_rows: manifest.query_rows(),
            public,
            database,
            preprocessed,
        })
    }

    /// Answers one encrypted query framed for session `id`. A directory query
    /// covers every row; a companion query every row or exactly its
    /// `query_rows` prefix.
    fn respond(&self, id: &Hash, body: &[u8]) -> Result<Vec<u8>, Error> {
        if body.len() < HEADER_BYTES || &body[..4] != MAGIC {
            return Err(Error::Malformed);
        }
        if body[4..36] != *id {
            return Err(Error::Revision);
        }
        let (setup, rows) = (&self.profile.setup, self.profile.rows);
        let upload = &body[HEADER_BYTES..];
        let (keys, query) = match self.kind {
            Kind::Directory => P8.parse_accepted(setup, upload, rows),
            Kind::Companion => P8.parse_selection(setup, upload, self.query_rows as usize, rows),
        }
        .map_err(|_| Error::Malformed)?;
        let intermediate = self.database.multiply(&query)?;
        let mut response = body[..HEADER_BYTES].to_vec();
        response.extend(
            P8.pack(&self.preprocessed, &keys, &intermediate)
                .map_err(|_| Error::Pir)?,
        );
        Ok(response)
    }
}

/// Column-major byte plaintexts for the receiver's P8 ring scan.
struct Database {
    rows: usize,
    values: Vec<u8>,
}

impl Database {
    /// Transposes `rows` rows of [`ROW_BYTES`] bytes into one column per byte.
    /// `data` is a validated table, so it is exactly `rows` rows.
    fn new(rows: usize, data: &[u8]) -> Result<Self, Error> {
        const _: () = assert!(COLS == ROW_BYTES);
        let len = data.len();
        let mut values = Vec::new();
        values.try_reserve_exact(len).map_err(|_| Error::Pir)?;
        values.resize(len, 0);
        zakura_simd::dispatch(TransposeBytes {
            rows,
            cols: COLS,
            input: data,
            output: &mut values,
        });
        Ok(Self { rows, values })
    }

    /// Multiplies `query`, one coefficient below `Q` per row, by every column modulo `Q`.
    fn multiply(&self, query: &[u64]) -> Result<Vec<u64>, Error> {
        const _: () = assert!(Q.is_power_of_two());
        if query.len() != self.rows || query.iter().any(|&value| value >= Q) {
            return Err(Error::Pir);
        }
        // Wrapping products and sums preserve the low bits modulo Q.
        Ok(scan_u8_columns(&self.values, self.rows, query))
    }
}

struct TransposeBytes<'a> {
    rows: usize,
    cols: usize,
    input: &'a [u8],
    output: &'a mut [u8],
}

impl<S: Simd> Operation<S> for TransposeBytes<'_> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        transpose_bytes_simd(simd, self.rows, self.cols, self.input, self.output);
    }
}

#[inline(always)]
fn transpose_bytes_simd<S: Simd>(
    simd: S,
    rows: usize,
    cols: usize,
    input: &[u8],
    output: &mut [u8],
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let width = S::U8_LANES;
    let u64_lanes = S::U64_LANES;
    let main_rows = (rows / 8) * 8;
    let main_cols = (cols / width) * width;

    // Transpose 8-row × `U8_LANES`-col tiles in 3 stages of `u8_zip_lo`/`u8_zip_hi`
    // (bit-reversed row pairing so the final stage emits contiguous 8-byte column
    // runs in every `u64` lane).
    let mut words = [0u64; 8];
    for row in (0..main_rows).step_by(8) {
        for col in (0..main_cols).step_by(width) {
            let r0 = simd.u8_load(&input[row * cols + col..]);
            let r1 = simd.u8_load(&input[(row + 1) * cols + col..]);
            let r2 = simd.u8_load(&input[(row + 2) * cols + col..]);
            let r3 = simd.u8_load(&input[(row + 3) * cols + col..]);
            let r4 = simd.u8_load(&input[(row + 4) * cols + col..]);
            let r5 = simd.u8_load(&input[(row + 5) * cols + col..]);
            let r6 = simd.u8_load(&input[(row + 6) * cols + col..]);
            let r7 = simd.u8_load(&input[(row + 7) * cols + col..]);

            let a0 = simd.u8_zip_lo(r0, r4);
            let a1 = simd.u8_zip_hi(r0, r4);
            let a2 = simd.u8_zip_lo(r1, r5);
            let a3 = simd.u8_zip_hi(r1, r5);
            let a4 = simd.u8_zip_lo(r2, r6);
            let a5 = simd.u8_zip_hi(r2, r6);
            let a6 = simd.u8_zip_lo(r3, r7);
            let a7 = simd.u8_zip_hi(r3, r7);

            let b0 = simd.u8_zip_lo(a0, a4);
            let b1 = simd.u8_zip_hi(a0, a4);
            let b2 = simd.u8_zip_lo(a1, a5);
            let b3 = simd.u8_zip_hi(a1, a5);
            let b4 = simd.u8_zip_lo(a2, a6);
            let b5 = simd.u8_zip_hi(a2, a6);
            let b6 = simd.u8_zip_lo(a3, a7);
            let b7 = simd.u8_zip_hi(a3, a7);

            let cols_packed = [
                simd.u8_zip_lo(b0, b4),
                simd.u8_zip_hi(b0, b4),
                simd.u8_zip_lo(b1, b5),
                simd.u8_zip_hi(b1, b5),
                simd.u8_zip_lo(b2, b6),
                simd.u8_zip_hi(b2, b6),
                simd.u8_zip_lo(b3, b7),
                simd.u8_zip_hi(b3, b7),
            ];
            for (j, vec) in cols_packed.into_iter().enumerate() {
                simd.u64_store(simd.u8_to_u64(vec), &mut words[..u64_lanes]);
                let base_col = col + j * u64_lanes;
                for (k, &word) in words[..u64_lanes].iter().enumerate() {
                    output[(base_col + k) * rows + row..][..8].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        for col in main_cols..cols {
            let dst = &mut output[col * rows + row..][..8];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = input[(row + i) * cols + col];
            }
        }
    }

    if main_rows < rows {
        let count = rows - main_rows;
        for col in 0..cols {
            let dst = &mut output[col * rows + main_rows..][..count];
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = input[(main_rows + i) * cols + col];
            }
        }
    }
}

/// A prepared directory or companion and its session.
#[derive(Clone)]
pub struct Server<M> {
    session: Session<M>,
    id: Hash,
    prepared: Arc<Prepared>,
}

impl Server<Directory> {
    /// Checks the whole directory with [`DirectoryTable::validate`], then
    /// prepares it. Returns its entries for preparing companions against it.
    pub fn directory(table: DirectoryTable) -> Result<(Self, Vec<Entry>), Error> {
        let entries = table.validate()?;
        Ok((Self::prepare(table.manifest, table.data)?, entries))
    }
}

impl Server<Companion> {
    /// Checks the whole companion against `directory` and its `entries` with
    /// [`CompanionTable::validate`], including the zero suffix past
    /// `query_rows`, then prepares it.
    pub fn companion(
        table: CompanionTable,
        directory: &Directory,
        entries: &[Entry],
    ) -> Result<Self, Error> {
        table.validate(directory, entries)?;
        Self::prepare(table.manifest, table.data)
    }
}

impl<M: Table> Server<M> {
    /// Prepares validated rows and derives their session.
    fn prepare(manifest: M, data: Vec<u8>) -> Result<Self, Error> {
        let prepared = Arc::new(Prepared::new(&manifest, data)?);
        let session = Session {
            manifest,
            public_digest: Sha256::digest(&prepared.public).into(),
        };
        Ok(Self {
            id: session.id()?,
            session,
            prepared,
        })
    }

    /// The session clients fetch.
    pub fn session(&self) -> &Session<M> {
        &self.session
    }

    /// The session ID, [`Session::id`] of [`Self::session`].
    pub fn id(&self) -> Hash {
        self.id
    }

    /// The public setup clients download once per session.
    pub fn public(&self) -> &[u8] {
        &self.prepared.public
    }

    /// Answers one encrypted query for this session, refusing any other length
    /// or session.
    pub fn respond(&self, body: &[u8]) -> Result<Vec<u8>, Error> {
        self.prepared.respond(&self.id, body)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct TransposeBytesVec<'a> {
        rows: usize,
        cols: usize,
        input: &'a [u8],
    }

    impl<S: Simd> Operation<S> for TransposeBytesVec<'_> {
        type Output = Vec<u8>;

        #[inline(always)]
        fn portable(self, simd: S) -> Vec<u8> {
            let mut out = vec![0u8; self.input.len()];
            transpose_bytes_simd(simd, self.rows, self.cols, self.input, &mut out);
            out
        }
    }

    #[test]
    fn transpose_bytes_matches_scalar_across_all_backends() {
        for rows in [0, 1, 7, 8, 9, 15, 16, 17, 35, 64] {
            for cols in [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 131] {
                let input: Vec<u8> = (0..rows * cols)
                    .map(|i| (i as u8).wrapping_mul(173).wrapping_add(29))
                    .collect();
                let mut expected = vec![0u8; input.len()];
                for row in 0..rows {
                    for col in 0..cols {
                        expected[col * rows + row] = input[row * cols + col];
                    }
                }
                let actual = zakura_simd::check_dispatch(TransposeBytesVec {
                    rows,
                    cols,
                    input: &input,
                });
                assert_eq!(
                    actual, expected,
                    "transpose_bytes mismatch for rows={rows}, cols={cols}"
                );
            }
        }
    }
}
