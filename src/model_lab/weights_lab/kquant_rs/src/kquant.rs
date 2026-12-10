use half::f16;

pub trait Value: Copy + Into<f64> {}
impl Value for f32 {}
impl Value for f64 {}

pub const QK_K: usize = 256;
pub const MAX_TYPE_SIZE: usize = 210;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QType {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    NotWholeBlocks { bytes: usize, qtype: QType },
    ValueCount { got: usize, want: usize },
    NonFinite,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotWholeBlocks { bytes, qtype } => write!(
                f,
                "{bytes} bytes is not a whole number of {} blocks",
                qtype.name()
            ),
            Error::ValueCount { got, want } => {
                write!(f, "{got} values given, the blocks hold {want}")
            }
            Error::NonFinite => write!(f, "values must be finite where the grid is"),
        }
    }
}

impl QType {
    pub fn from_ggml(t: u32) -> Option<Self> {
        match t {
            8 => Some(QType::Q8_0),
            12 => Some(QType::Q4K),
            13 => Some(QType::Q5K),
            14 => Some(QType::Q6K),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            QType::Q4K => "Q4_K",
            QType::Q5K => "Q5_K",
            QType::Q6K => "Q6_K",
            QType::Q8_0 => "Q8_0",
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            QType::Q8_0 => 32,
            _ => QK_K,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            QType::Q4K => 144,
            QType::Q5K => 176,
            QType::Q6K => 210,
            QType::Q8_0 => 34,
        }
    }

    fn sub_block(self) -> usize {
        match self {
            QType::Q6K => 16,
            _ => 32,
        }
    }

    fn code_range(self) -> (i16, i16) {
        match self {
            QType::Q4K => (0, 15),
            QType::Q5K => (0, 31),
            QType::Q6K => (0, 63),
            QType::Q8_0 => (-128, 127),
        }
    }

    fn code_offset(self) -> i16 {
        match self {
            QType::Q6K => -32,
            _ => 0,
        }
    }

    fn has_mins(self) -> bool {
        matches!(self, QType::Q4K | QType::Q5K)
    }

    pub fn n_blocks(self, bytes: usize) -> Result<usize, Error> {
        if !bytes.is_multiple_of(self.type_size()) {
            return Err(Error::NotWholeBlocks { bytes, qtype: self });
        }
        Ok(bytes / self.type_size())
    }
}

/// Every field of one block. Q6_K scales are int8 and its codes unsigned (0..63);
/// Q8_0 codes are int8 and it has no scales.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub qtype: QType,
    pub d: u16,
    pub dmin: u16,
    pub scales: [i16; 16],
    pub mins: [u8; 8],
    pub codes: [i16; QK_K],
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

pub fn unpack(qtype: QType, b: &[u8]) -> Block {
    debug_assert_eq!(b.len(), qtype.type_size());
    let mut blk = Block {
        qtype,
        d: 0,
        dmin: 0,
        scales: [0; 16],
        mins: [0; 8],
        codes: [0; QK_K],
    };
    match qtype {
        QType::Q8_0 => {
            blk.d = le16(b, 0);
            for (c, &q) in blk.codes[..32].iter_mut().zip(&b[2..34]) {
                *c = q as i8 as i16;
            }
        }
        QType::Q6K => {
            let (ql, qh) = (&b[0..128], &b[128..192]);
            for (s, &q) in blk.scales.iter_mut().zip(&b[192..208]) {
                *s = q as i8 as i16;
            }
            blk.d = le16(b, 208);
            for h in 0..2 {
                for j in 0..128 {
                    let low = if j < 64 {
                        ql[h * 64 + j] & 0x0F
                    } else {
                        ql[h * 64 + j - 64] >> 4
                    };
                    let high = (qh[h * 32 + j % 32] >> (2 * (j / 32))) & 0x03;
                    blk.codes[h * 128 + j] = (low | (high << 4)) as i16;
                }
            }
        }
        QType::Q4K | QType::Q5K => {
            blk.d = le16(b, 0);
            blk.dmin = le16(b, 2);
            let s = &b[4..16];
            for i in 0..4 {
                blk.scales[i] = (s[i] & 0x3F) as i16;
                blk.scales[i + 4] = ((s[8 + i] & 0x0F) | ((s[i] >> 2) & 0x30)) as i16;
                blk.mins[i] = s[4 + i] & 0x3F;
                blk.mins[i + 4] = (s[8 + i] >> 4) | ((s[4 + i] >> 2) & 0x30);
            }
            let qs = if qtype == QType::Q4K {
                &b[16..144]
            } else {
                &b[48..176]
            };
            for c in 0..4 {
                for i in 0..32 {
                    let q = qs[c * 32 + i];
                    blk.codes[c * 64 + i] = (q & 0x0F) as i16;
                    blk.codes[c * 64 + 32 + i] = (q >> 4) as i16;
                }
            }
            if qtype == QType::Q5K {
                let qh = &b[16..48];
                for k in 0..8 {
                    for i in 0..32 {
                        blk.codes[k * 32 + i] |= (((qh[i] >> k) & 0x01) << 4) as i16;
                    }
                }
            }
        }
    }
    blk
}

pub fn pack(blk: &Block, out: &mut [u8]) {
    let qtype = blk.qtype;
    debug_assert_eq!(out.len(), qtype.type_size());
    let (lo, hi) = qtype.code_range();
    debug_assert!(
        blk.codes[..qtype.block_size()]
            .iter()
            .all(|&c| (lo..=hi).contains(&c))
    );
    let c8 = |i: usize| blk.codes[i] as u8;
    match qtype {
        QType::Q8_0 => {
            out[0..2].copy_from_slice(&blk.d.to_le_bytes());
            for i in 0..32 {
                out[2 + i] = c8(i);
            }
        }
        QType::Q6K => {
            for h in 0..2 {
                for j in 0..64 {
                    let a = c8(h * 128 + j) & 0x0F;
                    let b = c8(h * 128 + 64 + j) & 0x0F;
                    out[h * 64 + j] = a | (b << 4);
                }
                for j in 0..32 {
                    let mut q = 0u8;
                    for k in 0..4 {
                        q |= (c8(h * 128 + k * 32 + j) >> 4) << (2 * k);
                    }
                    out[128 + h * 32 + j] = q;
                }
            }
            for i in 0..16 {
                out[192 + i] = blk.scales[i] as i8 as u8;
            }
            out[208..210].copy_from_slice(&blk.d.to_le_bytes());
        }
        QType::Q4K | QType::Q5K => {
            out[0..2].copy_from_slice(&blk.d.to_le_bytes());
            out[2..4].copy_from_slice(&blk.dmin.to_le_bytes());
            let sc = |i: usize| blk.scales[i] as u8;
            for i in 0..4 {
                out[4 + i] = sc(i) | ((sc(i + 4) >> 4) << 6);
                out[8 + i] = blk.mins[i] | ((blk.mins[i + 4] >> 4) << 6);
                out[12 + i] = (sc(i + 4) & 0x0F) | ((blk.mins[i + 4] & 0x0F) << 4);
            }
            let qs_at = if qtype == QType::Q4K { 16 } else { 48 };
            for c in 0..4 {
                for i in 0..32 {
                    let a = c8(c * 64 + i) & 0x0F;
                    let b = c8(c * 64 + 32 + i) & 0x0F;
                    out[qs_at + c * 32 + i] = a | (b << 4);
                }
            }
            if qtype == QType::Q5K {
                for i in 0..32 {
                    let mut q = 0u8;
                    for k in 0..8 {
                        q |= ((c8(k * 32 + i) >> 4) & 0x01) << k;
                    }
                    out[16 + i] = q;
                }
            }
        }
    }
}

/// Step and offset of sub-block s: weight = step * (code + offset_code) - offset.
fn grid(blk: &Block, s: usize) -> (f32, f32) {
    let d = f16::from_bits(blk.d).to_f32();
    match blk.qtype {
        QType::Q8_0 => (d, 0.0),
        QType::Q6K => (d * blk.scales[s] as f32, 0.0),
        QType::Q4K | QType::Q5K => {
            let dmin = f16::from_bits(blk.dmin).to_f32();
            (d * blk.scales[s] as f32, dmin * blk.mins[s] as f32)
        }
    }
}

#[inline(always)]
fn value(qtype: QType, step: f32, offset: f32, code: i16) -> f32 {
    let v = step * (code + qtype.code_offset()) as f32;
    if qtype.has_mins() { v - offset } else { v }
}

pub fn dequantize(blk: &Block, out: &mut [f32]) {
    let qtype = blk.qtype;
    let sub = qtype.sub_block();
    debug_assert_eq!(out.len(), qtype.block_size());
    for (s, (o, c)) in out
        .chunks_exact_mut(sub)
        .zip(blk.codes.chunks_exact(sub))
        .enumerate()
    {
        let (step, offset) = grid(blk, s);
        for (v, &code) in o.iter_mut().zip(c) {
            *v = value(qtype, step, offset, code);
        }
    }
}

#[inline(always)]
fn closer(a: f64, b: f64, x: f64) -> bool {
    let mid = a / 2.0 + b / 2.0;
    if a > b {
        x > mid
    } else if a < b {
        x < mid
    } else {
        false
    }
}

fn frozen(step: f32, offset: f32) -> bool {
    !step.is_finite() || step == 0.0 || !offset.is_finite()
}

/// Whether every value sits where encode can place it: finite wherever the grid is.
pub fn check_values<T: Value>(blk: &Block, x: &[T]) -> Result<(), Error> {
    let sub = blk.qtype.sub_block();
    for (s, xs) in x.chunks_exact(sub).enumerate() {
        let (step, offset) = grid(blk, s);
        if !frozen(step, offset) && !xs.iter().all(|&v| v.into().is_finite()) {
            return Err(Error::NonFinite);
        }
    }
    Ok(())
}

/// Put x onto the block's grid with the scales fixed: each weight takes the nearest
/// code, the current code winning ties. A sub-block whose step is zero or whose grid
/// is not finite keeps its codes. Call check_values first.
pub fn encode<T: Value>(blk: &mut Block, x: &[T]) {
    let qtype = blk.qtype;
    let sub = qtype.sub_block();
    let (lo, hi) = qtype.code_range();
    let co = qtype.code_offset();
    let bs = qtype.block_size();
    debug_assert_eq!(x.len(), bs);
    let grids: [(f32, f32); 16] = std::array::from_fn(|s| {
        if s < bs / sub {
            grid(blk, s)
        } else {
            (0.0, 0.0)
        }
    });
    for ((codes, xs), &(step, offset)) in blk.codes[..bs]
        .chunks_exact_mut(sub)
        .zip(x.chunks_exact(sub))
        .zip(&grids)
    {
        if frozen(step, offset) {
            continue;
        }
        let step64 = step as f64;
        let off64 = if qtype.has_mins() { offset as f64 } else { 0.0 };
        for (code, &xv) in codes.iter_mut().zip(xs) {
            let xi: f64 = xv.into();
            let mut r = ((xi + off64) / step64).round_ties_even();
            if r.is_nan() {
                r = 0.0;
            }
            let r = (r - co as f64).clamp(lo as f64, hi as f64) as i16;
            let mut best = *code;
            let mut best_v = value(qtype, step, offset, best) as f64;
            for cand in [(r - 1).max(lo), r, (r + 1).min(hi)] {
                let cand_v = value(qtype, step, offset, cand) as f64;
                if closer(cand_v, best_v, xi) {
                    best = cand;
                    best_v = cand_v;
                }
            }
            *code = best;
        }
    }
}

/// Unpack, optionally re-encode onto the block's own grid, and pack every block of
/// buf in place; return how many blocks changed.
pub fn roundtrip(qtype: QType, buf: &mut [u8], reencode: bool) -> Result<usize, Error> {
    let ts = qtype.type_size();
    qtype.n_blocks(buf.len())?;
    let mut values = [0f32; QK_K];
    let mut out = [0u8; MAX_TYPE_SIZE];
    let mut changed = 0;
    for chunk in buf.chunks_exact_mut(ts) {
        let mut blk = unpack(qtype, chunk);
        if reencode {
            let v = &mut values[..qtype.block_size()];
            dequantize(&blk, v);
            encode(&mut blk, v);
        }
        pack(&blk, &mut out[..ts]);
        if out[..ts] != *chunk {
            chunk.copy_from_slice(&out[..ts]);
            changed += 1;
        }
    }
    Ok(changed)
}

pub fn dequantize_into(qtype: QType, raw: &[u8], out: &mut [f32]) -> Result<(), Error> {
    let n = qtype.n_blocks(raw.len())?;
    let bs = qtype.block_size();
    if out.len() != n * bs {
        return Err(Error::ValueCount {
            got: out.len(),
            want: n * bs,
        });
    }
    for (b, o) in raw
        .chunks_exact(qtype.type_size())
        .zip(out.chunks_exact_mut(bs))
    {
        dequantize(&unpack(qtype, b), o);
    }
    Ok(())
}

/// Re-encode values onto the grid of raw's blocks; raw is left untouched on error.
pub fn requantize<T: Value>(qtype: QType, raw: &[u8], values: &[T]) -> Result<Vec<u8>, Error> {
    let n = qtype.n_blocks(raw.len())?;
    let bs = qtype.block_size();
    if values.len() != n * bs {
        return Err(Error::ValueCount {
            got: values.len(),
            want: n * bs,
        });
    }
    let ts = qtype.type_size();
    let mut out = vec![0u8; raw.len()];
    for ((b, x), o) in raw
        .chunks_exact(ts)
        .zip(values.chunks_exact(bs))
        .zip(out.chunks_exact_mut(ts))
    {
        let mut blk = unpack(qtype, b);
        check_values(&blk, x)?;
        encode(&mut blk, x);
        pack(&blk, o);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [QType; 4] = [QType::Q4K, QType::Q5K, QType::Q6K, QType::Q8_0];

    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    fn blocks(qtype: QType, n: usize, seed: u64) -> Vec<u8> {
        let ts = qtype.type_size();
        let mut raw = noise(n * ts, seed);
        for (i, b) in raw.chunks_exact_mut(ts).enumerate() {
            let d = f16::from_f32(1e-3 + i as f32 * 1e-4)
                .to_bits()
                .to_le_bytes();
            let at = if qtype == QType::Q6K { 208 } else { 0 };
            b[at..at + 2].copy_from_slice(&d);
            if qtype.has_mins() {
                b[2..4].copy_from_slice(&d);
            }
        }
        raw
    }

    #[test]
    fn pack_inverts_unpack_for_any_bytes() {
        for q in ALL {
            let raw = noise(q.type_size() * 64, 3);
            let mut out = vec![0u8; raw.len()];
            for (b, o) in raw
                .chunks_exact(q.type_size())
                .zip(out.chunks_exact_mut(q.type_size()))
            {
                pack(&unpack(q, b), o);
            }
            assert_eq!(out, raw, "{}", q.name());
        }
    }

    #[test]
    fn reencoding_own_values_changes_nothing() {
        for q in ALL {
            let mut raw = blocks(q, 32, 5);
            let stock = raw.clone();
            assert_eq!(roundtrip(q, &mut raw, true), Ok(0), "{}", q.name());
            assert_eq!(raw, stock);
        }
    }

    #[test]
    fn requantize_moves_codes_to_the_nearest_value() {
        for q in ALL {
            let raw = blocks(q, 8, 11);
            let mut v = vec![0f32; 8 * q.block_size()];
            dequantize_into(q, &raw, &mut v).unwrap();
            let mut nudged = v.clone();
            let blk = unpack(q, &raw[..q.type_size()]);
            let (step, _) = grid(&blk, 0);
            nudged[0] = v[0] + step;
            let new = requantize(q, &raw, &nudged).unwrap();
            let mut back = vec![0f32; v.len()];
            dequantize_into(q, &new, &mut back).unwrap();
            assert!(
                (back[0] - nudged[0]).abs() <= (v[0] - nudged[0]).abs(),
                "{}",
                q.name()
            );
            assert_eq!(back[1..], v[1..]);
        }
    }

    #[test]
    fn non_finite_values_are_refused_where_the_grid_is_finite() {
        let raw = blocks(QType::Q8_0, 1, 2);
        let mut v = vec![0f32; 32];
        v[3] = f32::NAN;
        assert_eq!(requantize(QType::Q8_0, &raw, &v), Err(Error::NonFinite));
    }

    #[test]
    fn a_partial_block_is_refused() {
        let mut raw = vec![0u8; 35];
        assert!(matches!(
            roundtrip(QType::Q8_0, &mut raw, false),
            Err(Error::NotWholeBlocks { bytes: 35, .. })
        ));
    }
}
