use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

const MAGIC: u32 = 0x4655_4747;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMS: u32 = 4;
const MAX_COUNT: u64 = 1 << 30;
const MAX_STRING: u64 = 1 << 30;
const MAX_NESTING: u32 = 64;

pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

/// The tensor table of one GGUF file. Metadata values are skipped, never kept, so
/// the index costs a few bytes per tensor however large the vocabulary arrays are.
pub struct Index {
    pub data_offset: u64,
    pub tensors: Vec<TensorInfo>,
}

struct Reader {
    r: BufReader<File>,
    len: u64,
}

impl Reader {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut b = [0u8; N];
        self.r
            .read_exact(&mut b)
            .map_err(|e| format!("truncated GGUF header: {e}"))?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn pos(&mut self) -> Result<u64, String> {
        self.r.stream_position().map_err(|e| e.to_string())
    }

    fn skip(&mut self, n: u64) -> Result<(), String> {
        let end = self.pos()?.checked_add(n);
        if end.is_none_or(|e| e > self.len) {
            return Err("GGUF header runs past the end of the file".into());
        }
        self.r.seek_relative(n as i64).map_err(|e| e.to_string())
    }

    fn string_len(&mut self) -> Result<u64, String> {
        let n = self.u64()?;
        if n > MAX_STRING || n > self.len.saturating_sub(self.pos()?) {
            return Err("GGUF string runs past the end of the file".into());
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.string_len()?;
        let mut b = vec![0u8; n as usize];
        self.r
            .read_exact(&mut b)
            .map_err(|e| format!("truncated GGUF header: {e}"))?;
        String::from_utf8(b).map_err(|_| "GGUF string is not UTF-8".into())
    }

    fn skip_string(&mut self) -> Result<(), String> {
        let n = self.string_len()?;
        self.skip(n)
    }

    fn skip_value(&mut self, vtype: u32, depth: u32) -> Result<(), String> {
        if depth > MAX_NESTING {
            return Err(format!("GGUF arrays nest deeper than {MAX_NESTING}"));
        }
        match vtype {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            10..=12 => self.skip(8),
            8 => self.skip_string(),
            9 => {
                let item = self.u32()?;
                let n = self.u64()?;
                if n > MAX_COUNT {
                    return Err(format!("GGUF array of {n} items exceeds {MAX_COUNT}"));
                }
                if item == 8 {
                    (0..n).try_for_each(|_| self.skip_string())
                } else if item == 9 {
                    (0..n).try_for_each(|_| self.skip_value(9, depth + 1))
                } else {
                    let size = scalar_size(item)?;
                    let total = n.checked_mul(size).ok_or("GGUF array is too long")?;
                    self.skip(total)
                }
            }
            t => Err(format!("unknown GGUF value type {t}")),
        }
    }
}

fn scalar_size(vtype: u32) -> Result<u64, String> {
    match vtype {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        t => Err(format!("unknown GGUF value type {t}")),
    }
}

pub fn read_index(path: &Path) -> Result<Index, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut r = Reader {
        r: BufReader::with_capacity(1 << 16, file),
        len,
    };
    if r.u32()? != MAGIC {
        return Err(format!("{} is not a GGUF file", path.display()));
    }
    let version = r.u32()?;
    if version & 0xFFFF == 0 {
        return Err(format!("{} is not in host byte order", path.display()));
    }
    if !(2..=3).contains(&version) {
        return Err(format!("GGUF version {version} is not supported"));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    if n_tensors > MAX_COUNT || n_kv > MAX_COUNT {
        return Err(format!("GGUF counts {n_tensors} tensors and {n_kv} keys"));
    }
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..n_kv {
        let key = r.string()?;
        let vtype = r.u32()?;
        if key == "general.alignment" {
            if vtype != 4 {
                return Err("general.alignment is not a u32".into());
            }
            alignment = u64::from(r.u32()?);
            if !alignment.is_power_of_two() || alignment > len {
                return Err(format!("general.alignment {alignment} is invalid"));
            }
        } else {
            r.skip_value(vtype, 0)?;
        }
    }
    let mut tensors = Vec::with_capacity(n_tensors.min(1 << 16) as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let n_dims = r.u32()?;
        if n_dims > MAX_DIMS {
            return Err(format!("{name} has {n_dims} dimensions"));
        }
        let dims = (0..n_dims)
            .map(|_| r.u64())
            .collect::<Result<Vec<_>, _>>()?;
        let ggml_type = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }
    let end = r.pos()?;
    let data_offset = end.div_ceil(alignment) * alignment;
    Ok(Index {
        data_offset,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn header(kv: &[u8], n_kv: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(MAGIC.to_le_bytes());
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(n_kv.to_le_bytes());
        b.extend(kv);
        b
    }

    fn index_of(bytes: &[u8], tag: &str) -> Result<Index, String> {
        sparse_index_of(bytes, 0, tag)
    }

    fn sparse_index_of(bytes: &[u8], hole: u64, tag: &str) -> Result<Index, String> {
        let path = std::env::temp_dir().join(format!("wl-gguf-{tag}-{}", std::process::id()));
        let mut f = File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        f.set_len(bytes.len() as u64 + hole).unwrap();
        let out = read_index(&path);
        std::fs::remove_file(&path).unwrap();
        out
    }

    #[test]
    fn deeply_nested_arrays_are_refused_not_recursed() {
        let mut kv = Vec::new();
        kv.extend(1u64.to_le_bytes());
        kv.push(b'k');
        kv.extend(9u32.to_le_bytes());
        for _ in 0..10_000 {
            kv.extend(9u32.to_le_bytes());
            kv.extend(1u64.to_le_bytes());
        }
        let err = index_of(&header(&kv, 1), "nest").err().unwrap();
        assert!(err.contains("nest deeper"), "{err}");
    }

    #[test]
    fn oversized_metadata_strings_are_refused() {
        let mut kv = Vec::new();
        kv.extend(1u64.to_le_bytes());
        kv.push(b'k');
        kv.extend(8u32.to_le_bytes());
        kv.extend((MAX_STRING + 1).to_le_bytes());
        let err = sparse_index_of(&header(&kv, 1), MAX_STRING + 2, "longstr")
            .err()
            .unwrap();
        assert!(err.contains("past the end"), "{err}");
    }

    #[test]
    fn oversized_counts_are_refused() {
        let mut b = header(&[], 0);
        b[8..16].copy_from_slice(&(MAX_COUNT + 1).to_le_bytes());
        assert!(index_of(&b, "count").err().unwrap().contains("counts"));
    }
}
