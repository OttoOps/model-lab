use std::cell::RefCell;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;

use crate::kquant::{self, QType};

thread_local! {
    static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Read n_bytes at offset, round-trip the blocks of a codec type (other types pass
/// through unchanged), and write the bytes back; return how many blocks changed.
/// Memory is one reusable buffer per thread, the size of the largest span it saw.
pub fn roundtrip_span(
    file: &File,
    offset: u64,
    n_bytes: usize,
    qtype: Option<QType>,
    reencode: bool,
) -> io::Result<usize> {
    // SAFETY: F_GETFL only reads the flags of a descriptor `file` keeps open.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if flags & libc::O_ACCMODE != libc::O_RDWR || flags & libc::O_APPEND != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the descriptor must be open read-write and not in append mode",
        ));
    }
    BUF.with_borrow_mut(|buf| {
        buf.resize(n_bytes, 0);
        file.read_exact_at(buf, offset)?;
        let changed = match qtype {
            Some(q) => kquant::roundtrip(q, buf, reencode)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?,
            None => 0,
        };
        file.write_all_at(buf, offset)?;
        Ok(changed)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn a_span_round_trips_in_place() {
        let path = std::env::temp_dir().join(format!("wl-span-{}", std::process::id()));
        let mut raw = vec![7u8; 100];
        raw.extend((0..34 * 3).map(|i| i as u8));
        raw[100..102].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
        File::create(&path).unwrap().write_all(&raw).unwrap();
        let file = File::options().read(true).write(true).open(&path).unwrap();
        let changed = roundtrip_span(&file, 100, 34 * 3, Some(QType::Q8_0), true).unwrap();
        assert_eq!(changed, 0);
        assert_eq!(roundtrip_span(&file, 0, 100, None, true).unwrap(), 0);
        assert_eq!(std::fs::read(&path).unwrap(), raw);
        let append = File::options().read(true).append(true).open(&path).unwrap();
        let err = roundtrip_span(&append, 0, 2, None, false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::read(&path).unwrap(), raw);
        std::fs::remove_file(&path).unwrap();
    }
}
