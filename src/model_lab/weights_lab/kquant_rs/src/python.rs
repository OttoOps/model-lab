use std::fs::File;
use std::os::fd::{BorrowedFd, RawFd};
use std::path::PathBuf;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyNotImplementedError, PyOSError, PyValueError};
use pyo3::prelude::*;

use crate::gguf;
use crate::kquant::{self, QType};
use crate::span;

type TensorRow = (String, u32, Vec<u64>, u64);

fn codec(qtype: u32) -> PyResult<QType> {
    QType::from_ggml(qtype)
        .ok_or_else(|| PyNotImplementedError::new_err(format!("no block codec for type {qtype}")))
}

fn value_error(e: kquant::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The data offset and (name, ggml type, dims, offset from the data start) of every
/// tensor in a GGUF file.
#[pyfunction]
fn gguf_index(py: Python<'_>, path: PathBuf) -> PyResult<(u64, Vec<TensorRow>)> {
    let index = py
        .detach(|| gguf::read_index(&path))
        .map_err(PyValueError::new_err)?;
    let rows = index
        .tensors
        .into_iter()
        .map(|t| (t.name, t.ggml_type, t.dims, t.offset))
        .collect();
    Ok((index.data_offset, rows))
}

#[pyfunction]
fn dequantize<'py>(
    py: Python<'py>,
    raw: PyReadonlyArray1<'py, u8>,
    qtype: u32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let q = codec(qtype)?;
    let raw = raw.as_slice()?;
    let n = q.n_blocks(raw.len()).map_err(value_error)?;
    let mut out = vec![0f32; n * q.block_size()];
    py.detach(|| kquant::dequantize_into(q, raw, &mut out))
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, out))
}

#[derive(FromPyObject)]
enum Values<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    F64(PyReadonlyArray1<'py, f64>),
}

/// Re-encode float32 or float64 values onto the grid of raw's blocks.
#[pyfunction]
fn requantize<'py>(
    py: Python<'py>,
    raw: PyReadonlyArray1<'py, u8>,
    qtype: u32,
    values: Values<'py>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let q = codec(qtype)?;
    let raw = raw.as_slice()?;
    let out = match &values {
        Values::F32(v) => {
            let v = v.as_slice()?;
            py.detach(|| kquant::requantize(q, raw, v))
        }
        Values::F64(v) => {
            let v = v.as_slice()?;
            py.detach(|| kquant::requantize(q, raw, v))
        }
    }
    .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, out))
}

/// The blocks of raw unpacked, optionally re-encoded, and packed; with the count of
/// blocks that changed.
#[pyfunction]
fn roundtrip<'py>(
    py: Python<'py>,
    raw: PyReadonlyArray1<'py, u8>,
    qtype: u32,
    reencode: bool,
) -> PyResult<(Bound<'py, PyArray1<u8>>, usize)> {
    let q = codec(qtype)?;
    let mut buf = raw.as_slice()?.to_vec();
    let changed = py
        .detach(|| kquant::roundtrip(q, &mut buf, reencode))
        .map_err(value_error)?;
    Ok((PyArray1::from_vec(py, buf), changed))
}

/// Round-trip n_bytes of an open file at offset in place, without holding the GIL.
/// Types with no codec pass through: read and written back unchanged.
#[pyfunction]
fn roundtrip_span(
    py: Python<'_>,
    fd: RawFd,
    offset: u64,
    n_bytes: usize,
    qtype: u32,
    reencode: bool,
) -> PyResult<usize> {
    if fd < 0 {
        return Err(PyValueError::new_err("fd must be an open file descriptor"));
    }
    // SAFETY: the caller owns fd and keeps it open for the duration of this call;
    // it is duplicated at once and only the duplicate is used.
    let owned = unsafe { BorrowedFd::borrow_raw(fd) }
        .try_clone_to_owned()
        .map_err(PyOSError::new_err)?;
    let file = File::from(owned);
    let q = QType::from_ggml(qtype);
    py.detach(|| span::roundtrip_span(&file, offset, n_bytes, q, reencode))
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::InvalidData | std::io::ErrorKind::InvalidInput => {
                PyValueError::new_err(e.to_string())
            }
            _ => PyOSError::new_err(e),
        })
}

#[pymodule]
fn wl_kquant(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gguf_index, m)?)?;
    m.add_function(wrap_pyfunction!(dequantize, m)?)?;
    m.add_function(wrap_pyfunction!(requantize, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip_span, m)?)?;
    Ok(())
}
