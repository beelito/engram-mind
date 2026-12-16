//! The loops that run over every row of a column, for engram.
//!
//! Every function here has a pure-Python twin in `engram/_kernels.py` that
//! takes and returns the same things; engram uses these when this module is
//! installed. Codes, record ids and row lists arrive as buffers of unsigned
//! 32-bit integers (an `array("I")` or a `memoryview` of a mapped file) and
//! rows go back as `bytes` the caller wraps in an `array("I")`.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// A read-only view of a buffer of u32. The buffer stays alive (and the GIL
/// held) for the whole call, so the slice is valid while we use it.
fn view<'a>(buf: &'a PyBuffer<u32>) -> PyResult<&'a [u32]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a contiguous buffer of uint32"));
    }
    Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u32, buf.item_count()) })
}

fn bytes_of<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
    let raw = unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
    };
    PyBytes::new(py, raw)
}

/// Rows whose code is `code`.
#[pyfunction]
fn scan<'py>(py: Python<'py>, codes: PyBuffer<u32>, code: u32) -> PyResult<Bound<'py, PyBytes>> {
    let c = view(&codes)?;
    let out: Vec<u32> = py.allow_threads(|| {
        c.iter().enumerate().filter(|(_, &x)| x == code).map(|(r, _)| r as u32).collect()
    });
    Ok(bytes_of(py, &out))
}

/// Live rows ordered by the rank of their code, and where each rank starts.
#[pyfunction]
fn counting_sort<'py>(
    py: Python<'py>,
    codes: PyBuffer<u32>,
    rank: PyBuffer<u32>,
    nranks: usize,
    eids: PyBuffer<u32>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (c, rk, e) = (view(&codes)?, view(&rank)?, view(&eids)?);
    if e.len() < c.len() {
        return Err(PyValueError::new_err("fewer record ids than codes"));
    }
    if c.iter().zip(e).any(|(&x, &id)| id != 0 && (x as usize >= rk.len() || rk[x as usize] as usize >= nranks)) {
        return Err(PyValueError::new_err("a code has no rank"));
    }
    let (order, starts) = py.allow_threads(|| {
        let mut starts = vec![0u32; nranks + 1];
        for (&x, &id) in c.iter().zip(e) {
            if id != 0 {
                starts[rk[x as usize] as usize + 1] += 1;
            }
        }
        for k in 0..nranks {
            starts[k + 1] += starts[k];
        }
        let mut pos: Vec<u32> = starts[..nranks].to_vec();
        let mut order = vec![0u32; starts[nranks] as usize];
        for (r, (&x, &id)) in c.iter().zip(e).enumerate() {
            if id != 0 {
                let k = rk[x as usize] as usize;
                order[pos[k] as usize] = r as u32;
                pos[k] += 1;
            }
        }
        (order, starts)
    });
    Ok((bytes_of(py, &order), bytes_of(py, &starts)))
}

/// The live rows among `rows` whose code in every column equals its target.
#[pyfunction]
fn match_rows<'py>(
    py: Python<'py>,
    rows: PyBuffer<u32>,
    columns: Vec<PyBuffer<u32>>,
    targets: Vec<u32>,
    eids: PyBuffer<u32>,
) -> PyResult<Bound<'py, PyBytes>> {
    if columns.len() != targets.len() {
        return Err(PyValueError::new_err("one target per column"));
    }
    let rs = view(&rows)?;
    let e = view(&eids)?;
    let cols: Vec<&[u32]> = columns.iter().map(view).collect::<PyResult<_>>()?;
    let out: Vec<u32> = rs
        .iter()
        .copied()
        .filter(|&r| {
            let r = r as usize;
            r < e.len() && e[r] != 0
                && cols.iter().zip(&targets).all(|(col, &t)| r < col.len() && col[r] == t)
        })
        .collect();
    Ok(bytes_of(py, &out))
}

/// Codes of the `live` rows renumbered 0, 1, 2... in order of first use, and
/// the old code behind each new one.
#[pyfunction]
fn remap<'py>(
    py: Python<'py>,
    codes: PyBuffer<u32>,
    live: PyBuffer<u32>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (c, l) = (view(&codes)?, view(&live)?);
    if l.iter().any(|&r| r as usize >= c.len()) {
        return Err(PyValueError::new_err("a live row is past the end of the codes"));
    }
    let max = l.iter().map(|&r| c[r as usize]).max().map_or(0, |m| m as usize + 1);
    let (out, used) = py.allow_threads(|| {
        let mut seen = vec![u32::MAX; max];
        let mut used: Vec<u32> = Vec::new();
        let mut out = Vec::with_capacity(l.len());
        for &r in l {
            let old = c[r as usize];
            let mut n = seen[old as usize];
            if n == u32::MAX {
                n = used.len() as u32;
                seen[old as usize] = n;
                used.push(old);
            }
            out.push(n);
        }
        (out, used)
    });
    Ok((bytes_of(py, &out), bytes_of(py, &used)))
}

/// Row lists of a column's live rows: `first` holds one row per code (-1 for
/// none, -2 when several) and the dict the rows of every code held more than once.
#[pyfunction]
fn postings<'py>(
    py: Python<'py>,
    codes: PyBuffer<u32>,
    ncodes: usize,
    eids: PyBuffer<u32>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let (c, e) = (view(&codes)?, view(&eids)?);
    if e.len() < c.len() || c.iter().zip(e).any(|(&x, &id)| id != 0 && x as usize >= ncodes) {
        return Err(PyValueError::new_err("codes and record ids do not fit together"));
    }
    let mut first = vec![-1i32; ncodes];
    let mut count = vec![0u32; ncodes];
    for (&x, &id) in c.iter().zip(e) {
        if id != 0 {
            count[x as usize] += 1;
        }
    }
    let mut multi: Vec<Vec<u32>> = vec![Vec::new(); ncodes];
    for (r, (&x, &id)) in c.iter().zip(e).enumerate() {
        if id == 0 {
            continue;
        }
        let k = x as usize;
        if count[k] == 1 {
            first[k] = r as i32;
        } else {
            first[k] = -2;
            multi[k].push(r as u32);
        }
    }
    let d = PyDict::new(py);
    for (k, rows) in multi.iter().enumerate() {
        if !rows.is_empty() {
            d.set_item(k, bytes_of(py, rows))?;
        }
    }
    Ok((bytes_of(py, &first), d))
}

#[pymodule]
fn engram_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API", 1)?;
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(counting_sort, m)?)?;
    m.add_function(wrap_pyfunction!(match_rows, m)?)?;
    m.add_function(wrap_pyfunction!(remap, m)?)?;
    m.add_function(wrap_pyfunction!(postings, m)?)?;
    Ok(())
}
