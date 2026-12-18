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

mod gist;
mod words;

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


// ------------------------------------------------------------ API 2: recall
// The loops a recall spends its time in: the gist comparison of every deep
// note, the exact score of the few thousand it keeps, the decay of each
// note's strength, and the word lists' scores.

fn slice<'a, T: pyo3::buffer::Element>(buf: &'a PyBuffer<T>, what: &str) -> PyResult<&'a [T]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("expected a contiguous buffer for {what}")));
    }
    Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const T, buf.item_count()) })
}

fn slice_mut<'a, T: pyo3::buffer::Element>(buf: &'a PyBuffer<T>, what: &str) -> PyResult<&'a mut [T]> {
    if buf.readonly() || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("expected a writable contiguous buffer for {what}")));
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(buf.buf_ptr() as *mut T, buf.item_count()) })
}

fn threads_for(work: usize) -> usize {
    let most = std::thread::available_parallelism().map_or(1, |p| p.get()).min(8);
    (work / 2_000_000).clamp(1, most)
}

/// Run `f(start, part)` over pieces of `out`, on a few threads when there is
/// a lot to do: `each` is about how many steps one item takes.
fn par_fill<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], each: usize, f: F) {
    let t = threads_for(out.len().saturating_mul(each.max(1)));
    if t <= 1 {
        f(0, out);
        return;
    }
    let step = out.len().div_ceil(t);
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(step).enumerate() {
            let f = &f;
            s.spawn(move || f(k * step, part));
        }
    });
}

/// The rows whose gist is nearest the query's (bits that differ, counted over
/// `words` 64-bit words per row, stored word by word: `bits[j * n + r]`).
/// Takes the smallest distance that covers `want` rows, and every row at or
/// under it (so a tie keeps a few more), dead rows (`alive[r] == 0`) left out.
/// Rows come back sorted.
#[pyfunction]
#[pyo3(signature = (bits, words, q, want, alive=None))]
fn hamming_top<'py>(
    py: Python<'py>,
    bits: PyBuffer<u64>,
    words: usize,
    q: PyBuffer<u64>,
    want: usize,
    alive: Option<PyBuffer<u8>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let b = slice(&bits, "bits")?;
    let qb = slice(&q, "query")?;
    if words == 0 || qb.len() != words || b.len() % words != 0 {
        return Err(PyValueError::new_err("bits, words and query do not fit together"));
    }
    let n = b.len() / words;
    let al = match &alive {
        Some(a) => {
            let a = slice(a, "alive")?;
            if a.len() != n {
                return Err(PyValueError::new_err("one alive flag per row"));
            }
            Some(a)
        }
        None => None,
    };
    let out: Vec<u32> = py.allow_threads(|| {
        let mut dist = vec![0u16; n];
        par_fill(&mut dist, words, |at, part| {
            for (j, &qw) in qb.iter().enumerate() {
                let col = &b[j * n + at..j * n + at + part.len()];
                for (d, &w) in part.iter_mut().zip(col) {
                    *d += (w ^ qw).count_ones() as u16;
                }
            }
        });
        let live = |r: usize| al.is_none_or(|a| a[r] != 0);
        let mut count = vec![0usize; words * 64 + 1];
        let mut nlive = 0usize;
        for (r, &d) in dist.iter().enumerate() {
            if live(r) {
                count[d as usize] += 1;
                nlive += 1;
            }
        }
        let cut = if want >= nlive {
            u16::MAX
        } else {
            let mut sum = 0usize;
            let mut c = 0usize;
            while c < count.len() {
                sum += count[c];
                if sum >= want {
                    break;
                }
                c += 1;
            }
            c as u16
        };
        (0..n).filter(|&r| dist[r] <= cut && live(r)).map(|r| r as u32).collect()
    });
    Ok(bytes_of(py, &out))
}

/// The rows whose gist scores best against the query itself (not its gist):
/// each row's score is `lut[b * 256 + byte b of its gist]` summed over its
/// bytes, where the caller's table holds, for every byte of a gist, the sum of
/// the query's numbers (rounded to whole numbers) over the bits set in it.
/// That is the query's dot product with the row's signs, up to a constant,
/// and ranks rows far closer to their full vectors than bits that differ.
/// Every row (or only `rows`), dead ones left out; the `want` best and any
/// tied with the last. Rows come back sorted.
#[pyfunction]
#[pyo3(signature = (bits, words, lut, want, alive=None, rows=None))]
fn sign_top<'py>(
    py: Python<'py>,
    bits: PyBuffer<u64>,
    words: usize,
    lut: PyBuffer<i32>,
    want: usize,
    alive: Option<PyBuffer<u8>>,
    rows: Option<PyBuffer<i64>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let b = slice(&bits, "bits")?;
    let t = slice(&lut, "table")?;
    if words == 0 || t.len() != words * 8 * 256 || b.len() % words != 0 {
        return Err(PyValueError::new_err("bits, words and table do not fit together"));
    }
    let n = b.len() / words;
    let al = match &alive {
        Some(a) => {
            let a = slice(a, "alive")?;
            if a.len() != n {
                return Err(PyValueError::new_err("one alive flag per row"));
            }
            Some(a)
        }
        None => None,
    };
    let picks = match &rows {
        Some(r) => {
            let r = slice(r, "rows")?;
            if r.iter().any(|&x| x < 0 || x as usize >= n) {
                return Err(PyValueError::new_err("a row is out of range"));
            }
            Some(r)
        }
        None => None,
    };
    let out: Vec<u32> = py.allow_threads(|| {
        let len = picks.map_or(n, |p| p.len());
        let mut score = vec![0i32; len];
        par_fill(&mut score, words * 8, |at, part| {
            for (j, tj) in t.chunks_exact(8 * 256).enumerate() {
                let col = &b[j * n..(j + 1) * n];
                for (k, sc) in part.iter_mut().enumerate() {
                    let r = picks.map_or(at + k, |p| p[at + k] as usize);
                    let w = col[r];
                    let mut acc = 0i32;
                    for byte in 0..8 {
                        acc += tj[byte * 256 + ((w >> (8 * byte)) & 0xff) as usize];
                    }
                    *sc += acc;
                }
            }
        });
        let row_of = |k: usize| picks.map_or(k, |p| p[k] as usize);
        let live = |k: usize| al.is_none_or(|a| a[row_of(k)] != 0);
        let mut live_scores: Vec<i32> = (0..len).filter(|&k| live(k)).map(|k| score[k]).collect();
        let cut = if want == 0 {
            i32::MAX
        } else if want >= live_scores.len() {
            i32::MIN
        } else {
            let at = live_scores.len() - want;
            *live_scores.select_nth_unstable(at).1
        };
        let mut got: Vec<u32> =
            (0..len).filter(|&k| score[k] >= cut && live(k)).map(|k| row_of(k) as u32).collect();
        got.sort_unstable();
        got
    });
    Ok(bytes_of(py, &out))
}

fn dot8(row: &[i8], q: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // Safety: the CPU has just said it has both.
            return unsafe { dot8_avx2(row, q) };
        }
    }
    dot8_plain(row, q)
}

/// dot8 on 8 lanes at once: 8 bytes widened to 32-bit floats, then one fused
/// multiply-add, two such sums in flight.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot8_avx2(row: &[i8], q: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = row.len().min(q.len());
    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut j = 0;
    while j + 16 <= n {
        let b = _mm_loadu_si128(row.as_ptr().add(j) as *const __m128i);
        let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(b)));
        a0 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(q.as_ptr().add(j)), a0);
        a1 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(q.as_ptr().add(j + 8)), a1);
        j += 16;
    }
    let a = _mm256_add_ps(a0, a1);
    let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
    let mut out = _mm_cvtss_f32(s);
    while j < n {
        out += row[j] as f32 * q[j];
        j += 1;
    }
    out
}

fn dot8_plain(row: &[i8], q: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let mut rc = row.chunks_exact(8);
    let mut qc = q.chunks_exact(8);
    for (r, w) in (&mut rc).zip(&mut qc) {
        for k in 0..8 {
            acc[k] += r[k] as f32 * w[k];
        }
    }
    let mut tail = 0f32;
    for (&r, &w) in rc.remainder().iter().zip(qc.remainder()) {
        tail += r as f32 * w;
    }
    acc.iter().sum::<f32>() + tail
}

/// Cosine similarity of the query with 8-bit vectors: each row's numbers are
/// `q8[r * dim + j] * scale[r]`. Every row, or only `rows`; one 32-bit float
/// each, in that order.
#[pyfunction]
#[pyo3(signature = (q8, dim, scale, q, rows=None))]
fn dot_q8<'py>(
    py: Python<'py>,
    q8: PyBuffer<i8>,
    dim: usize,
    scale: PyBuffer<f32>,
    q: PyBuffer<f32>,
    rows: Option<PyBuffer<i64>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let m = slice(&q8, "vectors")?;
    let sc = slice(&scale, "scales")?;
    let qv = slice(&q, "query")?;
    if dim == 0 || qv.len() != dim || m.len() % dim != 0 || sc.len() * dim != m.len() {
        return Err(PyValueError::new_err("vectors, scales and query do not fit together"));
    }
    let n = sc.len();
    let picks = match &rows {
        Some(r) => {
            let r = slice(r, "rows")?;
            if r.iter().any(|&x| x < 0 || x as usize >= n) {
                return Err(PyValueError::new_err("a row is out of range"));
            }
            Some(r)
        }
        None => None,
    };
    let out: Vec<f32> = py.allow_threads(|| {
        let len = picks.map_or(n, |p| p.len());
        let mut out = vec![0f32; len];
        par_fill(&mut out, dim, |at, part| {
            for (k, o) in part.iter_mut().enumerate() {
                let r = picks.map_or(at + k, |p| p[at + k] as usize);
                *o = dot8(&m[r * dim..(r + 1) * dim], qv) * sc[r];
            }
        });
        out
    });
    Ok(bytes_of(py, &out))
}

/// The C library's pow, the one Python's math.pow calls: looked up among the
/// symbols already loaded (the toolchain's own copy, linked into this module,
/// can differ from it in the last bit).
#[cfg(unix)]
fn c_pow() -> Option<extern "C" fn(f64, f64) -> f64> {
    let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"pow".as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*mut libc::c_void, extern "C" fn(f64, f64) -> f64>(p) })
    }
}

#[cfg(not(unix))]
fn c_pow() -> Option<extern "C" fn(f64, f64) -> f64> {
    extern "C" {
        fn pow(x: f64, y: f64) -> f64;
    }
    extern "C" fn call(x: f64, y: f64) -> f64 {
        unsafe { pow(x, y) }
    }
    Some(call)
}

/// Each note's strength decayed to `now`: `s * pow(0.5, max(0, now - touch) /
/// half_life)` for the notes `ids`, with the C library's pow (as Python's
/// math.pow), so the numbers match one note's to the last bit.
#[pyfunction]
fn decayed<'py>(
    py: Python<'py>,
    strength: PyBuffer<f64>,
    touch: PyBuffer<f64>,
    ids: PyBuffer<i64>,
    now: f64,
    half_life: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = slice(&strength, "strengths")?;
    let t = slice(&touch, "touches")?;
    let id = slice(&ids, "ids")?;
    if id.iter().any(|&i| i < 0 || i as usize >= s.len() || i as usize >= t.len()) {
        return Err(PyValueError::new_err("a note id is out of range"));
    }
    let pow = c_pow().ok_or_else(|| PyValueError::new_err("the C library's pow was not found"))?;
    let out: Vec<f64> = py.allow_threads(|| {
        id.iter()
            .map(|&i| {
                let i = i as usize;
                let d = now - t[i];
                let gone = (if d > 0.0 { d } else { 0.0 }) / half_life;
                s[i] * pow(0.5, gone)
            })
            .collect()
    });
    Ok(bytes_of(py, &out))
}

/// One word's list added to the running scores (BM25), as the word index's
/// numpy step does, to the last bit. Before the cut (`closed` false): notes
/// past the end, or with no length (-1), or left out by `mask`, are skipped,
/// and the notes met for the first time are marked in `seen` and returned.
/// After it: only notes already seen are scored, and nothing is returned.
#[pyfunction]
#[pyo3(signature = (score, seen, lens, ids, tfs, weight, k0, kl, closed, mask=None))]
#[allow(clippy::too_many_arguments)]
fn score_words<'py>(
    py: Python<'py>,
    score: PyBuffer<f64>,
    seen: PyBuffer<u8>,
    lens: PyBuffer<f64>,
    ids: PyBuffer<i64>,
    tfs: PyBuffer<f64>,
    weight: f64,
    k0: f64,
    kl: f64,
    closed: bool,
    mask: Option<PyBuffer<u8>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let sc = slice_mut(&score, "scores")?;
    let se = slice_mut(&seen, "seen")?;
    let la = slice(&lens, "lengths")?;
    let id = slice(&ids, "ids")?;
    let tf = slice(&tfs, "counts")?;
    let mk = match &mask {
        Some(m) => Some(slice(m, "mask")?),
        None => None,
    };
    let cap = la.len();
    if sc.len() < cap || se.len() < cap || id.len() != tf.len() || mk.is_some_and(|m| m.len() < cap) {
        return Err(PyValueError::new_err("scores, lengths and lists do not fit together"));
    }
    let new: Vec<i64> = py.allow_threads(|| {
        let mut new = Vec::new();
        for (&i, &t) in id.iter().zip(tf) {
            if i < 0 || i as usize >= cap {
                continue;
            }
            let i = i as usize;
            if closed {
                if se[i] != 0 {
                    sc[i] += weight * t / (t + k0 + kl * la[i]);
                }
                continue;
            }
            let m = la[i];
            if m < 0.0 || mk.is_some_and(|mk| mk[i] == 0) {
                continue;
            }
            sc[i] += weight * t / (t + k0 + kl * m);
            if se[i] == 0 {
                se[i] = 1;
                new.push(i as i64);
            }
        }
        new
    });
    Ok(bytes_of(py, &new))
}

#[pymodule]
fn engram_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API", 1)?;
    m.add("RECALL", 2)?; // the recall loops below are here (2: sign_top)
    m.add_function(wrap_pyfunction!(scan, m)?)?;
    m.add_function(wrap_pyfunction!(counting_sort, m)?)?;
    m.add_function(wrap_pyfunction!(match_rows, m)?)?;
    m.add_function(wrap_pyfunction!(remap, m)?)?;
    m.add_function(wrap_pyfunction!(postings, m)?)?;
    m.add_function(wrap_pyfunction!(hamming_top, m)?)?;
    m.add_function(wrap_pyfunction!(sign_top, m)?)?;
    m.add_function(wrap_pyfunction!(dot_q8, m)?)?;
    m.add_function(wrap_pyfunction!(decayed, m)?)?;
    m.add_function(wrap_pyfunction!(score_words, m)?)?;
    m.add("GIST", 2)?; // the near-repeat and correction searches (gist.rs; 2: gists made in Python)
    m.add_class::<gist::Gists>()?;
    m.add_function(wrap_pyfunction!(gist::guards, m)?)?;
    m.add_function(wrap_pyfunction!(gist::py_sum, m)?)?;
    m.add("WORDS", 1)?;
    m.add_function(wrap_pyfunction!(words::pack_lists, m)?)?;
    m.add_class::<words::Indexer>()?;
    Ok(())
}
