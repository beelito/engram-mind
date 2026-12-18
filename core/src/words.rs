//! API 4: packing the word index for its copy on disk (`Words.save`).
//!
//! Each word's list is a Python dict {note id: count}. Saving it means:
//! keep the ids of notes that still exist, sort them, write each as the gap
//! from the one before (small numbers pack well), and write each count capped
//! at 255. Python does that one id at a time through generators; here one call
//! walks every dict. The bytes are the same as Python's.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn bytes_of<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
    let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyBytes::new(py, raw)
}

/// For each dict in `lists`: the ids `i` with `0 <= i < len(live)` and
/// `live[i] >= 0`, sorted, as gaps (u32) appended to one buffer, their counts
/// (u8, capped at 255) to another, and how many each list kept (u32).
#[pyfunction]
pub fn pack_lists<'py>(
    py: Python<'py>,
    lists: &Bound<'py, PyList>,
    live: PyBuffer<f64>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if !live.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a contiguous buffer for live"));
    }
    let live: &[f64] = unsafe { std::slice::from_raw_parts(live.buf_ptr() as *const f64, live.item_count()) };
    let mut gaps: Vec<u32> = Vec::new();
    let mut tfs: Vec<u8> = Vec::new();
    let mut kept: Vec<u32> = Vec::with_capacity(lists.len());
    let mut row: Vec<(u64, u8)> = Vec::new();
    for item in lists.iter() {
        let d = item.downcast::<PyDict>()?;
        row.clear();
        for (k, v) in d.iter() {
            // ids that are not plain non-negative ints in range are not held
            let Ok(i) = k.extract::<i64>() else { continue };
            if i < 0 || (i as u64) >= live.len() as u64 || !(live[i as usize] >= 0.0) {
                continue;
            }
            let tf: i64 = v.extract()?;
            row.push((i as u64, tf.clamp(0, 255) as u8));
        }
        row.sort_unstable_by_key(|r| r.0);
        let mut prev = 0u64;
        for &(i, tf) in &row {
            gaps.push((i - prev) as u32);
            tfs.push(tf);
            prev = i;
        }
        kept.push(row.len() as u32);
    }
    Ok((bytes_of(py, &gaps), PyBytes::new(py, &tfs), bytes_of(py, &kept)))
}


/// Adding a new note to the word index (`Words.put`), the common case: the
/// note was not indexed before and no list is still packed as read from disk.
/// Splits the text into words the way `engram._words.words` does, counts them
/// (in the order they first appear, as `collections.Counter` keeps them), and
/// adds the note to each word's dict, its score bounds and its cache, the same
/// steps as Python's `put`. Text that is not all ASCII is left to Python
/// (`None`), since lower-casing other letters can make new ASCII ones.
#[pyclass(module = "engram_core")]
pub struct Indexer {
    stop: std::collections::HashSet<String>,
}

#[pymethods]
impl Indexer {
    #[new]
    fn new(stop: Vec<String>) -> Self {
        Indexer { stop: stop.into_iter().collect() }
    }

    /// Index note `nid` with `text` into `post` {word: {nid: count}}, `stat`
    /// {word: [most count, fewest words]} and `arr` (cached arrays, dropped
    /// for each word touched). Returns the note's number of words, or None
    /// (nothing changed) for text that is not all ASCII.
    fn put<'py>(
        &self,
        py: Python<'py>,
        post: &Bound<'py, PyDict>,
        stat: &Bound<'py, PyDict>,
        arr: &Bound<'py, PyDict>,
        nid: i64,
        text: &str,
    ) -> PyResult<Option<i64>> {
        if !text.is_ascii() {
            return Ok(None);
        }
        let b = text.as_bytes();
        let mut order: Vec<String> = Vec::new();
        let mut count: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
        let mut buf = String::new();
        let mut i = 0;
        while i < b.len() {
            if !b[i].is_ascii_alphanumeric() {
                i += 1;
                continue;
            }
            let start = i;
            while i < b.len() && b[i].is_ascii_alphanumeric() {
                i += 1;
            }
            buf.clear();
            buf.push_str(&text[start..i]);
            buf.make_ascii_lowercase();
            if self.stop.contains(buf.as_str()) {
                continue;
            }
            let mut w: &str = &buf;
            for end in ["ing", "ed", "es", "s"] {
                if w.len() > end.len() + 3 && w.ends_with(end) {
                    w = &w[..w.len() - end.len()];
                    break;
                }
            }
            if w.len() > 4 && w.ends_with('e') {
                w = &w[..w.len() - 1];
            }
            if let Some(c) = count.get_mut(w) {
                *c += 1;
            } else {
                count.insert(w.to_string(), 1);
                order.push(w.to_string());
            }
        }
        let n: i64 = count.values().sum();
        for w in &order {
            let tf = count[w];
            let key = pyo3::types::PyString::new(py, w);
            let d = match post.get_item(&key)? {
                Some(d) => d.downcast_into::<PyDict>()?,
                None => {
                    let d = PyDict::new(py);
                    post.set_item(&key, &d)?;
                    d
                }
            };
            d.set_item(nid, tf)?;
            if arr.contains(&key)? {
                arr.del_item(&key)?;
            }
            match stat.get_item(&key)? {
                None => stat.set_item(&key, PyList::new(py, [tf, n])?)?,
                Some(st) => {
                    let st = st.downcast_into::<PyList>()?;
                    if tf > st.get_item(0)?.extract::<i64>()? {
                        st.set_item(0, tf)?;
                    }
                    if n < st.get_item(1)?.extract::<i64>()? {
                        st.set_item(1, n)?;
                    }
                }
            }
        }
        Ok(Some(n))
    }
}
