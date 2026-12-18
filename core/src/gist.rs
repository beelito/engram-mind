//! API 3: the near-repeat and correction searches (`Mind.similar`,
//! `Mind.corrections`, and so `dedupe(near=True)` and `sleep`).
//!
//! Python's versions spend their time making a set of words for every note
//! (the "gist") and then comparing sets of strings. Here every word becomes a
//! number once, each note's gist is a short sorted list of numbers, and the
//! comparisons walk those lists. The answers are the same as Python's to the
//! last bit: words are numbered in the order Python sorts them, and sums are
//! added in that order with the same rounding Python's `sum` uses.
//!
//! Everything that needs Python's judgement (which notes are hidden, the
//! word weights, the guard of a note with non-ASCII text) stays in Python and
//! is handed in.

use std::collections::{HashMap, HashSet};

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyString};

fn bytes_of<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
    let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyBytes::new(py, raw)
}

fn view<'a, T: pyo3::buffer::Element>(buf: &'a PyBuffer<T>, what: &str) -> PyResult<&'a [T]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("expected a contiguous buffer for {what}")));
    }
    Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const T, buf.item_count()) })
}

const NONE: u32 = u32::MAX;

#[inline]
fn alnum(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

/// `_stem_of` in mind.py, on an ASCII lower-case word.
fn stem_of(word: &[u8]) -> &[u8] {
    let ends = |w: &[u8], e: &[u8]| w.ends_with(e);
    let mut w = word;
    if ends(w, b"es") && w.len() > 4 && {
        let r = &w[..w.len() - 2];
        ends(r, b"s") || ends(r, b"x") || ends(r, b"z") || ends(r, b"ch") || ends(r, b"sh")
    } {
        w = &w[..w.len() - 2];
    } else if ends(w, b"s") && w.len() > 3 && !(ends(w, b"ss") || ends(w, b"us") || ends(w, b"is")) {
        w = &w[..w.len() - 1];
    }
    for e in [&b"ing"[..], b"ed", b"ly"] {
        if ends(w, e) && w.len() - e.len() >= 3 {
            w = &w[..w.len() - e.len()];
            break;
        }
    }
    if w.len() > 4 && ends(w, b"e") {
        &w[..w.len() - 1]
    } else {
        w
    }
}

/// Python's `sum` over floats, in the order given: plain adding before 3.12,
/// Neumaier's compensated adding from 3.12 on.
#[inline]
fn pysum<I: Iterator<Item = f64>>(it: I, compensated: bool) -> f64 {
    if !compensated {
        let mut s = 0.0;
        for x in it {
            s += x;
        }
        return s;
    }
    let (mut f, mut c) = (0.0f64, 0.0f64);
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// Merge-walk two sorted lists: what only `a` has, what both have, what only `b` has.
#[inline]
fn split3(a: &[u32], b: &[u32], oa: &mut Vec<u32>, both: &mut Vec<u32>, ob: &mut Vec<u32>) {
    oa.clear();
    both.clear();
    ob.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                oa.push(a[i]);
                i += 1
            }
            std::cmp::Ordering::Greater => {
                ob.push(b[j]);
                j += 1
            }
            std::cmp::Ordering::Equal => {
                both.push(a[i]);
                i += 1;
                j += 1
            }
        }
    }
    oa.extend_from_slice(&a[i..]);
    ob.extend_from_slice(&b[j..]);
}

/// Every note's gist as numbers, with what the searches need about each word.
#[pyclass(module = "engram_core")]
pub struct Gists {
    vocab: Vec<String>,
    light: Vec<bool>,
    /// a name like read_csr or a word with a digit (`_likeness`'s "names")
    name: Vec<bool>,
    /// a digit in the word, as Python's str.isdigit sees it
    digit: Vec<bool>,
    ident: Vec<bool>,
    toks: Vec<u32>,
    offs: Vec<usize>,
    w: Vec<f64>,
    compensated: bool,
}

struct Scratch {
    oa: Vec<u32>,
    both: Vec<u32>,
    ob: Vec<u32>,
}

impl Scratch {
    fn new() -> Self {
        Scratch { oa: Vec::new(), both: Vec::new(), ob: Vec::new() }
    }
}

impl Gists {
    #[inline]
    fn note(&self, i: usize) -> &[u32] {
        &self.toks[self.offs[i]..self.offs[i + 1]]
    }

    fn n(&self) -> usize {
        self.offs.len() - 1
    }

    #[inline]
    fn sum(&self, ts: &[u32]) -> f64 {
        pysum(ts.iter().map(|&t| self.w[t as usize]), self.compensated)
    }

    /// `_likeness(a, b, w, swaps)` in mind.py.
    fn like(&self, a: &[u32], b: &[u32], swaps: bool, s: &mut Scratch) -> f64 {
        split3(a, b, &mut s.oa, &mut s.both, &mut s.ob);
        let (oa, both, ob) = (&s.oa, &s.both, &s.ob);
        if !oa.is_empty()
            && !ob.is_empty()
            && !swaps
            && !(oa.iter().all(|&t| self.light[t as usize]) && ob.iter().all(|&t| self.light[t as usize]))
        {
            return 0.0;
        }
        let shared = self.sum(both);
        if shared == 0.0 {
            return 0.0;
        }
        if !swaps {
            let mut names = f64::NEG_INFINITY;
            let mut any = false;
            for &t in oa.iter().chain(ob.iter()) {
                if self.name[t as usize] {
                    any = true;
                    names = names.max(self.w[t as usize]);
                }
            }
            if any {
                let top = both.iter().map(|&t| self.w[t as usize]).fold(f64::NEG_INFINITY, f64::max);
                if names > top {
                    return 0.0;
                }
            }
        }
        let mut extra = self.sum(oa) + self.sum(ob);
        if oa.is_empty() || ob.is_empty() {
            extra *= 0.5;
        }
        shared / (shared + extra)
    }

    /// The `k` rarest words of note `i` among `eligible` notes' counts: by
    /// (light, how many notes hold it, the word).
    fn rarest(&self, i: usize, df: &[u32], k: usize) -> Vec<u32> {
        let mut ts: Vec<u32> = self.note(i).to_vec();
        ts.sort_by_key(|&t| (self.light[t as usize], df[t as usize], t));
        ts.truncate(k);
        ts
    }

    fn parts(&self, ts: &[u32]) -> HashSet<&str> {
        let mut out = HashSet::new();
        for &t in ts {
            if self.ident[t as usize] {
                out.extend(self.vocab[t as usize].split(['_', '.']));
            }
        }
        out
    }

    /// `_correction` in mind.py, on two eligible notes (kind, subject,
    /// section and guard given as codes; 0 is "none" for subject and section).
    #[allow(clippy::too_many_arguments)]
    fn correction(&self, i: usize, j: usize, kind: &[u32], subj: &[u32], sect: &[u32], key: &[u32],
                  s: &mut Scratch) -> f64 {
        if kind[i] != kind[j] {
            return 0.0;
        }
        if subj[i] != 0 && subj[j] != 0 && subj[i] != subj[j] {
            return 0.0;
        }
        if sect[i] != 0 && sect[j] != 0 && sect[i] != sect[j] {
            return 0.0;
        }
        let (a, b) = (self.note(i), self.note(j));
        split3(a, b, &mut s.oa, &mut s.both, &mut s.ob);
        let l = &self.light;
        if s.both.iter().filter(|&&t| !l[t as usize]).count() < 2 {
            return 0.0;
        }
        let na = s.oa.iter().filter(|&&t| !l[t as usize]).count();
        let nb = s.ob.iter().filter(|&&t| !l[t as usize]).count();
        if key[i] != key[j] {
            if na > 1 || nb > 1 {
                return 0.0;
            }
        } else {
            if !((1..=2).contains(&na) && (1..=2).contains(&nb)) {
                return 0.0;
            }
            let pa: Vec<u32> = s.oa.iter().copied().filter(|&t| !l[t as usize]).collect();
            let pb: Vec<u32> = s.ob.iter().copied().filter(|&t| !l[t as usize]).collect();
            let (xa, xb) = (self.parts(&pa), self.parts(&pb));
            if xa.intersection(&xb).next().is_some() {
                return 0.0;
            }
            let shared = self.sum(&s.both);
            let traded = self.sum(&s.oa).max(self.sum(&s.ob));
            let score = if shared != 0.0 { shared / (shared + traded) } else { 0.0 };
            return if score >= 0.5 { score } else { 0.0 };
        }
        let score = self.like(a, b, true, s);
        if score >= 0.6 { score } else { 0.0 }
    }
}

#[pymethods]
impl Gists {
    /// The gist of each text, as `_gist` in mind.py makes it: names like
    /// read_csr kept whole (lower case), other words lower-cased and stemmed,
    /// stop words dropped unless written in capitals, one-letter words dropped.
    /// A text that is not a string is a gist Python already made (a list of
    /// words), for text beyond ASCII, which Python folds; `digits` names the
    /// words among those with a digit as Python counts digits.
    #[new]
    #[pyo3(signature = (texts, stop, light, compensated, digits=None))]
    fn new(texts: &Bound<'_, PyList>, stop: HashSet<String>, light: HashSet<String>, compensated: bool,
           digits: Option<HashSet<String>>) -> PyResult<Self> {
        let digits = digits.unwrap_or_default();
        let stop: HashSet<Vec<u8>> = stop.into_iter().map(String::into_bytes).collect();
        let mut ids: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut words: HashMap<Vec<u8>, u32> = HashMap::new(); // word as written -> token or NONE
        let mut names: Vec<Vec<u8>> = Vec::new();
        let mut toks: Vec<u32> = Vec::new();
        let mut offs: Vec<usize> = vec![0];
        let mut low: Vec<u8> = Vec::new();
        let intern = |w: &[u8], ids: &mut HashMap<Vec<u8>, u32>, names: &mut Vec<Vec<u8>>| -> u32 {
            if let Some(&k) = ids.get(w) {
                return k;
            }
            let k = names.len() as u32;
            ids.insert(w.to_vec(), k);
            names.push(w.to_vec());
            k
        };
        for item in texts.iter() {
            let start = toks.len();
            let Ok(s) = item.downcast::<PyString>() else {
                for w in item.try_iter()? {
                    let w = w?;
                    let w = w.downcast::<PyString>()?.to_str()?;
                    toks.push(intern(w.as_bytes(), &mut ids, &mut names));
                }
                let part = &mut toks[start..];
                part.sort_unstable();
                let mut k = start;
                for r in start..toks.len() {
                    if r == start || toks[r] != toks[k - 1] {
                        toks[k] = toks[r];
                        k += 1;
                    }
                }
                toks.truncate(k);
                offs.push(toks.len());
                continue;
            };
            let b = s.to_str()?.as_bytes();
            let mut i = 0;
            while i < b.len() {
                if !alnum(b[i]) {
                    i += 1;
                    continue;
                }
                let s0 = i;
                while i < b.len() && alnum(b[i]) {
                    i += 1;
                }
                let e = i;
                // a name: the run, then one or more (. or _) and another run
                let mut j = e;
                let mut groups = 0;
                while j + 1 < b.len() && (b[j] == b'_' || b[j] == b'.') && alnum(b[j + 1]) {
                    j += 1;
                    while j < b.len() && alnum(b[j]) {
                        j += 1;
                    }
                    groups += 1;
                }
                if groups > 0 {
                    low.clear();
                    low.extend(b[s0..j].iter().map(|c| c.to_ascii_lowercase()));
                    toks.push(intern(&low, &mut ids, &mut names));
                    i = j;
                    continue;
                }
                let word = &b[s0..e];
                let t = match words.get(word) {
                    Some(&t) => t,
                    None => {
                        low.clear();
                        low.extend(word.iter().map(|c| c.to_ascii_lowercase()));
                        let upper = word.iter().any(|c| c.is_ascii_uppercase())
                            && !word.iter().any(|c| c.is_ascii_lowercase());
                        let t = if stop.contains(&low) && !(upper && word.len() > 1) {
                            NONE
                        } else {
                            let st = stem_of(&low);
                            if st.len() > 1 { intern(st, &mut ids, &mut names) } else { NONE }
                        };
                        if words.len() < 2_000_000 {
                            words.insert(word.to_vec(), t);
                        }
                        t
                    }
                };
                if t != NONE {
                    toks.push(t);
                }
            }
            let part = &mut toks[start..];
            part.sort_unstable();
            let mut k = start;
            for r in start..toks.len() {
                if r == start || toks[r] != toks[k - 1] {
                    toks[k] = toks[r];
                    k += 1;
                }
            }
            toks.truncate(k);
            offs.push(toks.len());
        }
        // number the words in the order Python sorts them
        let mut order: Vec<u32> = (0..names.len() as u32).collect();
        order.sort_by(|&a, &b| names[a as usize].cmp(&names[b as usize]));
        let mut remap = vec![0u32; names.len()];
        for (new, &old) in order.iter().enumerate() {
            remap[old as usize] = new as u32;
        }
        for t in toks.iter_mut() {
            *t = remap[*t as usize];
        }
        for k in 0..offs.len() - 1 {
            toks[offs[k]..offs[k + 1]].sort_unstable();
        }
        let vocab: Vec<String> = order
            .iter()
            .map(|&o| String::from_utf8(names[o as usize].clone()).expect("UTF-8"))
            .collect();
        let lightv = vocab.iter().map(|v| light.contains(v)).collect();
        let ident: Vec<bool> = vocab.iter().map(|v| v.contains(['_', '.'])).collect();
        let digit: Vec<bool> = vocab
            .iter()
            .map(|v| v.bytes().any(|c| c.is_ascii_digit()) || (!v.is_ascii() && digits.contains(v)))
            .collect();
        let name = ident.iter().zip(&digit).map(|(&id, &d)| id || d).collect();
        let nv = vocab.len();
        Ok(Gists { vocab, light: lightv, name, digit, ident, toks, offs, w: vec![0.0; nv], compensated })
    }

    fn __len__(&self) -> usize {
        self.n()
    }

    /// The words, in the order they are numbered.
    fn vocab<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, &self.vocab)
    }

    /// Note `i`'s gist as words.
    fn words(&self, i: usize) -> PyResult<Vec<String>> {
        if i >= self.n() {
            return Err(PyValueError::new_err("no such note"));
        }
        Ok(self.note(i).iter().map(|&t| self.vocab[t as usize].clone()).collect())
    }

    /// Take these words out of every note's gist (`drop[t]` nonzero).
    fn drop_words(&mut self, drop: PyBuffer<u8>) -> PyResult<()> {
        let d = view(&drop, "drop")?;
        if d.len() != self.vocab.len() {
            return Err(PyValueError::new_err("one flag per word"));
        }
        let mut out = Vec::with_capacity(self.toks.len());
        let mut offs = vec![0usize];
        for i in 0..self.n() {
            out.extend(self.note(i).iter().copied().filter(|&t| d[t as usize] == 0));
            offs.push(out.len());
        }
        self.toks = out;
        self.offs = offs;
        Ok(())
    }

    /// Take out the words `_core` in mind.py leaves out: those with a digit,
    /// the words in `neg` (the ones that say no), days, months and today.
    fn drop_core_words(&mut self, neg: HashSet<String>) {
        let drop: Vec<bool> = self
            .vocab
            .iter()
            .zip(&self.digit)
            .map(|(v, &d)| d || neg.contains(v) || is_day(v.as_bytes()))
            .collect();
        let mut out = Vec::with_capacity(self.toks.len());
        let mut offs = vec![0usize];
        for i in 0..self.n() {
            out.extend(self.note(i).iter().copied().filter(|&t| !drop[t as usize]));
            offs.push(out.len());
        }
        self.toks = out;
        self.offs = offs;
    }

    /// How many words of each note's gist are not light (u32 per note).
    fn heavy_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let out: Vec<u32> = (0..self.n())
            .map(|i| self.note(i).iter().filter(|&&t| !self.light[t as usize]).count() as u32)
            .collect();
        bytes_of(py, &out)
    }

    /// How many of the `eligible` notes hold each word (u32 per word).
    fn doc_counts<'py>(&self, py: Python<'py>, eligible: PyBuffer<u8>) -> PyResult<Bound<'py, PyBytes>> {
        let el = view(&eligible, "eligible")?;
        if el.len() != self.n() {
            return Err(PyValueError::new_err("one flag per note"));
        }
        let mut df = vec![0u32; self.vocab.len()];
        for i in 0..self.n() {
            if el[i] != 0 {
                for &t in self.note(i) {
                    df[t as usize] += 1;
                }
            }
        }
        Ok(bytes_of(py, &df))
    }

    /// Each word's weight (float64 per word), as Python works it out.
    fn set_weights(&mut self, w: PyBuffer<f64>) -> PyResult<()> {
        let w = view(&w, "weights")?;
        if w.len() != self.vocab.len() {
            return Err(PyValueError::new_err("one weight per word"));
        }
        self.w = w.to_vec();
        Ok(())
    }

    /// `_likeness` of notes `i` and `j`.
    #[pyo3(signature = (i, j, swaps=false))]
    fn likeness(&self, i: usize, j: usize, swaps: bool) -> PyResult<f64> {
        if i >= self.n() || j >= self.n() {
            return Err(PyValueError::new_err("no such note"));
        }
        Ok(self.like(self.note(i), self.note(j), swaps, &mut Scratch::new()))
    }

    /// The pairs of eligible notes `similar` scores at `threshold` or more,
    /// before its guard check: (first, second, score), first < second, as
    /// u32, u32 and float64 bytes. Each pair once.
    fn near_pairs<'py>(&self, py: Python<'py>, eligible: PyBuffer<u8>, df: PyBuffer<u32>, threshold: f64)
                       -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let el = view(&eligible, "eligible")?;
        let df = view(&df, "counts")?;
        if el.len() != self.n() || df.len() != self.vocab.len() {
            return Err(PyValueError::new_err("eligible and counts do not fit"));
        }
        let (a, b, sc) = py.allow_threads(|| {
            let n = self.n();
            let mut rare = vec![(NONE, NONE); n];
            let mut byrare: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            for i in 0..n {
                if el[i] == 0 {
                    continue;
                }
                let r = self.rarest(i, df, 2);
                let p = if r[0] < r[1] { (r[0], r[1]) } else { (r[1], r[0]) };
                rare[i] = (r[0], r[1]);
                byrare.entry(p).or_default().push(i as u32);
            }
            let mut found: HashMap<(u32, u32), f64> = HashMap::new();
            let mut seen: HashSet<u32> = HashSet::new();
            let mut s = Scratch::new();
            for i in 0..n {
                if el[i] == 0 {
                    continue;
                }
                let toks = self.note(i);
                seen.clear();
                for u in [rare[i].0, rare[i].1] {
                    for &v in toks {
                        if v == u {
                            continue;
                        }
                        let Some(got) = byrare.get(&if u < v { (u, v) } else { (v, u) }) else { continue };
                        for &o in got {
                            let o = o as usize;
                            if o == i || !seen.insert(o as u32) {
                                continue;
                            }
                            let other = self.note(o);
                            // core <= other's set, or other - toks only light words
                            let core_in = toks
                                .iter()
                                .filter(|&&t| !self.light[t as usize])
                                .all(|t| other.binary_search(t).is_ok());
                            let extra_light = || {
                                other.iter().all(|t| self.light[*t as usize] || toks.binary_search(t).is_ok())
                            };
                            if !(core_in || extra_light()) {
                                continue;
                            }
                            let (x, y) = if i < o { (i, o) } else { (o, i) };
                            let score = self.like(self.note(x), self.note(y), false, &mut s);
                            if score >= threshold {
                                found.insert((x as u32, y as u32), score);
                            }
                        }
                    }
                }
            }
            let mut pairs: Vec<((u32, u32), f64)> = found.into_iter().collect();
            pairs.sort_unstable_by_key(|p| p.0);
            let a: Vec<u32> = pairs.iter().map(|p| p.0 .0).collect();
            let b: Vec<u32> = pairs.iter().map(|p| p.0 .1).collect();
            let sc: Vec<f64> = pairs.iter().map(|p| p.1).collect();
            (a, b, sc)
        });
        Ok((bytes_of(py, &a), bytes_of(py, &b), bytes_of(py, &sc)))
    }

    /// The pairs `corrections` finds among eligible notes: (earlier, later,
    /// score) by position, as u32, u32 and float64 bytes. Kind, subject,
    /// section and guard come as one u32 code per note (subject and section
    /// 0 for none).
    #[allow(clippy::too_many_arguments)]
    fn correction_pairs<'py>(&self, py: Python<'py>, eligible: PyBuffer<u8>, df: PyBuffer<u32>,
                             kind: PyBuffer<u32>, subject: PyBuffer<u32>, section: PyBuffer<u32>,
                             key: PyBuffer<u32>)
                             -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let el = view(&eligible, "eligible")?;
        let df = view(&df, "counts")?;
        let (kd, sj, se, ky) = (view(&kind, "kind")?, view(&subject, "subject")?, view(&section, "section")?,
                                view(&key, "key")?);
        let n = self.n();
        if el.len() != n || df.len() != self.vocab.len() || [kd.len(), sj.len(), se.len(), ky.len()] != [n; 4] {
            return Err(PyValueError::new_err("the codes do not fit the notes"));
        }
        let (a, b, sc) = py.allow_threads(|| {
            let mut rare: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut post: HashMap<u32, Vec<u32>> = HashMap::new();
            for i in 0..n {
                if el[i] == 0 {
                    continue;
                }
                rare[i] = self.rarest(i, df, 3);
                for &t in &rare[i] {
                    post.entry(t).or_default().push(i as u32);
                }
            }
            let (mut a, mut b, mut sc) = (Vec::new(), Vec::new(), Vec::new());
            let mut seen: HashSet<u32> = HashSet::new();
            let mut s = Scratch::new();
            for i in 0..n {
                if el[i] == 0 {
                    continue;
                }
                seen.clear();
                for t in &rare[i] {
                    for &o in &post[t] {
                        if o as usize <= i || !seen.insert(o) {
                            continue;
                        }
                        let score = self.correction(i, o as usize, kd, sj, se, ky, &mut s);
                        if score != 0.0 {
                            a.push(i as u32);
                            b.push(o);
                            sc.push(score);
                        }
                    }
                }
            }
            (a, b, sc)
        });
        Ok((bytes_of(py, &a), bytes_of(py, &b), bytes_of(py, &sc)))
    }
}

// ------------------------------------------------------------- guards
// `_guard(text)` in mind.py for ASCII text: the numbers, days and months, and
// whether it says no. Text with other characters is left to Python (its
// case folding and word boundaries reach past ASCII).

const DAY_STEMS: [&str; 12] = ["mon", "tue", "tues", "wed", "wednes", "thu", "thur", "thurs", "fri", "sat", "satur", "sun"];
const MONTHS: [&str; 24] = ["jan", "january", "feb", "february", "mar", "march", "apr", "april", "may", "jun", "june",
                            "jul", "july", "aug", "august", "sep", "sept", "september", "oct", "october", "nov",
                            "november", "dec", "december"];
const NOTS: [&str; 5] = ["not", "no", "never", "without", "cannot"];

fn is_day(w: &[u8]) -> bool {
    let s = match std::str::from_utf8(w) {
        Ok(s) => s,
        Err(_) => return false,
    };
    if MONTHS.contains(&s) || ["today", "tomorrow", "yesterday"].contains(&s) {
        return true;
    }
    DAY_STEMS.iter().any(|d| {
        s.strip_prefix(d).is_some_and(|rest| rest.is_empty() || rest == "day" || rest == "days")
    })
}

#[inline]
fn word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn guard_ascii(text: &[u8]) -> String {
    let low: Vec<u8> = text.iter().map(|c| c.to_ascii_lowercase()).collect();
    let mut nums: Vec<&[u8]> = Vec::new();
    let mut days: Vec<&[u8]> = Vec::new();
    let mut no = false;
    let n = low.len();
    // numbers: \d+(?:[.,:/-]\d+)*
    let mut i = 0;
    while i < n {
        if !low[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let s = i;
        while i < n && low[i].is_ascii_digit() {
            i += 1;
        }
        while i + 1 < n && b".,:/-".contains(&low[i]) && low[i + 1].is_ascii_digit() {
            i += 1;
            while i < n && low[i].is_ascii_digit() {
                i += 1;
            }
        }
        nums.push(&low[s..i]);
    }
    // words between word boundaries: days, months and "no" words
    let mut i = 0;
    while i < n {
        if !word(low[i]) {
            i += 1;
            continue;
        }
        let s = i;
        while i < n && word(low[i]) {
            i += 1;
        }
        let w = &low[s..i];
        if is_day(w) {
            days.push(&w[..3]);
        }
        if !no && NOTS.iter().any(|x| x.as_bytes() == w) {
            no = true;
        }
    }
    // n't at the end of a word
    if !no {
        for k in 0..n.saturating_sub(2) {
            if &low[k..k + 3] == b"n't" && (k + 3 == n || !word(low[k + 3])) {
                no = true;
                break;
            }
        }
    }
    nums.sort_unstable();
    nums.dedup();
    days.sort_unstable();
    days.dedup();
    let join = |v: &[&[u8]]| v.iter().map(|x| std::str::from_utf8(x).unwrap()).collect::<Vec<_>>().join("\x01");
    format!("{}\x02{}\x02{}", join(&nums), join(&days), if no { "1" } else { "0" })
}

/// Each text's guard as a code (u32 per text), and the guards behind the
/// codes, written "numbers\x02days\x02no" with \x01 between items. Texts
/// that are not plain ASCII get code 2**32 - 1 and are left to Python.
#[pyfunction]
pub fn guards<'py>(py: Python<'py>, texts: &Bound<'py, PyList>) -> PyResult<(Bound<'py, PyBytes>, Vec<String>)> {
    let mut codes = Vec::with_capacity(texts.len());
    let mut seen: HashMap<String, u32> = HashMap::new();
    let mut keys: Vec<String> = Vec::new();
    for item in texts.iter() {
        let s = item.downcast::<PyString>()?.to_str()?;
        if !s.is_ascii() {
            codes.push(NONE);
            continue;
        }
        let g = guard_ascii(s.as_bytes());
        let c = match seen.get(&g) {
            Some(&c) => c,
            None => {
                let c = keys.len() as u32;
                seen.insert(g.clone(), c);
                keys.push(g);
                c
            }
        };
        codes.push(c);
    }
    Ok((bytes_of(py, &codes), keys))
}

/// Python's float `sum` of a list, in order, as these functions add (for tests).
#[pyfunction]
pub fn py_sum(xs: Vec<f64>, compensated: bool) -> f64 {
    pysum(xs.into_iter(), compensated)
}
