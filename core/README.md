# engram-mind-core

The optional compiled core for [engram-mind](https://github.com/beelito/engram-mind),
written in Rust. You import it as `engram_core`, but you never call it yourself:
`engram` uses it when it is installed and falls back to plain Python when it is
not, with the same answers either way.

```
pip install "engram-mind[rust]"
```

It speeds up the work that grows with the size of a memory: recall scoring,
finding near repeats and corrections, and building the word index. At a
million notes `corrections()` goes from about 385 s to 17 s.
