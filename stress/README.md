# Stress tests

Run from the repository root. Each prints one line per case: `ok` or `FAIL`.

| Script | What it does |
|---|---|
| `scale.py N [dir]` | N records (try 100000, 1000000, 5000000): encode, searches, save, small save, open, memory |
| `odd_input.py` | unicode, huge strings, None, nan, cycles, deep nesting, wide objects, odd keys, flags |
| `heavy.py [scale]` | 2,000 shapes, 2,000-field objects, one record updated 100k times, big branches and merges |
| `concurrency.py` | plain Cortex writers, 16 Mind writers with 8 readers, 4 memory servers on one file |
| `crash.py` | kill -9 during saves, files cut at random lengths, random bytes flipped |

## Results (Dec 13, 2026; 4 cores, roaring + Rust core)

| Records | Encode | Memory | File | Save | Small save | Open after a small save |
|---|---|---|---|---|---|---|
| 100k | 1.5 s | 49 MB | 9 MB | 0.02 s | | 63 ms |
| 1M | 15 s | 391 MB | 92 MB | 0.26 s | 2.3 ms | 0.34 s (was 1.2 s) |
| 5M | 84 s | 2.1 GB | 482 MB | 2.1 s | | 5.8 s (before the fixes) |

At 5M: recall 10 µs, unique find 0.02 ms, three-field count 0.3 ms.

What it found and what changed:
- Opening a file whose last save changed a few rows rebuilt every column: now only the changed columns.
- Each save re-wrote a record's whole history: now only new entries (100 saves of a 100k-version record: 169 MB to 1.8 MB, open 2.4 s to 36 ms).
- Two plain `Cortex` objects saving to one file: the second cut off the first's save. Now it raises `FileChanged` (`Mind` reloads and locks for you).
- Damaged files could open with wrong data (blocks had no checksum). Format 5 checks every frame and its header; damage raises `DamagedFile`, a save cut short by a crash is dropped and every finished save stays. Format 4 files still open and save.
- Combined `IntFlag` values (`A | B`) could not be recalled.
- Updating 0.0 to -0.0 was ignored.

Known limits: the first range search after a change rebuilds that field's order (0.6 s at 1M); searches that combine several broad conditions slow with size (7 ms at 1M, 45 ms at 5M); Mind writers wait on each other (about 20 ms per note with 8 to 16 writers) because each reloads the file another writer changed; dicts with tuple keys are refused.
