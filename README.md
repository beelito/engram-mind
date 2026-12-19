# Engram

<!-- mcp-name: io.github.beelito/engram-mind -->

[![Listed on mcpservers.org](https://mcpservers.org/badge.svg)](https://mcpservers.org/servers/beelito/engram-mind)

Long-term memory for AI agents, modeled loosely on how the brain stores and
recalls memories: notes get stronger when they are used and fade when they
are not, notes used together get linked, and every change is kept, so you can
ask what was true on any past day. It runs locally, has no required
dependencies, and plugs into Claude Code, Claude Desktop or any MCP client.

```
pip install engram-mind            # the package; you import it as engram
pip install "engram-mind[meaning]" # adds meaning search (fastembed + numpy)
pip install "engram-mind[rust]"    # adds the compiled core (Linux), for big memories
claude mcp add --scope user engram -- uvx engram-mind --store ~/.engram/memory.engram
```

**[See the charts: Engram against stock agent memory and an Obsidian vault](https://beelito.github.io/engram-mind/)**

## Does it help?

### On public memory benchmarks

Retrieval only: did Engram put the right part of the history in front of the
model? No answers are generated or judged. Scripts are in `benchmarks/public/`;
the data is not included (download links are in each script).

**[LongMemEval](https://github.com/xiaowu0162/LongMemEval)-S** (MIT): 470
questions, each over its own history of about 50 chat sessions (about 490
turns). Each session is one note, remembered at its session's date, and the
question is asked at its own date. Sessions are ranked by their first note in
the results.

| | Some answer session in top 5 | All answer sessions in top 5 | All in top 10 | NDCG@10 |
|---|---|---|---|---|
| Engram, words only | **97.7%** | **86.4%** | **91.7%** | **0.912** |
| Plain BM25 over the same sessions (ours) | 97.2% | 83.2% | 90.4% | 0.903 |
| BM25, published by agentmemory (Oct 2026) | 96.2% | 84.7% | | |

(One note per turn instead scores 96.4% and 84.5%.)
It is weakest on questions that need several sessions (74% have every answer
session in the top 5) and on preference questions (87%).

**Pushing it higher (0.11).** To tune without fooling ourselves, the questions
were split in two by a hash of their id: every setting was chosen on one half
and scored once on the other 247. Here each of the user's messages is one
note, and a session counts as found when any of its messages is in the top 5.

| On the held-out 247 | All answer sessions in top 5 | Extra cost per recall |
|---|---|---|
| Words only | 87.0% | none |
| Best word-only tweaks we found | 88.3% | none |
| Words + meaning (bge-small, default half and half) | **91.5%** | under 0.1 s |
| Words + meaning, then a local reranker rereads the top 30 | **93.5%** | about 5 s on 4 CPU cores |

Meaning search fixed most of the misses on questions that span several
sessions (45 to 53 of 60) and on preferences (13 to 14 of 14). The reranker
(`bge-reranker-v2-m3`, int8, about 570 MB) helped most with questions about
dates (61 to 66 of 75). Both return the same number of notes, so the model
reads no extra tokens. Things that did not help: nudging scores by time,
splitting questions into parts, and reranking single sentences.

**[LoCoMo](https://github.com/snap-research/locomo)** (CC BY-NC 4.0): 10 very
long conversations, 1,536 questions with marked evidence turns. Share of the
evidence turns found in the top k:

| | R@5 | R@10 | R@25 | R@50 |
|---|---|---|---|---|
| Engram, words only | 50.9 | 58.4 | 67.7 | 74.2 |
| Plain BM25 (ours) | 49.2 | 55.6 | 64.9 | 69.3 |
| Engram + fastembed (bge-small, 33M, CPU) | 56.8 | 66.7 | 77.2 | 83.1 |
| DRAGON retriever, from the LoCoMo paper | 58.8 | 67.5 | 79.9 | 84.8 |

On LoCoMo, word search alone falls well short of a trained retriever; with a
small local model Engram comes within about 2 points of the paper's
retriever. Multi-hop questions are the hardest for every method.

**[PersonaMem](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1)** (MIT,
32k split): 589 questions over long chats where the user's tastes change
(therapy, dating, family, music...). Each question has four candidate replies
and one fits who the user is now. Language models read the whole chat; here
there is no model at all: each option is reduced to the words that set it
apart, and the option whose best recalled match says most of it wins.

| | Right pick | Taste changed over time | Recall a shared fact |
|---|---|---|---|
| Engram, words only, no model | 47.0% | 30.1% | 21.3% |
| Plain BM25, same picker (ours) | 49.3% | 28.5% | 25.3% |
| Frontier models reading the whole chat (paper) | about 50% | | |
| Chance | 25% | 25% | 25% |

Memory alone gets close to what big models manage, but neither method does much
better than chance when the user changed their mind: picking the *current* preference over
an older one is the open problem, and the next thing to fix.

### On one real project's notes

A Markdown vault of 3,109 files (5.4 MB),
with 143 commits of history, loaded into Engram as about 47,000 notes. The
same 60 questions went to Engram and to an agent that greps the folder and
reads whole files. "Right" means the answer was in the text the model would
see; tokens are characters / 4.

| Question type | Engram | Engram, top 40 | grep + read files |
|---|---|---|---|
| Facts as they stand (30) | 24 right, ~510 tokens | 28 right, ~2,800 tokens | 28 right, ~33,600 tokens |
| What the notes said on a past day (12) | 9 right, 0 misleading, ~480 tokens | | 8 right, 10 misleading, ~41,700 tokens |
| Facts that changed over time (12) | 5 right | 5 right | 9 right, 5 misleading, ~43,000 tokens |

So Engram's top 40 matches the file-reading agent's score with about 1/12 of
the tokens, its default answer gets most of them with about 1/65, and it gives
far fewer stale answers about the past. It is weaker on facts that changed many times, where
reading whole files still finds more. A plain BM25 search over the files does
about as well as Engram on today's facts; Engram's edge is history, strength
and the session briefing. Searching takes about 2 ms at 3,000 notes.

**With prompt caching counted.** Anthropic bills a prompt's repeated start
at 0.05× the input price on Claude Opus and Sonnet 5.5 (0.1× on other models)
and new text at 1.25×, and the cache only matches from the start of the
prompt. Replaying what each method read on this vault through those prices
(`benchmarks/public/cache_cost.py`; memory's part of the bill, sessions of 10
questions, US dollars per 1,000 questions on Sonnet 5.5):

| Setup | Engram | Engram, top 40 | grep + read files |
|---|---|---|---|
| No caching | $117 | $235 | $3,331 |
| One session, files read again for each question | $7.37 | $17.92 | $249 (passes 200k tokens) |
| One session, each file read only once | $7.32 | $17.45 | $69 |
| New session for each question, cache expired | $5.85 | $11.50 | $112 |
| Best case: shared files lined up at the start | $1.27 | $5.95 | $15.50 |

Caching narrows the gap most when the agent never reads a file twice or the
same files open every request (one notes file came back in 35 of 42
questions): the agent then pays about 10× Engram's default and 2.6 to 4× its
top 40. On LongMemEval, where every question has its own history, the agent
goes from 2.7× Engram's cost without caching to 1.9× with it.

**Meaning search** (0.9, optional) finds notes worded differently from the
question. With the small fastembed model (bge-small-en-v1.5), on hand-written
paraphrase questions:

| Notes | First result right, words only | With meaning search |
|---|---|---|
| Plain-language notes, 2,710 notes (20 questions) | 2 | 7 |
| Code-heavy project notes, 47,103 notes (22 questions) | 7 | 7 |

It helps a lot on everyday notes and barely at all on code-heavy ones, where
exact names already match. Embedding 47,000 notes took about 90 minutes on a
shared cloud CPU; it happens once, and only changed notes are embedded again.

The question sets for these two come from the author's own notes and are not
included; `benchmarks/` has the runners so you can test on yours.

## Status

A prototype (0.14.0): 369 tests pass, the file format may still change, and it
has been used by one person so far. Python 3.10+. MIT license. Issues and
ideas are welcome.

## Under the hood: the cortex

Engram is built on a brain-inspired store for Python objects. It never keeps the object you
give it. It learns the object's generic **shape** once (`Dog(breed, name)`)
and keeps a **record** of the specific values that fire through that shape
(`"pitbull", "Rex"`). Recall reads the record and calls the class's
constructor with those values to recreate the object. The same shape can make
new ones.

```python
from engram import Cortex

brain = Cortex()
rex = brain.encode(Dog("pitbull", "Rex", 3))

brain.record(rex)   # {'class': '__main__:Dog', 'fields': ['breed', 'name', 'age'],
                    #  'types': ['str', 'str', 'int'], 'values': ['pitbull', 'Rex', 3]}
brain.recall(rex)                       # Dog('pitbull', 'Rex', 3), a new object
brain.imagine(rex, name="Max")          # Dog('pitbull', 'Max', 3)
brain.imagine(Dog, breed="husky", name="Koda", age=1)
brain.remember(breed="pitbull")         # partial cue brings back the whole memory

brain.update(rex, age=4)                # keeps only the field that changed
brain.recall(rex, as_of=1)              # Dog('pitbull', 'Rex', 3), the first version
brain.history(rex)                      # each version, when, and what it changed

brain.find(Dog, breed="pitbull", age__gt=3)   # every match, rarest condition first
brain.find(Dog, age=between(2, 5))

branch = brain.fork()                   # change a copy, compare it, merge it back
branch.update(rex, name="Max")
branch.diff()                           # Diff(changed={rex: {'name': ('Rex', 'Max')}})
brain.merge(branch)

brain.save("dogs.engram")               # later saves append only what changed
brain = Cortex.open("dogs.engram")      # maps the file: opens in under a millisecond
```

- **Pathway**: the generic shape. Class name, field order, field types. Learned once.
- **Engram**: one record. The pathway id plus the values. Strings, numbers,
  booleans and None are kept as themselves; dates, decimals, enums and other
  simple types as strings. Nested objects are their own records.
- **Cortex**: the store. Encodes, recalls, makes variations, completes partial
  cues, links memories, strengthens and lets them fade.
- **Time travel**: `update()` keeps a new version of a record by storing only
  the fields that changed. `recall(ref, as_of=...)` rebuilds any version, by
  number (1, 2, ... or -1 for the one before) or by time (a float or datetime).
- **Compact storage**: records are not Python objects. Each shape packs its
  records field by field: one small code per value in a packed array, and each
  distinct value once. 50,000 five-field rows take about 12 MB, down from 59 MB in 0.2.
- **Bitmap index**: values held by several records keep a compressed bitmap of
  their rows (Roaring, with `pyroaring`), so a strict search on several fields
  is a few bitmap ANDs: 0.2 ms instead of 26 ms for 50,000 rows.
- **Searches**: `find()` takes equal, range (`gt`, `between`, or `age__gt=3`)
  and `one_of` conditions, and dotted names for nested records. The planner
  starts from the condition that keeps the fewest records.
- **Branches**: `fork()`, `diff()` and `merge()`, built on time travel. Merging
  takes changes field by field and stops on real conflicts.
- **Files**: `save()` writes one append-only file; `Cortex.open()` maps it, so
  columns are used straight from the file and loaded only when touched.
- **Fast recall**: each shape gets a rebuild plan the first time it is
  recalled, so a recall reads the row and calls the constructor directly:
  about 1 µs, down from 6 µs in 0.4. Objects that cannot change (frozen
  dataclasses, named tuples, tuples, frozensets) are kept in a small cache
  (`Cortex(cache=4096)`, the default) and come back in about 0.3 µs.
  `recall(ref, shared=True)` uses the cache for any object, for callers that
  promise not to change what they get. Any change to a record clears its entry.
- **Ranges stay ready**: the sorted order behind range searches is patched
  after updates, new records and forgets instead of being built again, so the
  first range after a change takes 0.2 ms instead of 14 to 33 ms.
- **Optional speed-ups**: `pip install pyroaring` for compressed bitmaps, and
  the Rust core in `core/` (`maturin build --release`, then install the wheel)
  for the loops over whole columns. Without them engram uses pure-Python
  versions with the same results. `engram.backends()` says which are in use;
  `ENGRAM_PURE=1` turns both off.

## A memory for AI sessions

`engram.Mind` is a long-term memory for AI assistants built on a cortex, and
`engram-mcp` serves it over the Model Context Protocol (MCP), so any MCP
client (Claude Code, Claude Desktop and others) can use it. Each memory is a
`Note`: one sentence plus its kind (fact, preference, rule, decision, task,
person, event, idea), subject, status (active, open, done, outdated), tags and
source.

```python
from engram import Mind

mind = Mind("~/.engram/memory.engram")
mind.remember("Wants replies short, with the answer first", kind="preference")
task = mind.remember("Fix the preview lag on the tablet", kind="task",
                     subject="Comet", status="open")
mind.briefing("Comet")          # rules, open tasks, decisions, strongest facts
mind.recall("preview lag")       # ranked by words and strength; strengthens hits
mind.update(task, status="done") # the old version stays in its history
mind.remember("Deploys fail if the cache volume is still mounted",
              kind="gotcha", pinned=True)   # never fades
mind.recall(subject="Comet", as_of="2026-12-01")   # what was true then
with mind.session() as s:        # work in a branch, merge back at the end
    s.remember("Tried the beta on a second tablet", subject="Comet")
```

- **Briefing**: what a new session should read first, inside a size budget.
- **Recall**: exact filters (bitmaps) plus word ranking (BM25), mixed with
  strength. With a meaning model it also finds notes that share no words
  with the question (see Meaning search below).
- **Strength**: remembering a note again or recalling it makes it stronger;
  untouched notes fade (half-life 30 days by default). `fade()` forgets the
  faintest. Fading only lowers a note's rank; nothing is deleted unless you
  call `fade()` or apply a sleep pass.
- **Pins** (0.10): for a rare note that costs a lot when missed, like a
  deploy gotcha you hit twice a year. `mind.pin(id)` (or
  `remember(..., pinned=True)`) holds the note's strength where it is: it
  still grows when the note is used, but never fades. `fade()` and the sleep
  pass never forget a pinned note, and the briefing lists pinned notes right
  after the rules. A pin is the tag `pinned`, so it shows in the note's
  history, a repeat keeps it, and `recall(tags="pinned")` or
  `mind.pinned()` lists them. `mind.unpin(id)` lets the note fade again from
  where it is.
- **Repeats merge**: remembering a text the memory already holds (ignoring
  case and spacing) strengthens that note and adds the new tags and source
  to it, instead of making a copy. Recall and the briefing also show each
  text once. `mind.dedupe()` folds the copies an older store already holds.
- **Near repeats** (0.7): `mind.similar()` lists notes that say the same
  thing in other words; `mind.dedupe(near=True)` folds them, keeping every
  wording in the kept note's history. A changed number, day, "not" or name
  keeps two notes apart. Nothing is folded unless you ask.
- **Linked recall** (0.8): inside `with mind.episode():` notes remembered,
  updated or recalled together get linked, more strongly each episode they
  meet. Recall then also brings up notes linked to its best matches, even
  with no shared words, marked `via` ("linked to #12"). The MCP server makes
  each session an episode. `mind.link(a, b)` links by hand.
- **Corrections** (0.8): `mind.corrections()` lists pairs where a newer note
  looks like a correction of an older one (one detail changed);
  `mind.corrects(id)` checks one note. Nothing is changed: mark the older
  note outdated if it really is replaced. Notes that start with a section
  label like `[Handoff > Next]` are compared only within the same section,
  and table rows are skipped, so a journal's repeated template lines are
  not flagged (0.8.1).
- **What changed** (0.8): `mind.changes(since)` sorts notes into new,
  changed, done and outdated. `mark_seen()` / `last_seen()` keep when the last
  session began, and `briefing(since=...)` opens with what changed.
- **Plans** (0.8): `plan = mind.branch()` is a copy to change freely;
  `mind.diff(plan)` shows its changes and `mind.merge(plan)` brings them back
  (or just drop it).
- **Sleep pass** (0.8): `mind.sleep()` reports what one tidy-up would do:
  fold repeats, forget faint notes untouched for months (never rules,
  preferences, decisions, people, open tasks or pinned notes) and list notes said often
  enough to become rules. `mind.sleep(apply=True)` does it.
- **Imports**: `with mind.batch(): ...` or `mind.remember_many([...])` locks
  and saves once for the whole block and saves the word index at its end.
  One `remember` on its own is still saved before it returns.
- **Compaction**: `mind.compact()` rewrites the file without forgotten notes
  and old saves; call it after forgetting many notes. It also happens by
  itself once appended saves outgrow the rest of the file.
- **Subject briefing**: `briefing("Northside")` lists only notes about it,
  counts them in its header, and adds general rules after, if there is room.
- **Shared file**: several sessions can use one file at once. Each reads the
  file again when another has written, and writes hold a lock.
- **Fast at scale** (0.6): search skips notes that cannot make the top
  results, `as_of` uses a time index, and the word index is saved beside the
  file as `memory.engram.words` so opening does not rebuild it (delete it
  any time; it is rebuilt on the next search). Text and indexes are stored
  compressed and read in pieces: about 0.1 s to open and answer at 150,000
  notes. Files from 0.4 and 0.5 open as they are.

- **Meaning search** (0.9): `Mind(path, embed=embedder("fastembed"))`
  mixes word matches with meaning matches, half and half by default
  (`meaning_weight=`). Each note is embedded once; vectors are kept in
  `<store>.vectors` and a note is embedded again only when its text
  changes. Engram ships no model. Ready-made embedders in `engram.meaning`:
  `fastembed` (`pip install fastembed`, CPU, about 70 MB model),
  `st:MODEL` (sentence-transformers) and `ollama:MODEL` (a running Ollama,
  no Python package). `python -m engram.meaning STORE --embed fastembed`
  embeds every note ahead of time. Search uses numpy when it is installed.

- **Time spans** (0.11): `recall("rent", since="2026-03-01", until="2026-03-31")`
  only looks at notes first written in that span. A bare day counts whole.
  Notes are kept in order of when they were written, so the span is found by
  binary search before any scoring: on 48,000 notes spread over three years,
  a one-week recall takes 0.4 ms against 7.5 ms for a full recall, and finds
  every right note in the span, where recalling 500 and then filtering by
  date took 30 ms and missed most of them.

- **Reranker** (0.11, optional): `Mind(path, embed=..., rerank=reranker("fastembed"))`
  has a small cross-encoder reread the top 30 matches (`rerank_top=`) next to
  the question and reorder them. It is slower (about 5 s a recall on a
  4-core CPU) and needs a larger model download, so it stays off unless you
  turn it on.

- **Lean at a million notes** (0.12): pages of text and word lists are kept
  in memory only while they are used (least recently used go first). A store
  of 1,000,000 notes opens in about 0.2 s and a recall takes tens of
  milliseconds.

- **Topic loading** (0.12, with meaning search): past 50,000 notes the
  vectors are grouped into topics (k-means, about the square root of the
  note count). Only a short gist of each vector (one bit per number) stays
  in memory; the full vectors stay on disk, grouped by topic, and only the
  rows a recall needs are read. On 1,000,000 notes with meaning search,
  memory use went from about 2 GB to about 0.5 GB with the same recall,
  and the first recall from 5.1 s to 1.05 s.
  Each place (`Mind(path, place="my-repo")`) learns which topics it uses;
  that heat fades over two weeks and those topics are read ahead when the
  store opens. `mind.focus("my-repo", "the settings screen")` reads ahead
  the topics closest to what a session is working on.

- **Markdown export** (0.12): `mind.export_markdown("out/")` writes the
  memory back out as Markdown, one file per file the notes came from, each
  note under its heading (or under its kind, such as Rules or Decisions).
  Outdated notes are left out unless `outdated=True`; `meta=True` adds a
  hidden comment with each note's id, kind and strength. Files already in
  the folder are never replaced unless `overwrite=True`. Notes imported from
  a vault and exported again come back the same.

- **Store viewer** (0.12): `engram-view memory.engram` opens a page in your
  browser to look through a memory: counts and strength, topics on a map
  with how hot each is per place, pinned notes, fading notes and the ones
  the next sleep pass would forget, notes by file and heading, and each
  note with its history and related notes. It only reads, saves nothing,
  and answers only this computer (127.0.0.1). At 1,000,000 notes it takes
  about 8 s to open, then every view under 1 s.

- **Faster recall** (0.13): the loops a recall spends its time in (gist
  distances, 8-bit dot products, strength decay, word scores) run in the
  Rust core when it is installed, and in numpy otherwise, with the same
  answers. Meaning vectors are kept in 8 bits with a scale per vector
  instead of 16-bit floats: the vector file is about half the size
  (829 MB to 449 MB at 1,000,000 notes). Recall at 1,000,000 notes with
  meaning search went from 85 ms to 49 ms (median); LongMemEval stayed at
  91.9% without the reranker. Old vector files are still read.

- **Reranker only when it matters** (0.13): the reranker is asked only when
  the best notes are close (the best leads the third best by less than
  `rerank_gap=0.25`). On LongMemEval's held-out half it skipped the
  reranker on 39% of questions at the same 93.5%. `rerank_gap=None` asks
  it every time.

- **Instant open** (0.13): closing a memory (or ending a batch) rewrites the
  file whole once the saves appended to it pass a tenth of the rest, so the
  next open reads one snapshot instead of replaying many saves. A
  1,000,000-note store opens in 0.14 s instead of 0.9 s; the rewrite takes
  a few seconds at that size, once per tenth of growth.

- **Embedding in the background** (0.13, with meaning search): notes are
  embedded on a thread of their own as they are written, so a recall right
  after writing doesn't wait for the model. With bge-small, a recall after
  writing 5 notes went from about 230 ms to 43 ms.
  `embed_in_background=False` turns it off.

- **Sharper binary search** (0.14, past 50,000 notes): each vector's
  1-bit gist (the sign of each number) is now scored against the query's own
  numbers instead of counting the bits that differ from the query's gist.
  That ranks the true neighbours so much higher that recall rereads 2,000
  full vectors from disk instead of 5,000 and still matches an exact search
  more often (on 89,537 real messages: the same top 10 as exact for 467 of
  470 questions, against 464). At 1,000,000 notes, recall went from 49 to
  46 ms and peak memory from 745 to 608 MB.

- **Word search in any language** (0.14): words with accents stay whole and
  match however they're typed ("città" and "citta" are one word; before, the
  accented letter cut the word short), other alphabets are searched instead
  of dropped, and Chinese, Japanese and Korean text is read in pairs of
  characters. A few other languages' commonest words are skipped like
  English ones. English results are the same as before.

- **Faster upkeep** (next): the work that compares every note with every other
  (`similar`, `corrections`, and so `dedupe(near=True)` and `sleep`) runs in
  the Rust core: each note's words become a short sorted list of numbers once,
  and the comparisons walk those lists. At 1,000,000 notes, `corrections` went
  from 385 s to 17 s, `similar` from 44 s to 6 s and the sleep preview from 49
  s to 12 s, with peak memory down from 2.9 GB to 1.6 GB. Adding notes to the
  word index and packing its copy on disk run in the core too (importing
  300,000 notes: 48 s to 27 s), its copy is compressed faster (closing a
  1,000,000-note memory: 7.9 s to 1.7 s), and `briefing` sorts only the notes
  it can show (1.2 s to 0.8 s). The answers are the same to the last bit, with
  or without the core; notes in other languages give the same answers too;
  LongMemEval gave the same answer to every question (91.9% with meaning
  search, 93.5% with the reranker).

### Connect it to an AI client

Install once on the computer that runs the client:

```
pip install engram-mind
```

Claude Code (for every project):

```
claude mcp add --scope user engram -- engram-mcp --store ~/.engram/memory.engram
```

Claude Desktop, in `claude_desktop_config.json`:

```json
{"mcpServers": {"engram": {"command": "engram-mcp",
                           "args": ["--store", "/home/you/.engram/memory.engram"]}}}
```

The server tells the client to call `briefing` at the start of a session,
`recall` before saying it doesn't know, `remember` for durable facts, and
`update` when a fact changes. Its tools: briefing, remember, recall, update,
forget, pin, unpin, history, changes, related, repeats, corrections,
fold_repeats, sleep, focus, export, start_plan, plan_changes, merge_plan and drop_plan.
`remember` takes `pinned`, and `update` with new tags keeps a pin (only
`unpin` takes it off). Folding, the sleep pass
and merging a plan happen only when the user asks. `examples/ai_session.py` shows two
sessions sharing one memory.

For meaning search add `--embed fastembed` (or `--embed ollama:nomic-embed-text`,
or set `ENGRAM_EMBED`). If the model can't be loaded the server says why on
stderr and keeps working by words alone. Add `--rerank fastembed` (or
`ENGRAM_RERANK`) for the reranker. `recall` takes `since` and `until`.

See `examples/demo.py`. Tests: `python -m pytest`.

Benchmarks: `benchmarks/` (speed, scale, and the AI memory and meaning tests).

## A Claude Code plugin: memory per repository

`claude-plugin/` holds `engram-memory`, a Claude Code plugin built on
`engram.code`: one memory per git repository (inside `.git/engram/`), a
briefing when a session starts, notes recalled before a file is edited, a log
of each session, memory that follows git branches and merges, `known_at` for
what was known at a commit, fading of stale notes, and pins (`pin`,
`unpin`, or `remember` with `pinned`) for the gotchas that must never fade. See
`claude-plugin/README.md` to install it (or upload
`engram-memory-upload.zip` from the release in the Claude app's Upload a plugin
screen), and `claude-plugin/simulate.py` for
the simulated sessions that test it.

## An opencode plugin

`opencode-plugin/` holds `opencode-engram-mind`, the same memory for
[opencode](https://opencode.ai): it registers the Engram server, briefs the
model when a session starts, shows the notes linked to a file when it's edited,
logs each session and asks once to save a note after a big change. It shares
`.git/engram/` with the Claude Code plugin, so both tools see one memory. It
carries Engram inside and needs only Python 3.10 or newer (on Windows it finds
`py -3`). One command installs it for every project:

```
opencode plugin opencode-engram-mind -g
```

or, from a clone, `opencode plugin ./engram-mind/opencode-plugin -g`. See
`opencode-plugin/README.md` for options.
