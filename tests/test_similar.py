"""Near repeats: notes that say the same thing in other words (Mind.similar)."""
from engram import Mind

FILLER = [
    "Kiln app booking page loads slowly on old phones", "Priya owns the payments code",
    "Weekly review happens with the whole team", "The logo uses the teal brand colour",
    "Groceries are ordered online for delivery", "Running shoes need replacing soon",
    "The portfolio site runs on a static host", "Learning Spanish with a short daily lesson",
]


def _mind(*texts):
    m = Mind(None)
    for t in FILLER:
        m.remember(t)
    ids = [m.remember(t) for t in texts]
    return m, ids


def _together(m, a, b):
    return any({a, b} <= {h.id for h in g} for g in m.similar())


def test_rewordings_are_found():
    for a, b in [
        ("User prefers dark mode in the editor", "The user likes dark mode in their editor"),
        ("The Etsy shop name is StitchNest", "The Etsy shop is called StitchNest"),
        ("Invoices are due 30 days after delivery", "Invoices due within 30 days of delivery"),
        ("Etsy listings need 10 photos each", "Each Etsy listing should have 10 photos"),
        ("Stoneware is fired at cone 6 in the kiln", "Kiln firing schedule is cone 6 for stoneware"),
    ]:
        m, (x, y) = _mind(a, b)
        assert _together(m, x, y), (a, b)


def test_a_changed_detail_is_a_different_memory():
    for a, b in [
        ("Dentist appointment on Dec 4", "Dentist appointment on Dec 9"),  # number
        ("Meeting moved to Thursday", "Meeting moved to Friday"),  # day
        ("The build uses LTO", "The build does not use LTO"),  # no
        ("Staging deploys run nightly", "Production deploys run nightly"),  # swapped word
        ("read_csr() handles mie", "write_csr() handles mie"),  # names stay whole
        ("Book the bathroom tile quote", "Call the bathroom tile quote"),  # a light word for a real one
        ("nova_core.v was discussed on Monday",
         "dep_earlier() in nova_core.v was discussed on Monday"),  # narrower fact
        ("Prefers TypeScript over JavaScript for new code",
         "Prefers TypeScript over JavaScript for new code in v2.1"),  # narrower: a version
    ]:
        m, (x, y) = _mind(a, b)
        assert not _together(m, x, y), (a, b)


def test_groups_start_oldest_and_change_nothing():
    m, (x, y, z) = _mind("The heat press runs at 385F for shirts",
                         "Heat press: runs at 385F for shirts",
                         "The heat press always runs at 385F for shirts")
    before = (len(m), [m.history(i) for i in (x, y, z)])
    groups = m.similar()
    assert len(groups) == 1
    g = groups[0]
    assert [h.id for h in g] == [x, y, z]
    assert g[0].score == 1.0 and all(0.75 <= h.score <= 1.0 for h in g)
    assert (len(m), [m.history(i) for i in (x, y, z)]) == before


def test_no_chains():
    # each next note adds a word to the last: neighbours alike, ends not
    m, ids = _mind("Ship the kiln booking app", "Ship the kiln booking app beta",
                   "Ship the kiln booking app beta build", "Ship the kiln booking app beta build tonight")
    for g in m.similar(threshold=0.9):
        first = g[0].id
        assert all(h.score >= 0.9 for h in g), first


def test_outdated_notes_and_threshold():
    m, (x, y) = _mind("Sara is the designer on the Comet project", "Sara is Comet's designer")
    assert _together(m, x, y)
    assert not m.similar(threshold=0.99)
    m.update(y, status="outdated")
    assert not m.similar()


def test_limit():
    m, _ = _mind("The CI workflow caches node_modules", "CI caches node_modules in the workflow",
                 "The test suite runs with pytest from the repo root",
                 "Run the test suite with pytest from the repo root")
    assert len(m.similar()) == 2
    assert len(m.similar(limit=1)) == 1


def test_fold_only_when_asked_keeps_every_wording(tmp_path):
    path = tmp_path / "mem.engram"
    m = Mind(path)
    for t in FILLER:
        m.remember(t)
    a = m.remember("Sara is Comet's designer", tags="team", source="chat")
    b = m.remember("Sara is the designer on the Comet project", tags="comet", source="notes")
    c = m.remember("Dentist appointment on Dec 4")
    d = m.remember("Dentist appointment on Dec 9")
    n = len(m)
    assert m.dedupe() == 0 and len(m) == n  # exact only: nothing to do
    strength = m.get(a).strength + m.get(b).strength
    assert m.dedupe(near=True) == 1
    assert len(m) == n - 1
    kept = m.get(a)
    assert kept.note.text == "Sara is the designer on the Comet project"  # the fullest wording
    assert kept.note.tag_set() == {"team", "comet"}
    assert kept.note.source == "chat; notes"
    assert kept.strength >= strength * 0.99
    said = {v["changed"].get("text") for v in m.history(a)} | {v["before"].get("text") for v in m.history(a)}
    assert {"Sara is Comet's designer", "Sara is the designer on the Comet project"} <= said
    assert {c, d} <= {h.id for h in m.recall("dentist appointment")}
    m.close()
    again = Mind(path)
    assert len(again) == n - 1 and again.get(a).note.text == kept.note.text
    assert again.recall("Comet designer")[0].id == a


def test_fold_takes_an_outdated_copy_without_reviving_it():
    m, (x, y) = _mind("The staging server resets every night", "Staging server is reset nightly")
    m.update(y, status="outdated")
    assert m.dedupe(near=True) == 0  # outdated notes are not repeats
