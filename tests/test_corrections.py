"""Catching corrections: a newer note that changes one detail of an older one."""
from engram import Mind
from engram.mcp_server import Server

FILLER = [
    "Priya owns the payments code", "The logo uses the teal brand colour",
    "Groceries are ordered online for delivery", "Running shoes need replacing soon",
    "The portfolio site runs on a static host", "Learning Spanish with a short daily lesson",
    "Weekly review happens with the whole team", "Kiln app booking page loads slowly on old phones",
]

CORRECTED = [
    ("Dentist appointment on Dec 4", "Dentist appointment moved to Dec 9"),  # date
    ("Team standup is on Thursday", "Team standup is on Friday now"),  # day
    ("The build uses LTO", "The build does not use LTO anymore"),  # not
    ("Rent is 1450 a month", "Rent is 1500 a month"),  # number
    ("The Etsy shop is called StitchNest", "The Etsy shop is called ThreadNest"),  # name
    ("Priya owns the payments code", "Marco owns the payments code"),  # person
    ("Deploys go to Fly.io", "Deploys go to Render"),  # place
    ("User prefers tabs for indentation", "User prefers spaces for indentation"),  # word
]

NOT_CORRECTED = [
    ("User prefers dark mode in the editor", "The user likes dark mode in their editor"),  # reworded
    ("read_csr returns a u32", "write_csr returns a u32"),  # two functions
    ("Etsy listings need 10 photos each", "Etsy listings need good lighting for photos"),
    ("Invoices are due 30 days after delivery", "Invoices due within 30 days of delivery"),
    ("Kiln fires stoneware at cone 6", "Glaze recipes are kept in a notebook"),
]


def _mind():
    t = [1.8e9]
    m = Mind(None, clock=lambda: t[0])
    for x in FILLER:
        m.remember(x)
    return m, t


def _pair(old, new):
    m, t = _mind()
    t[0] += 3600
    a = m.remember(old)
    t[0] += 3600
    b = m.remember(new)
    return m, a, b


def test_changed_details_are_caught():
    for old, new in CORRECTED:
        m, a, b = _pair(old, new)
        assert (a, b) in [(o.id, n.id) for o, n in m.corrections()], (old, new)
        assert [h.id for h in m.corrects(b)] == [a], (old, new)
        assert m.corrects(a) == []  # only a later note corrects


def test_other_pairs_are_left_alone():
    for old, new in NOT_CORRECTED:
        m, a, b = _pair(old, new)
        assert m.corrections() == [] and m.corrects(b) == [], (old, new)


def test_nothing_is_changed_and_outdated_notes_drop_out():
    m, a, b = _pair(*CORRECTED[0])
    before = (m.get(a).note, m.get(b).note, m.get(a).versions)
    m.corrections()
    m.corrects(b)
    assert (m.get(a).note, m.get(b).note, m.get(a).versions) == before
    m.update(a, status="outdated")
    assert m.corrections() == [] and m.corrects(b) == []


def test_kinds_and_subjects_must_agree():
    m, t = _mind()
    a = m.remember("Standup is on Thursday", kind="event", subject="Kiln app")
    t[0] += 60
    b = m.remember("Standup is on Friday", kind="rule", subject="Kiln app")
    t[0] += 60
    c = m.remember("Standup is on Monday", kind="event", subject="Portfolio")
    assert m.corrections() == [] and m.corrects(b) == [] and m.corrects(c) == []


def test_items_of_a_list_are_not_corrections():
    m, t = _mind()
    ids = []
    for op in ("ADD", "SUB", "MUL", "DIV"):
        t[0] += 60
        ids.append(m.remember(f"The decoder handles the {op} instruction"))
    assert m.corrections() == []
    assert all(m.corrects(i) == [] for i in ids)


def test_notes_kept_together_are_not_corrections():
    m, t = _mind()
    m.remember("Rent is 1450 a month")
    b = m.remember("Rent is 1500 a month")  # same moment: an import, not a correction
    assert m.corrections() == [] and m.corrects(b) == []


def test_newest_first_and_limit():
    m, t = _mind()
    for old, new in CORRECTED[:3]:
        t[0] += 60
        m.remember(old)
    for old, new in CORRECTED[:3]:
        t[0] += 60
        m.remember(new)
    pairs = m.corrections()
    assert [n.note.text for _, n in pairs] == [new for _, new in reversed(CORRECTED[:3])]
    assert len(m.corrections(limit=2)) == 2
    assert all(o.created < n.created and 0 < n.score <= 1 for o, n in pairs)


def test_server_remember_points_at_the_older_note(tmp_path):
    t = [1.8e9]
    s = Server(Mind(tmp_path / "mem.engram", clock=lambda: t[0]))
    call = lambda name, **a: s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",  # noqa: E731
                                       "params": {"name": name, "arguments": a}})["result"]
    a = call("remember", text="Team standup is on Thursday")["structuredContent"]["id"]
    t[0] += 86400
    res = call("remember", text="Team standup is on Friday now")
    assert res["structuredContent"]["may_correct"] == [a]
    assert "may correct" in res["content"][0]["text"] and f"#{a}" in res["content"][0]["text"]
    res = call("corrections")
    assert res["structuredContent"]["pairs"][0]["older"]["id"] == a
    call("update", id=a, status="outdated")
    assert call("corrections")["structuredContent"]["pairs"] == []
    again = call("remember", text="Team standup is on Friday now")
    assert again["structuredContent"]["may_correct"] == []


def test_same_line_under_two_headings_is_a_template():
    # a journal repeats "vtest_all 71/71" under each step: two days, not a change
    m, a, b = _pair("[Step 3: PLIC in RTL] vtest_all suite passes 71/71",
                    "[Step 4: UART in RTL] vtest_all suite passes 72/72")
    assert m.corrections() == [] and m.corrects(b) == []


def test_correction_inside_one_section_is_still_caught():
    m, a, b = _pair("[Handoff > Deploys] Production deploys go out on Fridays",
                    "[Handoff > Deploys] Production deploys go out on Mondays")
    assert [(o.id, n.id) for o, n in m.corrections()] == [(a, b)]
    assert [h.id for h in m.corrects(b)] == [a]


def test_labelled_and_plain_notes_still_compare():
    m, a, b = _pair("[Decisions] Production deploys go out on Fridays",
                    "Production deploys go out on Mondays")
    assert [h.id for h in m.corrects(b)] == [a]


def test_table_rows_are_not_corrections():
    m, a, b = _pair("[Scoreboard] | nova_rename_6w | 21.7 ps | 5,621 cells |",
                    "[Scoreboard] | nova_rename_6w | 22.3 ps | 5,635 cells |")
    assert m.corrections() == [] and m.corrects(b) == []
    m, a, b = _pair("| rent | 1450 a month |", "| rent | 1500 a month |")
    assert m.corrections() == [] and m.corrects(b) == []
