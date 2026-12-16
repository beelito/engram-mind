"""Questions about your own Markdown vault, with the strings a right answer contains.

kind "now": a fact as the vault states it today.
kind "changed": a fact whose value changed over the project; ``stale`` lists
    earlier values. A result is misleading when a stale value shows before the
    current one.
kind "then": what the vault said on a past day (``as_of``); ``now`` lists
    today's value, which is the wrong answer there.
kind "start": what a new session should know without searching; scored on
    the start-of-session context alone.

The author's results in the README came from a private project vault, whose
questions are not included. Replace these examples with questions about yours.
"""

Q = [
    dict(kind="now", q="What license is the repository under?", keys=["MIT"]),
    dict(kind="changed", q="What is the default port now?", keys=["8080"], stale=["3000"]),
]
