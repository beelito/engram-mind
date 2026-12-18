"""An optional reranker reorders recall's best notes."""
import pytest

from engram import Mind
from engram.meaning import reranker, reranker_from_spec


def by_length(query, texts):  # a stand-in cross-encoder: longer text, better answer
    by_length.calls.append(len(texts))
    return [len(t) for t in texts]


def test_reranker_reorders_the_best_notes(tmp_path):
    by_length.calls = []
    m = Mind(tmp_path / "m.engram", rerank=by_length, rerank_top=5, rerank_gap=None)
    short = m.remember("cat")
    long_ = m.remember("cat sat on the warm mat all afternoon")
    mid = m.remember("cat on a mat")
    hits = m.recall("cat", limit=3, reinforce=False)
    assert [h.id for h in hits] == [long_, mid, short]
    assert hits[0].score == 1.0 and 0.5 <= hits[-1].score < hits[0].score
    assert by_length.calls == [3]


def test_reranker_reads_only_the_top_few(tmp_path):
    by_length.calls = []
    m = Mind(tmp_path / "m.engram", rerank=by_length, rerank_top=4)
    for i in range(20):
        m.remember(f"cat note {i} " + "x" * i)
    hits = m.recall("cat", limit=2, reinforce=False)
    assert by_length.calls == [4] and len(hits) == 2


def test_no_query_no_rerank(tmp_path):
    by_length.calls = []
    m = Mind(tmp_path / "m.engram", rerank=by_length)
    m.remember("cat")
    m.remember("dog")
    assert len(m.recall(None, reinforce=False)) == 2
    assert by_length.calls == []


def test_bad_settings(tmp_path):
    with pytest.raises(ValueError):
        Mind(tmp_path / "m.engram", rerank=by_length, rerank_top=0)
    with pytest.raises(ValueError):
        reranker("nope")
    assert reranker_from_spec("") is None and reranker_from_spec("${x}") is None
    assert reranker_from_spec("nope") is None
