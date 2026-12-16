"""The compiled core (when installed) gives exactly what the Python loops give."""
import random
from array import array

import pytest

from engram import _kernels as K

core = pytest.importorskip("engram_core")
if K.BACKEND != "rust":
    pytest.skip("the compiled core is turned off", allow_module_level=True)


def data(seed, n=2000, ncodes=50):
    rng = random.Random(seed)
    codes = array("I", (rng.randrange(ncodes) for _ in range(n)))
    eids = array("I", (0 if rng.random() < 0.1 else i + 1 for i in range(n)))
    return rng, codes, eids, ncodes


def rust(name):
    return getattr(K, name)


@pytest.mark.parametrize("seed", range(5))
def test_kernels_agree(seed):
    rng, codes, eids, ncodes = data(seed)
    view = memoryview(codes.tobytes()).cast("I")  # as from a mapped file
    for c in (0, 7, ncodes + 3):
        assert rust("scan")(view, c) == K.PY["scan"](codes, c)
    order = list(range(ncodes))
    rng.shuffle(order)
    rank = array("I", order)
    assert rust("counting_sort")(codes, rank, ncodes, eids) == K.PY["counting_sort"](codes, rank, ncodes, eids)
    rows = array("I", sorted(rng.sample(range(len(codes)), 300)))
    other = array("I", (rng.randrange(3) for _ in codes))
    args = (rows, [codes, other], [codes[rows[0]], 1], eids)
    assert rust("match_rows")(*args) == K.PY["match_rows"](*args)
    live = array("I", (r for r, e in enumerate(eids) if e))
    assert rust("remap")(codes, live) == K.PY["remap"](codes, live)
    assert rust("postings")(codes, ncodes, eids) == K.PY["postings"](codes, ncodes, eids)


def test_bad_input_is_refused_not_misread():
    with pytest.raises(ValueError):
        core.counting_sort(array("I", [5]), array("I", [0]), 1, array("I", [1]))
    with pytest.raises(ValueError):
        core.remap(array("I", [1]), array("I", [3]))
