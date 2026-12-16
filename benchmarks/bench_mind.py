import sys, time, tempfile, random
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "src"))
from engram.mind import Mind
random.seed(1)
vocab = "comet nova feeds embroidery beta users price tablet stylus lag preview android linux windows etsy shop cpu core watch fpga design pattern thread stitch color export file sync cloud test release bug fix plan idea".split()
subjects = ["Comet", "Nova", "feeds", "Etsy", ""]
kinds = ["fact"] * 6 + ["decision", "task", "preference", "person"]
for n in (1000, 10000):
    path = tempfile.mkdtemp() + "/m.engram"
    m = Mind(path)
    t = time.perf_counter()
    with m._writing():
        for i in range(n):
            note = __import__("engram.mind", fromlist=["_make"])._make(
                " ".join(random.choices(vocab, k=10)) + f" #{i}", random.choice(kinds),
                random.choice(subjects), "open" if random.random() < .05 else "active", "", "")
            m._cx.encode(note)
    bulk = time.perf_counter() - t
    t = time.perf_counter(); m.remember("one more note about comet pricing", subject="Comet"); one = time.perf_counter() - t
    m.close()
    t = time.perf_counter(); m = Mind(path); op = time.perf_counter() - t
    t = time.perf_counter(); b0 = m.briefing(); br0 = time.perf_counter() - t
    t = time.perf_counter(); b = m.briefing("Comet"); br = time.perf_counter() - t
    t = time.perf_counter(); m.recall("comet price beta"); r1 = time.perf_counter() - t
    t = time.perf_counter(); m.recall("comet price beta"); r2 = time.perf_counter() - t
    t = time.perf_counter(); m.recall(subject="Nova", kind="decision", reinforce=False); rf = time.perf_counter() - t
    import os
    print(f"{n} notes: file {os.path.getsize(path)/1e6:.2f} MB, bulk {bulk:.2f}s, remember one {one*1000:.1f} ms, open {op*1000:.1f} ms, "
          f"briefing {br0*1000:.0f} ms, briefing with subject (builds word index) {br*1000:.0f} ms, first recall {r1*1000:.0f} ms, next recall {r2*1000:.0f} ms, filter only {rf*1000:.1f} ms")
