"""Check that every answer key really is in the vault (today, or on its day)."""
import subprocess, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from questions import Q
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from engram.mind import parse_time
REPO, VAULT = sys.argv[1], sys.argv[2]

def text_at(rev):
    if rev is None:
        out = []
        for d, _, fs in os.walk(os.path.join(REPO, VAULT)):
            for f in fs:
                if f.endswith('.md'):
                    out.append(open(os.path.join(d, f), errors='replace').read())
        return "\n".join(out).lower()
    files = subprocess.run(["git", "-C", REPO, "ls-tree", "-r", "--name-only", rev, "--", VAULT + "/Tracking"], capture_output=True, text=True).stdout.split("\n")
    return "\n".join(subprocess.run(["git", "-C", REPO, "show", f"{rev}:{f}"], capture_output=True, text=True, errors='replace').stdout for f in files if f.endswith('.md')).lower()

now = text_at(None)
bad = 0
for q in Q:
    if q["kind"] == "then":
        rev = subprocess.run(["git", "-C", REPO, "rev-list", "-1", f"--before=@{int(parse_time(q['as_of']))}", "HEAD"], capture_output=True, text=True).stdout.strip()
        t = text_at(rev)
        ok = any(k.lower() in t for k in q["keys"])
        stillnow = any(k.lower() in t for k in q["now"])
    else:
        ok = any(k.lower() in now for k in q["keys"])
    if not ok:
        bad += 1
        print("MISSING", q["kind"], q.get("as_of", ""), q["q"], q["keys"])
print(len(Q), "questions,", bad, "missing")
