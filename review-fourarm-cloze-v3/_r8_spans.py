p = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/run_fourarm_cloze.py"
ls = open(p, encoding="utf-8").read().splitlines()

def span(a, b, title):
    print("\n===== %s (lines %d-%d) =====" % (title, a, b))
    for i in range(a - 1, min(b, len(ls))):
        print("%4d| %s" % (i + 1, ls[i]))

span(95, 145, "audit construction")
span(270, 300, "checkpoint / report")
span(320, 390, "run_cuda entry + lock assert + CLI")

print("\n===== grep: test/confirm/cohort/args/unlock =====")
for i, l in enumerate(ls, 1):
    low = l.lower()
    if any(t in low for t in ("test_split", "unlock", "cohort(", "split", "confirm", "add_argument", "argparse", "overwrite", "exists()")):
        print("%4d| %s" % (i, l))
