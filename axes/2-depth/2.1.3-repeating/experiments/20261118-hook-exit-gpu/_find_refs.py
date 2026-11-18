import os

base = r"D:\vibe\pathlm\.scratch"
for d in sorted(os.listdir(base)):
    p = os.path.join(base, d)
    if not os.path.isdir(p):
        continue
    try:
        names = os.listdir(p)
    except OSError:
        continue
    hits = [f for f in names if "hook" in f.lower() or "protocol-gpu" in f.lower()]
    if hits:
        print(d, sorted(hits))
print("=== done")
