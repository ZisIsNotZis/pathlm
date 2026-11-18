import subprocess, hashlib, json, pathlib
R = "D:/vibe/pathlm"
rel = "axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8/"
def g(*a):
    r = subprocess.run(["git", "-C", R] + list(a), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip() if r.returncode == 0 else "ERR:" + r.stderr.strip()
print("log:"); print(g("log", "--oneline", "-5"))
print("status slice:", g("status", "--porcelain", "--", rel) or "(clean)")
for rev in ("869b54f1", "3a5988ed", "d3d4e31f", "c6fa23d2", "HEAD"):
    b = subprocess.run(["git", "-C", R, "cat-file", "blob", rev + ":" + rel + "ready-check.json"], capture_output=True).stdout
    if not b:
        print(rev, "NO SUCH BLOB"); continue
    d = json.loads(b.decode("utf-8"))
    cs = d.get("contract_sha256", {})
    ok = bad = 0
    for f, sha in cs.items():
        hb = subprocess.run(["git", "-C", R, "cat-file", "blob", "869b54f1:" + rel + f], capture_output=True).stdout
        if hashlib.sha256(hb).hexdigest() == sha: ok += 1
        else: bad += 1
    print(rev, "bytes", len(b), "warnings", d.get("warnings"), "contract ok", ok, "bad", bad)
disk = pathlib.Path(R) / rel / "ready-check.json"
print("disk bytes", disk.stat().st_size, "blob", g("hash-object", str(disk))[:12])
