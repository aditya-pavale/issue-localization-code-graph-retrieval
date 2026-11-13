"""Download the competition's per-task code graph (.json) and node embeddings (.npz).
Resumable (skips files already present), retries on timeouts, downloads several files in parallel."""
import json, subprocess, pathlib, concurrent.futures as cf
root = pathlib.Path(__file__).resolve().parent.parent
tasks = [json.loads(l) for l in open(root / "data/tasks.jsonl")]
jobs = []
for t in tasks:
    prefix = t["repo"].split("/")[1]
    for kind, ext in (("graphs", "json"), ("embeddings", "npz")):
        name = f"{kind}/{prefix}_{t['base_commit']}.{ext}"
        jobs.append((name, kind, root / "data" / name))

def fetch(job):
    name, kind, dest = job
    if dest.exists() and dest.stat().st_size > 100: return name, True
    for attempt in range(3):
        try:
            subprocess.run(["kaggle", "competitions", "download", "-c", "gemma-4-developer-agent", "-f", name,
                            "-p", str(root / "data" / kind)], capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            pass
        if dest.exists() and dest.stat().st_size > 100: return name, True
    return name, False

done = failed = 0
with cf.ThreadPoolExecutor(max_workers=6) as ex:
    for name, ok in ex.map(fetch, jobs):
        done += ok; failed += (not ok)
        if not ok: print("FAILED", name, flush=True)
        if (done + failed) % 20 == 0: print(f"{done + failed}/{len(jobs)} files ok={done} failed={failed}", flush=True)
print(f"DONE ok={done} failed={failed}", flush=True)
