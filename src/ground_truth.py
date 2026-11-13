"""Gold files per task, taken from the task's reference patch (never from the tests).

A retrieval hit means: the retriever's ranked list contains a symbol that lives in a file the gold patch modified.
New files cannot be retrieved (they do not exist at the base commit), so only modified existing .py files count.
"""
import json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_tasks(path=None):
    return [json.loads(l) for l in open(path or ROOT / "data/tasks.jsonl")]


def gold_files(patch: str) -> set[str]:
    """Existing, non-test .py files modified by the gold patch."""
    out = set()
    for blk in re.split(r"(?m)^--- ", patch)[1:]:
        name = blk.split("\n", 1)[0].strip().split("\t")[0]
        is_new = bool(re.search(r"(?m)^@@ -0,0 ", blk))
        if name.startswith("a/"): name = name[2:]
        if is_new or name == "/dev/null" or not name.endswith(".py"):
            continue
        low = name.lower()
        if "/tests/" in "/" + low or low.startswith("test") or "/test_" in low or low.endswith("_test.py"):
            continue
        out.add(name)
    return out


def file_to_module_keys(path: str) -> set[str]:
    """Dotted module names a file path may appear under in the graph (the graph drops source-root prefixes)."""
    p = re.sub(r"\.py$", "", path).replace("/__init__", "")
    parts = p.split("/")
    keys = {".".join(parts)}
    for drop in ("src", "docs_src"):                      # e.g. docs_src/x/y.py -> x.y ; src/requests/a.py -> requests.a
        if parts and parts[0] == drop:
            keys.add(".".join(parts[1:]))
    return keys


if __name__ == "__main__":
    tasks = load_tasks()
    n = [len(gold_files(t["patch"])) for t in tasks]
    print("tasks with >=1 gold file:", sum(x > 0 for x in n), "of", len(tasks))
