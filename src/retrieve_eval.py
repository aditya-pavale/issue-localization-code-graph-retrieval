"""Issue localization: rank a repo's code symbols for a GitHub issue and score against the gold patch's files.

Variants (all CPU, no LLM, no extra downloads):
  A  BM25 over symbol id + source text
  B  TF-IDF cosine over the same text
  C  A + call-graph score propagation (callers/callees of strong hits get a boost)
  D  C + similarity to the top hits in the competition's precomputed 256-d node embeddings
Metric: Hit@k and MRR, at symbol level (any symbol inside a gold file) and file level (files ranked by best symbol).
"""
import json, pathlib, re, sys
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ground_truth import ROOT, gold_files, file_to_module_keys, load_tasks

KS = (1, 3, 5, 10, 20)
_split = re.compile(r"[A-Za-z]+|\d+")
_camel = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def tokenize(text: str) -> list[str]:
    out = []
    for w in _split.findall(text):
        for p in _camel.findall(w) or [w]:
            p = p.lower()
            if len(p) > 1 and p not in ENGLISH_STOP_WORDS:
                out.append(p)
    return out


class RepoIndex:
    def __init__(self, graph_path, emb_path):
        g = json.load(open(graph_path))
        self.ids = [n["id"] for n in g["nodes"]]
        self.pos = {i: k for k, i in enumerate(self.ids)}
        docs = [(n["id"].replace(".", " ") + " ") * 2 + n["text"][:4000] for n in g["nodes"]]
        self.cv = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        self.tf = self.cv.fit_transform(docs).tocsc().astype(np.float32)
        n = len(self.ids)
        self.df = np.asarray((self.tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (n - self.df + 0.5) / (self.df + 0.5)).astype(np.float32)
        self.dl = np.asarray(self.tf.sum(axis=1)).ravel(); self.avgdl = self.dl.mean()
        self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        self.X = self.tfidf.fit_transform(docs)
        rows, cols = [], []
        for e in g["edges"]:
            a, b = self.pos.get(e["source"]), self.pos.get(e["target"])
            if a is not None and b is not None and a != b:
                rows += [a, b]; cols += [b, a]
        A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n)); A.data[:] = 1
        deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)
        self.A = sparse.diags(1 / deg) @ A
        z = np.load(emb_path, allow_pickle=False)
        E = np.zeros((n, z[z.files[0]].shape[0]), np.float32)
        for k in z.files:
            if k in self.pos: E[self.pos[k]] = z[k]
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9); self.E = E

    def bm25(self, query, k1=1.5, b=0.75):
        q = self.cv.transform([query]); terms = q.indices
        s = np.zeros(len(self.ids), np.float32)
        norm = k1 * (1 - b + b * self.dl / self.avgdl)
        for t in terms:                                   # binary query terms: long issues repeat words a lot
            col = self.tf[:, t]; idx = col.indices; tf = col.data
            s[idx] += self.idf[t] * tf * (k1 + 1) / (tf + norm[idx])
        return s

    def tfidf_cos(self, query):
        return np.asarray((self.X @ self.tfidf.transform([query]).T).todense()).ravel().astype(np.float32)

    def propagate(self, s, alpha=0.3):
        m = s.max()
        if m <= 0: return s
        sn = s / m
        return sn + alpha * (self.A @ sn)

    def embed_expand(self, s, beta=0.3, seeds=5):
        m = s.max()
        if m <= 0: return s
        top = np.argsort(-s)[:seeds]
        c = self.E[top].mean(axis=0); sim = np.maximum(self.E @ c, 0)
        return s / m + beta * sim / max(sim.max(), 1e-9)

    def variants(self, query):
        a = self.bm25(query)
        c = self.propagate(a)
        return {"A BM25": a, "B TF-IDF": self.tfidf_cos(query), "C BM25+graph": c, "D BM25+graph+emb": self.embed_expand(c)}


def module_of(node_id: str) -> str:
    """Heuristic file/module of a symbol id: components before the first CamelCase one, else all but the last."""
    parts = node_id.split(".")
    for i, p in enumerate(parts):
        if i > 0 and p[:1].isupper(): return ".".join(parts[:i])
    return ".".join(parts[:-1]) if len(parts) > 1 else node_id


def evaluate(max_tasks=None):
    res, used, cache = {}, 0, {}
    for t in load_tasks():                                 # iterate tasks (two tasks can share a base commit)
        stem = f"{t['repo'].split('/')[1]}_{t['base_commit']}"
        gp, ep = ROOT / "data/graphs" / (stem + ".json"), ROOT / "data/embeddings" / (stem + ".npz")
        if not (gp.exists() and ep.exists()): continue
        if stem not in cache: cache = {stem: RepoIndex(gp, ep)}      # keep only the most recent index in memory
        idx = cache[stem]
        gold = {f: file_to_module_keys(f) for f in gold_files(t["patch"])}
        gold = {f: k for f, k in gold.items() if any(i == x or i.startswith(x + ".") for i in idx.ids for x in k)}
        if not gold: continue                              # new-file-only or symbol-less patches cannot be scored
        gkeys = set().union(*gold.values())
        is_gold = np.array([any(i == x or i.startswith(x + ".") for x in gkeys) for i in idx.ids])
        mods = np.array([module_of(i) for i in idx.ids]); mod_gold = np.array([m in gkeys for m in mods])
        q = t["problem_statement"][:6000]
        for name, s in idx.variants(q).items():
            order = np.argsort(-s, kind="stable")
            r_sym = int(np.argmax(is_gold[order])) + 1 if is_gold[order].any() else 10**6
            seen, files = set(), []                        # file ranking = order of first appearance of each module
            for j in order:
                if mods[j] not in seen: seen.add(mods[j]); files.append(mod_gold[j])
            r_file = (int(np.argmax(files)) + 1) if any(files) else 10**6
            res.setdefault(name, {"sym": [], "file": []}); res[name]["sym"].append(r_sym); res[name]["file"].append(r_file)
        used += 1
        if max_tasks and used >= max_tasks: break
    return res, used


def table(res):
    lines = []
    for level in ("sym", "file"):
        lines.append(f"\n{'Symbol' if level == 'sym' else 'File'}-level  " + "  ".join(f"Hit@{k:<2}" for k in KS) + "   MRR")
        for name, d in res.items():
            r = np.array(d[level]); hits = "  ".join(f"{(r <= k).mean():6.3f}" for k in KS)
            lines.append(f"{name:<20}{hits}  {np.mean(1 / r):.3f}")
    return "\n".join(lines)


def paired_bootstrap(res, base="A BM25", level="file", n=5000, seed=0):
    """95% CI of (variant - base) for Hit@10 and MRR, resampling tasks (paired, since every variant sees the same tasks)."""
    rng = np.random.default_rng(seed); out = ["\nPaired bootstrap vs " + base + f" ({level}-level, 95% CI of the difference)"]
    b = np.array(res[base][level]); m = len(b); idx = rng.integers(0, m, size=(n, m))
    for name, d in res.items():
        if name == base: continue
        r = np.array(d[level])
        for label, f in (("Hit@10", lambda x: (x <= 10).astype(float)), ("MRR", lambda x: 1 / x)):
            diff = (f(r) - f(b))[idx].mean(axis=1); lo, hi = np.percentile(diff, [2.5, 97.5])
            out.append(f"{name:<20}{label:<7}{(f(r) - f(b)).mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]" + ("   *" if lo > 0 or hi < 0 else ""))
    return "\n".join(out)


if __name__ == "__main__":
    res, used = evaluate()
    print(f"scored tasks: {used}"); print(table(res)); print(paired_bootstrap(res, level="file")); print(paired_bootstrap(res, level="sym"))
    json.dump({k: {l: [int(x) for x in v] for l, v in d.items()} for k, d in res.items()}, open(ROOT / "results.json", "w"))
