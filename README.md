# Issue localization with code-graph retrieval

Given a GitHub issue, which files in the repository need to change? This project ranks a repo's code symbols for an
issue and scores the ranking against the files changed by the real fix. It is the retrieval half of a software
engineering agent, built for the [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent)
competition data (pre-computed code graphs and node embeddings for fastapi, rich, requests and httpx). Everything runs
on CPU in about two minutes; no LLM is involved.

## Setup and answer key

- **Questions:** 129 public tasks (issue text plus the reference patch). **124 are scorable**: the rest only add new files
  (nothing to retrieve at the base commit) or change files with no functions or classes.
- **Answer key, no hand labeling:** the files modified by the reference patch, excluding tests. A symbol counts as a hit if it
  lives in one of those files.
- **Query:** the issue's problem statement only (no hints, no patch, no tests).

## Methods

| | Method |
|---|---|
| A | BM25 over each symbol's name and source text (identifiers split on camelCase and snake_case) |
| B | TF-IDF cosine over the same text |
| C | A, plus call-graph propagation: a symbol's score is boosted by the scores of its callers and callees (alpha = 0.3) |
| D | C, plus similarity to the top-5 hits in the competition's precomputed 256-d node embeddings (beta = 0.3) |

The hyperparameters (alpha, beta, 5 seeds) were fixed before looking at results and were not tuned on these tasks.

## Results (124 tasks)

File-level (files ranked by their best-scoring symbol):

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Hit@20 | MRR |
|---|---|---|---|---|---|---|
| A BM25 | 0.218 | 0.387 | 0.484 | 0.669 | 0.887 | 0.353 |
| B TF-IDF | 0.185 | 0.323 | 0.484 | 0.629 | 0.823 | 0.322 |
| C BM25 + graph | 0.226 | 0.435 | 0.516 | 0.726 | 0.919 | 0.373 |
| **D BM25 + graph + embeddings** | **0.242** | **0.452** | **0.524** | **0.750** | **0.919** | **0.386** |

Paired bootstrap against BM25 (95% CI of the difference, file level; `*` = interval excludes zero):

| | Hit@10 | MRR |
|---|---|---|
| TF-IDF | -0.040 [-0.113, +0.032] | -0.031 [-0.079, +0.019] |
| BM25 + graph | +0.056 [+0.016, +0.105] `*` | +0.020 [-0.004, +0.044] |
| BM25 + graph + embeddings | **+0.081** [+0.032, +0.129] `*` | **+0.033** [+0.011, +0.056] `*` |

Symbol-level results are in `results.txt`. There the gains are smaller and **not** statistically distinguishable from BM25.

## What this shows, and what it does not

- Using the call graph and the node embeddings reliably improves file-level ranking over plain keyword search:
  roughly +8 points of Hit@10 (0.67 to 0.75) and +0.03 MRR.
- Absolute accuracy is modest. The right file is first only about a quarter of the time, so this is a candidate generator
  for an agent, not a localizer on its own. The top 20 files contain a right file for 92% of tasks.
- TF-IDF is not better than BM25 (the difference is within noise).
- Limits: 124 tasks drawn from four repositories (mostly fastapi and rich); the symbol-to-file mapping at file level is a naming
  heuristic (`src/retrieve_eval.py: module_of`); and the embeddings are node-to-node only, so free-text issues cannot be embedded
  with them. A text encoder was not tried.

## Run it

```bash
python -m venv --system-site-packages .venv      # needs numpy, scipy, scikit-learn
# data: competition files are not redistributed here; download them with the Kaggle CLI after accepting the rules
kaggle competitions download -c gemma-4-developer-agent -f tasks.jsonl -p data
python src/download_graphs.py                     # ~850 MB of graphs and embeddings, resumable, parallel
.venv/bin/python src/retrieve_eval.py             # prints both tables and the bootstrap, writes results.json
```

`src/ground_truth.py` builds the answer key from the reference patches. `src/retrieve_eval.py` holds the four retrievers
and the metrics. The competition's data is not included in this repository.
