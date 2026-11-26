# Handover: KG knowledge-vector steering on MultiHal

Context for a fresh Claude Code session on the CUDA machine. Read this first.

## Research idea
1. Run the model on **question + relevant KG path** in the prompt, and on **question alone** (the normal prompt).
2. Take the difference in activations between the two runs. That difference is the **knowledge vector**.
3. At inference time, steer the question-only run with that vector. Choose the layer(s) and scale by sweeping.
4. Benchmark on MultiHal. **Can steering beat prompt-based knowledge injection?**

### Baselines and design caveat
- Compare three conditions: (a) question only, (b) question + KG path in the prompt, (c) question only + steering.
- **Confound:** a vector built for each question still needs that question's KG path at inference time, so "beats prompting" is a narrow claim. Ways to make it a real win:
  - fewer context tokens,
  - robustness to wrong or distracting paths,
  - a vector that generalises across questions (averaged per relation, domain or source), so it doesn't need recomputing for each question. This is the strongest result.
- Evaluation: MultiHal's paper uses semantic similarity (Sentence Transformers) between the output and the gold answer. NLI or LLM-as-judge are alternatives.
- **Still open:** which model to use. Ask the user.

## Data: decisions made
- Dataset: `ernlavr/multihal` on HF. The user is the MultiHal author. Use the English split only for now.
  - File: `eng/test-multihal_df_eng_Latn.json` (84 MB, 25,905 paths, 7,095 questions).
- All released paths already have `judged_score` 4 or 5, so the judge score doesn't separate clean from noisy.
- The cleanliness test is whether the gold answer can be recovered from `trip_labels`. Matching works like this:
  - dates are normalised against the ISO dates in the path,
  - numbers must match exactly,
  - for DefAn, any one of its `;`-separated answers is enough.

| source | questions | % with an answer-bearing path |
|---|---|---|
| defan | 1975 | 98% |
| simpleqa | 1246 | 91% |
| halueval | 3420 | 87% |
| tqa_gen | 77 | 25% |
| shroom2024 | 160 | 9% |
| felm | 17 | 6% |
| halubench | 200 | 4% |

- **Keep:** SimpleQA, HaluEval and DefAn. For each question, use its best answer-bearing path.
- **Drop:** TruthfulQA (`tqa_gen`), Shroom, FELM and HaluBench. Their answers are long free text that a KG path can't carry.
- **Drop DefAn `qsranking` too (not yet done in the script).** Its answers are bare numbers that can match by chance, only 32% of its paths mention the year the question asks about, and university rankings change from year to year.
- Clean subset: about 6,052 questions, or **about 5,400 once `qsranking` is dropped** (SimpleQA about 1.1k, HaluEval about 3.0k, DefAn about 1.3k).

## Repo state
- `scripts/profile_multihal.py`: prints the per-source report. With `--write`, it writes the clean subset (best answer-bearing path per question, from `CLEAN_SOURCES`).
- `data/` is gitignored, so re-download it on the new machine:
  ```bash
  mkdir -p data/raw
  curl -L -o data/raw/multihal_eng.json \
    https://huggingface.co/datasets/ernlavr/multihal/resolve/main/eng/test-multihal_df_eng_Latn.json
  uv run --with pandas --with python-dateutil python scripts/profile_multihal.py \
    --write data/processed/multihal_clean_eng.jsonl
  ```
- No `pyproject.toml` yet. Scripts run with `uv run --with ...`.

## Next steps
1. Drop `qsranking` in the clean-subset builder.
2. Ask the user which model to use, then set up a `pyproject.toml` with torch, transformers, pandas and python-dateutil.
3. Write a script that extracts the paired activations and builds the knowledge vectors:
   - Capture the residual stream at the last prompt token, for each layer.
   - Use the same chat template for both conditions.
4. Steering hook plus a sweep over layer and scale on a small dev split. Hold out a test split.
5. Evaluate (a), (b) and (c) per source benchmark.
