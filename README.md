# R²-Mem

R²-Mem learns reusable search rules from evaluated memory-search trajectories. The same prompts and retrieval procedure run on LoCoMo, HotpotQA and NarrativeQA.

## Method

1. **Collect trajectories.** Run GAM independently for each seed, backbone and dataset setting. Each seed builds its own document memories and indexes, then runs search and answering on its source and test questions. Save each question's plan, integrated notes, reflection decisions and prediction. Only that seed's source trajectories enter experience construction.
2. **Evaluate.** The offline evaluator defaults to GPT-4o. It sees the source question, reference answers, prediction and complete trajectory. Each step receives four Planning and four Reflection scores, each from 0 to 3. Each module is assessed separately.
3. **Learn.** Keep module scores of 0–5 for corrective rules and 10–12 for positive rules. For each retained example the target Qwen model makes two calls. Keep the summary and situation from the first call and the actionable IF–THEN rule from the second. Both calls receive the evaluator's diagnosis.
4. **Retrieve.** Planning uses the current request as its condition. Reflection uses the original question and current notes. Encode `(situation)condition` with BGE-M3, normalize the vectors, and select three rules by exact inner product within the corresponding module. Only the selected rules enter the decision prompts.
5. **Answer.** Plan, retrieve pages and integrate evidence, then check sufficiency. If needed, generate a follow-up request. Stop after at most three rounds. Answer from the last notes. Held-out reference answers are used for scoring and never enter the online agent.

[Learning and evaluation](r2mem/learning.py) · [Experience retrieval](r2mem/bank.py) · [Search](r2mem/agent.py) · [Prompts](r2mem/prompts/) · [Splits](r2mem/data.py)

## Setup

Use Linux, Python 3.12 and JDK 21. Set `JAVA_HOME` to the JDK and put its `bin` directory on `PATH`. Run commands from this directory. Keep the client environment active because the Lucene indexer invokes `python`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

git clone --filter=blob:none --no-checkout https://github.com/NeurIPS-2026-code/Reflective-Experience-for-Memory-Search.git ../gam-ref
git -C ../gam-ref sparse-checkout set gam eval data/locomo
git -C ../gam-ref checkout --detach e0fe67c7fd8549587a0e00566f02954eb618f26c

python -m unittest discover -s tests -v
python -m r2mem locomo --stage prepare
```

The baseline follows the original [GAM authors' research implementation](https://github.com/VectorSpaceLab/general-agentic-memory/tree/main/research). The [pinned compatible checkout](https://github.com/NeurIPS-2026-code/Reflective-Experience-for-Memory-Search/tree/e0fe67c7fd8549587a0e00566f02954eb618f26c) supplies the memory agent, research loop, retrieval tools, dataset utilities, baseline answer prompts and metrics. The adapter checks the research agent's SHA-256. Use `--gam-root` for a different checkout location. The external experiment scripts are unused.

### Model service

Use a separate GPU environment with vLLM supporting `structured_outputs` for JSON schemas and regex constraints. Start a local OpenAI-compatible service. For example, in a second terminal with vLLM installed, run

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 \
  --dtype float16 --max-model-len 32768 --generation-config vllm \
  --enable-prefix-caching --enforce-eager
```

The default client uses this service for memory construction, learning and inference. For 3B or 14B, keep 7B on port 8000 and serve the chosen model on port 8001. Add the following options to each run, substituting the selected model name.

```bash
--model Qwen/Qwen2.5-3B-Instruct --url http://127.0.0.1:8001/v1 --memory-url http://127.0.0.1:8000/v1
```

If memory snapshots for every selected seed already exist in the same output directory, you can stop the 7B service and omit `--memory-url` when running another backbone on the same setting and seeds.

Set `OPENAI_API_KEY` through the client environment or a secret manager. Only offline evaluation requires this key. It sends source trajectories and source answers to the OpenAI API and incurs API charges. The default judge is `gpt-4o`. Record any override of `--judge` and use a fresh output directory when changing judges. Use `VLLM_API_KEY` only for an authenticated local service.

## Reproduction

Run the following commands in the client environment. The default seeds are 42, 43 and 44. Append `--seeds 42` to start with one split. Each seed determines the split and the sampling seeds for memory construction, GAM search and answer generation. For example, LoCoMo runs GAM on all 1,540 questions for each seed, for a total of 4,620 baseline predictions per backbone. A complete run can take substantial GPU time.

```bash
python -m r2mem locomo
python -m r2mem hotpotqa --length 56k
python -m r2mem hotpotqa --length 224k
python -m r2mem hotpotqa --length 448k
python -m r2mem narrativeqa
```

| Dataset | Source per split | Test per split | Backbones |
|---|---:|---:|---|
| LoCoMo | 81 / 152 / 150 | 1,459 / 1,388 / 1,390 | 3B, 7B, 14B |
| HotpotQA, each length | 25 | 103 | 3B, 7B |
| NarrativeQA | 60 | 240 | 3B, 7B |
| HotpotQA, expanded, each length | 50 | 206 | 3B, 7B |
| NarrativeQA, expanded | 120 | 480 | 3B, 7B |

- **LoCoMo** uses the checkout's `locomo10.json`. Exclude category 5. The source conversation is conv-30, conv-26 or conv-47 respectively. All other conversations form the test set.
- **HotpotQA** uses the same 128 MemAgent questions with 400, 1,600 or 3,200 documents. Stratify source sampling by that seed's GAM F1 at each length, grouping perfect, zero and partial scores. Test IDs may differ across seeds, models or lengths. The nominal lengths describe the external corpus. The model context is 32,768 tokens.
- **NarrativeQA** uses the full story text from the eight test shards. Shuffle questions by seed and take the first 300 unique document–question pairs. The first 60 supply experience. A story can occur on both sides.
- **Expanded runs** use `--double` on HotpotQA and NarrativeQA. The NarrativeQA extension adds 60 source and 240 test questions. The HotpotQA extension samples 128 additional [validation questions](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) matched by type and yes/no status, then augments each original ten-document context with shuffled distractors. This is a custom extension.

[Dataset URLs and checksums](r2mem/datasets.json) pin the question files and test shards. They download into `cache/data/` on first use. The expanded HotpotQA file is pinned in [data.py](r2mem/data.py). Follow the upstream data terms. The first model run also needs access to the Qwen tokenizer, BGE-M3 and the o200k_base vocabulary.

## Stages and outputs

Use `--stage prepare` for a data check without inference. To run stages separately, use `baseline`, `learn`, `test`, then `report` with identical dataset, model and seed options. The default `all` runs the pipeline through reporting. Rerun the same command to resume. Keep one writer per output setting. Select a fresh `--output` directory when changing code, prompts or checkpoints.

- `outputs/<setting>/memory/<seed>/` contains document snapshots and indexes. GAM and R²-Mem use the same snapshot within a seed. Backbones with the same memory model can also share that seed's snapshots. LoCoMo uses one page per session. HotpotQA and NarrativeQA use 2,048-token pages with o200k_base and BGE-M3 respectively.
- `outputs/<setting>/<model>/<seed>/baseline/` holds that run's GAM results. The seed directory also holds split IDs, source digests, grades, distilled items, a frozen bank and held-out predictions. Reporting pairs results by seed, question ID and memory checkpoint. Use a new output directory for the first run after upgrading from a shared baseline. Keep these files local because they contain source material.
- `report-42-43-44.json` compares GAM and R²-Mem. LoCoMo reports F1 and BLEU-1 for Categories 1–4 followed by Overall. HotpotQA and NarrativeQA report overall F1. F1 and BLEU-1 use a 0–100 scale. Each split is question-weighted, followed by the equal-weight mean across splits. The splits overlap.
- Both methods report mean online tokens per held-out question for each scope. This includes input and output tokens from search, situation generation, answer generation and recorded generation retries. It excludes memory construction, embedding, offline grading and learning. Each prediction stores per-call usage. Incomplete usage gives `N/A` in the table and `null` in JSON for the affected mean. Avoid adding totals across overlapping splits.

| Stage | Temperature | Output token cap |
|---|---:|---:|
| Memory construction (LoCoMo / HotpotQA / NarrativeQA) | 0.3 | 256 / 128 / 112 |
| GAM search / answer | 0.3 | 2,048 / 128 |
| Evaluator | 0.3 | 4,096 |
| Learner | 0.3 | 1,024 |
| R²-Mem search / answer | 0.3 | 2,048 / 256 |

The comparison measures the complete systems, including different answer prompts and decoding settings. Rebuilding memories, changing model revisions or changing the external judge can affect scores. Tests exercise the policy with scripted model outputs, the external search loop and FAISS. They require no API credentials.
