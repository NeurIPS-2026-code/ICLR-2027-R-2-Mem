# 🧠 R²-Mem: Reflective Experience for Memory Search

## 📄 Abstract

A correct answer can hide unnecessary searches. A failed search can still contain a useful plan. **R²-Mem** learns from individual decisions in a memory search trajectory. A **Rubric-guided Evaluator** scores each planning and reflection step and explains what worked or went wrong. A **self-Reflection Learner** turns this feedback into reusable rules. At inference time, the agent retrieves relevant rules to decide what to search for and when to stop, without updating model parameters.

On LoCoMo with Qwen2.5-3B, the paper reports a **22.9% relative F1 gain** over GAM, **12.9% fewer online tokens**, and **20.2% fewer search iterations**.

## Framework Overview

![R²-Mem builds separate planning and reflection experience banks offline and retrieves relevant rules during search.](assets/pipeline.png)

- **Offline.** The evaluator reads the full GAM trajectory, prediction, and reference answer for each source question. It scores Planning and Reflection separately on four criteria, each from 0 to 3. The learner extracts practices to repeat from steps scoring 10–12 and corrective IF–THEN rules from steps scoring 0–5.
- **Online.** For Planning, the agent describes the information needed by the current query. For Reflection, it assesses the evidence in temporary memory against the original question. BGE-M3 encodes each situation together with its input. The agent retrieves the top three rules from the corresponding bank. Both banks stay fixed during testing.

## Project Structure

```text
R²-Mem/
├── r2mem/
│   ├── __main__.py      # Run the pipeline or individual stages
│   ├── data.py          # Load datasets and build splits
│   ├── gam_adapter.py   # Interface to the official GAM research package
│   ├── learning.py      # Evaluate steps and distill experience
│   ├── bank.py          # Index and retrieve experience
│   ├── agent.py         # Plan, retrieve, integrate, and reflect
│   ├── prompts/         # Evaluator, learner, and search prompts
│   └── report.py        # Compare GAM and R²-Mem
├── tests/
└── requirements.txt
```

## Environment Setup

Use Linux, Python 3.12, and JDK 21. Set `JAVA_HOME` and add `$JAVA_HOME/bin` to `PATH`.

For the GAM baseline, use the [original authors’ research code](https://github.com/VectorSpaceLab/general-agentic-memory/tree/565db2cc2518d377e44389b82aecf3cc129d5fe5/research). R²-Mem imports it from a separate checkout. Run the following commands from the R²-Mem repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

git clone https://github.com/VectorSpaceLab/general-agentic-memory.git ../general-agentic-memory
git -C ../general-agentic-memory checkout --detach 565db2cc2518d377e44389b82aecf3cc129d5fe5

python -m r2mem locomo --stage prepare
```

For an existing checkout, pass `--gam-root /path/to/general-agentic-memory/research` when collecting trajectories or running inference.

### Launch vLLM

In a separate GPU environment, start a vLLM server with support for `structured_outputs`.

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 \
  --dtype float16 --max-model-len 32768 --generation-config vllm \
  --enable-prefix-caching --enforce-eager
```

## 🚀 Quick Start

Run these steps in the client environment for one LoCoMo split. Seed 42 uses **conv-30** to build experience and the other nine conversations for testing.

### Step 1 · Collect trajectories from the official GAM implementation

```bash
python -m r2mem locomo --seeds 42 --stage baseline
```

The adapter calls GAM’s `MemoryAgent` and `ResearchAgent` and saves each trajectory and prediction.

### Step 2 · Build the experience banks

Set `OPENAI_API_KEY` in the client environment. This step sends the 81 source trajectories and their reference answers to GPT-4o for evaluation and incurs API charges. The local Qwen model distills the feedback into planning and reflection rules.

```bash
python -m r2mem locomo --seeds 42 --stage learn
```

### Step 3 · Run R²-Mem

```bash
python -m r2mem locomo --seeds 42 --stage test
```

R²-Mem answers the 1,459 held-out questions using the same memory snapshot as GAM. It can search for up to three rounds. The agent never sees the test reference answers.

### Step 4 · Compare results

```bash
python -m r2mem locomo --seeds 42 --stage report
```

Open `outputs/locomo/Qwen2.5-7B-Instruct/report-42.json` for the four question categories and overall results.

## Reproduce the Three Benchmarks

Run each command separately for the full pipeline. GAM runs independently for seeds 42, 43, and 44. Each seed builds its own experience banks from its own GAM trajectories. Rerun a command to resume.

```bash
python -m r2mem locomo
python -m r2mem hotpotqa --length 56k
python -m r2mem hotpotqa --length 224k
python -m r2mem hotpotqa --length 448k
python -m r2mem narrativeqa
```

| Dataset | Experience source | Source questions | Test questions |
|---|---|---:|---:|
| LoCoMo · 42 | conv-30 | 81 | 1,459 |
| LoCoMo · 43 | conv-26 | 152 | 1,388 |
| LoCoMo · 44 | conv-47 | 150 | 1,390 |
| HotpotQA · each length | Stratified by GAM F1 | 25 | 103 |
| NarrativeQA | First 60 of 300 shuffled, unique document–question pairs | 60 | 240 |

All three datasets download automatically on first use. LoCoMo excludes Category 5. The HotpotQA lengths describe the searchable corpus.

**Qwen2.5-3B example.** Keep the 7B server on port 8000 for memory construction. Launch a second server using the same vLLM command with `Qwen/Qwen2.5-3B-Instruct` and port `8001`, then run

```bash
python -m r2mem locomo --model Qwen/Qwen2.5-3B-Instruct \
  --url http://127.0.0.1:8001/v1 --memory-url http://127.0.0.1:8000/v1
```

### Results

Each `report-42-43-44.json` gives the mean of the three per-seed results. Within a seed, every test question has equal weight. We report F1 and BLEU-1 on LoCoMo, F1 on HotpotQA and NarrativeQA, and mean online tokens per question on all three benchmarks.

The report warns about missing results and counts only paired questions. Token averages use recorded calls and omit questions with no usage data. Missing calls can understate token consumption.

## Acknowledgements

We thank the [GAM authors](https://github.com/VectorSpaceLab/general-agentic-memory) for releasing their memory search framework, retrieval tools, and evaluation scripts.
