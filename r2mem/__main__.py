import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import data, learning
from .bank import Bank, collect
from .client import endpoint
from .common import ROOT, TEMPERATURE, freeze, read, write
from .gam_adapter import GAM_ROOT, Documents
from .report import report


def build_bank(folder, rows, ids, seed, judge, model, workers, judge_temperature=TEMPERATURE):
    def process(q):
        row = rows[q]
        src = read(folder / "baseline" / f"{q}.json")
        if src["qid"] != q or src["seed"] != seed or not src["pred"].strip():
            raise ValueError(f"Unexpected source {q}")
        trace = src["trace"]
        path = folder / "grades" / f"{q}.json"
        if not path.exists():
            messages = learning.evaluation_messages(
                row["question"], row["gold"], src["pred"], trace
            )
            write(path, learning.evaluate(judge, messages, len(trace), judge_temperature))
        grades = read(path)["results"]
        dest = folder / "items" / f"{q}.json"
        if not dest.exists():
            write(dest, learning.learn(model, seed, q, row["question"], trace, grades))
        return read(dest)

    with ThreadPoolExecutor(workers) as pool:
        records = collect((x for group in pool.map(process, ids) for x in group), set(ids))
    freeze(folder / "bank.json", records)
    print(seed, {m: len(v) for m, v in records.items()}, flush=True)
    return records


def run(args):
    seeds = args.seeds
    name = args.dataset + ("-" + args.length if args.dataset == "hotpotqa" else "")
    if args.double:
        name += "-double"
    shared = args.output / name
    root = shared / args.model.split("/")[-1]
    if args.stage == "report":
        rows = read(shared / "questions.json")
        if args.dataset == "hotpotqa":
            for seed in seeds:
                split = read(root / str(seed) / "split.json")
                if split != data.split(args.dataset, rows, seed, args.double):
                    raise ValueError(
                        f"HotpotQA seed {seed} uses a different split. Use a fresh --output directory."
                    )
        return report(root, rows, seeds)
    rows, docs = data.load(args)
    freeze(shared / "questions.json", rows)
    freeze(
        shared / "memory_config.json",
        {
            "memory_model": args.memory_model,
            "embedding": args.embedding,
            "temperature": TEMPERATURE,
        },
    )
    files = (
        sorted(ROOT.glob("*.py"))
        + sorted((ROOT / "prompts").glob("*.txt"))
        + [ROOT / "prompts/learner_roles.json", ROOT / "datasets.json"]
    )
    freeze(
        root / "config.json",
        {
            "model": args.model,
            "tokenizer": args.tokenizer or args.model,
            "judge": args.judge,
            "judge_temperature": args.judge_temperature,
            "temperature": TEMPERATURE,
            "files": {f.name: data.checksum(f) for f in files},
        },
    )
    if args.stage == "test" and any(not (root / str(s) / "bank.json").is_file() for s in seeds):
        raise FileNotFoundError("Run the learn stage for every selected seed first")
    selected = {}
    for seed in seeds:
        selected[seed] = data.split(args.dataset, rows, seed, args.double)
        freeze(root / str(seed) / "split.json", selected[seed])
    runtime = None
    if args.stage in ("all", "baseline", "test"):
        runtime = Documents(args, docs, shared / "memory")
    for seed in seeds:
        folder = root / str(seed)
        baseline = folder / "baseline"
        split = selected[seed]
        ids = sorted(split["source"] + split["test"])
        if args.stage == "prepare":
            n_docs = len({rows[q]["sid"] for q in ids})
            print(f"{name} | seed {seed} | {len(ids)} questions | {n_docs} documents")
            continue
        if args.stage in ("all", "baseline"):
            runtime.run(rows, ids, baseline, seed)
        for q in ids:
            v = read(baseline / f"{q}.json")
            if v["qid"] != q or v["seed"] != seed or not v["pred"].strip() or not v["trace"]:
                raise ValueError(f"Invalid baseline for seed {seed}, question {q}")
        sources = selected[seed]["source"]
        freeze(
            folder / "sources.json",
            {q: data.checksum(baseline / f"{q}.json") for q in sources},
        )
    if args.stage in ("prepare", "baseline"):
        return
    if args.stage in ("all", "learn"):
        judge = None
        model = runtime.model if runtime else endpoint(args.model, args.url)
        for seed in seeds:
            folder = root / str(seed)
            if not (folder / "bank.json").exists():
                if judge is None:
                    judge = endpoint(args.judge)
                build_bank(
                    folder,
                    rows,
                    selected[seed]["source"],
                    seed,
                    judge,
                    model,
                    args.workers,
                    args.judge_temperature,
                )
            freeze(folder / "bank.sha.json", {"sha256": data.checksum(folder / "bank.json")})
    if args.stage == "learn":
        return
    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer(args.embedding, device="cpu")
    enc.max_seq_length = 512
    for seed in seeds:
        folder = root / str(seed)
        records = read(folder / "bank.json")
        freeze(folder / "bank.sha.json", {"sha256": data.checksum(folder / "bank.json")})
        verified = collect(
            [r for items in records.values() for r in items], set(selected[seed]["source"])
        )
        if verified != records:
            raise ValueError("Mismatched module index")
        bank = Bank(enc, records)
        runtime.run(rows, selected[seed]["test"], folder / "predictions", seed, bank)
    report(root, rows, seeds)


def main():
    cli = argparse.ArgumentParser(prog="python -m r2mem")
    cli.add_argument("dataset", choices=["locomo", "hotpotqa", "narrativeqa"])
    cli.add_argument(
        "--stage", choices=["prepare", "baseline", "learn", "test", "report", "all"], default="all"
    )
    cli.add_argument("--gam-root", type=Path, default=GAM_ROOT)
    cli.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    cli.add_argument("--url", default="http://127.0.0.1:8000/v1")
    cli.add_argument("--memory-model", default="Qwen/Qwen2.5-7B-Instruct")
    cli.add_argument("--memory-url")
    cli.add_argument("--tokenizer")
    cli.add_argument("--embedding", default="BAAI/bge-m3")
    cli.add_argument("--judge", default="gpt-4o")
    cli.add_argument(
        "--judge-temperature",
        type=float,
        default=TEMPERATURE,
        help="Sampling temperature for offline evaluation (default: %(default)s)",
    )
    cli.add_argument(
        "--seeds", nargs="+", type=int, choices=list(data.SOURCES), default=list(data.SOURCES)
    )
    cli.add_argument("--length", choices=list(data.LENGTHS))
    cli.add_argument("--double", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    args = cli.parse_args()
    if args.dataset == "locomo" and args.double:
        cli.error("--double applies to HotpotQA and NarrativeQA")
    if args.length and args.dataset != "hotpotqa":
        cli.error("--length applies to HotpotQA")
    args.length = args.length or "56k"
    if args.workers < 1 or len(args.seeds) != len(set(args.seeds)):
        cli.error("Use positive workers and distinct seeds")
    if not args.model.split("/")[-1] or args.model.split("/")[-1] in (".", "..", "memory"):
        cli.error("Invalid model identifier")
    run(args)


if __name__ == "__main__":
    main()
