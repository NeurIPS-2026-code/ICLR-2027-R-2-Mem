import warnings
from statistics import mean

from .common import read, write

METHODS = {"gam": "GAM", "r2mem": "R²-Mem"}
METRICS = {"f1": "F1", "bleu1": "BLEU-1", "tokens": "tokens/query"}


def online_tokens(record):
    counts = []
    for call in record.get("calls") or []:
        if not isinstance(call, dict) or call.get("role") not in ("research", "answer"):
            continue
        count = call.get("total_tokens")
        if type(count) is not int or count < 0:
            parts = (call.get("prompt_tokens"), call.get("completion_tokens"))
            if not all(type(n) is int and n >= 0 for n in parts):
                continue
            count = sum(parts)
        counts.append(count)
    return sum(counts) if counts else None


def available_mean(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def format_summary(summary):
    columns = [
        (metric, method, f"{name} {label}")
        for metric, label in METRICS.items()
        if metric in summary["overall"]
        for method, name in METHODS.items()
    ]
    header = ["Scope"] + [title for _, _, title in columns]
    rows = []
    for scope, results in summary.items():
        label = scope.replace("_", " ").capitalize()
        values = [results[k][m]["mean"] for k, m, _ in columns]
        rows.append([label] + ["N/A" if x is None else f"{x:.3f}" for x in values])
    widths = [max(map(len, col)) for col in zip(header, *rows)]
    return "\n".join(
        "  ".join(
            cell.rjust(w) if i else cell.ljust(w) for i, (cell, w) in enumerate(zip(row, widths))
        )
        for row in [header, *rows]
    )


def report(root, rows, seeds):
    groups = {}
    metrics = ["f1", "tokens"]
    if any("category" in r for r in rows.values()):
        groups.update({f"category_{i}": i for i in range(1, 5)})
        metrics = list(METRICS)
    groups["overall"] = None
    scores = {}
    for seed in seeds:
        folder = root / str(seed)
        split = read(folder / "split.json")
        source, ids = split["source"], split["test"]
        if not source or not ids or len(set(source + ids)) != len(source) + len(ids):
            raise ValueError("Empty, overlapping or duplicate source/test IDs")
        if not set(source + ids) <= rows.keys():
            raise ValueError("Unknown question IDs")
        pairs = {}
        for q in ids:
            try:
                a = read(folder / "baseline" / f"{q}.json")
                b = read(folder / "predictions" / f"{q}.json")
            except FileNotFoundError as error:
                warnings.warn(f"Seed {seed} skipped {q}, missing {error.filename}")
                continue
            if (
                a["qid"] != q
                or b["qid"] != q
                or a["checkpoint"] != b["checkpoint"]
                or a["seed"] != seed
                or b["seed"] != seed
            ):
                raise ValueError(f"Unpaired result for seed {seed}, question {q}")
            if any(r.get(k) is None for r in (a, b) for k in metrics if k != "tokens"):
                warnings.warn(f"Seed {seed} skipped {q}, missing answer score")
                continue
            for result in (a, b):
                result["tokens"] = online_tokens(result)
            pairs[q] = a, b
        scores[seed] = {}
        for scope, category in groups.items():
            selected = [
                pair
                for q, pair in pairs.items()
                if category is None or rows[q]["category"] == category
            ]
            values = {"n": len(selected)}
            for k in metrics:
                values[k] = {
                    "gam": available_mean(a[k] for a, b in selected),
                    "r2mem": available_mean(b[k] for a, b in selected),
                }
            scores[seed][scope] = values
    summary = {}
    for scope in groups:
        summary[scope] = {}
        for k in metrics:
            stats = {
                method: {"mean": available_mean(scores[s][scope][k][method] for s in seeds)}
                for method in METHODS
            }
            summary[scope][k] = stats
    print(format_summary(summary))
    write(
        root / ("report-" + "-".join(map(str, seeds)) + ".json"),
        {"splits": scores, "summary": summary},
    )
