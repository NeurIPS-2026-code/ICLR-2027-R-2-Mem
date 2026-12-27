import hashlib
import random
import re
import shutil
from collections import Counter
from urllib.request import urlopen

from .common import ROOT, read

SOURCES = {42: "conv-30", 43: "conv-26", 44: "conv-47"}
LENGTHS = {"56k": 400, "224k": 1600, "448k": 3200}
DEV = {
    "file": "data/hotpotqa/dev.parquet",
    "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
    "sha256": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(folder, entry):
    path = folder / entry["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        with urlopen(entry["url"], timeout=180) as src, temp.open("wb") as out:
            shutil.copyfileobj(src, out)
        if checksum(temp) != entry["sha256"]:
            raise ValueError(f"Invalid download {path.name}")
        temp.replace(path)
    elif checksum(path) != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def locomo(path):
    rows, docs = {}, {}
    for sample in read(path):
        sid = sample["sample_id"]
        docs[sid] = sample
        for i, x in enumerate(sample["qa"], 1):
            if x["category"] in (1, 2, 3, 4):
                rows[f"{sid}:q{i}"] = {
                    "sid": sid,
                    "question": x["question"],
                    "gold": [str(x["answer"])],
                    "category": x["category"],
                }
    if len(rows) != 1540 or len(docs) != 10:
        raise ValueError("Expected ten LoCoMo conversations and 1540 questions")
    return rows, docs


def normalized(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def narrative(files):
    import pyarrow.parquet as pq

    rows, docs = {}, {}
    for path in sorted(files):
        for batch in pq.ParquetFile(path).iter_batches(
            32, columns=["document", "question", "answers"]
        ):
            for x in batch.to_pylist():
                doc = x["document"]
                sid = doc["id"]
                docs.setdefault(sid, doc["text"])
                rows[f"narrativeqa-{sid}-{len(rows)}"] = {
                    "sid": sid,
                    "question": x["question"]["text"],
                    "gold": [a["text"] for a in x["answers"]],
                }
    if len(rows) != 10557 or len(docs) != 355:
        raise ValueError("Unexpected NarrativeQA test shards")
    return rows, docs


def expand(original, dev, count):
    def group(x):
        return x["type"], x["answer"].strip().casefold() in ("yes", "no")

    need = Counter(group(dev[x["index"]]) for x in original)
    seen = {normalized(x["input"]) for x in original}
    corpus = {}
    for x in dev:
        c = x["context"]
        for title, sents in zip(c["title"], c["sentences"]):
            if title and "".join(sents).strip():
                corpus.setdefault(title, "".join(sents))
    titles = sorted(corpus)
    order = list(range(len(dev)))
    random.Random(20261227).shuffle(order)
    for i in order:
        x = dev[i]
        q, g, c = normalized(x["question"]), group(x), x["context"]
        if not q or q in seen or not need[g] or len(set(c["title"])) != 10:
            continue
        if not set(x["supporting_facts"]["title"]) <= set(c["title"]):
            continue
        seen.add(q)
        need[g] -= 1
        pars = dict(zip(c["title"], map("".join, c["sentences"])))
        rng = random.Random(f"qa5-v1:{i}")
        for title in rng.sample(titles, 3210):
            if len(pars) == count:
                break
            pars.setdefault(title, corpus[title])
        items = list(pars.items())
        rng.shuffle(items)
        text = "\n\n".join(f"Document {j}:\n{k}\n{v}" for j, (k, v) in enumerate(items, 1))
        yield {"index": i, "input": x["question"], "answers": [x["answer"]], "context": text}
        if not any(need.values()):
            return
    raise ValueError("Incomplete distractor sample")


def load(args):
    if args.dataset == "locomo":
        path = args.gam_root / "data/locomo/locomo10.json"
        if checksum(path) != "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4":
            raise ValueError("Unexpected LoCoMo data")
        return locomo(path)
    files = read(ROOT / "datasets.json")
    if args.dataset == "narrativeqa":
        return narrative([fetch(args.cache, x) for x in files if "narrativeqa/" in x["file"]])
    count = LENGTHS[args.length]
    entry = next(x for x in files if x["file"].endswith(f"eval_{count}.json"))
    samples = read(fetch(args.cache, entry))
    if args.double:
        import pyarrow.parquet as pq

        samples += list(expand(samples, pq.read_table(fetch(args.cache, DEV)).to_pylist(), count))
    rows, docs = {}, {}
    for x in samples:
        sid = "hotpotqa-" + str(x["index"])
        rows[sid] = {"sid": sid, "question": x["input"], "gold": x["answers"]}
        docs[sid] = x["context"]
    if len(rows) != (256 if args.double else 128):
        raise ValueError("Wrong HotpotQA sample size")
    return rows, docs


def split(dataset, rows, seed, double=False, scores=None):
    rng = random.Random(seed)
    ids = list(rows)
    if dataset == "locomo":
        source = [q for q in ids if rows[q]["sid"] == SOURCES[seed]]
    elif dataset == "narrativeqa":
        rng.shuffle(ids)
        unique = {}
        for q in ids:
            unique.setdefault((rows[q]["sid"], normalized(rows[q]["question"])), q)
            if len(unique) == (600 if double else 300):
                break
        ids = list(unique.values())
        source = ids[:60] + ids[300:360]
    else:
        bins = [[], [], []]
        for q in ids:
            f = scores[q]
            if not 0 <= f <= 100:
                raise ValueError("Invalid baseline F1")
            bins[0 if f == 100 else 1 if f == 0 else 2].append(q)
        count = 50 if double else 25
        sizes = [len(b) * count // len(ids) for b in bins]
        sizes[sizes.index(max(sizes))] += count - sum(sizes)
        source = [q for b, n in zip(bins, sizes) for q in rng.sample(b, n)]
        rng.shuffle(source)
    chosen = set(source)
    test = [q for q in ids if q not in chosen]
    expected = {
        "locomo": {42: (81, 1459), 43: (152, 1388), 44: (150, 1390)}[seed],
        "hotpotqa": (50, 206) if double else (25, 103),
        "narrativeqa": (120, 480) if double else (60, 240),
    }[dataset]
    if (
        len(chosen) != len(source)
        or (len(source), len(test)) != expected
        or chosen.intersection(test)
    ):
        raise ValueError("Invalid source/test split")
    return {"source": source, "test": test}
