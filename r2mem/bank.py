from threading import Lock

from .common import MODULES


def collect(items, source):
    bank = {m: [] for m in MODULES}
    seen = set()
    for row in items:
        key = row["qid"], row["step"], row["module"]
        if row["qid"] not in source or key in seen:
            raise ValueError(f"Unexpected source or duplicate experience {key}")
        seen.add(key)
        bank[row["module"]].append(row)
    for module, records in bank.items():
        if len(records) < 3 or len({r["qid"] for r in records}) < 2:
            raise ValueError(f"Insufficient {module} experience")
    return bank


class Bank:
    def __init__(self, encoder, records):
        import faiss

        self.encoder = encoder
        self.lock = Lock()
        self.records = records
        self.index = {}
        for module in MODULES:
            keys = [f"({x['situation']}){x['condition']}" for x in records[module]]
            vectors = self.encode(keys)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.index[module] = index

    def encode(self, texts):
        with self.lock:
            return self.encoder.encode(
                texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
            ).astype("float32")

    def retrieve(self, module, situation, condition):
        index = self.index[module]
        query = self.encode([f"({situation}){condition}"])
        scores, ids = index.search(query, index.ntotal)
        hits = [(int(i), float(s)) for i, s in zip(ids[0][:3], scores[0][:3])]
        rules = [self.records[module][i]["experience"] for i, _ in hits]
        return "\n".join(f"({n})experience:{rule}\n\n" for n, rule in enumerate(rules, 1)), hits
