import copy
import importlib
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Lock

from .client import Generator, endpoint
from .common import TEMPERATURE, prompt, read, write
from .data import checksum

GAM_ROOT = Path("../general-agentic-memory/research")
AGENT_SHA = "48e7e2b2be41fbc4f84ff6971a16a6a599804090b94e0da3bcb91436a7da082d"


def connect(root, dataset):
    root = root.resolve()
    agent = root / "gam_research/agents/research_agent.py"
    if not agent.is_file():
        raise FileNotFoundError(
            "Set --gam-root to the official GAM research/ directory (see README.md)"
        )
    if checksum(agent) != AGENT_SHA:
        raise ValueError("Use the official GAM revision in README.md")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import gam_research

    evaluation = importlib.import_module(f"eval.{dataset}_test")
    if not (root / "gam_research/__init__.py").samefile(gam_research.__file__) or not (
        root / "eval" / f"{dataset}_test.py"
    ).samefile(evaluation.__file__):
        raise ImportError("GAM and its evaluation scripts must come from --gam-root")
    return gam_research, evaluation


class CheckedTool:
    def __init__(self, tool, lock):
        self.tool, self.lock = tool, lock
        self.failed = False

    def search(self, *args, **kwargs):
        with self.lock:
            try:
                return self.tool.search(*args, **kwargs)
            except Exception:
                self.failed = True
                raise


class Documents:
    def __init__(self, args, docs, base):
        self.args, self.docs, self.base = args, docs, base
        self.gam, self.eval = connect(args.gam_root, args.dataset)
        if self.gam.DenseRetriever is None:
            raise ImportError("Install FlagEmbedding and faiss-cpu for dense retrieval")
        from transformers import AutoTokenizer

        self.model = endpoint(args.model, args.url)
        self.memory_model = endpoint(args.memory_model, args.memory_url or args.url)
        self.tokenizer = (
            None
            if args.dataset == "locomo"
            else AutoTokenizer.from_pretrained(args.tokenizer or args.model)
        )
        self.splitter = (
            AutoTokenizer.from_pretrained(args.embedding) if args.dataset == "narrativeqa" else None
        )
        self.dense = self.gam.DenseRetriever(
            vars(
                self.gam.DenseRetrieverConfig(
                    model_name=args.embedding, devices=["cpu"], index_dir=str(base)
                )
            )
        )
        self.lock = Lock()

    def chunks(self, sid):
        doc = self.docs[sid]
        if self.args.dataset == "locomo":
            return self.eval.build_session_chunks_for_sample(doc)
        if self.splitter is None:
            import tiktoken

            enc = tiktoken.get_encoding("o200k_base")
            tokens = enc.encode(doc, disallowed_special=())
        else:
            enc = self.splitter
            tokens = enc.encode(doc, add_special_tokens=False)
        return self.eval._smart_split_by_tokens(doc, tokens, 2048, enc)

    def prepare(self, sid, seed):
        import numpy as np
        from gam_research.retriever.dense_retriever import _build_faiss_index
        from pyserini.search.lucene import LuceneSearcher

        g = self.gam
        folder = self.base / str(seed) / sid
        snapshot = folder / "memory.json"
        memory, pages = g.InMemoryMemoryStore(), g.InMemoryPageStore()
        partial = folder / "partial.json"
        if snapshot.exists() or partial.exists():
            state = read(snapshot if snapshot.exists() else partial)
            if state["seed"] != seed:
                raise ValueError(f"Wrong memory seed for {sid}")
            memory.save(g.MemoryState(**state["memory"]))
            pages.save([g.Page(**p) for p in state["pages"]])
        if not snapshot.exists():
            if self.args.memory_model != self.args.model and not self.args.memory_url:
                raise ValueError("Point --memory-url to the shared 7B service")
            limit = {"locomo": 256, "hotpotqa": 128, "narrativeqa": 112}[self.args.dataset]
            gen = Generator(
                self.memory_model, TEMPERATURE, limit, seed=seed, qid=sid, role="memory"
            )
            agent = g.MemoryAgent(memory_store=memory, page_store=pages, generator=gen)
            chunks = self.chunks(sid)
            if not chunks:
                raise ValueError(f"Empty document {sid}")
            start = len(pages.load())
            gen.count = start
            if start > len(chunks):
                raise ValueError("Unexpected memory snapshot size")
            for j, chunk in enumerate(chunks[start:], start + 1):
                agent.memorize(chunk)
                if gen.errors or len(pages.load()) != j:
                    raise RuntimeError(f"Memory creation failed for {sid}")
                if j % 10 == 0 or j == len(chunks):
                    write(
                        partial,
                        {
                            "seed": seed,
                            "memory": memory.load().model_dump(),
                            "pages": [p.model_dump() for p in pages.load()],
                        },
                    )
            partial.replace(snapshot)
        digest = checksum(snapshot)
        vector = copy.copy(self.dense)
        vector.config = dict(vector.config, index_dir=str(folder / "dense"))
        keyword = g.BM25Retriever({"index_dir": str(folder / "bm25"), "threads": 1})
        page = g.IndexRetriever({"index_dir": str(folder / "pages")})
        page.page_store = pages
        marker = folder / "index.json"
        if not marker.exists():
            with self.lock:
                vector.build(pages)
            keyword.build(pages)
            write(marker, {"memory": digest})
        else:
            if read(marker)["memory"] != digest:
                raise ValueError("Memory and index disagree")
            vector.pages = keyword.pages = pages.load()
            vector.doc_emb = np.load(folder / "dense/doc_emb.npy", allow_pickle=False)
            if len(vector.doc_emb) != len(vector.pages):
                raise ValueError("Missing dense pages")
            vector.index = _build_faiss_index(vector.doc_emb)
            keyword.searcher = LuceneSearcher(str(folder / "bm25/index"))
        return memory, pages, {"vector": vector, "keyword": keyword, "page_index": page}, digest

    def predict(self, qid, row, context, seed, bank):
        from .agent import R2Mem

        memory, pages, tools, digest = context
        wrapped = {k: CheckedTool(v, self.lock) for k, v in tools.items()}
        question = row["question"]
        reader = Generator(self.model, TEMPERATURE, 2048, self.tokenizer, seed, qid)
        answer = Generator(
            self.model, TEMPERATURE, 128 if bank is None else 256, None, seed, qid, "answer"
        )
        args = {"memory_store": memory, "page_store": pages, "generator": reader, "max_iters": 3}
        if bank is None:
            agent = self.gam.ResearchAgent(**args)
        else:
            tokenizer = self.tokenizer if self.args.dataset == "hotpotqa" else None
            agent = R2Mem(**args, bank=bank, page_tokenizer=tokenizer)
        agent.retrievers = wrapped
        result = agent.research(question)
        trace = result.raw_memory["iterations"]
        if reader.errors or any(t.failed for t in wrapped.values()) or not 1 <= len(trace) <= 3:
            raise RuntimeError(f"Search failed for {qid}")
        if bank is None and self.args.dataset == "locomo":
            pred = self.eval.answer_with_summary(
                row["category"], result.integrated_memory, question, answer
            )
        else:
            text = (
                self.eval.make_prompt(result.integrated_memory, question)
                if bank is None
                else prompt("answer").format(summary=result.integrated_memory, question=question)
            )
            pred = answer.generate_single(text)["text"].strip()
        if not pred:
            raise ValueError(f"Empty answer for {qid}")
        if self.args.dataset == "locomo":
            scores = {
                "f1": 100 * self.eval.f1_score(pred, row["gold"][0]),
                "bleu1": 100 * self.eval.bleu1_score(pred, row["gold"][0]),
            }
        else:
            scores = {"f1": 100 * self.eval._calculate_f1(pred, row["gold"])}
        return dict(
            qid=qid,
            seed=seed,
            pred=pred,
            checkpoint=digest,
            trace=trace,
            routing=agent.routing if bank is not None else [],
            calls=reader.calls + answer.calls,
            page_counts=agent.page_counts if bank is not None else [],
            clipped_calls=reader.clips,
            **scores,
        )

    def run(self, rows, ids, out, seed, bank=None):
        pending = defaultdict(list)
        for q in ids:
            if not (out / f"{q}.json").exists():
                pending[rows[q]["sid"]].append(q)

        def process(sid):
            context = self.prepare(sid, seed)
            for q in pending[sid]:
                write(out / f"{q}.json", self.predict(q, rows[q], context, seed, bank))

        with (
            open(os.devnull, "w") as quiet,
            redirect_stdout(quiet),
            ThreadPoolExecutor(self.args.workers) as pool,
        ):
            for i, _ in enumerate(pool.map(process, pending), 1):
                print(
                    f"seed {seed} {out.name} documents {i}/{len(pending)}",
                    file=sys.stderr,
                    flush=True,
                )
