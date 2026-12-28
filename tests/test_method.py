import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from r2mem import data, learning
from r2mem.bank import Bank, collect
from r2mem.client import Generator, endpoint
from r2mem.common import read, seed_for, write
from r2mem.gam_adapter import GAM_ROOT, Documents, connect
from r2mem.report import online_tokens, report

ROOT = Path(os.environ.get("GAM_ROOT", GAM_ROOT))
PLAN = {
    "info_needs": ["owner"],
    "tools": ["page_index"],
    "page_index": [0],
    "keyword_collection": [],
    "vector_queries": [],
}
TRACE = [
    {
        "step": 0,
        "plan": PLAN,
        "temp_memory": {"content": "one clue", "sources": ["0"]},
        "decision": {"enough": False, "new_request": "next clue"},
    },
    {
        "step": 1,
        "plan": PLAN,
        "temp_memory": {"content": "two clues", "sources": ["0"]},
        "decision": {"enough": True, "new_request": None},
    },
]


class Encoder:
    def encode(self, texts, **kwargs):
        return np.array([[1.0, 0] if "owner" in t else [0, 1.0] for t in texts])


class Stub:
    def __init__(self, *replies):
        self.queue = iter(replies)
        self.requests = []

    def __call__(self, messages, **params):
        self.requests.append((messages, params))
        value = next(self.queue)
        text = value if isinstance(value, str) else json.dumps(value)
        obj = {
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 10},
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
            model="mock",
            model_dump=lambda: obj,
        )


def grades():
    return [
        dict(
            module=k,
            step=i,
            rubrics={f"criterion {d}": score for d in range(4)},
            **{"reason and advice": "verify the link"},
        )
        for i, score in enumerate([3, 1])
        for k in learning.MODULES
    ]


class Protocol(unittest.TestCase):
    def test_judge_temperature(self):
        judge = Stub({"results": grades()}, {"results": grades()})
        with patch("openai.OpenAI") as client, patch("httpx.Client"):
            client.return_value.chat.completions.create = judge
            call = endpoint("gpt-4o", "http://localhost")
            learning.evaluate(call, [], 2)
            learning.evaluate(call, [], 2, temperature=0.2)
        self.assertEqual([p["temperature"] for _, p in judge.requests], [0.3, 0.2])

    def test_reflection_parity(self):
        g, _ = connect(ROOT, "locomo")
        from r2mem.agent import R2Mem

        bank = SimpleNamespace(retrieve=lambda *args: ("rule", []))
        pages = g.InMemoryPageStore()
        pages.add(g.Page(header="page", content="the passage"))
        index = g.IndexRetriever({})
        index.page_store = pages
        situation = {"situation": "owner"}
        cases = [
            ([{"enough": True}], 1, True),
            ([{"enough": False}, {"new_requests": ["next"]}], 3, False),
            (["invalid JSON"], 3, False),
            ([{"enough": False}, "invalid JSON"], 3, False),
        ]
        for replies, rounds, enough in cases:
            traces = []
            for cls in (g.ResearchAgent, R2Mem):
                step = [PLAN, TRACE[0]["temp_memory"], *replies]
                kwargs = {}
                if cls is R2Mem:
                    step = [situation, *step[:2], situation, *replies]
                    kwargs["bank"] = bank
                model = Stub(*(step * rounds))
                agent = cls(
                    page_store=pages,
                    generator=Generator(model, 0.3, 2048),
                    max_iters=3,
                    **kwargs,
                )
                agent.retrievers = {"page_index": index}
                with self.subTest(agent=cls.__name__, replies=replies), redirect_stdout(StringIO()):
                    trace = agent.research("who").raw_memory["iterations"]
                    traces.append([t["decision"] for t in trace])
                    self.assertEqual(agent.generator.errors, [])
                    self.assertEqual(len(trace), rounds)
                    self.assertEqual(len(model.requests), rounds * len(step))
                    self.assertTrue(all(t["decision"]["enough"] == enough for t in trace))
            self.assertEqual(len(traces), 2)
            self.assertEqual(traces[0], traces[1])

    def test_long_context(self):
        connect(ROOT, "hotpotqa")
        from r2mem.agent import fit_pages

        tok = SimpleNamespace(
            apply_chat_template=lambda messages, **kw: messages[0]["content"],
            encode=lambda text, **kw: list(text),
            decode=lambda ids: "".join(ids),
        )
        hits = [
            SimpleNamespace(source="vector", page_id=str(i), snippet=c * 12000)
            for i, c in enumerate("abc")
        ]
        n, text = fit_pages(hits, "{question} {result} {evidence_context}", "q", "", tok)
        self.assertEqual(n, 2)
        self.assertTrue(text.endswith("b" * 12000))
        model = Stub("ok")
        reader = Generator(model, 0.3, 2048, tok)
        reader.generate_single("start" + "a" * 32000 + "end")
        sent = model.requests[0][0][0]["content"]
        self.assertTrue(sent.startswith("start") and sent.endswith("end"))
        self.assertLess(len(sent), 30100)

    def test_locomo(self):
        cache = Path(os.environ.get("R2MEM_CACHE", "cache"))
        rows, docs = data.load(SimpleNamespace(dataset="locomo", cache=cache))
        self.assertEqual(len(docs), 10)
        for s, conv in data.SOURCES.items():
            parts = data.split("locomo", rows, s)
            self.assertEqual({rows[q]["sid"] for q in parts["source"]}, {conv})
            self.assertNotIn(conv, {rows[q]["sid"] for q in parts["test"]})

    def test_other_splits(self):
        for double in (False, True):
            rows = {i: {"sid": "doc", "question": str(i)} for i in range(700)}
            p = data.split("narrativeqa", rows, 42, double)
            self.assertEqual(len(p["source"]), 120 if double else 60)

    def test_hotpotqa_split_by_id(self):
        for double in (False, True):
            ids = [f"hotpotqa-{i}" for i in range(256 if double else 128)]
            changed = {q: {"gold": ["changed"], "f1": 100} for q in reversed(ids)}
            sources = set()
            for seed in (42, 43, 44):
                split = data.split("hotpotqa", ids, seed, double)
                self.assertEqual(split, data.split("hotpotqa", changed, seed, double))
                self.assertEqual(len(split["source"]), 50 if double else 25)
                self.assertEqual(len(split["test"]), 206 if double else 103)
                self.assertCountEqual(split["source"] + split["test"], ids)
                sources.add(frozenset(split["source"]))
            self.assertEqual(len(sources), 3)

    def test_hotpotqa_expansion_ignores_labels(self):
        original = [{"index": 0, "input": "original question"}]
        dev = [
            {
                "question": f"query {i}",
                "answer": "yes",
                "context": {
                    "title": [f"title-{i}-{j}" for j in range(10)],
                    "sentences": [["text"]] * 10,
                },
            }
            for i in range(322)
        ]
        first = list(data.expand(original, dev, 400))
        for row in dev:
            row["answer"] = "different"
        second = list(data.expand(original, dev, 400))
        self.assertEqual(len(first), 1)
        self.assertNotEqual(first[0]["index"], 0)
        self.assertEqual(first[0]["index"], second[0]["index"])
        self.assertEqual(first[0]["context"], second[0]["context"])
        self.assertEqual(second[0]["answers"], ["different"])

    def test_learning(self):
        messages = learning.evaluation_messages("who", ["reference"], "prediction", TRACE)
        self.assertIn("(step 1)", messages[1]["content"])
        judge = Stub("invalid", {"results": grades()})
        result = learning.evaluate(judge, messages, 2)
        self.assertEqual(len(judge.requests), 2)
        self.assertNotIn("extra_body", judge.requests[0][1])
        self.assertEqual(judge.requests[0][1]["max_completion_tokens"], 4096)
        self.assertEqual(set(result), {"results", "model"})
        replies = [
            {
                "thinking": "ok",
                "summary": "notes",
                "situation": f"context {i}",
                "experience": f"rule {i}",
            }
            for i in range(8)
        ]
        model = Stub(*replies)
        items = learning.learn(model, 42, "q", "who", TRACE, result["results"])
        self.assertEqual(len(items), 4)
        self.assertEqual(items[2]["condition"], "next clue")
        self.assertEqual(items[3]["condition"], "question:who temp_memory:two clues")
        self.assertEqual(items[0]["situation"], "context 0")
        self.assertEqual(items[0]["experience"], "rule 1")
        self.assertEqual(model.requests[0][1]["seed"], model.requests[1][1]["seed"])
        self.assertNotIn("The IF clause must", model.requests[0][0][1]["content"])
        self.assertIn("The IF clause must", model.requests[1][0][1]["content"])
        self.assertRaises(ValueError, collect, items, {"another"})
        middle = [dict(g, rubrics={d: 2 for d in g["rubrics"]}) for g in grades()]
        self.assertEqual(learning.learn(Stub(), 42, "q", "who", TRACE, middle), [])

    def test_partial_grades(self):
        grade = {"module": "Reflection", "step": 1, "rubrics": {"custom": 2.5}}
        judge = Stub({"results": [grade]})
        with self.assertWarnsRegex(UserWarning, "returned grades"):
            result = learning.evaluate(judge, [], 2)
        self.assertEqual(len(judge.requests), 1)
        reply = {"thinking": "ok", "summary": "note", "situation": "s", "experience": "rule"}
        model = Stub(reply, reply)
        with self.assertWarnsRegex(UserWarning, "skipped"):
            items = learning.learn(model, 42, "q", "who", TRACE, [{}, *result["results"], grade])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["score"], 2.5)
        self.assertEqual(items[0]["module"], "Reflection")

    def test_usage(self):
        gen = Generator(Stub("invalid", {"situation": "owner"}), 0.3, 2048, seed=42, qid="q")
        gen.generate_single("q", schema=learning.schema("situation"))
        calls = gen.calls + [
            {"role": "answer", "prompt_tokens": 4, "completion_tokens": 2},
            {"role": "memory", "total_tokens": 500},
        ]
        self.assertEqual(online_tokens({"calls": calls}), 26)
        calls[0]["total_tokens"] = None
        self.assertEqual(online_tokens({"calls": calls}), 16)
        self.assertEqual(online_tokens({"calls": [calls[2]]}), 6)
        self.assertIsNone(online_tokens({"calls": [calls[0]]}))

    def test_partial_report(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            rows = {q: {"category": c} for q, c in zip("sabcd", [1, 1, 1, 2, 3])}
            for seed in (42, 43):
                write(root / str(seed) / "split.json", {"source": ["s"], "test": list("abcd")})
            for q in "abcd":
                record = {"qid": q, "seed": 42, "checkpoint": "one", "f1": 10, "bleu1": 20}
                if q == "a":
                    record["calls"] = [{"role": "answer", "total_tokens": 8}]
                if q != "c":
                    write(root / f"42/baseline/{q}.json", record)
                if q != "d":
                    write(root / f"42/predictions/{q}.json", dict(record, f1=30))
            with self.assertWarnsRegex(UserWarning, "missing"):
                report(root, rows, [42, 43])
            r = read(root / "report-42-43.json")
            self.assertEqual(r["splits"]["42"]["overall"]["n"], 2)
            self.assertEqual(r["splits"]["43"]["overall"]["n"], 0)
            self.assertIsNone(r["summary"]["category_2"]["f1"]["gam"]["mean"])
            self.assertEqual(r["summary"]["overall"]["tokens"]["gam"]["mean"], 8)
            self.assertEqual(r["summary"]["overall"]["f1"]["r2mem"]["mean"], 30)

    def test_paired_report(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            record = {"qid": "q", "checkpoint": "one"}
            for i in (42, 43, 44):
                write(root / str(i) / "baseline/q.json", dict(record, seed=i, f1=i - 33))
                write(root / str(i) / "split.json", {"source": ["source"], "test": ["q"]})
                calls = [
                    {"role": "research", "total_tokens": i},
                    {"role": "answer", "total_tokens": 7},
                ]
                write(root / str(i) / "predictions/q.json", dict(record, seed=i, f1=i, calls=calls))
            rows = {"q": {}, "source": {}}
            report(root, rows, [42, 43, 44])
            r = read(root / "report-42-43-44.json")
            self.assertEqual(set(r["summary"]["overall"]), {"f1", "tokens"})
            self.assertEqual(set(r["splits"]["42"]["overall"]), {"n", "f1", "tokens"})
            self.assertEqual(
                r["summary"]["overall"]["tokens"], {"gam": {"mean": None}, "r2mem": {"mean": 50}}
            )
            self.assertEqual(
                r["summary"]["overall"]["f1"], {"gam": {"mean": 10}, "r2mem": {"mean": 43}}
            )
            write(root / "42/baseline/q.json", dict(record, seed=43, f1=10))
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                report(root, rows, [42])
            write(root / "42/split.json", {"source": ["q"], "test": ["q"]})
            with self.assertRaisesRegex(ValueError, "overlapping"):
                report(root, rows, [42])

    def test_category_report(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()) as output:
            root = Path(folder)
            rows = {f"q{i}": {"category": i} for i in range(1, 5)}
            write(root / "42/split.json", {"source": ["source"], "test": list(rows)})
            for q, row in rows.items():
                calls = [
                    {"role": "research", "total_tokens": row["category"] * 10},
                    {"role": "answer", "total_tokens": 2},
                ]
                record = {"qid": q, "checkpoint": "one", "calls": calls, "bleu1": 20}
                write(root / f"42/baseline/{q}.json", dict(record, seed=42, f1=10))
                write(root / f"42/predictions/{q}.json", dict(record, seed=42, f1=row["category"]))
            report(root, dict(rows, source={"category": 1}), [42])
            data = read(root / "report-42.json")
            scopes = [f"category_{i}" for i in range(1, 5)] + ["overall"]
            self.assertEqual(list(data["summary"]), scopes)
            self.assertEqual(list(data["splits"]["42"]), scopes)
            self.assertEqual(data["summary"]["overall"]["f1"]["r2mem"]["mean"], 2.5)
            self.assertEqual(data["summary"]["overall"]["tokens"]["r2mem"]["mean"], 27)
            self.assertEqual(data["summary"]["category_4"]["tokens"]["gam"]["mean"], 42)
            lines = output.getvalue().splitlines()
            self.assertEqual(len(lines), 6)
            self.assertEqual(
                " ".join(lines[0].split()),
                "Scope GAM F1 R²-Mem F1 GAM BLEU-1 R²-Mem BLEU-1 GAM tokens/query R²-Mem tokens/query",
            )
            for line, scope in zip(lines[1:], scopes):
                self.assertTrue(line.startswith(scope.replace("_", " ").capitalize()))
                self.assertEqual(set(data["summary"][scope]), {"f1", "bleu1", "tokens"})
                self.assertEqual(set(data["splits"]["42"][scope]), {"n", "f1", "bleu1", "tokens"})
                for metric in ("f1", "bleu1", "tokens"):
                    self.assertEqual(set(data["splits"]["42"][scope][metric]), {"gam", "r2mem"})
                    self.assertEqual(set(data["summary"][scope][metric]), {"gam", "r2mem"})

    def test_two_rounds(self):
        records = collect(
            [
                {
                    "qid": q,
                    "module": m,
                    "step": 0,
                    "situation": q,
                    "condition": q,
                    "experience": q + " rule",
                }
                for m in learning.MODULES
                for q in ("one", "two", "three", "owner")
            ],
            {"one", "two", "three", "owner"},
        )
        bank = Bank(Encoder(), records)
        for dataset in ("locomo", "hotpotqa", "narrativeqa"):
            g, ev = connect(ROOT, dataset)
            memory, pages = g.InMemoryMemoryStore(), g.InMemoryPageStore()
            memory.add("abstract")
            pages.add(g.Page(header="page", content="the passage"))
            index = g.IndexRetriever({})
            index.page_store = pages
            ctx = memory, pages, {"page_index": index}, "one"
            doc = Documents.__new__(Documents)
            doc.gam = g
            from threading import Lock

            doc.eval, doc.args, doc.lock, doc.tokenizer = (
                ev,
                SimpleNamespace(dataset=dataset),
                Lock(),
                None,
            )
            situation = {"situation": "owner"}
            doc.model = Stub(
                situation,
                PLAN,
                TRACE[0]["temp_memory"],
                situation,
                {"enough": False},
                {"new_requests": ["next clue"]},
                situation,
                PLAN,
                TRACE[1]["temp_memory"],
                situation,
                {"enough": True},
                "Ada",
            )
            row = {"question": "who", "gold": ["protected gold"], "category": 1}
            with redirect_stdout(StringIO()):
                result = doc.predict("heldout", row, ctx, 42, bank)
            self.assertEqual(result["trace"], TRACE)
            self.assertEqual(doc.model.requests[-1][1]["max_tokens"], 256)
            self.assertEqual(len(result["calls"]), 12)
            self.assertEqual(len(result["routing"]), 4)
            self.assertTrue(all(len(r["selected"]) == 3 for r in result["routing"]))
            self.assertNotIn("protected gold", str(doc.model.requests))
            self.assertIn("owner rule", doc.model.requests[1][0][0]["content"])
            self.assertIn("next clue", doc.model.requests[6][0][0]["content"])
            self.assertEqual(doc.model.requests[0][1]["seed"], seed_for(42, "heldout/research/1"))
            doc.model = Stub(PLAN, TRACE[0]["temp_memory"], {"enough": True}, "Ada")
            with redirect_stdout(StringIO()):
                result = doc.predict("heldout", row, ctx, 43, None)
            self.assertEqual(doc.model.requests[0][1]["seed"], seed_for(43, "heldout/research/1"))
            self.assertEqual(doc.model.requests[-1][1]["seed"], seed_for(43, "heldout/answer/1"))
            self.assertEqual(doc.model.requests[-1][1]["max_tokens"], 256)
            self.assertEqual(len(result["trace"]), 1)
            self.assertEqual(result["routing"], [])
            self.assertEqual(len(result["calls"]), 4)
