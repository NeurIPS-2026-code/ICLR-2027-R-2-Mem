import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from test_method import TRACE, Encoder, Stub, grades

from r2mem import __main__ as cli
from r2mem.common import read, write
from r2mem.gam_adapter import Documents


class Pipeline(unittest.TestCase):
    def test_hotpotqa_prepare_and_report(self):
        rows = {f"q{i}": {"sid": str(i)} for i in range(128)}
        with (
            TemporaryDirectory() as tmp,
            patch.object(cli.data, "load", return_value=(rows, {})),
            patch.object(cli, "Documents") as documents,
            redirect_stdout(StringIO()),
        ):
            argv = ["r2mem", "hotpotqa", "--seeds", "42", "--output", tmp, "--stage"]
            with patch.object(sys, "argv", argv + ["prepare"]):
                cli.main()
            documents.assert_not_called()
            path = Path(tmp) / "hotpotqa-56k/Qwen2.5-7B-Instruct/42/split.json"
            split = read(path)
            self.assertEqual(split, cli.data.split("hotpotqa", rows, 42))
            a, b = split["source"], split["test"]
            a[0], b[0] = b[0], a[0]
            write(path, split)
            with (
                patch.object(sys, "argv", argv + ["report"]),
                self.assertRaisesRegex(ValueError, "different split"),
            ):
                cli.main()

    def test_resume(self):
        generated = []

        class FakeDocuments(Documents):
            def __init__(self, args, docs, base):
                self.args = args
                self.model = model

            def prepare(self, sid, seed):
                return f"{sid}-{seed}"

            def predict(self, qid, row, context, seed, bank):
                if read(out / str(seed) / "split.json") != parts:
                    raise AssertionError("Split must be fixed before inference")
                if bank is not None:
                    for entries in bank.records.values():
                        if qid in {e["qid"] for e in entries}:
                            raise AssertionError("Source/test overlap")
                generated.append((seed, qid, bank is None))
                return {
                    "qid": qid,
                    "seed": seed,
                    "pred": f"prediction-{seed}",
                    "trace": TRACE,
                    "checkpoint": context,
                    "f1": seed - 33 if bank is None else 15,
                }

        model = Stub(
            *[{"thinking": "ok", "summary": "notes", "situation": "a", "experience": "rule"}] * 72
        )
        judge = Stub(*[{"results": grades()}] * 9)
        rows = {
            f"q{n}": {"question": "question", "gold": ["reference"], "sid": "document"}
            for n in range(5)
        }
        parts = {"source": ["q0", "q1", "q2"], "test": ["q3", "q4"]}
        with (
            TemporaryDirectory() as tmp,
            patch.object(cli, "Documents", FakeDocuments),
            patch.object(cli.data, "load", return_value=(rows, {})),
            patch.object(cli.data, "split", return_value=parts) as split,
            patch.object(cli, "endpoint", return_value=judge),
            patch.dict(
                sys.modules,
                {
                    "sentence_transformers": SimpleNamespace(
                        SentenceTransformer=lambda *a, **kw: Encoder()
                    )
                },
            ),
            patch.object(
                sys,
                "argv",
                [
                    "r2mem",
                    "hotpotqa",
                    "--output",
                    tmp,
                    "--workers",
                    "1",
                    "--judge-temperature",
                    "0.2",
                ],
            ),
            redirect_stdout(StringIO()),
        ):
            out = Path(tmp) / "hotpotqa-56k/Qwen2.5-7B-Instruct"
            cli.main()
            self.assertEqual(len(generated), 21)
            self.assertEqual(read(out / "config.json")["judge_temperature"], 0.2)
            self.assertEqual({params["temperature"] for _, params in judge.requests}, {0.2})
            self.assertEqual({params["temperature"] for _, params in model.requests}, {0.3})
            for i, seed in enumerate((42, 43, 44)):
                self.assertEqual(split.call_args_list[i].args, ("hotpotqa", rows, seed, False))
                self.assertIn(f"prediction-{seed}", judge.requests[3 * i][0][1]["content"])
                for q in rows:
                    self.assertIn((seed, q, True), generated)
                    baseline = read(out / str(seed) / "baseline" / f"{q}.json")
                    self.assertEqual(baseline["seed"], seed)
            generated.clear()
            cli.main()
            self.assertFalse(generated)
            self.assertEqual(len(judge.requests), 9)
            self.assertEqual(len(model.requests), 72)
            self.assertEqual(
                read(out / "report-42-43-44.json")["summary"]["overall"]["f1"],
                {"gam": {"mean": 10}, "r2mem": {"mean": 15}},
            )
            (out / "43/baseline/q4.json").unlink()
            cli.main()
            self.assertEqual(generated, [(43, "q4", True)])
            path = out / "42/bank.json"
            path.write_text(json.dumps({}), encoding="utf-8")
            with self.assertRaises(ValueError):
                cli.main()
